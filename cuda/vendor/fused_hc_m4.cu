#include "qwen4_kernels.h"

#include <cuda_runtime.h>

/* Three launches per HC call:
   1. optional combine + grouped Gemma RMSNorm
   2. one block per down/inject row, four warps split K
   3. up projection fused into the sigmoid gate mix
   Weights use ld.global.cs.v4.u32 so a stack of distinct HC weights
   does not stay resident in L2.
*/

static __device__ __forceinline__ uint4 ldcs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ float sigmoidf_hc(float x) {
    return 1.f / (1.f + expf(-x));
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ float dot8(uint4 v, const float* x) {
    float4 a = *reinterpret_cast<const float4*>(x);
    float4 c = *reinterpret_cast<const float4*>(x + 4);
    float b0 = __uint_as_float((v.x & 0xffffu) << 16);
    float b1 = __uint_as_float(v.x & 0xffff0000u);
    float b2 = __uint_as_float((v.y & 0xffffu) << 16);
    float b3 = __uint_as_float(v.y & 0xffff0000u);
    float b4 = __uint_as_float((v.z & 0xffffu) << 16);
    float b5 = __uint_as_float(v.z & 0xffff0000u);
    float b6 = __uint_as_float((v.w & 0xffffu) << 16);
    float b7 = __uint_as_float(v.w & 0xffff0000u);
    return a.x * b0 + a.y * b1 + a.z * b2 + a.w * b3 + c.x * b4 + c.y * b5 + c.z * b6 + c.w * b7;
}

__global__ void hc_combine_norm_kernel(Qwen4HcParams p) {
    const int m = (int)blockIdx.x >> 2;
    const int s = (int)blockIdx.x & 3;
    const int tid = (int)threadIdx.x;
    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + s] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const float* src = p.h_prev + ((size_t)m * 8192 + (size_t)s * 2048);
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)s * 2048;
    float* hout = p.h_out + ((size_t)m * 8192 + (size_t)s * 2048);
    float* xn = p.xn + ((size_t)m * 8192 + (size_t)s * 2048);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        float h = src[idx];
        if (p.has_prev) h += blk[idx] * scale;
        hout[idx] = h;
        ss += h * h;
    }
    __shared__ float red[128];
    red[tid] = ss;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] * (1.f / 2048.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        float yv = hout[idx] * inv;
        xn[idx] = yv * (1.f + nw[idx]);
    }
}

__global__ void __launch_bounds__(128, 4)
hc_down_kernel(Qwen4HcParams p) {
    const int row = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const unsigned short* rowp = p.w_down + (size_t)row * 8192;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        int k = (warp * 32 + lane) * 8 + t * 1024;
        uint4 v = ldcs_v4(rowp + k);
        const float* x0 = p.xn + k;
        acc0 += dot8(v, x0);
        if (p.M > 1) acc1 += dot8(v, x0 + 8192);
        if (p.M > 2) acc2 += dot8(v, x0 + 16384);
        if (p.M > 3) acc3 += dot8(v, x0 + 24576);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    acc2 = warp_sum(acc2);
    acc3 = warp_sum(acc3);
    __shared__ float part[4][4];
    if (lane == 0) {
        part[warp][0] = acc0;
        part[warp][1] = acc1;
        part[warp][2] = acc2;
        part[warp][3] = acc3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s0 = part[0][0] + part[1][0] + part[2][0] + part[3][0];
        float s1 = part[0][1] + part[1][1] + part[2][1] + part[3][1];
        float s2 = part[0][2] + part[1][2] + part[2][2] + part[3][2];
        float s3 = part[0][3] + part[1][3] + part[2][3] + part[3][3];
        float s[4] = {s0, s1, s2, s3};
        for (int m = 0; m < p.M; ++m) {
            if (row < 256) {
                float x = s[m] * 0.25f;
                p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
            } else if (p.inj) {
                p.inj[(size_t)m * 4 + (row - 256)] = s[m];
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
hc_up_kernel(Qwen4HcParams p) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int d = (int)blockIdx.x * 4 + warp;
    uint4 vs[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned short* rowp = p.w_up + ((size_t)(s * 2048 + d) * 256);
        vs[s] = ldcs_v4(rowp + lane * 8);
    }
    float mix0 = 0.f, mix1 = 0.f, mix2 = 0.f, mix3 = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float g0 = warp_sum(dot8(vs[s], p.lowrank + lane * 8));
        float g1 = 0.f, g2 = 0.f, g3 = 0.f;
        if (p.M > 1) g1 = warp_sum(dot8(vs[s], p.lowrank + 256 + lane * 8));
        if (p.M > 2) g2 = warp_sum(dot8(vs[s], p.lowrank + 512 + lane * 8));
        if (p.M > 3) g3 = warp_sum(dot8(vs[s], p.lowrank + 768 + lane * 8));
        if (lane == 0) {
            mix0 += sigmoidf_hc(g0) * p.xn[(size_t)s * 2048 + d];
            if (p.M > 1) mix1 += sigmoidf_hc(g1) * p.xn[8192 + (size_t)s * 2048 + d];
            if (p.M > 2) mix2 += sigmoidf_hc(g2) * p.xn[16384 + (size_t)s * 2048 + d];
            if (p.M > 3) mix3 += sigmoidf_hc(g3) * p.xn[24576 + (size_t)s * 2048 + d];
        }
    }
    if (lane == 0) {
        p.y[d] = 0.25f * mix0;
        if (p.M > 1) p.y[2048 + d] = 0.25f * mix1;
        if (p.M > 2) p.y[4096 + d] = 0.25f * mix2;
        if (p.M > 3) p.y[6144 + d] = 0.25f * mix3;
    }
}

extern "C" int qwen4_launch_hc(const Qwen4HcParams* params) {
    if (!params || params->M < 1 || params->M > 4) return 1;
    hc_combine_norm_kernel<<<params->M * 4, 128>>>(*params);
    int rows = params->use_combine ? 260 : 256;
    hc_down_kernel<<<rows, 128>>>(*params);
    hc_up_kernel<<<512, 128>>>(*params);
    return (int)cudaGetLastError();
}
