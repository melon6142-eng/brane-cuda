#include "qwen4_kernels.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float sp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float sp_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

/* One block per query head, 16 warps split the selected tokens. */
__global__ void qsa_sparse_attn_kernel(
    const float* __restrict__ q_post,
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int* __restrict__ expanded,
    float* __restrict__ attn_gated,
    int seq) {
    const int h = (int)blockIdx.x;
    if (h >= 16) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const int kv = h >> 3;

    __shared__ float qsh[256];
    __shared__ float gsh[256];
    __shared__ float scores[2051];
    __shared__ float pacc[16][256];
    __shared__ float psum[16];
    __shared__ float mx_s;
    __shared__ int nsel_s;

    if (tid == 0) {
        int n = expanded[2051];
        if (n < 0) n = 0;
        if (n > 2051) n = 2051;
        nsel_s = n;
    }
    if (tid < 256) {
        qsh[tid] = q_post[h * 256 + tid];
        gsh[tid] = gate[h * 256 + tid];
    }
    __syncthreads();
    const int n_sel = nsel_s;

    for (int i = warp; i < n_sel; i += nwarps) {
        int idx = expanded[i];
        float partial = 0.f;
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* k = k_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                partial += qsh[lane + t * 32] * __bfloat162float(k[lane + t * 32]);
        }
        float dot = sp_warp_sum(partial);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (lane == 0)
            scores[i] = (idx >= 0 && idx < seq) ? dot * 0.0625f : -1.0e30f;
    }
    __syncthreads();

    float my = -1.0e30f;
    for (int i = tid; i < n_sel; i += (int)blockDim.x) my = fmaxf(my, scores[i]);
    my = sp_warp_max(my);
    if (lane == 0) psum[warp] = my;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < nwarps) ? psum[lane] : -1.0e30f;
        m = sp_warp_max(m);
        if (lane == 0) mx_s = m;
    }
    __syncthreads();
    const float mx = mx_s;

    for (int d = lane; d < 256; d += 32) pacc[warp][d] = 0.f;
    if (lane == 0) psum[warp] = 0.f;
    __syncwarp();

    for (int i = warp; i < n_sel; i += nwarps) {
        float w = expf(scores[i] - mx);
        if (lane == 0) psum[warp] += w;
        int idx = expanded[i];
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* v = v_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                int d = lane + t * 32;
                pacc[warp][d] += w * __bfloat162float(v[d]);
            }
        }
    }
    __syncthreads();

    if (tid < 256) {
        float a = 0.f;
        for (int w = 0; w < nwarps; ++w) a += pacc[w][tid];
        float s = 0.f;
        if (tid == 0) {
            for (int w = 0; w < nwarps; ++w) s += psum[w];
            psum[0] = s;
        }
    }
    __syncthreads();
    if (tid < 256) {
        float inv = (psum[0] > 0.f) ? (1.f / psum[0]) : 0.f;
        float sig = 1.f / (1.f + expf(-gsh[tid]));
        float a = 0.f;
        for (int w = 0; w < nwarps; ++w) a += pacc[w][tid];
        attn_gated[h * 256 + tid] = a * inv * sig;
    }
}

extern "C" int qwen4_launch_qsa_sparse_attn(
    const float* q_post,
    const float* gate,
    const unsigned short* k_cache,
    const unsigned short* v_cache,
    const int* expanded,
    float* attn_gated,
    int seq) {
    qsa_sparse_attn_kernel<<<16, 512>>>(
        q_post, gate,
        reinterpret_cast<const __nv_bfloat16*>(k_cache),
        reinterpret_cast<const __nv_bfloat16*>(v_cache),
        expanded, attn_gated, seq);
    return (int)cudaGetLastError();
}
