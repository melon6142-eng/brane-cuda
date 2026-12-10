#include "mma16n8_v4.cuh"
#include "qwen4_kernels.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>

/* M=1..1024 HyperConnection.
   combine + grouped RMS stays one block per stream.
   down and up are the shared bf16 GEMM (weights reused inside each 32-token strip).
   silu(down/4) and the 4-stream gate mix are the epilogue.
*/

static __device__ __forceinline__ float sigmoidf_hc(float x) {
    return 1.f / (1.f + expf(-x));
}

__global__ void hc_combine_norm_wide(Qwen4HcParams p) {
    const int m = (int)blockIdx.x >> 2;
    const int s = (int)blockIdx.x & 3;
    if (m >= p.M) return;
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
        xn[idx] = hout[idx] * inv * (1.f + nw[idx]);
    }
}

__global__ void hc_silu_kernel(const float* down, float* lowrank, float* inj, int M, int rows, int use_combine) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * rows;
    if (idx >= total) return;
    int m = idx / rows;
    int r = idx - m * rows;
    float s = down[idx];
    if (r < 256) {
        float x = s * 0.25f;
        lowrank[(size_t)m * 256 + r] = x * (1.f / (1.f + expf(-x)));
    } else if (r < 260 && use_combine && inj) {
        inj[(size_t)m * 4 + (r - 256)] = s;
    }
}

__global__ void hc_mix_kernel(const float* gate, const float* xn, float* y, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * 2048;
    if (i >= total) return;
    int m = i >> 11;
    int d = i & 2047;
    float mix = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        float g = gate[(size_t)m * 8192 + row];
        mix += (1.f / (1.f + expf(-g))) * xn[(size_t)m * 8192 + row];
    }
    y[i] = 0.25f * mix;
}

static __device__ void hc_mma_xt(
    float d[4], const float* X, int stride, int M, int k0,
    const __nv_bfloat16* W, int nrows, int n0, int lane, __nv_bfloat16* Xs) {
    for (int i = lane; i < 16 * 8; i += 32) {
        int k = i >> 3;
        int m = i & 7;
        float v = (m < M) ? X[(size_t)m * stride + k0 + k] : 0.f;
        Xs[k * 8 + m] = __float2bfloat16(v);
    }
    __syncwarp();
    int src = lane >> 2;
    int g = lane & 3;
    uint4 lo0 = make_uint4(0, 0, 0, 0), lo1 = lo0, hi0 = lo0, hi1 = lo0;
    if (n0 + src < nrows) {
        const __nv_bfloat16* rp = W + ((size_t)(n0 + src) * stride + k0);
        lo0 = ldcs_v4(rp);
        lo1 = ldcs_v4(rp + 8);
    }
    if (n0 + src + 8 < nrows) {
        const __nv_bfloat16* hp = W + ((size_t)(n0 + src + 8) * stride + k0);
        hi0 = ldcs_v4(hp);
        hi1 = ldcs_v4(hp + 8);
    }
    int brow = (lane & 3) * 2;
    int bcol = lane >> 2;
    uint32_t b0 = (uint32_t)__bfloat16_as_ushort(Xs[brow * 8 + bcol]) |
                  ((uint32_t)__bfloat16_as_ushort(Xs[(brow + 1) * 8 + bcol]) << 16);
    uint32_t b1 = (uint32_t)__bfloat16_as_ushort(Xs[(brow + 8) * 8 + bcol]) |
                  ((uint32_t)__bfloat16_as_ushort(Xs[(brow + 9) * 8 + bcol]) << 16);
    mma16n8k16_bf16(d, word8(lo0, lo1, g), word8(hi0, hi1, g), word8(lo0, lo1, g + 4), word8(hi0, hi1, g + 4), b0, b1);
    __syncwarp();
}

__global__ void __launch_bounds__(128, 8)
hc_down_small(Qwen4HcParams p) {
    const int row = (int)blockIdx.x;
    const int rows = p.use_combine ? 260 : 256;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int M = p.M;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(p.w_down) + (size_t)row * 8192;
    for (int step = tid; step < 8192 / 8; step += 128) {
        int k = step * 8;
        uint4 raw = ldcs_v4(wrow + k);
        unsigned word[4] = {raw.x, raw.y, raw.z, raw.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short bits = (j & 1) ? (unsigned short)(word[j >> 1] >> 16) : (unsigned short)word[j >> 1];
            wv[j] = __bfloat162float(__ushort_as_bfloat16(bits));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) continue;
            float4 a = *reinterpret_cast<const float4*>(p.xn + ((size_t)m * 8192 + k));
            float4 b = *reinterpret_cast<const float4*>(p.xn + ((size_t)m * 8192 + k + 4));
            acc[m] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w;
            acc[m] += wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        acc[m] = v;
    }
    __shared__ float sm[4][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) sm[warp][m] = acc[m];
    }
    __syncthreads();
    if (tid != 0 || row >= rows) return;
    for (int m = 0; m < M; ++m) {
        float s = sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m];
        if (row < 256) {
            float x = s * 0.25f;
            p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
        } else if (p.inj) {
            p.inj[(size_t)m * 4 + (row - 256)] = s;
        }
    }
}

__global__ void __launch_bounds__(32, 8)
hc_up_small(Qwen4HcParams p, float* gate) {
    const int n0 = (int)blockIdx.x * 16;
    const int lane = (int)threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 Xs[16 * 8];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < 256; k0 += 16)
        hc_mma_xt(d, p.lowrank, 256, p.M, k0, reinterpret_cast<const __nv_bfloat16*>(p.w_up), 8192, n0, lane, Xs);
    int row = lane >> 2;
    int col = (lane & 3) * 2;
    int r0 = n0 + row;
    int r1 = r0 + 8;
    if (col < p.M) gate[(size_t)col * 8192 + r0] = d[0];
    if (col + 1 < p.M) gate[(size_t)(col + 1) * 8192 + r0] = d[1];
    if (col < p.M) gate[(size_t)col * 8192 + r1] = d[2];
    if (col + 1 < p.M) gate[(size_t)(col + 1) * 8192 + r1] = d[3];
}

__global__ void hc_combine_norm_quant_wide(
    Qwen4HcParams p, unsigned char* __restrict__ xn_q, __nv_bfloat16* __restrict__ xn_bf, float* __restrict__ xn_s) {
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int s = tid >> 7;
    const int t = tid & 127;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + s] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const float* src = p.h_prev + ((size_t)m * 8192 + (size_t)s * 2048);
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)s * 2048;
    float* hout = p.h_out + ((size_t)m * 8192 + (size_t)s * 2048);
    float hv[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = t + i * 128;
        float h = src[idx];
        if (p.has_prev) h += blk[idx] * scale;
        hout[idx] = h;
        hv[i] = h;
        ss += h * h;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float smem[4][4];
    if (lane == 0) smem[s][t >> 5] = ss;
    __syncthreads();
    float stream_ss = smem[s][0] + smem[s][1] + smem[s][2] + smem[s][3];
    float inv = rsqrtf(stream_ss * (1.f / 2048.f) + 1e-6f);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = t + i * 128;
        float v = hv[i] * inv * (1.f + nw[idx]);
        hv[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smax[16];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 16) ? smax[lane] : 0.f;
        for (int off = 8; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        if (lane == 0) {
            float sc = (mv > 0.f) ? (mv / 448.f) : 1.f;
            smax[0] = sc;
            xn_s[m] = sc;
        }
    }
    __syncthreads();
    float inv_s = 1.f / smax[0];
    unsigned char* xq_dst = xn_q + ((size_t)m * 8192 + (size_t)s * 2048);
    __nv_bfloat16* xbf_dst = xn_bf + ((size_t)m * 8192 + (size_t)s * 2048);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = t + i * 128;
        float v = hv[i];
        xbf_dst[idx] = __float2bfloat16(v);
        xq_dst[idx] = (unsigned char)__nv_cvt_float_to_fp8(v * inv_s, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void hc_mix_scaled_bf_f4(
    const __nv_bfloat16* __restrict__ gate_bf, const float* __restrict__ as, const float* __restrict__ bs,
    const __nv_bfloat16* __restrict__ xn_bf, float* __restrict__ y, int M) {
    int i4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i4 >= M * 512) return;
    int m = i4 >> 9;
    int d4 = i4 & 511;
    float a = as[m];
    float4 mix = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off4 = (size_t)m * 2048 + (size_t)s * 512 + d4;
        float4 bv = reinterpret_cast<const float4*>(bs)[s * 512 + d4];
        uint2 gu = reinterpret_cast<const uint2*>(gate_bf)[off4];
        uint2 xu = reinterpret_cast<const uint2*>(xn_bf)[off4];
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gu.y));
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        mix.x += (1.f / (1.f + expf(-(g0.x * a * bv.x)))) * x0.x;
        mix.y += (1.f / (1.f + expf(-(g0.y * a * bv.y)))) * x0.y;
        mix.z += (1.f / (1.f + expf(-(g1.x * a * bv.z)))) * x1.x;
        mix.w += (1.f / (1.f + expf(-(g1.y * a * bv.w)))) * x1.y;
    }
    reinterpret_cast<float4*>(y)[i4] = make_float4(0.25f * mix.x, 0.25f * mix.y, 0.25f * mix.z, 0.25f * mix.w);
}

__global__ void hc_mix_scaled_f32_f4(
    const float* __restrict__ gate, const float* __restrict__ as, const float* __restrict__ bs,
    const __nv_bfloat16* __restrict__ xn_bf, float* __restrict__ y, int M) {
    int i4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i4 >= M * 512) return;
    int m = i4 >> 9;
    int d4 = i4 & 511;
    float a = as[m];
    float4 mix = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        size_t off4 = (size_t)m * 2048 + (size_t)s * 512 + d4;
        float4 bv = reinterpret_cast<const float4*>(bs)[s * 512 + d4];
        float4 g = reinterpret_cast<const float4*>(gate)[off4];
        uint2 xu = reinterpret_cast<const uint2*>(xn_bf)[off4];
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xu.y));
        mix.x += (1.f / (1.f + expf(-(g.x * a * bv.x)))) * x0.x;
        mix.y += (1.f / (1.f + expf(-(g.y * a * bv.y)))) * x0.y;
        mix.z += (1.f / (1.f + expf(-(g.z * a * bv.z)))) * x1.x;
        mix.w += (1.f / (1.f + expf(-(g.w * a * bv.w)))) * x1.y;
    }
    reinterpret_cast<float4*>(y)[i4] = make_float4(0.25f * mix.x, 0.25f * mix.y, 0.25f * mix.z, 0.25f * mix.w);
}

extern "C" int qwen4_dense_bf16_mnk(const float* x, const unsigned short* w, float* y, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk(const float* x, const unsigned char* w, const float* scale, float* y, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_preq(const unsigned char* xq, const float* xs, const unsigned char* w, const float* scale, float* y, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_raw(const float* x, const unsigned char* w, float* y, const float** x_scale_out, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_raw_bf16(const float* x, const unsigned char* w, __nv_bfloat16* y, const float** x_scale_out, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_preq_raw_bf16(const unsigned char* xq, const unsigned char* w, __nv_bfloat16* y, int M, int N, int K);
extern "C" int qwen4_hc_get_w8a8();

__global__ void hc_scale_silu_quant_bf_wide(
    const __nv_bfloat16* __restrict__ down_bf,
    const float* __restrict__ xn_s,
    const float* __restrict__ s_down,
    unsigned char* __restrict__ lr_q,
    float* __restrict__ lr_s,
    float* __restrict__ inj,
    int M,
    int use_combine)
{
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const float as = xn_s[m];
    if (use_combine && inj && tid < 4) {
        float iv = __bfloat162float(down_bf[(size_t)m * 272 + (256 + tid)]) * as * s_down[256 + tid];
        inj[(size_t)m * 4 + tid] = iv;
    }
    float s = __bfloat162float(down_bf[(size_t)m * 272 + tid]) * as * s_down[tid];
    float x = s * 0.25f;
    float v = x * (1.f / (1.f + __expf(-x)));
    float a = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (warp == 0) {
        a = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0) {
            float sc = (a > 0.f) ? (a / 448.f) : 1.f;
            sm[0] = sc;
            lr_s[m] = sc;
        }
    }
    __syncthreads();
    float inv = 1.f / sm[0];
    lr_q[(size_t)m * 256 + tid] = (unsigned char)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
}

/* ---- BF16 residual-stream variant (Sprint 3B) ----
   Same math as hc_combine_norm_quant_wide (fp32 internal accumulation, bf16
   I/O on the residual stream only). uint2-vectorized bf16 load/store. */

static __device__ __forceinline__ uint2 ld_cs_u2_hc(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}
static __device__ __forceinline__ void st_cs_u2_hc(void* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__global__ void hc_combine_norm_quant_wide_bf(
    Qwen4HcParamsBf p, unsigned char* __restrict__ xn_q, __nv_bfloat16* __restrict__ xn_bf, float* __restrict__ xn_s) {
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int s = tid >> 7;
    const int t = tid & 127;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + s] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const __nv_bfloat16* src = p.h_prev + ((size_t)m * 8192 + (size_t)s * 2048);
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)s * 2048;
    __nv_bfloat16* hout = p.h_out + ((size_t)m * 8192 + (size_t)s * 2048);
    float hv[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = i * 512 + t * 4;
        uint2 raw = ld_cs_u2_hc(src + base);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float4 bv = p.has_prev ? *reinterpret_cast<const float4*>(blk + base) : make_float4(0.f, 0.f, 0.f, 0.f);
        float h0 = p.has_prev ? (f0.x + bv.x * scale) : f0.x;
        float h1 = p.has_prev ? (f0.y + bv.y * scale) : f0.y;
        float h2 = p.has_prev ? (f1.x + bv.z * scale) : f1.x;
        float h3 = p.has_prev ? (f1.y + bv.w * scale) : f1.y;
        hv[i * 4 + 0] = h0;
        hv[i * 4 + 1] = h1;
        hv[i * 4 + 2] = h2;
        hv[i * 4 + 3] = h3;
        ss += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
        __nv_bfloat162 o0 = __floats2bfloat162_rn(h0, h1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(h2, h3);
        uint2 out_u;
        out_u.x = *reinterpret_cast<const unsigned int*>(&o0);
        out_u.y = *reinterpret_cast<const unsigned int*>(&o1);
        st_cs_u2_hc(hout + base, out_u);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float smem[4][4];
    if (lane == 0) smem[s][t >> 5] = ss;
    __syncthreads();
    float stream_ss = smem[s][0] + smem[s][1] + smem[s][2] + smem[s][3];
    float inv = rsqrtf(stream_ss * (1.f / 2048.f) + 1e-6f);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = i * 512 + t * 4;
        float4 w4 = *reinterpret_cast<const float4*>(nw + base);
        float v0 = hv[i * 4 + 0] * inv * (1.f + w4.x);
        float v1 = hv[i * 4 + 1] * inv * (1.f + w4.y);
        float v2 = hv[i * 4 + 2] * inv * (1.f + w4.z);
        float v3 = hv[i * 4 + 3] * inv * (1.f + w4.w);
        hv[i * 4 + 0] = v0;
        hv[i * 4 + 1] = v1;
        hv[i * 4 + 2] = v2;
        hv[i * 4 + 3] = v3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smax[16];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 16) ? smax[lane] : 0.f;
        for (int off = 8; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        if (lane == 0) {
            float sc = (mv > 0.f) ? (mv / 448.f) : 1.f;
            smax[0] = sc;
            xn_s[m] = sc;
        }
    }
    __syncthreads();
    float inv_s = 1.f / smax[0];
    unsigned char* xq_dst = xn_q + ((size_t)m * 8192 + (size_t)s * 2048);
    __nv_bfloat16* xbf_dst = xn_bf + ((size_t)m * 8192 + (size_t)s * 2048);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = i * 512 + t * 4;
        float v0 = hv[i * 4 + 0], v1 = hv[i * 4 + 1], v2 = hv[i * 4 + 2], v3 = hv[i * 4 + 3];
        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
        uint2 out_u;
        out_u.x = *reinterpret_cast<const unsigned int*>(&o0);
        out_u.y = *reinterpret_cast<const unsigned int*>(&o1);
        *reinterpret_cast<uint2*>(xbf_dst + base) = out_u;
        unsigned char qb[4];
        qb[0] = (unsigned char)__nv_cvt_float_to_fp8(v0 * inv_s, __NV_SATFINITE, __NV_E4M3);
        qb[1] = (unsigned char)__nv_cvt_float_to_fp8(v1 * inv_s, __NV_SATFINITE, __NV_E4M3);
        qb[2] = (unsigned char)__nv_cvt_float_to_fp8(v2 * inv_s, __NV_SATFINITE, __NV_E4M3);
        qb[3] = (unsigned char)__nv_cvt_float_to_fp8(v3 * inv_s, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint1*>(xq_dst + base) = *reinterpret_cast<const uint1*>(qb);
    }
}

/* ---- BF16 residual-stream variant, non-fp8 path ---- */
__global__ void hc_combine_norm_wide_bf(Qwen4HcParamsBf p) {
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int t = tid & 127;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ssc = tid >> 7;
    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + ssc] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const __nv_bfloat16* src = p.h_prev + ((size_t)m * 8192 + (size_t)ssc * 2048);
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)ssc * 2048;
    __nv_bfloat16* hout = p.h_out + ((size_t)m * 8192 + (size_t)ssc * 2048);
    float hv[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = t * 16 + i * 4;
        uint2 raw = *reinterpret_cast<const uint2*>(src + base);
        __nv_bfloat162 h0 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
        __nv_bfloat162 h1 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
        float fv[4] = {__bfloat162float(h0.x), __bfloat162float(h0.y), __bfloat162float(h1.x), __bfloat162float(h1.y)};
        __nv_bfloat16 pb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float hh = fv[j];
            if (p.has_prev) hh += blk[base + j] * scale;
            hv[i * 4 + j] = hh;
            ss += hh * hh;
            pb[j] = __float2bfloat16(hh);
        }
        *reinterpret_cast<uint2*>(hout + base) = *reinterpret_cast<const uint2*>(pb);
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float smem[4][4];
    if (lane == 0) smem[ssc][t >> 5] = ss;
    __syncthreads();
    float stream_ss = smem[ssc][0] + smem[ssc][1] + smem[ssc][2] + smem[ssc][3];
    float inv = rsqrtf(stream_ss * (1.f / 2048.f) + 1e-6f);
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = t * 16 + i;
        float v = hv[i] * inv * (1.f + nw[idx]);
        hv[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smax[16];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 16) ? smax[lane] : 0.f;
        for (int off = 8; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        if (lane == 0) {
            float sc = (mv > 0.f) ? (mv / 448.f) : 1.f;
            smax[0] = sc;
        }
    }
    __syncthreads();
    float inv_s = 1.f / smax[0];
    float* xn_dst = p.xn + ((size_t)m * 8192 + (size_t)ssc * 2048);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = t * 16 + i * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            xn_dst[base + j] = hv[i * 4 + j] * inv_s;
        }
    }
}


static __device__ __forceinline__ void mma16n8k32_hc_v4(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128, 2)
hc_up_mix_fp8_wide_bf_k(
    const unsigned char* __restrict__ lq,
    const float* __restrict__ ls,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ s_up,
    const __nv_bfloat16* __restrict__ xn_bf,
    float* __restrict__ y_out,
    int M)
{
    __shared__ __align__(16) uint8_t xs[128 * 256];
    __shared__ __align__(16) uint8_t ws[2][16 * 256];
    __shared__ __align__(16) __nv_bfloat16 xns[4][32][16];

    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int d0 = (int)blockIdx.x * 16;
    const int m_cta = (int)blockIdx.y * 128;
    if (d0 >= 2048 || m_cta >= M) return;

    for (int i = tid; i < (128 * 256) / 16; i += 128) {
        int off = i << 4;
        int m_rel = off >> 8;
        int k = off & 255;
        int m = m_cta + m_rel;
        uint4 xv = (m < M)
            ? *reinterpret_cast<const uint4*>(lq + (size_t)m * 256 + k)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(xs + off) = xv;
    }

    auto load_ws = [&](int s, int buf) {
        int sbase = s * 2048;
        for (int i = tid; i < (16 * 256) / 16; i += 128) {
            int rr = i >> 4;
            int k16 = i & 15;
            uint4 wv = *reinterpret_cast<const uint4*>(w_up + (size_t)(sbase + d0 + rr) * 256 + (k16 << 4));
            *reinterpret_cast<uint4*>(ws[buf] + (i << 4)) = wv;
        }
    };

    load_ws(0, 0);
    __syncthreads();

    const int group = lane >> 2;
    const int t = lane & 3;
    const int r0 = d0 + group;
    const int r1 = r0 + 8;
    const int m_warp = m_cta + warp * 32;
    const uint8_t* xs_w = xs + warp * 32 * 256;

    float mix[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        mix[c][0] = 0.f; mix[c][1] = 0.f; mix[c][2] = 0.f; mix[c][3] = 0.f;
    }

    float sx0[4], sx1[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col0 = m_warp + c * 8 + t * 2;
        int col1 = col0 + 1;
        sx0[c] = (col0 < M) ? ls[col0] : 0.f;
        sx1[c] = (col1 < M) ? ls[col1] : 0.f;
    }

    const int xn_r = lane >> 1;
    const int xn_h = (lane & 1) * 8;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int buf = s & 1;
        if (s + 1 < 4) load_ws(s + 1, buf ^ 1);
        int sbase = s * 2048;

        // Coalesced 16-byte uint4 loads of xn_bf[m_warp + 0..31, sbase + d0..d0+15]
        for (int half = 0; half < 2; ++half) {
            int rr = half * 16 + xn_r;
            int gm = m_warp + rr;
            uint4 xv = (gm < M)
                ? *reinterpret_cast<const uint4*>(xn_bf + (size_t)gm * 8192 + sbase + d0 + xn_h)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&xns[warp][rr][xn_h]) = xv;
        }
        __syncwarp();

        float slo = s_up[sbase + r0];
        float shi = s_up[sbase + r1];
        float g[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            g[c][0] = 0.f; g[c][1] = 0.f; g[c][2] = 0.f; g[c][3] = 0.f;
        }
        const uint8_t* cur_ws = ws[buf];
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 32) {
            const uint8_t* ra = cur_ws + group * 256 + k0;
            const uint8_t* rb = cur_ws + (group + 8) * 256 + k0;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 4);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16 + t * 4);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 16 + t * 4);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t* xb = xs_w + (c * 8 + group) * 256 + k0;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                mma16n8k32_hc_v4(g[c], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int rel0 = c * 8 + t * 2;
            int rel1 = rel0 + 1;
            float x0 = __bfloat162float(xns[warp][rel0][group]);
            float x2 = __bfloat162float(xns[warp][rel0][group + 8]);
            float x1 = __bfloat162float(xns[warp][rel1][group]);
            float x3 = __bfloat162float(xns[warp][rel1][group + 8]);
            mix[c][0] += (1.f / (1.f + expf(-(g[c][0] * slo * sx0[c])))) * x0;
            mix[c][2] += (1.f / (1.f + expf(-(g[c][2] * shi * sx0[c])))) * x2;
            mix[c][1] += (1.f / (1.f + expf(-(g[c][1] * slo * sx1[c])))) * x1;
            mix[c][3] += (1.f / (1.f + expf(-(g[c][3] * shi * sx1[c])))) * x3;
        }
        if (s + 1 < 4) __syncthreads();
    }

    __syncthreads();
    float (*ys)[32][16] = reinterpret_cast<float (*)[32][16]>(xs);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int rel0 = c * 8 + t * 2;
        int rel1 = rel0 + 1;
        ys[warp][rel0][group]     = 0.25f * mix[c][0];
        ys[warp][rel0][group + 8] = 0.25f * mix[c][2];
        ys[warp][rel1][group]     = 0.25f * mix[c][1];
        ys[warp][rel1][group + 8] = 0.25f * mix[c][3];
    }
    __syncwarp();

    // Coalesced float4 stores to y_out
    const int yr_base = lane >> 2;
    const int yc4 = (lane & 3) * 4;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        int rr = sub * 8 + yr_base;
        int gm = m_warp + rr;
        if (gm < M) {
            *reinterpret_cast<float4*>(y_out + (size_t)gm * 2048 + d0 + yc4) =
                *reinterpret_cast<const float4*>(&ys[warp][rr][yc4]);
        }
    }
}

extern "C" int qwen4_launch_hc_wide_bf(const Qwen4HcParamsBf* params) {
    if (!params || params->M < 1 || params->M > 8192) return 1;
    if (params->M <= 64) return 5;  /* bf16 path is M > 64 only */
    static int s_hc_dbg = -1;
    if (s_hc_dbg < 0) { const char* e = getenv("QWEN4_HC_BF_DBG"); s_hc_dbg = (e && e[0] == '1') ? 1 : 0; }
    if (s_hc_dbg) fprintf(stderr, "HC-BF16 M=%d\n", params->M);
    static float* gate = nullptr;
    static float* down = nullptr;
    static __nv_bfloat16* down_bf = nullptr;
    static unsigned char* xn_q = nullptr;
    static __nv_bfloat16* xn_bf = nullptr;
    static __nv_bfloat16* gate_bf = nullptr;
    static float* xn_s = nullptr;
    static unsigned char* lr_q = nullptr;
    static float* lr_s = nullptr;
    static int g_hc_tile = -1;
    if (!gate) {
        if (cudaMalloc(&gate, (size_t)8192 * 8192 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&down, (size_t)8192 * 272 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&down_bf, (size_t)8192 * 272 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_q, (size_t)8192 * 8192) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_bf, (size_t)8192 * 8192 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&gate_bf, (size_t)8192 * 8192 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_s, (size_t)8192 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&lr_q, (size_t)8192 * 256) != cudaSuccess) return 2;
        if (cudaMalloc(&lr_s, (size_t)8192 * sizeof(float)) != cudaSuccess) return 2;
    }
    if (g_hc_tile < 0) {
        g_hc_tile = 512;
        const char* e = getenv("QWEN4_HC_TILE");
        if (e && e[0] != 0) {
            int t = atoi(e);
            if (t < 64) t = 64;
            if (t > 8192) t = 8192;
            g_hc_tile = t;
        }
    }
    for (int off = 0; off < params->M; off += g_hc_tile) {
        int n = params->M - off;
        if (n > g_hc_tile) n = g_hc_tile;
        if (n < 64) n = 64;  /* M>=64 gemm guard; kChunk-row buffers make the padded tail unused */
        Qwen4HcParamsBf sub = *params;
        sub.M = n;
        sub.h_prev = params->h_prev + (size_t)off * 8192;
        if (params->block_out) sub.block_out = params->block_out + (size_t)off * 2048;
        if (params->prev_inj) sub.prev_inj = params->prev_inj + (size_t)off * 4;
        sub.h_out = params->h_out + (size_t)off * 8192;
        if (params->xn) sub.xn = params->xn + (size_t)off * 8192;
        if (params->lowrank) sub.lowrank = params->lowrank + (size_t)off * 256;
        if (params->inj) sub.inj = params->inj + (size_t)off * 4;
        sub.y = params->y + (size_t)off * 2048;
        if (params->w_down_fp8 && params->w_up_fp8) {
            hc_combine_norm_quant_wide_bf<<<sub.M, 512, 0, cudaStreamPerThread>>>(sub, xn_q, xn_bf, xn_s);
            int st = qwen4_dense_fp8_mnk_preq_raw_bf16(xn_q, sub.w_down_fp8, down_bf, sub.M, 272, 8192);
            if (s_hc_dbg) fprintf(stderr, "  down preq_raw_bf16 st=%d M=%d\n", st, sub.M);
            if (st == 0) {
                hc_scale_silu_quant_bf_wide<<<sub.M, 256, 0, cudaStreamPerThread>>>(
                    down_bf, xn_s, sub.s_down_fp8, lr_q, lr_s, sub.inj, sub.M, sub.use_combine);
                st = qwen4_dense_fp8_mnk_preq_raw_bf16(lr_q, sub.w_up_fp8, gate_bf, sub.M, 8192, 256);
                if (s_hc_dbg) fprintf(stderr, "  up preq_raw_bf16 st=%d M=%d\n", st, sub.M);
                if (st == 0) {
                    hc_mix_scaled_bf_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                        gate_bf, lr_s, sub.s_up_fp8, xn_bf, sub.y, sub.M);
                    int e = cudaGetLastError();
                    if (e) return (int)e;
                    continue;
                }
            }
            st = qwen4_dense_fp8_mnk_preq(xn_q, xn_s, sub.w_down_fp8, sub.s_down_fp8, down, sub.M, 272, 8192);
            if (s_hc_dbg) fprintf(stderr, "  down preq st=%d M=%d\n", st, sub.M);
            if (st != 0) return st;
            hc_silu_kernel<<<((size_t)sub.M * 272 + 127) / 128, 128, 0, cudaStreamPerThread>>>(
                down, sub.lowrank, sub.inj, sub.M, 272, sub.use_combine);
            const float* up_xs = nullptr;
            st = qwen4_dense_fp8_mnk_raw_bf16(sub.lowrank, sub.w_up_fp8, gate_bf, &up_xs, sub.M, 8192, 256);
            if (st == 0) {
                hc_mix_scaled_bf_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    gate_bf, up_xs, sub.s_up_fp8, xn_bf, sub.y, sub.M);
            } else {
                st = qwen4_dense_fp8_mnk_raw(sub.lowrank, sub.w_up_fp8, gate, &up_xs, sub.M, 8192, 256);
                if (st != 0) return st;
                hc_mix_scaled_f32_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    gate, up_xs, sub.s_up_fp8, xn_bf, sub.y, sub.M);
            }
        } else {
            hc_combine_norm_wide_bf<<<sub.M, 512, 0, cudaStreamPerThread>>>(sub);
            int rows = sub.use_combine ? 260 : 256;
            int st = qwen4_dense_bf16_mnk(sub.xn, sub.w_down, down, sub.M, rows, 8192);
            if (st != 0) return st;
            hc_silu_kernel<<<((size_t)sub.M * (size_t)rows + 127) / 128, 128, 0, cudaStreamPerThread>>>(
                down, sub.lowrank, sub.inj, sub.M, rows, sub.use_combine);
            st = qwen4_dense_bf16_mnk(sub.lowrank, sub.w_up, gate, sub.M, 8192, 256);
            if (getenv("QWEN4_HC_BF_DBG")) fprintf(stderr, "  up bf16 st=%d M=%d\n", st, sub.M);
            if (st != 0) return st;
            hc_mix_kernel<<<((size_t)sub.M * 2048 + 127) / 128, 128, 0, cudaStreamPerThread>>>(gate, sub.xn, sub.y, sub.M);
        }
        int e = cudaGetLastError();
        if (e) return (int)e;
    }
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_hc_wide(const Qwen4HcParams* params) {
    if (!params || params->M < 1 || params->M > 8192) return 1;
    if (params->M <= 64 && params->w_down_fp8 && params->w_up_fp8 && qwen4_hc_get_w8a8()) {
        return qwen4_launch_hc(params);
    }
    if (params->M <= 64 && params->w_down_fp8 && params->w_up_fp8) {
        for (int off = 0; off < params->M; off += 32) {
            int n = params->M - off;
            if (n > 32) n = 32;
            Qwen4HcParams sub = *params;
            sub.M = n;
            sub.h_prev = params->h_prev + (size_t)off * 8192;
            if (params->block_out) sub.block_out = params->block_out + (size_t)off * 2048;
            if (params->prev_inj) sub.prev_inj = params->prev_inj + (size_t)off * 4;
            sub.h_out = params->h_out + (size_t)off * 8192;
            sub.xn = params->xn + (size_t)off * 8192;
            sub.lowrank = params->lowrank + (size_t)off * 256;
            if (params->inj) sub.inj = params->inj + (size_t)off * 4;
            sub.y = params->y + (size_t)off * 2048;
            int rc = qwen4_launch_hc(&sub);
            if (rc) return rc;
        }
        return 0;
    }
    static float* gate = nullptr;
    static float* down = nullptr;
    static __nv_bfloat16* down_bf = nullptr;
    static unsigned char* xn_q = nullptr;
    static __nv_bfloat16* xn_bf = nullptr;
    static __nv_bfloat16* gate_bf = nullptr;
    static float* xn_s = nullptr;
    static unsigned char* lr_q = nullptr;
    static float* lr_s = nullptr;
    static int g_hc_tile = -1;
    if (!gate) {
        if (cudaMalloc(&gate, (size_t)8192 * 8192 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&down, (size_t)8192 * 272 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&down_bf, (size_t)8192 * 272 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_q, (size_t)8192 * 8192) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_bf, (size_t)8192 * 8192 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&gate_bf, (size_t)8192 * 8192 * sizeof(__nv_bfloat16)) != cudaSuccess) return 2;
        if (cudaMalloc(&xn_s, (size_t)8192 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&lr_q, (size_t)8192 * 256) != cudaSuccess) return 2;
        if (cudaMalloc(&lr_s, (size_t)8192 * sizeof(float)) != cudaSuccess) return 2;
    }
    if (g_hc_tile < 0) {
        g_hc_tile = 512;
        const char* e = getenv("QWEN4_HC_TILE");
        if (e && e[0] != 0) {
            int t = atoi(e);
            if (t < 64) t = 64;
            if (t > 8192) t = 8192;
            g_hc_tile = t;
        }
    }
    for (int off = 0; off < params->M; off += g_hc_tile) {
        int n = params->M - off;
        if (n > g_hc_tile) n = g_hc_tile;
        if (n < 64) n = 64;  /* M>=64 gemm guard; kChunk-row buffers make the padded tail unused */
        Qwen4HcParams sub = *params;
        sub.M = n;
        sub.h_prev = params->h_prev + (size_t)off * 8192;
        if (params->block_out) sub.block_out = params->block_out + (size_t)off * 2048;
        if (params->prev_inj) sub.prev_inj = params->prev_inj + (size_t)off * 4;
        sub.h_out = params->h_out + (size_t)off * 8192;
        if (params->xn) sub.xn = params->xn + (size_t)off * 8192;
        if (params->lowrank) sub.lowrank = params->lowrank + (size_t)off * 256;
        if (params->inj) sub.inj = params->inj + (size_t)off * 4;
        sub.y = params->y + (size_t)off * 2048;
        if (params->w_down_fp8 && params->w_up_fp8) {
            hc_combine_norm_quant_wide<<<sub.M, 512, 0, cudaStreamPerThread>>>(sub, xn_q, xn_bf, xn_s);
            int st = qwen4_dense_fp8_mnk_preq_raw_bf16(xn_q, sub.w_down_fp8, down_bf, sub.M, 272, 8192);
            if (st == 0) {
                hc_scale_silu_quant_bf_wide<<<sub.M, 256, 0, cudaStreamPerThread>>>(
                    down_bf, xn_s, sub.s_down_fp8, lr_q, lr_s, sub.inj, sub.M, sub.use_combine);
                st = qwen4_dense_fp8_mnk_preq_raw_bf16(lr_q, sub.w_up_fp8, gate_bf, sub.M, 8192, 256);
                if (st == 0) {
                    hc_mix_scaled_bf_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                        gate_bf, lr_s, sub.s_up_fp8, xn_bf, sub.y, sub.M);
                    int e = cudaGetLastError();
                    if (e) return (int)e;
                    continue;
                }
            }
            st = qwen4_dense_fp8_mnk_preq(xn_q, xn_s, sub.w_down_fp8, sub.s_down_fp8, down, sub.M, 272, 8192);
            if (st != 0) return st;
            hc_silu_kernel<<<((size_t)sub.M * 272 + 127) / 128, 128, 0, cudaStreamPerThread>>>(
                down, sub.lowrank, sub.inj, sub.M, 272, sub.use_combine);
            const float* up_xs = nullptr;
            st = qwen4_dense_fp8_mnk_raw_bf16(sub.lowrank, sub.w_up_fp8, gate_bf, &up_xs, sub.M, 8192, 256);
            if (st == 0) {
                hc_mix_scaled_bf_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    gate_bf, up_xs, sub.s_up_fp8, xn_bf, sub.y, sub.M);
            } else {
                st = qwen4_dense_fp8_mnk_raw(sub.lowrank, sub.w_up_fp8, gate, &up_xs, sub.M, 8192, 256);
                if (st != 0) return st;
                hc_mix_scaled_f32_f4<<<((size_t)sub.M * 512 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    gate, up_xs, sub.s_up_fp8, xn_bf, sub.y, sub.M);
            }
        } else {
            hc_combine_norm_wide<<<sub.M * 4, 128, 0, cudaStreamPerThread>>>(sub);
            int rows = sub.use_combine ? 260 : 256;
            if (sub.M <= 8) {
                hc_down_small<<<rows, 128, 0, cudaStreamPerThread>>>(sub);
                hc_up_small<<<8192 / 16, 32, 0, cudaStreamPerThread>>>(sub, gate);
                hc_mix_kernel<<<((size_t)sub.M * 2048 + 127) / 128, 128, 0, cudaStreamPerThread>>>(gate, sub.xn, sub.y, sub.M);
            } else {
                int down_stride = sub.w_down_fp8 ? 272 : rows;
                int st = sub.w_down_fp8
                    ? qwen4_dense_fp8_mnk(sub.xn, sub.w_down_fp8, sub.s_down_fp8, down, sub.M, 272, 8192)
                    : qwen4_dense_bf16_mnk(sub.xn, sub.w_down, down, sub.M, rows, 8192);
                if (st != 0) return st;
                hc_silu_kernel<<<((size_t)sub.M * (size_t)down_stride + 127) / 128, 128, 0, cudaStreamPerThread>>>(
                    down, sub.lowrank, sub.inj, sub.M, down_stride, sub.use_combine);
                st = sub.w_up_fp8
                    ? qwen4_dense_fp8_mnk(sub.lowrank, sub.w_up_fp8, sub.s_up_fp8, gate, sub.M, 8192, 256)
                    : qwen4_dense_bf16_mnk(sub.lowrank, sub.w_up, gate, sub.M, 8192, 256);
                if (st != 0) return st;
                hc_mix_kernel<<<((size_t)sub.M * 2048 + 127) / 128, 128, 0, cudaStreamPerThread>>>(gate, sub.xn, sub.y, sub.M);
            }
        }
        int e = cudaGetLastError();
        if (e) return (int)e;
    }
    return (int)cudaGetLastError();
}
