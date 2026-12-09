#include "qwen4_kernels.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include "gdn_prefill.cu"
template __global__ void tf_gdn_prefill::chain_kernel<float, float, 64, 32>(
    const float *__restrict__, const float *__restrict__, const __nv_bfloat16 *__restrict__,
    const float *__restrict__, const float *__restrict__, const float *, float *,
    __nv_bfloat16 *__restrict__, int, int, int);
template __global__ void tf_gdn_prefill::chain_kernel<__nv_bfloat16, float, 64, 32>(
    const __nv_bfloat16 *__restrict__, const __nv_bfloat16 *__restrict__, const __nv_bfloat16 *__restrict__,
    const float *__restrict__, const float *__restrict__, const float *, float *,
    __nv_bfloat16 *__restrict__, int, int, int);

/* M=9..1024 GDN prefill/wide core.
   Phase 7A:
   - gdn_conv_qk_par: 2D grid (64 channel groups x ceil(M/8) token tiles) eliminates serial loop.
   - gdn_conv_state_update: updates final 3-tap conv_state once per call.
   - M>=64 skips FP32 vv / core hops: conv writes BF16 v directly; gate reads chain_kernel BF16 output directly.
   - Supports FP32 or BF16 temporal state layout selected by p.ssm_bf16 (FP32 accumulators kept throughout).
*/

static constexpr int kMaxM = 8192;
static constexpr int kTokTile = 16;
static constexpr int kConvTile = 16;

__device__ __forceinline__ float core_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float core_softplus(float x) {
    return (x > 20.f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float wide_load(const float* p, int idx) { return p[idx]; }
__device__ __forceinline__ float wide_load(const __nv_bfloat16* p, int idx) { return __bfloat162float(p[idx]); }
__device__ __forceinline__ void wide_store(float* p, int idx, float v) { p[idx] = v; }
__device__ __forceinline__ void wide_store(__nv_bfloat16* p, int idx, float v) { p[idx] = __float2bfloat16(v); }

template <bool WriteVBf16>
__global__ void gdn_conv_qk_par(Qwen4GdnCoreParams p, __nv_bfloat16* __restrict__ v_bf) {
    const int group = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int c = group * 128 + lane;
    const int t0 = (int)blockIdx.y * kConvTile;
    float* vv = p.core - ((size_t)kMaxM * 32 * 128);

    const float* w = p.w_conv + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float x0, x1, x2;
    if (t0 == 0) {
        x0 = p.conv_state[(size_t)c * 3 + 0];
        x1 = p.conv_state[(size_t)c * 3 + 1];
        x2 = p.conv_state[(size_t)c * 3 + 2];
    } else {
        x0 = p.qkv[(size_t)(t0 - 3) * 8192 + c];
        x1 = p.qkv[(size_t)(t0 - 2) * 8192 + c];
        x2 = p.qkv[(size_t)(t0 - 1) * 8192 + c];
    }

    __shared__ float red[128];
    for (int dt = 0; dt < kConvTile; ++dt) {
        const int t = t0 + dt;
        if (t >= p.M) break;
        float xcur = p.qkv[(size_t)t * 8192 + c];
        float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * xcur;
        float yv = acc / (1.f + expf(-acc));
        x0 = x1;
        x1 = x2;
        x2 = xcur;
        if (group < 32) {
            red[lane] = yv * yv;
            __syncthreads();
            if (lane < 64) red[lane] += red[lane + 64];
            __syncthreads();
            if (lane < 32) {
                float sum = red[lane] + red[lane + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                }
                if (lane == 0) red[0] = sum;
            }
            __syncthreads();
            int is_k = group >= 16;
            int h = group & 15;
            float inv = rsqrtf(red[0] + 1e-6f);
            float scale = is_k ? inv : inv * (1.f / sqrtf(128.f));
            float* dst = (is_k ? p.kn : p.qn) + ((size_t)t * 16 + h) * 128;
            dst[lane] = yv * scale;
        } else {
            size_t out_idx = (size_t)t * 4096 + (size_t)(group - 32) * 128 + lane;
            if (WriteVBf16) {
                v_bf[out_idx] = __float2bfloat16(yv);
            } else {
                vv[out_idx] = yv;
            }
        }
    }
}

__global__ void gdn_conv_state_update(Qwen4GdnCoreParams p) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x;
    if (p.M >= 3) {
        p.conv_state[(size_t)c * 3 + 0] = p.qkv[(size_t)(p.M - 3) * 8192 + c];
        p.conv_state[(size_t)c * 3 + 1] = p.qkv[(size_t)(p.M - 2) * 8192 + c];
        p.conv_state[(size_t)c * 3 + 2] = p.qkv[(size_t)(p.M - 1) * 8192 + c];
    } else if (p.M == 2) {
        float s2 = p.conv_state[(size_t)c * 3 + 2];
        p.conv_state[(size_t)c * 3 + 0] = s2;
        p.conv_state[(size_t)c * 3 + 1] = p.qkv[c];
        p.conv_state[(size_t)c * 3 + 2] = p.qkv[8192 + c];
    } else {
        float s1 = p.conv_state[(size_t)c * 3 + 1];
        float s2 = p.conv_state[(size_t)c * 3 + 2];
        p.conv_state[(size_t)c * 3 + 0] = s1;
        p.conv_state[(size_t)c * 3 + 1] = s2;
        p.conv_state[(size_t)c * 3 + 2] = p.qkv[c];
    }
}

template <typename S>
__global__ void __launch_bounds__(128, 4)
gdn_temporal_wide_t(Qwen4GdnCoreParams p) {
    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.y * 4 + warp;
    const int ih = head >> 1;
    __shared__ float ks[kTokTile * 128];
    __shared__ float qs[kTokTile * 128];
    const S* grow = reinterpret_cast<const S*>(p.temporal) + ((size_t)head * 128 + row) * 128;
    float s0 = wide_load(grow, lane);
    float s1 = wide_load(grow, lane + 32);
    float s2 = wide_load(grow, lane + 64);
    float s3 = wide_load(grow, lane + 96);
    const float* vv = p.core - ((size_t)kMaxM * 32 * 128);
    for (int base = 0; base < p.M; base += kTokTile) {
        int n = p.M - base;
        if (n > kTokTile) n = kTokTile;
        for (int i = (int)threadIdx.x; i < n * 128; i += (int)blockDim.x) {
            int t = i >> 7;
            int k = i & 127;
            ks[i] = p.kn[((size_t)(base + t) * 16 + ih) * 128 + k];
            qs[i] = p.qn[((size_t)(base + t) * 16 + ih) * 128 + k];
        }
        __syncthreads();
        for (int t = 0; t < n; ++t) {
            int gt = base + t;
            float sp = core_softplus(p.a[(size_t)gt * 32 + head] + p.dt_bias[head]);
            float eg = expf(-expf(p.A_log[head]) * sp);
            float beta = 1.f / (1.f + expf(-p.b[(size_t)gt * 32 + head]));
            float vrow = vv[((size_t)gt * 32 + head) * 128 + row];
            float k0 = ks[t * 128 + lane];
            float k1 = ks[t * 128 + lane + 32];
            float k2 = ks[t * 128 + lane + 64];
            float k3 = ks[t * 128 + lane + 96];
            float q0 = qs[t * 128 + lane];
            float q1 = qs[t * 128 + lane + 32];
            float q2 = qs[t * 128 + lane + 64];
            float q3 = qs[t * 128 + lane + 96];
            s0 *= eg;
            s1 *= eg;
            s2 *= eg;
            s3 *= eg;
            float dot = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
            dot = core_warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            float bv = (vrow - dot) * beta;
            s0 += bv * k0;
            s1 += bv * k1;
            s2 += bv * k2;
            s3 += bv * k3;
            float od = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
            od = core_warp_sum(od);
            if (lane == 0) p.core[((size_t)gt * 32 + head) * 128 + row] = od;
            if constexpr (std::is_same<S, __nv_bfloat16>::value) {
                s0 = __bfloat162float(__float2bfloat16(s0));
                s1 = __bfloat162float(__float2bfloat16(s1));
                s2 = __bfloat162float(__float2bfloat16(s2));
                s3 = __bfloat162float(__float2bfloat16(s3));
            }
        }
        __syncthreads();
    }
    S* dst = reinterpret_cast<S*>(p.temporal) + ((size_t)head * 128 + row) * 128;
    wide_store(dst, lane, s0);
    wide_store(dst, lane + 32, s1);
    wide_store(dst, lane + 64, s2);
    wide_store(dst, lane + 96, s3);
}

__global__ void gdn_gate_wide(Qwen4GdnCoreParams p) {
    const int job = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (job >= p.M * 32) return;
    int t = job >> 5;
    int h = job & 31;
    const float* row = p.core + ((size_t)t * 32 + h) * 128;
    float* dst = p.gated_out + ((size_t)t * 4096 + h * 128);
    const float* z_t = p.z + (size_t)t * 4096 + h * 128;
    float r0 = row[lane], r1 = row[lane + 32], r2 = row[lane + 64], r3 = row[lane + 96];
    float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = rsqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (p.norm_w[lane]) * (1.f / (1.f + expf(-z_t[lane])));
    dst[lane + 32] = r1 * inv * (p.norm_w[lane + 32]) * (1.f / (1.f + expf(-z_t[lane + 32])));
    dst[lane + 64] = r2 * inv * (p.norm_w[lane + 64]) * (1.f / (1.f + expf(-z_t[lane + 64])));
    dst[lane + 96] = r3 * inv * (p.norm_w[lane + 96]) * (1.f / (1.f + expf(-z_t[lane + 96])));
}

__global__ void gdn_gate_wide_bf(Qwen4GdnCoreParams p, const __nv_bfloat16* __restrict__ y_bf) {
    const int job = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (job >= p.M * 32) return;
    int t = job >> 5;
    int h = job & 31;
    const __nv_bfloat16* row = y_bf + ((size_t)t * 32 + h) * 128;
    float* dst = p.gated_out + ((size_t)t * 4096 + h * 128);
    const float* z_t = p.z + (size_t)t * 4096 + h * 128;
    float r0 = __bfloat162float(row[lane]);
    float r1 = __bfloat162float(row[lane + 32]);
    float r2 = __bfloat162float(row[lane + 64]);
    float r3 = __bfloat162float(row[lane + 96]);
    float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = rsqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (p.norm_w[lane]) * (1.f / (1.f + expf(-z_t[lane])));
    dst[lane + 32] = r1 * inv * (p.norm_w[lane + 32]) * (1.f / (1.f + expf(-z_t[lane + 32])));
    dst[lane + 64] = r2 * inv * (p.norm_w[lane + 64]) * (1.f / (1.f + expf(-z_t[lane + 64])));
    dst[lane + 96] = r3 * inv * (p.norm_w[lane + 96]) * (1.f / (1.f + expf(-z_t[lane + 96])));
}

extern "C" int qwen4_gdn_scratch_wide(void) {
    return 8192 + kMaxM * 16 * 128 + kMaxM * 16 * 128 + kMaxM * 32 * 128 + kMaxM * 4096;
}

extern "C" void qwen4_gdn_bind_wide(Qwen4GdnCoreParams* p, float* base) {
    p->conv_out = base;
    base += 8192;
    p->qn = base;
    base += kMaxM * 16 * 128;
    p->kn = base;
    base += kMaxM * 16 * 128;
    base += kMaxM * 32 * 128;
    p->core = base;
}

static __nv_bfloat16* gdn_vbf = nullptr;
static __nv_bfloat16* gdn_qbf = nullptr;
static __nv_bfloat16* gdn_kbf = nullptr;
static __nv_bfloat16* gdn_ybf = nullptr;
static float* gdn_g = nullptr;
static float* gdn_beta = nullptr;
static float* gdn_state_f32 = nullptr;

__global__ void p6_gdn_gb(const float* a, const float* b, const float* Alog, const float* dt, float* g, float* beta, int M) {
    int i = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (i >= M * 32) return;
    int h = i - (i / 32) * 32;
    float x = a[i] + dt[h];
    float sp = x > 20.f ? x : log1pf(expf(x));
    g[i] = expf(-expf(Alog[h]) * sp);
    beta[i] = 1.f / (1.f + expf(-b[i]));
}
__global__ void p6_f2bf(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int n) {
    int tid = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
        int n4 = n >> 2;
        if (tid < n4) {
            float4 f = reinterpret_cast<const float4*>(x)[tid];
            __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
            __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
            reinterpret_cast<uint2*>(y)[tid] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&p0),
                *reinterpret_cast<const uint32_t*>(&p1));
        }
        return;
    }
    if (tid < n) y[tid] = __float2bfloat16(x[tid]);
}
__global__ void p6_bf2f(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int n) {
    int tid = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
        int n4 = n >> 2;
        if (tid < n4) {
            uint2 u = reinterpret_cast<const uint2*>(x)[tid];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            reinterpret_cast<float4*>(y)[tid] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        return;
    }
    if (tid < n) y[tid] = __bfloat162float(x[tid]);
}

extern "C" int qwen4_launch_gdn_wide(const Qwen4GdnCoreParams* params) {
    if (!params || params->M < 1 || params->M > kMaxM) return 1;
    int ty = (params->M + kConvTile - 1) / kConvTile;
    int blocks = (params->M * 32 + 3) / 4;
    if (params->M >= 64) {
        if (!gdn_vbf) {
            cudaMalloc(&gdn_vbf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_qbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_kbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
            cudaMalloc(&gdn_ybf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
            cudaMalloc(&gdn_g, (size_t)kMaxM * 32 * sizeof(float));
            cudaMalloc(&gdn_beta, (size_t)kMaxM * 32 * sizeof(float));
            cudaMalloc(&gdn_state_f32, (size_t)32 * 128 * 128 * sizeof(float));
            fprintf(stderr, "TF_GDN ready\n");
        }
        gdn_conv_qk_par<true><<<dim3(64, ty), 128>>>(*params, gdn_vbf);
        gdn_conv_state_update<<<64, 128>>>(*params);
        int ng = params->M * 32;
        p6_gdn_gb<<<(ng + 255) / 256, 256>>>(params->a, params->b, params->A_log, params->dt_bias, gdn_g, gdn_beta, params->M);
        float* chain_state = params->temporal;
        if (params->ssm_bf16) {
            p6_bf2f<<<(131072 + 255) / 256, 256>>>((const __nv_bfloat16*)params->temporal, gdn_state_f32, 32 * 128 * 128);
            chain_state = gdn_state_f32;
        }
        tf_gdn_prefill::chain_kernel<float, float, 64, 32><<<dim3(32, 2), 128>>>(
            params->qn, params->kn, gdn_vbf, gdn_g, gdn_beta, chain_state, chain_state, gdn_ybf,
            params->M, 16, 32);
        if (params->ssm_bf16) {
            p6_f2bf<<<(131072 + 255) / 256, 256>>>(gdn_state_f32, (__nv_bfloat16*)params->temporal, 32 * 128 * 128);
        }
        gdn_gate_wide_bf<<<blocks, 128>>>(*params, gdn_ybf);
        return (int)cudaGetLastError();
    }
    gdn_conv_qk_par<false><<<dim3(64, ty), 128>>>(*params, nullptr);
    gdn_conv_state_update<<<64, 128>>>(*params);
    if (params->ssm_bf16) {
        gdn_temporal_wide_t<__nv_bfloat16><<<dim3(32, 32), 128>>>(*params);
    } else {
        gdn_temporal_wide_t<float><<<dim3(32, 32), 128>>>(*params);
    }
    gdn_gate_wide<<<blocks, 128>>>(*params);
    return (int)cudaGetLastError();
}


__global__ void gdn_conv_qk_par_bf16_qkvz(
    Qwen4GdnCoreParams p, __nv_bfloat16* __restrict__ q_bf, __nv_bfloat16* __restrict__ k_bf, __nv_bfloat16* __restrict__ v_bf,
    const __nv_bfloat16* __restrict__ qkvz_bf, const float* __restrict__ as, const float* __restrict__ bs) {
    const int group = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int c = group * 128 + lane;
    const int t0 = (int)blockIdx.y * kConvTile;

    const float* w = p.w_conv + (size_t)c * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    const float bsc = bs[c];
    float x0, x1, x2;
    if (t0 == 0) {
        x0 = p.conv_state[(size_t)c * 3 + 0];
        x1 = p.conv_state[(size_t)c * 3 + 1];
        x2 = p.conv_state[(size_t)c * 3 + 2];
    } else {
        x0 = __bfloat162float(qkvz_bf[(size_t)(t0 - 3) * 12288 + c]) * as[t0 - 3] * bsc;
        x1 = __bfloat162float(qkvz_bf[(size_t)(t0 - 2) * 12288 + c]) * as[t0 - 2] * bsc;
        x2 = __bfloat162float(qkvz_bf[(size_t)(t0 - 1) * 12288 + c]) * as[t0 - 1] * bsc;
    }

    __shared__ float red[128];
    for (int dt = 0; dt < kConvTile; ++dt) {
        const int t = t0 + dt;
        if (t >= p.M) break;
        float xcur = __bfloat162float(qkvz_bf[(size_t)t * 12288 + c]) * as[t] * bsc;
        float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * xcur;
        float yv = acc / (1.f + expf(-acc));
        x0 = x1;
        x1 = x2;
        x2 = xcur;
        if (group < 32) {
            red[lane] = yv * yv;
            __syncthreads();
            if (lane < 64) red[lane] += red[lane + 64];
            __syncthreads();
            if (lane < 32) {
                float sum = red[lane] + red[lane + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum += __shfl_down_sync(0xffffffffu, sum, off);
                }
                if (lane == 0) red[0] = sum;
            }
            __syncthreads();
            int is_k = group >= 16;
            int h = group & 15;
            float inv = rsqrtf(red[0] + 1e-6f);
            float scale = is_k ? inv : inv * (1.f / sqrtf(128.f));
            __nv_bfloat16* dst = (is_k ? k_bf : q_bf) + ((size_t)t * 16 + h) * 128;
            dst[lane] = __float2bfloat16(yv * scale);
        } else {
            size_t out_idx = (size_t)t * 4096 + (size_t)(group - 32) * 128 + lane;
            v_bf[out_idx] = __float2bfloat16(yv);
        }
    }
}

__global__ void gdn_conv_state_update_bf16_qkvz(
    Qwen4GdnCoreParams p, const __nv_bfloat16* __restrict__ qkvz_bf,
    const float* __restrict__ as, const float* __restrict__ bs) {
    const int c = (int)blockIdx.x * 128 + (int)threadIdx.x;
    const float bsc = bs[c];
    p.conv_state[(size_t)c * 3 + 0] = __bfloat162float(qkvz_bf[(size_t)(p.M - 3) * 12288 + c]) * as[p.M - 3] * bsc;
    p.conv_state[(size_t)c * 3 + 1] = __bfloat162float(qkvz_bf[(size_t)(p.M - 2) * 12288 + c]) * as[p.M - 2] * bsc;
    p.conv_state[(size_t)c * 3 + 2] = __bfloat162float(qkvz_bf[(size_t)(p.M - 1) * 12288 + c]) * as[p.M - 1] * bsc;
}

__global__ void gdn_gate_wide_bf_qkvz(
    Qwen4GdnCoreParams p, const __nv_bfloat16* __restrict__ y_bf,
    const __nv_bfloat16* __restrict__ qkvz_bf, const float* __restrict__ as, const float* __restrict__ bs) {
    const int job = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    if (job >= p.M * 32) return;
    int t = job >> 5;
    int h = job & 31;
    const __nv_bfloat16* row = y_bf + ((size_t)t * 32 + h) * 128;
    float* dst = p.gated_out + ((size_t)t * 4096 + h * 128);
    const __nv_bfloat16* z_bf = qkvz_bf + (size_t)t * 12288 + 8192 + h * 128;
    const float* z_bs = bs + 8192 + h * 128;
    const float at = as[t];
    float r0 = __bfloat162float(row[lane]);
    float r1 = __bfloat162float(row[lane + 32]);
    float r2 = __bfloat162float(row[lane + 64]);
    float r3 = __bfloat162float(row[lane + 96]);
    float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = rsqrtf(ss / 128.f + 1e-6f);
    float z0 = __bfloat162float(z_bf[lane]) * at * z_bs[lane];
    float z1 = __bfloat162float(z_bf[lane + 32]) * at * z_bs[lane + 32];
    float z2 = __bfloat162float(z_bf[lane + 64]) * at * z_bs[lane + 64];
    float z3 = __bfloat162float(z_bf[lane + 96]) * at * z_bs[lane + 96];
    dst[lane]      = r0 * inv * (p.norm_w[lane])      * (1.f / (1.f + expf(-z0)));
    dst[lane + 32] = r1 * inv * (p.norm_w[lane + 32]) * (1.f / (1.f + expf(-z1)));
    dst[lane + 64] = r2 * inv * (p.norm_w[lane + 64]) * (1.f / (1.f + expf(-z2)));
    dst[lane + 96] = r3 * inv * (p.norm_w[lane + 96]) * (1.f / (1.f + expf(-z3)));
}

extern "C" int qwen4_launch_gdn_wide_bf16_qkvz(
    const Qwen4GdnCoreParams* params,
    const __nv_bfloat16* qkvz_bf, const float* as, const float* bs) {
    if (!params || params->M < 64 || params->M > kMaxM) return 1;
    int ty = (params->M + kConvTile - 1) / kConvTile;
    int blocks = (params->M * 32 + 3) / 4;
    if (!gdn_vbf) {
        cudaMalloc(&gdn_vbf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_qbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_kbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_ybf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_g, (size_t)kMaxM * 32 * sizeof(float));
        cudaMalloc(&gdn_beta, (size_t)kMaxM * 32 * sizeof(float));
        cudaMalloc(&gdn_state_f32, (size_t)32 * 128 * 128 * sizeof(float));
        fprintf(stderr, "TF_GDN ready\n");
    }
    gdn_conv_qk_par_bf16_qkvz<<<dim3(64, ty), 128>>>(*params, gdn_qbf, gdn_kbf, gdn_vbf, qkvz_bf, as, bs);
    gdn_conv_state_update_bf16_qkvz<<<64, 128>>>(*params, qkvz_bf, as, bs);
    int ng = params->M * 32;
    p6_gdn_gb<<<(ng + 255) / 256, 256>>>(params->a, params->b, params->A_log, params->dt_bias, gdn_g, gdn_beta, params->M);
    float* chain_state = params->temporal;
    if (params->ssm_bf16) {
        p6_bf2f<<<(131072 + 255) / 256, 256>>>((const __nv_bfloat16*)params->temporal, gdn_state_f32, 32 * 128 * 128);
        chain_state = gdn_state_f32;
    }
    tf_gdn_prefill::chain_kernel<__nv_bfloat16, float, 64, 32><<<dim3(32, 2), 128>>>(
        gdn_qbf, gdn_kbf, gdn_vbf, gdn_g, gdn_beta, chain_state, chain_state, gdn_ybf,
        params->M, 16, 32);
    if (params->ssm_bf16) {
        p6_f2bf<<<(131072 + 255) / 256, 256>>>(gdn_state_f32, (__nv_bfloat16*)params->temporal, 32 * 128 * 128);
    }
    gdn_gate_wide_bf_qkvz<<<blocks, 128>>>(*params, gdn_ybf, qkvz_bf, as, bs);
    return (int)cudaGetLastError();
}

__global__ void __launch_bounds__(256) gdn_gate_wide_bf_qkvz_fp8(
    Qwen4GdnCoreParams p, const __nv_bfloat16* __restrict__ y_bf,
    const __nv_bfloat16* __restrict__ qkvz_bf, const float* __restrict__ as, const float* __restrict__ bs,
    unsigned char* __restrict__ out_xq, float* __restrict__ out_xs) {
    const int t = (int)blockIdx.x;
    if (t >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const float at = as[t];
    const float nw0 = p.norm_w[lane];
    const float nw1 = p.norm_w[lane + 32];
    const float nw2 = p.norm_w[lane + 64];
    const float nw3 = p.norm_w[lane + 96];

    float v[4][4];
    float my_max = 0.f;
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        const __nv_bfloat16* row = y_bf + ((size_t)t * 32 + h) * 128;
        const __nv_bfloat16* z_bf = qkvz_bf + (size_t)t * 12288 + 8192 + h * 128;
        const float* z_bs = bs + 8192 + h * 128;
        float r0 = __bfloat162float(row[lane]);
        float r1 = __bfloat162float(row[lane + 32]);
        float r2 = __bfloat162float(row[lane + 64]);
        float r3 = __bfloat162float(row[lane + 96]);
        float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        float inv = rsqrtf(ss / 128.f + 1e-6f);
        float z0 = __bfloat162float(z_bf[lane]) * at * z_bs[lane];
        float z1 = __bfloat162float(z_bf[lane + 32]) * at * z_bs[lane + 32];
        float z2 = __bfloat162float(z_bf[lane + 64]) * at * z_bs[lane + 64];
        float z3 = __bfloat162float(z_bf[lane + 96]) * at * z_bs[lane + 96];
        float o0 = r0 * inv * nw0 * (1.f / (1.f + expf(-z0)));
        float o1 = r1 * inv * nw1 * (1.f / (1.f + expf(-z1)));
        float o2 = r2 * inv * nw2 * (1.f / (1.f + expf(-z2)));
        float o3 = r3 * inv * nw3 * (1.f / (1.f + expf(-z3)));
        v[hi][0] = o0; v[hi][1] = o1; v[hi][2] = o2; v[hi][3] = o3;
        my_max = fmaxf(my_max, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));
    }
    for (int off = 16; off > 0; off >>= 1) my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = my_max;
    __syncthreads();
    if (warp == 0) {
        float a = (lane < 8) ? sm[lane] : 0.f;
        for (int off = 4; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0) {
            float sc = a > 0.f ? a / 448.f : 1.f;
            sm[0] = sc;
            out_xs[t] = sc;
        }
    }
    __syncthreads();
    float inv_s = 1.f / sm[0];
    unsigned char* dst_tok = out_xq + (size_t)t * 4096;
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        int h = warp * 4 + hi;
        unsigned char* dst = dst_tok + h * 128;
        dst[lane]      = (unsigned char)__nv_cvt_float_to_fp8(v[hi][0] * inv_s, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 32] = (unsigned char)__nv_cvt_float_to_fp8(v[hi][1] * inv_s, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 64] = (unsigned char)__nv_cvt_float_to_fp8(v[hi][2] * inv_s, __NV_SATFINITE, __NV_E4M3);
        dst[lane + 96] = (unsigned char)__nv_cvt_float_to_fp8(v[hi][3] * inv_s, __NV_SATFINITE, __NV_E4M3);
    }
}

extern "C" int qwen4_launch_gdn_wide_bf16_qkvz_fp8(
    const Qwen4GdnCoreParams* params,
    const __nv_bfloat16* qkvz_bf, const float* as, const float* bs,
    unsigned char* out_xq, float* out_xs) {
    if (!params || params->M < 64 || params->M > kMaxM) return 1;
    int ty = (params->M + kConvTile - 1) / kConvTile;
    if (!gdn_vbf) {
        cudaMalloc(&gdn_vbf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_qbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_kbf, (size_t)kMaxM * 16 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_ybf, (size_t)kMaxM * 32 * 128 * sizeof(__nv_bfloat16));
        cudaMalloc(&gdn_g, (size_t)kMaxM * 32 * sizeof(float));
        cudaMalloc(&gdn_beta, (size_t)kMaxM * 32 * sizeof(float));
        cudaMalloc(&gdn_state_f32, (size_t)32 * 128 * 128 * sizeof(float));
        fprintf(stderr, "TF_GDN ready\n");
    }
    gdn_conv_qk_par_bf16_qkvz<<<dim3(64, ty), 128>>>(*params, gdn_qbf, gdn_kbf, gdn_vbf, qkvz_bf, as, bs);
    gdn_conv_state_update_bf16_qkvz<<<64, 128>>>(*params, qkvz_bf, as, bs);
    int ng = params->M * 32;
    p6_gdn_gb<<<(ng + 255) / 256, 256>>>(params->a, params->b, params->A_log, params->dt_bias, gdn_g, gdn_beta, params->M);
    float* chain_state = params->temporal;
    if (params->ssm_bf16) {
        p6_bf2f<<<(131072 + 255) / 256, 256>>>((const __nv_bfloat16*)params->temporal, gdn_state_f32, 32 * 128 * 128);
        chain_state = gdn_state_f32;
    }
    tf_gdn_prefill::chain_kernel<__nv_bfloat16, float, 64, 32><<<dim3(32, 2), 128>>>(
        gdn_qbf, gdn_kbf, gdn_vbf, gdn_g, gdn_beta, chain_state, chain_state, gdn_ybf,
        params->M, 16, 32);
    if (params->ssm_bf16) {
        p6_f2bf<<<(131072 + 255) / 256, 256>>>(gdn_state_f32, (__nv_bfloat16*)params->temporal, 32 * 128 * 128);
    }
    gdn_gate_wide_bf_qkvz_fp8<<<params->M, 256>>>(*params, gdn_ybf, qkvz_bf, as, bs, out_xq, out_xs);
    return (int)cudaGetLastError();
}
