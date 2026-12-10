#include "qwen4_kernels.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <type_traits>

/* M=1..8 GDN core. temporal_state is read once, kept in registers across tokens, written once.
   One warp owns one V-row (4 floats per lane). Conv runs one warp per 128-channel group.
*/

static constexpr int kMaxM = 16;

__device__ __forceinline__ float core_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float core_warp_allsum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float core_softplus(float x) {
    return (x > 20.f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float core_load_s(const float* p, int idx) { return p[idx]; }
__device__ __forceinline__ float core_load_s(const __nv_bfloat16* p, int idx) { return __bfloat162float(p[idx]); }
__device__ __forceinline__ void core_store_s(float* p, int idx, float v) { p[idx] = v; }
__device__ __forceinline__ void core_store_s(__nv_bfloat16* p, int idx, float v) { p[idx] = __float2bfloat16(v); }

__device__ __forceinline__ float4 core_load_s4(const float* p, int idx) {
    return *reinterpret_cast<const float4*>(p + idx);
}
__device__ __forceinline__ float4 core_load_s4(const __nv_bfloat16* p, int idx) {
    uint2 u = *reinterpret_cast<const uint2*>(p + idx);
    float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void core_store_s4(float* p, int idx, float4 v) {
    *reinterpret_cast<float4*>(p + idx) = v;
}
__device__ __forceinline__ void core_store_s4(__nv_bfloat16* p, int idx, float4 v) {
    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&a);
    u.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(p + idx) = u;
}

__global__ void gdn_conv_qk_kernel(Qwen4GdnCoreParams p) {
    const int group = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int c0 = group * 128;
    float* vv = p.core - (kMaxM * 32 * 128);
    int c[4] = {c0 + lane, c0 + lane + 32, c0 + lane + 64, c0 + lane + 96};
    float s0[4], s1[4], s2[4], w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0[i] = p.conv_state[(size_t)c[i] * 3 + 0];
        s1[i] = p.conv_state[(size_t)c[i] * 3 + 1];
        s2[i] = p.conv_state[(size_t)c[i] * 3 + 2];
        const float* w = p.w_conv + (size_t)c[i] * 4;
        w0[i] = w[0];
        w1[i] = w[1];
        w2[i] = w[2];
        w3[i] = w[3];
    }
    for (int t = 0; t < p.M; ++t) {
        const float* qkv_t = p.qkv + (size_t)t * 8192;
        float y0, y1, y2, y3;
        float xcur = qkv_t[c[0]];
        float yv = w0[0] * s0[0] + w1[0] * s1[0] + w2[0] * s2[0] + w3[0] * xcur;
        y0 = yv / (1.f + expf(-yv));
        s0[0] = s1[0];
        s1[0] = s2[0];
        s2[0] = xcur;
        xcur = qkv_t[c[1]];
        yv = w0[1] * s0[1] + w1[1] * s1[1] + w2[1] * s2[1] + w3[1] * xcur;
        y1 = yv / (1.f + expf(-yv));
        s0[1] = s1[1];
        s1[1] = s2[1];
        s2[1] = xcur;
        xcur = qkv_t[c[2]];
        yv = w0[2] * s0[2] + w1[2] * s1[2] + w2[2] * s2[2] + w3[2] * xcur;
        y2 = yv / (1.f + expf(-yv));
        s0[2] = s1[2];
        s1[2] = s2[2];
        s2[2] = xcur;
        xcur = qkv_t[c[3]];
        yv = w0[3] * s0[3] + w1[3] * s1[3] + w2[3] * s2[3] + w3[3] * xcur;
        y3 = yv / (1.f + expf(-yv));
        s0[3] = s1[3];
        s1[3] = s2[3];
        s2[3] = xcur;
        if (group < 32) {
            int is_k = group >= 16;
            int h = group & 15;
            float ss = core_warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = 1.f / sqrtf(ss + 1e-6f);
            float scale = is_k ? inv : inv / sqrtf(128.f);
            float* dst = (is_k ? p.kn : p.qn) + ((size_t)t * 16 + h) * 128;
            float kq0 = y0 * scale;
            float kq1 = y1 * scale;
            float kq2 = y2 * scale;
            float kq3 = y3 * scale;
            dst[lane] = kq0;
            dst[lane + 32] = kq1;
            dst[lane + 64] = kq2;
            dst[lane + 96] = kq3;
            if (is_k && p.replay_k) {
                float* rk = p.replay_k + ((size_t)t * 16 + h) * 128;
                rk[lane] = kq0;
                rk[lane + 32] = kq1;
                rk[lane + 64] = kq2;
                rk[lane + 96] = kq3;
            }
            if (group == 0 && p.replay_a) {
                p.replay_a[(size_t)t * 32 + lane] = p.a[(size_t)t * 32 + lane];
                p.replay_b[(size_t)t * 32 + lane] = p.b[(size_t)t * 32 + lane];
            }
        } else {
            float* dst = vv + (size_t)t * 4096 + (group - 32) * 128;
            dst[lane] = y0;
            dst[lane + 32] = y1;
            dst[lane + 64] = y2;
            dst[lane + 96] = y3;
            if (p.replay_v) {
                float* rv = p.replay_v + (size_t)t * 4096 + (group - 32) * 128;
                rv[lane] = y0;
                rv[lane + 32] = y1;
                rv[lane + 64] = y2;
                rv[lane + 96] = y3;
            }
        }
        if (p.snap_conv) {
            float* snap = p.snap_conv + (size_t)t * p.snap_conv_stride;
            for (int i = 0; i < 4; ++i) {
                snap[(size_t)c[i] * 3 + 0] = s0[i];
                snap[(size_t)c[i] * 3 + 1] = s1[i];
                snap[(size_t)c[i] * 3 + 2] = s2[i];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p.conv_state[(size_t)c[i] * 3 + 0] = s0[i];
        p.conv_state[(size_t)c[i] * 3 + 1] = s1[i];
        p.conv_state[(size_t)c[i] * 3 + 2] = s2[i];
    }
}

template <typename S>
__global__ void __launch_bounds__(128)
gdn_temporal_kernel_t(Qwen4GdnCoreParams p) {
    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.y * 4 + warp;
    const int ih = head >> 1;
    __shared__ float ks[kMaxM * 128];
    __shared__ float qs[kMaxM * 128];
    __shared__ float st[4 * 128];
    for (int i = (int)threadIdx.x; i < p.M * 128; i += (int)blockDim.x) {
        int t = i >> 7;
        int k = i & 127;
        ks[i] = p.kn[((size_t)t * 16 + ih) * 128 + k];
        qs[i] = p.qn[((size_t)t * 16 + ih) * 128 + k];
    }
    const S* grow = reinterpret_cast<const S*>(p.temporal) + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
    for (int i = lane; i < 128; i += 32) st[warp * 128 + i] = core_load_s(grow, warp * 128 + i);
    __syncthreads();
    float s0 = st[warp * 128 + lane];
    float s1 = st[warp * 128 + lane + 32];
    float s2 = st[warp * 128 + lane + 64];
    float s3 = st[warp * 128 + lane + 96];
    const float* vv = p.core - (kMaxM * 32 * 128);
    const float exp_Alog = expf(p.A_log[head]);
    const float dt_h = p.dt_bias[head];
    for (int t = 0; t < p.M; ++t) {
        float sp = core_softplus(p.a[(size_t)t * 32 + head] + dt_h);
        float eg = expf(-exp_Alog * sp);
        float beta = 1.f / (1.f + expf(-p.b[(size_t)t * 32 + head]));
        float vrow = vv[((size_t)t * 32 + head) * 128 + row];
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
        if (lane == 0) p.core[((size_t)t * 32 + head) * 128 + row] = od;
        if constexpr (std::is_same<S, __nv_bfloat16>::value) {
            s0 = __bfloat162float(__float2bfloat16(s0));
            s1 = __bfloat162float(__float2bfloat16(s1));
            s2 = __bfloat162float(__float2bfloat16(s2));
            s3 = __bfloat162float(__float2bfloat16(s3));
        }
        if (p.snap_tem) {
            S* sd = reinterpret_cast<S*>(p.snap_tem) + (size_t)t * p.snap_tem_stride + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
            core_store_s(sd, warp * 128 + lane, s0);
            core_store_s(sd, warp * 128 + lane + 32, s1);
            core_store_s(sd, warp * 128 + lane + 64, s2);
            core_store_s(sd, warp * 128 + lane + 96, s3);
        }
    }
    if (!p.skip_tem_write) {
        st[warp * 128 + lane] = s0;
        st[warp * 128 + lane + 32] = s1;
        st[warp * 128 + lane + 64] = s2;
        st[warp * 128 + lane + 96] = s3;
        __syncwarp();
        S* dst = reinterpret_cast<S*>(p.temporal) + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
        for (int i = lane; i < 128; i += 32) core_store_s(dst, warp * 128 + i, st[warp * 128 + i]);
    }
}

template <typename S>
__global__ void __launch_bounds__(128)
gdn_replay_all_t(
    void* const* __restrict__ tem_ptrs,
    const float* __restrict__ replay_k,
    const float* __restrict__ replay_v,
    const float* __restrict__ replay_a,
    const float* __restrict__ replay_b,
    const float* const* __restrict__ alog_ptrs,
    const float* const* __restrict__ dt_ptrs,
    int acc)
{
    const int g = (int)blockIdx.z;
    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.y * 4 + warp;
    const int ih = head >> 1;

    __shared__ float ks[kMaxM * 128];
    __shared__ float st[4 * 128];

    const float* lk = replay_k + (size_t)g * kMaxM * 16 * 128;
    const float* lv = replay_v + (size_t)g * kMaxM * 32 * 128;
    const float* la = replay_a + (size_t)g * kMaxM * 32;
    const float* lb = replay_b + (size_t)g * kMaxM * 32;
    const float* alog_w = alog_ptrs[g];
    const float* dt_w = dt_ptrs[g];

    for (int i = (int)threadIdx.x; i < acc * 128; i += (int)blockDim.x) {
        int t = i >> 7;
        int k = i & 127;
        ks[i] = lk[((size_t)t * 16 + ih) * 128 + k];
    }

    S* tem = reinterpret_cast<S*>(tem_ptrs[g]);
    S* grow = tem + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
    for (int i = lane; i < 128; i += 32) st[warp * 128 + i] = core_load_s(grow, warp * 128 + i);
    __syncthreads();

    float s0 = st[warp * 128 + lane];
    float s1 = st[warp * 128 + lane + 32];
    float s2 = st[warp * 128 + lane + 64];
    float s3 = st[warp * 128 + lane + 96];

    const float exp_Alog = expf(alog_w[head]);
    const float dt_h = dt_w[head];

    for (int t = 0; t < acc; ++t) {
        float sp = core_softplus(la[(size_t)t * 32 + head] + dt_h);
        float eg = expf(-exp_Alog * sp);
        float beta = 1.f / (1.f + expf(-lb[(size_t)t * 32 + head]));
        float vrow = lv[((size_t)t * 32 + head) * 128 + row];
        float k0 = ks[t * 128 + lane];
        float k1 = ks[t * 128 + lane + 32];
        float k2 = ks[t * 128 + lane + 64];
        float k3 = ks[t * 128 + lane + 96];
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
        if constexpr (std::is_same<S, __nv_bfloat16>::value) {
            s0 = __bfloat162float(__float2bfloat16(s0));
            s1 = __bfloat162float(__float2bfloat16(s1));
            s2 = __bfloat162float(__float2bfloat16(s2));
            s3 = __bfloat162float(__float2bfloat16(s3));
        }
    }
    st[warp * 128 + lane] = s0;
    st[warp * 128 + lane + 32] = s1;
    st[warp * 128 + lane + 64] = s2;
    st[warp * 128 + lane + 96] = s3;
    __syncwarp();
    for (int i = lane; i < 128; i += 32) core_store_s(grow, warp * 128 + i, st[warp * 128 + i]);
}

__global__ void gdn_gate_kernel(Qwen4GdnCoreParams p) {
    const int job = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    const int jobs = p.M * 32;
    if (job >= jobs) return;
    int t = job >> 5;
    int h = job & 31;
    const float* row = p.core + ((size_t)t * 32 + h) * 128;
    float* dst = p.gated_out + ((size_t)t * 4096 + h * 128);
    const float* z_t = p.z + (size_t)t * 4096 + h * 128;
    float r0 = row[lane], r1 = row[lane + 32], r2 = row[lane + 64], r3 = row[lane + 96];
    float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * p.norm_w[lane] * (1.f / (1.f + expf(-z_t[lane])));
    dst[lane + 32] = r1 * inv * p.norm_w[lane + 32] * (1.f / (1.f + expf(-z_t[lane + 32])));
    dst[lane + 64] = r2 * inv * p.norm_w[lane + 64] * (1.f / (1.f + expf(-z_t[lane + 64])));
    dst[lane + 96] = r3 * inv * p.norm_w[lane + 96] * (1.f / (1.f + expf(-z_t[lane + 96])));
}

extern "C" int qwen4_gdn_core_scratch_floats(void) {
    return 8192 + kMaxM * 16 * 128 + kMaxM * 16 * 128 + kMaxM * 32 * 128 + kMaxM * 4096;
}

extern "C" void qwen4_gdn_core_bind_scratch(Qwen4GdnCoreParams* p, float* base) {
    p->conv_out = base;
    base += 8192;
    p->qn = base;
    base += kMaxM * 16 * 128;
    p->kn = base;
    base += kMaxM * 16 * 128;
    base += kMaxM * 32 * 128;
    p->core = base;
}

extern "C" int qwen4_launch_gdn_core(const Qwen4GdnCoreParams* params) {
    if (!params || params->M < 1 || params->M > kMaxM) return 1;
    gdn_conv_qk_kernel<<<64, 32>>>(*params);
    if (params->ssm_bf16) {
        gdn_temporal_kernel_t<__nv_bfloat16><<<dim3(32, 32), 128>>>(*params);
    } else {
        gdn_temporal_kernel_t<float><<<dim3(32, 32), 128>>>(*params);
    }
    int blocks = (params->M * 32 + 3) / 4;
    gdn_gate_kernel<<<blocks, 128>>>(*params);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_gdn_replay_all(
    void* const* tem_ptrs,
    const float* replay_k,
    const float* replay_v,
    const float* replay_a,
    const float* replay_b,
    const float* const* alog_ptrs,
    const float* const* dt_ptrs,
    int acc,
    int n_layers,
    int ssm_bf16)
{
    if (acc < 1 || acc > kMaxM || n_layers < 1) return 1;
    if (ssm_bf16) {
        gdn_replay_all_t<__nv_bfloat16><<<dim3(32, 32, n_layers), 128>>>(
            tem_ptrs, replay_k, replay_v, replay_a, replay_b, alog_ptrs, dt_ptrs, acc);
    } else {
        gdn_replay_all_t<float><<<dim3(32, 32, n_layers), 128>>>(
            tem_ptrs, replay_k, replay_v, replay_a, replay_b, alog_ptrs, dt_ptrs, acc);
    }
    return (int)cudaGetLastError();
}

static constexpr int kSlotScratchFloats =
    8192 + kMaxM * 16 * 128 + kMaxM * 16 * 128 + kMaxM * 32 * 128 + kMaxM * 4096;

__global__ void gdn_conv_qk_multi_kernel(
    const Qwen4SlotDevPtrs* __restrict__ slot_table,
    const int* __restrict__ d_slot_ids,
    int g_idx,
    const float* __restrict__ qkv,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ w_conv,
    float* __restrict__ scratch_multi,
    int K)
{
    const int b = (int)blockIdx.z;
    const int sid = d_slot_ids[b];
    const Qwen4SlotDevPtrs& S = slot_table[sid];
    float* sbase = scratch_multi + (size_t)b * kSlotScratchFloats;
    float* qn = sbase + 8192;
    float* kn = qn + kMaxM * 16 * 128;
    float* vv = kn + kMaxM * 16 * 128;

    const float* qkv_b = qkv + (size_t)b * K * 8192;
    const float* a_b = a_in + (size_t)b * K * 32;
    const float* b_b = b_in + (size_t)b * K * 32;
    float* conv_state = S.conv_a[g_idx];
    float* snap_conv = S.snap_conv + (size_t)g_idx * 8192 * 3;
    float* replay_k = S.replay_k + (size_t)g_idx * kMaxM * 16 * 128;
    float* replay_v = S.replay_v + (size_t)g_idx * kMaxM * 32 * 128;
    float* replay_a = S.replay_a + (size_t)g_idx * kMaxM * 32;
    float* replay_b = S.replay_b + (size_t)g_idx * kMaxM * 32;

    const int group = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int c0 = group * 128;
    int c[4] = {c0 + lane, c0 + lane + 32, c0 + lane + 64, c0 + lane + 96};
    float s0[4], s1[4], s2[4], w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0[i] = conv_state[(size_t)c[i] * 3 + 0];
        s1[i] = conv_state[(size_t)c[i] * 3 + 1];
        s2[i] = conv_state[(size_t)c[i] * 3 + 2];
        const float* w = w_conv + (size_t)c[i] * 4;
        w0[i] = w[0];
        w1[i] = w[1];
        w2[i] = w[2];
        w3[i] = w[3];
    }
    const size_t snap_stride = (size_t)30 * 8192 * 3;
    for (int t = 0; t < K; ++t) {
        const float* qkv_t = qkv_b + (size_t)t * 8192;
        float y0, y1, y2, y3;
        float xcur = qkv_t[c[0]];
        float yv = w0[0] * s0[0] + w1[0] * s1[0] + w2[0] * s2[0] + w3[0] * xcur;
        y0 = yv / (1.f + expf(-yv));
        s0[0] = s1[0]; s1[0] = s2[0]; s2[0] = xcur;
        xcur = qkv_t[c[1]];
        yv = w0[1] * s0[1] + w1[1] * s1[1] + w2[1] * s2[1] + w3[1] * xcur;
        y1 = yv / (1.f + expf(-yv));
        s0[1] = s1[1]; s1[1] = s2[1]; s2[1] = xcur;
        xcur = qkv_t[c[2]];
        yv = w0[2] * s0[2] + w1[2] * s1[2] + w2[2] * s2[2] + w3[2] * xcur;
        y2 = yv / (1.f + expf(-yv));
        s0[2] = s1[2]; s1[2] = s2[2]; s2[2] = xcur;
        xcur = qkv_t[c[3]];
        yv = w0[3] * s0[3] + w1[3] * s1[3] + w2[3] * s2[3] + w3[3] * xcur;
        y3 = yv / (1.f + expf(-yv));
        s0[3] = s1[3]; s1[3] = s2[3]; s2[3] = xcur;
        if (group < 32) {
            int is_k = group >= 16;
            int h = group & 15;
            float ss = core_warp_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = 1.f / sqrtf(ss + 1e-6f);
            float scale = is_k ? inv : inv / sqrtf(128.f);
            float* dst = (is_k ? kn : qn) + ((size_t)t * 16 + h) * 128;
            float kq0 = y0 * scale;
            float kq1 = y1 * scale;
            float kq2 = y2 * scale;
            float kq3 = y3 * scale;
            dst[lane] = kq0; dst[lane + 32] = kq1; dst[lane + 64] = kq2; dst[lane + 96] = kq3;
            if (is_k) {
                float* rk = replay_k + ((size_t)t * 16 + h) * 128;
                rk[lane] = kq0; rk[lane + 32] = kq1; rk[lane + 64] = kq2; rk[lane + 96] = kq3;
            }
            if (group == 0) {
                replay_a[(size_t)t * 32 + lane] = a_b[(size_t)t * 32 + lane];
                replay_b[(size_t)t * 32 + lane] = b_b[(size_t)t * 32 + lane];
            }
        } else {
            float* dst = vv + (size_t)t * 4096 + (group - 32) * 128;
            dst[lane] = y0; dst[lane + 32] = y1; dst[lane + 64] = y2; dst[lane + 96] = y3;
            float* rv = replay_v + (size_t)t * 4096 + (group - 32) * 128;
            rv[lane] = y0; rv[lane + 32] = y1; rv[lane + 64] = y2; rv[lane + 96] = y3;
        }
        float* snap = snap_conv + (size_t)t * snap_stride;
        for (int i = 0; i < 4; ++i) {
            snap[(size_t)c[i] * 3 + 0] = s0[i];
            snap[(size_t)c[i] * 3 + 1] = s1[i];
            snap[(size_t)c[i] * 3 + 2] = s2[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        conv_state[(size_t)c[i] * 3 + 0] = s0[i];
        conv_state[(size_t)c[i] * 3 + 1] = s1[i];
        conv_state[(size_t)c[i] * 3 + 2] = s2[i];
    }
}

template <typename S>
__global__ void __launch_bounds__(128)
gdn_temporal_multi_t(
    const Qwen4SlotDevPtrs* __restrict__ slot_table,
    const int* __restrict__ d_slot_ids,
    int g_idx,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ scratch_multi,
    int K)
{
    const int b = (int)blockIdx.z;
    const int sid = d_slot_ids[b];
    const Qwen4SlotDevPtrs& Sl = slot_table[sid];
    float* sbase = scratch_multi + (size_t)b * kSlotScratchFloats;
    const float* qn = sbase + 8192;
    const float* kn = qn + kMaxM * 16 * 128;
    const float* vv = kn + kMaxM * 16 * 128;
    float* core = sbase + 8192 + kMaxM * 16 * 128 * 2 + kMaxM * 32 * 128;
    const float* a_b = a_in + (size_t)b * K * 32;
    const float* b_b = b_in + (size_t)b * K * 32;

    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.y * 4 + warp;
    const int ih = head >> 1;
    __shared__ float ks[kMaxM * 128];
    __shared__ float qs[kMaxM * 128];
    __shared__ float s_eg[kMaxM];
    __shared__ float s_beta[kMaxM];
    for (int i = (int)threadIdx.x; i < K * 32; i += (int)blockDim.x) {
        int t = i >> 5;
        int k4 = i & 31;
        *reinterpret_cast<float4*>(ks + t * 128 + k4 * 4) =
            *reinterpret_cast<const float4*>(kn + ((size_t)t * 16 + ih) * 128 + k4 * 4);
        *reinterpret_cast<float4*>(qs + t * 128 + k4 * 4) =
            *reinterpret_cast<const float4*>(qn + ((size_t)t * 16 + ih) * 128 + k4 * 4);
    }
    if ((int)threadIdx.x < K) {
        int tt = (int)threadIdx.x;
        float exp_Alog = expf(A_log[head]);
        float dt_h = dt_bias[head];
        float sp = core_softplus(a_b[(size_t)tt * 32 + head] + dt_h);
        s_eg[tt] = expf(-exp_Alog * sp);
        s_beta[tt] = 1.f / (1.f + expf(-b_b[(size_t)tt * 32 + head]));
    }
    const S* grow = reinterpret_cast<const S*>(Sl.tem_a[g_idx]) + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
    __syncthreads();
    float4 sv = core_load_s4(grow, warp * 128 + lane * 4);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;
    for (int t = 0; t < K; ++t) {
        float eg = s_eg[t];
        float beta = s_beta[t];
        float vrow = vv[((size_t)t * 32 + head) * 128 + row];
        float4 kv = *reinterpret_cast<const float4*>(ks + t * 128 + lane * 4);
        float4 qv = *reinterpret_cast<const float4*>(qs + t * 128 + lane * 4);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;
        float dot = core_warp_allsum(s0 * kv.x + s1 * kv.y + s2 * kv.z + s3 * kv.w);
        float bv = (vrow - dot) * beta;
        s0 += bv * kv.x; s1 += bv * kv.y; s2 += bv * kv.z; s3 += bv * kv.w;
        float od = core_warp_sum(s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w);
        if (lane == 0) core[((size_t)t * 32 + head) * 128 + row] = od;
        if constexpr (std::is_same<S, __nv_bfloat16>::value) {
            s0 = __bfloat162float(__float2bfloat16(s0));
            s1 = __bfloat162float(__float2bfloat16(s1));
            s2 = __bfloat162float(__float2bfloat16(s2));
            s3 = __bfloat162float(__float2bfloat16(s3));
        }
    }
}

__global__ void gdn_gate_multi_kernel(
    const float* __restrict__ scratch_multi,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    float* __restrict__ gated_out,
    int B,
    int K)
{
    const int job = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    const int lane = (int)threadIdx.x & 31;
    const int jobs = B * K * 32;
    if (job >= jobs) return;
    int bt = job >> 5;
    int h = job & 31;
    int b = bt / K;
    int t = bt - b * K;
    const float* core = scratch_multi + (size_t)b * kSlotScratchFloats + 8192 + kMaxM * 16 * 128 * 2 + kMaxM * 32 * 128;
    const float* row = core + ((size_t)t * 32 + h) * 128;
    float* dst = gated_out + (((size_t)b * K + t) * 4096 + h * 128);
    const float* z_t = z + (((size_t)b * K + t) * 4096 + h * 128);
    float r0 = row[lane], r1 = row[lane + 32], r2 = row[lane + 64], r3 = row[lane + 96];
    float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * norm_w[lane] * (1.f / (1.f + expf(-z_t[lane])));
    dst[lane + 32] = r1 * inv * norm_w[lane + 32] * (1.f / (1.f + expf(-z_t[lane + 32])));
    dst[lane + 64] = r2 * inv * norm_w[lane + 64] * (1.f / (1.f + expf(-z_t[lane + 64])));
    dst[lane + 96] = r3 * inv * norm_w[lane + 96] * (1.f / (1.f + expf(-z_t[lane + 96])));
}

template <typename S>
__global__ void __launch_bounds__(128)
gdn_replay_multi_t(
    const Qwen4SlotDevPtrs* __restrict__ slot_table,
    const int* __restrict__ d_slot_ids,
    const int* __restrict__ d_acc_slots,
    const float* const* __restrict__ alog_ptrs,
    const float* const* __restrict__ dt_ptrs,
    int n_layers)
{
    const int b = (int)blockIdx.z / n_layers;
    const int g = (int)blockIdx.z - b * n_layers;
    const int sid = d_slot_ids[b];
    const int acc = d_acc_slots[b];
    if (acc < 1) return;
    const Qwen4SlotDevPtrs& Sl = slot_table[sid];

    const int head = (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int row = (int)blockIdx.y * 4 + warp;
    const int ih = head >> 1;

    __shared__ float ks[kMaxM * 128];
    __shared__ float s_eg[kMaxM];
    __shared__ float s_beta[kMaxM];

    const float* lk = Sl.replay_k + (size_t)g * kMaxM * 16 * 128;
    const float* lv = Sl.replay_v + (size_t)g * kMaxM * 32 * 128;
    const float* la = Sl.replay_a + (size_t)g * kMaxM * 32;
    const float* lb = Sl.replay_b + (size_t)g * kMaxM * 32;
    const float* alog_w = alog_ptrs[g];
    const float* dt_w = dt_ptrs[g];

    for (int i = (int)threadIdx.x; i < acc * 32; i += (int)blockDim.x) {
        int t = i >> 5;
        int k4 = i & 31;
        *reinterpret_cast<float4*>(ks + t * 128 + k4 * 4) =
            *reinterpret_cast<const float4*>(lk + ((size_t)t * 16 + ih) * 128 + k4 * 4);
    }
    if ((int)threadIdx.x < acc) {
        int tt = (int)threadIdx.x;
        float exp_Alog = expf(alog_w[head]);
        float dt_h = dt_w[head];
        float sp = core_softplus(la[(size_t)tt * 32 + head] + dt_h);
        s_eg[tt] = expf(-exp_Alog * sp);
        s_beta[tt] = 1.f / (1.f + expf(-lb[(size_t)tt * 32 + head]));
    }

    S* tem = reinterpret_cast<S*>(Sl.tem_a[g]);
    S* grow = tem + ((size_t)head * 128 + (int)blockIdx.y * 4) * 128;
    __syncthreads();

    float4 sv = core_load_s4(grow, warp * 128 + lane * 4);
    float s0 = sv.x, s1 = sv.y, s2 = sv.z, s3 = sv.w;

    for (int t = 0; t < acc; ++t) {
        float eg = s_eg[t];
        float beta = s_beta[t];
        float vrow = lv[((size_t)t * 32 + head) * 128 + row];
        float4 kv = *reinterpret_cast<const float4*>(ks + t * 128 + lane * 4);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;
        float dot = core_warp_allsum(s0 * kv.x + s1 * kv.y + s2 * kv.z + s3 * kv.w);
        float bv = (vrow - dot) * beta;
        s0 += bv * kv.x; s1 += bv * kv.y; s2 += bv * kv.z; s3 += bv * kv.w;
        if constexpr (std::is_same<S, __nv_bfloat16>::value) {
            s0 = __bfloat162float(__float2bfloat16(s0));
            s1 = __bfloat162float(__float2bfloat16(s1));
            s2 = __bfloat162float(__float2bfloat16(s2));
            s3 = __bfloat162float(__float2bfloat16(s3));
        }
    }
    core_store_s4(grow, warp * 128 + lane * 4, make_float4(s0, s1, s2, s3));
}

extern "C" int qwen4_launch_gdn_core_multi(
    const Qwen4SlotDevPtrs* slot_table,
    const int* d_slot_ids,
    int g_idx,
    const float* qkv,
    const float* z,
    const float* a,
    const float* b,
    const float* w_conv,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* gated_out,
    float* scratch_multi,
    int B,
    int K,
    int ssm_bf16)
{
    if (B < 1 || B > 32 || K < 1 || K > kMaxM) return 1;
    gdn_conv_qk_multi_kernel<<<dim3(64, 1, B), 32, 0, cudaStreamPerThread>>>(
        slot_table, d_slot_ids, g_idx, qkv, a, b, w_conv, scratch_multi, K);
    if (ssm_bf16) {
        gdn_temporal_multi_t<__nv_bfloat16><<<dim3(32, 32, B), 128, 0, cudaStreamPerThread>>>(
            slot_table, d_slot_ids, g_idx, a, b, A_log, dt_bias, scratch_multi, K);
    } else {
        gdn_temporal_multi_t<float><<<dim3(32, 32, B), 128, 0, cudaStreamPerThread>>>(
            slot_table, d_slot_ids, g_idx, a, b, A_log, dt_bias, scratch_multi, K);
    }
    int blocks = (B * K * 32 + 3) / 4;
    gdn_gate_multi_kernel<<<blocks, 128, 0, cudaStreamPerThread>>>(scratch_multi, z, norm_w, gated_out, B, K);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_gdn_replay_multi(
    const Qwen4SlotDevPtrs* slot_table,
    const int* d_slot_ids,
    const int* d_acc_slots,
    const float* const* alog_ptrs,
    const float* const* dt_ptrs,
    int B,
    int n_layers,
    int ssm_bf16)
{
    if (B < 1 || B > 32 || n_layers < 1) return 1;
    if (ssm_bf16) {
        gdn_replay_multi_t<__nv_bfloat16><<<dim3(32, 32, n_layers * B), 128, 0, cudaStreamPerThread>>>(
            slot_table, d_slot_ids, d_acc_slots, alog_ptrs, dt_ptrs, n_layers);
    } else {
        gdn_replay_multi_t<float><<<dim3(32, 32, n_layers * B), 128, 0, cudaStreamPerThread>>>(
            slot_table, d_slot_ids, d_acc_slots, alog_ptrs, dt_ptrs, n_layers);
    }
    return (int)cudaGetLastError();
}
