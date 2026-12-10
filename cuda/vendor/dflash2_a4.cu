/* Standalone DFlash2 draft step. Formulas match tools/gen_dflash2_golden.py.
   nvcc -O3 -arch=sm_121. No external libraries. */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "a4_qmm.h"

enum { H = 2048, BLOCK = 8, HEADS = 16, KVH = 2, HD = 128, MAXP = 256, DRAFT_MAX = 262208, DRAFT_RING = 4096, DRAFT_RING_MASK = 4095, V = 248320, TOPK = 16, MAX_DF_SLOTS = 32, MAX_DF_B = 32, MAX_DF_M = 256, ATTN_SPLITS = 8 };
extern "C" int qwen4_dense_fp8(const float *x, const unsigned char *w, const float *scale, float *y, int M, int N, int K);

struct DfMat {
    __nv_bfloat16 *bf;
    uint8_t *fp8;
    float *scale;
    uint8_t *a4;
    __nv_bfloat16 *a4s;
    __nv_bfloat16 *a4b;
    int rows, cols, npad;
};

struct DfTimes {
    double inject_bf, draft_bf, inject_fp8, draft_fp8, head_mma, head_bf, sel_bf, sel_fp8;
};

static DfMat g_mat[112];
static float *d_h, *d_r, *d_t, *d_u, *d_ctx, *d_logits, *d_cache_k, *d_cache_v, *d_anchor, *d_mask, *d_hp;
static int *d_topk_p_ids = nullptr;
static float *d_topk_p_vals = nullptr;
static float *d_attn_po = nullptr, *d_attn_pm = nullptr, *d_attn_pl = nullptr;
static int *d_nctx = nullptr;
static int *d_anchor_id = nullptr;
static bool g_mask_uploaded = false;
static int g_draft_gstate = 0;
static cudaGraphExec_t g_draft_gexec = nullptr;
static float *g_slot_ck[MAX_DF_SLOTS] = {};
static float *g_slot_cv[MAX_DF_SLOTS] = {};
static size_t g_slot_stride[MAX_DF_SLOTS] = {};
static int g_slot_max_seq[MAX_DF_SLOTS] = {};
static int g_cur_slot = 0;
static float **d_all_ck = nullptr, **d_all_cv = nullptr;
static size_t *d_all_stride = nullptr;
static int *d_b_slots = nullptr, *d_b_nctx = nullptr, *d_b_anchor_id = nullptr;
static int g_draft_b_gstate[MAX_DF_B + 1] = {};
static cudaGraphExec_t g_draft_b_gexec[MAX_DF_B + 1] = {};
static int *d_ext_slots = nullptr, *d_ext_pos = nullptr;
static int g_ext_gstate[16] = {};
static cudaGraphExec_t g_ext_gexec[16] = {};
static int *d_ids, *d_tok;
static float *d_vals;
static bool g_ready = false;
static int g_sh = 0;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "cuda %s\n", cudaGetErrorString(_e)); return 1; } } while (0)

static bool quantize_id(int id) {
    if (id == 0 || id == 3 || id == 6) return true;
    if (id >= 96 && id < 111) return true;
    if (id < 16) return false;
    int local = (id - 16) % 16;
    return local == 2 || local == 3 || local == 4 || local == 5 || local == 8 || local == 9 ||
           local == 10 || local == 12 || local == 14;
}

static int lid(int layer, int local) { return 16 + layer * 16 + local; }


static __device__ __forceinline__ float bf16_u4(uint4 v, int j) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[j >> 1];
    uint16_t bits = (j & 1) ? static_cast<uint16_t>(word >> 16) : static_cast<uint16_t>(word);
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

static __device__ __forceinline__ float dec_e4m3(uint8_t c) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(c, __NV_E4M3);
    return __half2float(__half(h));
}

static __device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

static __global__ void quant_rows(const __nv_bfloat16 *W, uint8_t *out, float *scale, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float amax = 0.f;
    for (int k = tid; k < cols; k += blockDim.x)
        amax = fmaxf(amax, fabsf(__bfloat162float(W[(size_t)row * cols + k])));
    __shared__ float sh[256];
    sh[tid] = amax;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
        __syncthreads();
    }
    float a = sh[0];
    float inv = a > 0.f ? 448.f / a : 0.f;
    if (tid == 0) scale[row] = a > 0.f ? a / 448.f : 1.f;
    for (int k = tid; k < cols; k += blockDim.x) {
        float x = __bfloat162float(W[(size_t)row * cols + k]) * inv;
        out[(size_t)row * cols + k] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
    }
}

static __global__ void gemv_bf(const float *X, const __nv_bfloat16 *W, float *Y, int M, int rows, int cols) {
    int row = (int)blockIdx.x * (int)blockDim.y + (int)threadIdx.y;
    int lane = threadIdx.x;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row < rows) {
        const __nv_bfloat16 *w = W + (size_t)row * cols;
        for (int k = lane * 8; k < cols; k += 256) {
            uint4 v = *reinterpret_cast<const uint4 *>(w + k);
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = bf16_u4(v, j);
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] += wv[j] * X[(size_t)m * cols + k + j];
            }
        }
    }
    for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
    if (lane == 0 && row < rows) {
        for (int m = 0; m < M; ++m) Y[(size_t)m * rows + row] = acc[m];
    }
}

static __global__ void gemv_fp8(const float *X, const uint8_t *W, const float *scale, float *Y, int M, int rows, int cols) {
    int row = (int)blockIdx.x * (int)blockDim.y + (int)threadIdx.y;
    int lane = threadIdx.x;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row < rows) {
        const uint8_t *w = W + (size_t)row * cols;
        for (int k = lane * 16; k < cols; k += 512) {
            uint4 v = *reinterpret_cast<const uint4 *>(w + k);
            uint32_t parts[4] = {v.x, v.y, v.z, v.w};
            for (int m = 0; m < M; ++m) {
                for (int j = 0; j < 16; ++j) {
                    uint32_t word = parts[j >> 2];
                    uint8_t code = static_cast<uint8_t>((word >> ((j & 3) * 8)) & 0xffu);
                    acc[m] += dec_e4m3(code) * X[(size_t)m * cols + k + j];
                }
            }
        }
    }
    float s = (row < rows && scale) ? scale[row] : 1.f;
    for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]) * s;
    if (lane == 0 && row < rows) {
        for (int m = 0; m < M; ++m) Y[(size_t)m * rows + row] = acc[m];
    }
}

static __global__ void rms_k(const float *x, const __nv_bfloat16 *w, float *y, int cols) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    const float *src = x + (size_t)row * cols;
    float sum = 0.f;
    for (int i = lane; i < cols; i += 32) sum += src[i] * src[i];
    sum = warp_sum(sum);
    float inv = rsqrtf(sum / (float)cols + 1e-6f);
    float *dst = y + (size_t)row * cols;
    for (int i = lane; i < cols; i += 32) dst[i] = src[i] * inv * __bfloat162float(w[i]);
}

static __global__ void add_rms_k(const float *x, float *residual, const __nv_bfloat16 *w, float *y, int cols) {
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    float *res = residual + (size_t)row * cols;
    const float *src = x + (size_t)row * cols;
    float *dst = y + (size_t)row * cols;
    if (cols == 2048 && blockDim.x == 256) {
        int i0 = tid * 4;
        int i1 = (tid + 256) * 4;
        float4 x0 = *reinterpret_cast<const float4 *>(src + i0);
        float4 x1 = *reinterpret_cast<const float4 *>(src + i1);
        float4 r0 = *reinterpret_cast<const float4 *>(res + i0);
        float4 r1 = *reinterpret_cast<const float4 *>(res + i1);
        r0.x += x0.x; r0.y += x0.y; r0.z += x0.z; r0.w += x0.w;
        r1.x += x1.x; r1.y += x1.y; r1.z += x1.z; r1.w += x1.w;
        *reinterpret_cast<float4 *>(res + i0) = r0;
        *reinterpret_cast<float4 *>(res + i1) = r1;
        float sum = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                  + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
        sum = warp_sum(sum);
        __shared__ float ws[8];
        if ((tid & 31) == 0) ws[tid >> 5] = sum;
        __syncthreads();
        float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4] + ws[5] + ws[6] + ws[7];
        float inv = rsqrtf(tot * (1.f / 2048.f) + 1e-6f);
        uint2 uw0 = *reinterpret_cast<const uint2 *>(w + i0);
        uint2 uw1 = *reinterpret_cast<const uint2 *>(w + i1);
        float2 fw0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uw0.x));
        float2 fw0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uw0.y));
        float2 fw1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uw1.x));
        float2 fw1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&uw1.y));
        *reinterpret_cast<float4 *>(dst + i0) = make_float4(r0.x * inv * fw0a.x, r0.y * inv * fw0a.y, r0.z * inv * fw0b.x, r0.w * inv * fw0b.y);
        *reinterpret_cast<float4 *>(dst + i1) = make_float4(r1.x * inv * fw1a.x, r1.y * inv * fw1a.y, r1.z * inv * fw1b.x, r1.w * inv * fw1b.y);
        return;
    }
    float sum = 0.f;
    for (int i = tid; i < cols; i += (int)blockDim.x) {
        float s = res[i] + src[i];
        res[i] = s;
        sum += s * s;
    }
    sum = warp_sum(sum);
    __shared__ float ws[8];
    if (blockDim.x > 32) {
        if ((tid & 31) == 0) ws[tid >> 5] = sum;
        __syncthreads();
        int nw = (int)(blockDim.x >> 5);
        float tot = 0.f;
        for (int wi = 0; wi < nw; ++wi) tot += ws[wi];
        sum = tot;
    }
    float inv = rsqrtf(sum / (float)cols + 1e-6f);
    for (int i = tid; i < cols; i += (int)blockDim.x) dst[i] = res[i] * inv * __bfloat162float(w[i]);
}

static __global__ void rope_k(float *x, int heads, const int *pos0p) {
    int pos0 = *pos0p;
    int row = blockIdx.x;
    int head = blockIdx.y;
    int i = threadIdx.x;
    if (i >= 64) return;
    float *v = x + ((size_t)row * heads + head) * HD;
    double ang = (double)(pos0 + row) * pow(1e7, -(double)i / 64.0);
    float c = (float)cos(ang), s = (float)sin(ang);
    float x1 = v[i], x2 = v[64 + i];
    v[i] = x1 * c - x2 * s;
    v[64 + i] = x2 * c + x1 * s;
}

static __global__ void conv_k(const float *x, const float *raw, const __nv_bfloat16 *base, float *y, int side) {
    int t = blockIdx.x;
    int c = threadIdx.x + blockIdx.y * blockDim.x;
    if (c >= H) return;
    int pos = t % BLOCK;
    int g = c / 16;
    float acc = 0.f;
    for (int tap = 0; tap < 2; ++tap) {
        if (pos < tap) continue;
        float b = __bfloat162float(base[(tap * H) + c]);
        float d = raw[((size_t)t * 512) + side * 256 + tap * 128 + g];
        acc += (b + d) * x[((size_t)(t - tap) * H) + c];
    }
    y[(size_t)t * H + c] = acc;
}

static __global__ void silu_mul_k(const float *gate, const float *up, float *y, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n) return;
    float x = gate[i];
    float sig = x >= 0.f ? 1.f / (1.f + expf(-x)) : expf(x) / (1.f + expf(x));
    y[i] = x * sig * up[i];
}

static __global__ void attn_k(const float *q, const float *k, const float *v, float *o, const int *nctxp) {
    int nctx = *nctxp;
    int t = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    int kvh = h >> 3;
    int qpos = nctx + t;
    const float *qq = q + ((size_t)t * HEADS + h) * HD;
    float scale = rsqrtf((float)HD);
    int S = nctx + BLOCK;
    int s0 = qpos >= 2047 ? qpos - 2047 : 0;
    float qv = qq[d];
    float acc = 0.f;
    float maxs = -1e30f;
    float sum = 0.f;
    __shared__ float red[4];
    for (int s = s0; s <= qpos && s < S; ++s) {
        size_t rs = (size_t)(s & DRAFT_RING_MASK);
        const float *kk = k + (rs * KVH + kvh) * HD;
        float part = qv * kk[d];
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
        if ((d & 31) == 0) red[d >> 5] = part;
        __syncthreads();
        float dot = red[0] + red[1] + red[2] + red[3];
        float sc = dot * scale;
        float m2 = fmaxf(maxs, sc);
        float alpha = __expf(maxs - m2);
        float prob = __expf(sc - m2);
        sum = sum * alpha + prob;
        const float *vv = v + (rs * KVH + kvh) * HD;
        acc = acc * alpha + prob * vv[d];
        maxs = m2;
        __syncthreads();
    }
    float *oo = o + ((size_t)t * HEADS + h) * HD;
    oo[d] = sum > 0.f ? acc / sum : 0.f;
}

template <bool BATCHED>
static __global__ void __launch_bounds__(256) attn_split_k(
    const float *__restrict__ q,
    const float *__restrict__ k_single, const float *__restrict__ v_single,
    float *const *__restrict__ all_ck, float *const *__restrict__ all_cv,
    const size_t *__restrict__ all_stride, const int *__restrict__ b_slots,
    const int *__restrict__ b_nctx, int layer,
    float *__restrict__ po, float *__restrict__ pm, float *__restrict__ pl)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t_pair = (int)blockIdx.x / ATTN_SPLITS;
    const int sp = (int)blockIdx.x - t_pair * ATTN_SPLITS;
    const int t0 = t_pair * 2;
    const int t1 = t0 + 1;
    const int kvh = (int)blockIdx.y;
    const int h = kvh * 8 + warp;
    const int b = (int)blockIdx.z;
    const int nctx = b_nctx[b];
    const float *k = BATCHED ? (all_ck[b_slots[b]] + (size_t)layer * all_stride[b_slots[b]]) : k_single;
    const float *v = BATCHED ? (all_cv[b_slots[b]] + (size_t)layer * all_stride[b_slots[b]]) : v_single;
    const int S = nctx + BLOCK;
    const int qpos0 = nctx + t0;
    const int qpos1 = nctx + t1;
    const int w0_lo = qpos0 >= 2047 ? qpos0 - 2047 : 0;
    const int w0_hi = qpos0 < S ? qpos0 : (S - 1);
    const int w1_lo = qpos1 >= 2047 ? qpos1 - 2047 : 0;
    const int w1_hi = qpos1 < S ? qpos1 : (S - 1);
    const int u_lo = w0_lo < w1_lo ? w0_lo : w1_lo;
    const int u_hi = w0_hi > w1_hi ? w0_hi : w1_hi;
    const int u_len = (u_hi >= u_lo) ? (u_hi - u_lo + 1) : 0;
    const int chunk = (u_len + ATTN_SPLITS - 1) / ATTN_SPLITS;
    int a = u_lo + sp * chunk;
    int b_end = u_lo + (sp + 1) * chunk;
    if (b_end > u_hi + 1) b_end = u_hi + 1;
    if (a > b_end) a = b_end;

    const float4 q0 = *reinterpret_cast<const float4 *>(q + ((size_t)(b * BLOCK + t0) * HEADS + h) * HD + lane * 4);
    const float4 q1 = *reinterpret_cast<const float4 *>(q + ((size_t)(b * BLOCK + t1) * HEADS + h) * HD + lane * 4);
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    const float scale = rsqrtf((float)HD);

    __shared__ float sk[16][128];
    __shared__ float sv[16][128];

    for (int s_tile = a; s_tile < b_end; s_tile += 16) {
        int tn = b_end - s_tile;
        if (tn > 16) tn = 16;
        for (int idx = tid; idx < tn * 32; idx += 256) {
            int j = idx >> 5;
            int f4 = idx & 31;
            size_t rs = (size_t)((s_tile + j) & DRAFT_RING_MASK);
            size_t off = (rs * KVH + kvh) * HD + f4 * 4;
            reinterpret_cast<float4 *>(sk[j])[f4] = *reinterpret_cast<const float4 *>(k + off);
            reinterpret_cast<float4 *>(sv[j])[f4] = *reinterpret_cast<const float4 *>(v + off);
        }
        __syncthreads();
        for (int j = 0; j < tn; ++j) {
            int s = s_tile + j;
            float4 kv = reinterpret_cast<const float4 *>(sk[j])[lane];
            float4 vv = reinterpret_cast<const float4 *>(sv[j])[lane];
            if (s >= w0_lo && s <= w0_hi) {
                float d = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
                float sc = d * scale;
                float nm = fmaxf(m0, sc);
                float al = __expf(m0 - nm);
                float pr = __expf(sc - nm);
                l0 = l0 * al + pr;
                acc0.x = acc0.x * al + pr * vv.x;
                acc0.y = acc0.y * al + pr * vv.y;
                acc0.z = acc0.z * al + pr * vv.z;
                acc0.w = acc0.w * al + pr * vv.w;
                m0 = nm;
            }
            if (s >= w1_lo && s <= w1_hi) {
                float d = q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
                float sc = d * scale;
                float nm = fmaxf(m1, sc);
                float al = __expf(m1 - nm);
                float pr = __expf(sc - nm);
                l1 = l1 * al + pr;
                acc1.x = acc1.x * al + pr * vv.x;
                acc1.y = acc1.y * al + pr * vv.y;
                acc1.z = acc1.z * al + pr * vv.z;
                acc1.w = acc1.w * al + pr * vv.w;
                m1 = nm;
            }
        }
        __syncthreads();
    }

    size_t slot0 = ((size_t)(b * BLOCK + t0) * HEADS + h) * ATTN_SPLITS + sp;
    size_t slot1 = ((size_t)(b * BLOCK + t1) * HEADS + h) * ATTN_SPLITS + sp;
    *reinterpret_cast<float4 *>(po + slot0 * HD + lane * 4) = acc0;
    *reinterpret_cast<float4 *>(po + slot1 * HD + lane * 4) = acc1;
    if (lane == 0) {
        pm[slot0] = m0; pl[slot0] = l0;
        pm[slot1] = m1; pl[slot1] = l1;
    }
}

static __global__ void __launch_bounds__(32) attn_merge_split_k(
    const float *__restrict__ po, const float *__restrict__ pm, const float *__restrict__ pl,
    float *__restrict__ o)
{
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int lane = (int)threadIdx.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = -1e30f, l = 0.f;
    const size_t base = ((size_t)(b * BLOCK + t) * HEADS + h) * ATTN_SPLITS;
#pragma unroll
    for (int sp = 0; sp < ATTN_SPLITS; ++sp) {
        float cl = pl[base + sp];
        if (cl <= 0.f) continue;
        float cm = pm[base + sp];
        float4 co = *reinterpret_cast<const float4 *>(po + (base + sp) * HD + lane * 4);
        float nm = fmaxf(m, cm);
        float al = (l > 0.f) ? __expf(m - nm) : 0.f;
        float bb = __expf(cm - nm);
        acc.x = acc.x * al + co.x * bb;
        acc.y = acc.y * al + co.y * bb;
        acc.z = acc.z * al + co.z * bb;
        acc.w = acc.w * al + co.w * bb;
        l = l * al + cl * bb;
        m = nm;
    }
    const float inv = (l > 0.f) ? (1.f / l) : 0.f;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    *reinterpret_cast<float4 *>(o + ((size_t)(b * BLOCK + t) * HEADS + h) * HD + lane * 4) = acc;
}

static __global__ void fill_block_k(float *h, const float *anchor, const float *mask) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= H) return;
    h[i] = anchor[i];
    for (int t = 1; t < BLOCK; ++t) h[(size_t)t * H + i] = mask[i];
}

static __device__ __forceinline__ void consider(float *v, int *id, float nv, int ni) {
    if (nv < v[TOPK - 1] || (nv == v[TOPK - 1] && ni >= id[TOPK - 1])) return;
    v[TOPK - 1] = nv;
    id[TOPK - 1] = ni;
    #pragma unroll
    for (int i = TOPK - 1; i > 0; --i) {
        float tv = v[i], pv = v[i - 1];
        int ti = id[i], pi = id[i - 1];
        bool gt = (tv > pv) || (tv == pv && ti < pi);
        v[i]     = gt ? pv : tv;
        v[i - 1] = gt ? tv : pv;
        id[i]     = gt ? pi : ti;
        id[i - 1] = gt ? ti : pi;
    }
}

template <typename T>
static __device__ __forceinline__ float topk_read(T x);
template <>
__device__ __forceinline__ float topk_read<float>(float x) { return x; }
template <>
__device__ __forceinline__ float topk_read<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
static __device__ void topk_block_merge(const T *rowp, int cols, int *ids, float *vals, int row) {
    int lane = threadIdx.x;
    float lv[TOPK];
    int li[TOPK];
    for (int i = 0; i < TOPK; ++i) {
        lv[i] = -1e30f;
        li[i] = 0x7fffffff;
    }
    for (int c = lane; c < cols; c += blockDim.x) consider(lv, li, topk_read(rowp[c]), c);
    __shared__ float sv[128 * TOPK];
    __shared__ int si[128 * TOPK];
    for (int i = 0; i < TOPK; ++i) {
        sv[lane * TOPK + i] = lv[i];
        si[lane * TOPK + i] = li[i];
    }
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < step) {
            const float *ov = sv + (lane + step) * TOPK;
            const int *oi = si + (lane + step) * TOPK;
            for (int i = 0; i < TOPK; ++i) {
                float nv = ov[i];
                int ni = oi[i];
                if (nv < lv[TOPK - 1] || (nv == lv[TOPK - 1] && ni >= li[TOPK - 1])) break;
                consider(lv, li, nv, ni);
            }
            if (step > 1) {
                for (int i = 0; i < TOPK; ++i) {
                    sv[lane * TOPK + i] = lv[i];
                    si[lane * TOPK + i] = li[i];
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        for (int i = 0; i < TOPK; ++i) {
            ids[row * TOPK + i] = li[i];
            vals[row * TOPK + i] = lv[i];
        }
    }
}

static __global__ void topk_k(const float *y, int rows, int cols, int *ids, float *vals) {
    (void)rows;
    int row = blockIdx.x;
    topk_block_merge(y + (size_t)row * cols, cols, ids, vals, row);
}

static __global__ void topk_bf(const __nv_bfloat16 *y, int rows, int cols, int *ids, float *vals) {
    (void)rows;
    int row = blockIdx.x;
    topk_block_merge(y + (size_t)row * cols, cols, ids, vals, row);
}

static __global__ void topk_bf_part_k(const __nv_bfloat16 *__restrict__ y, int cols,
                                      int *__restrict__ p_ids, float *__restrict__ p_vals) {
    int row = (int)blockIdx.x;
    int seg = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    int c0 = (seg == 0) ? 0 : (((int)(((size_t)seg * (size_t)cols) / 8)) & ~3);
    int c1 = (seg == 7) ? cols : (((int)(((size_t)(seg + 1) * (size_t)cols) / 8)) & ~3);
    float lv[TOPK];
    int li[TOPK];
    for (int i = 0; i < TOPK; ++i) {
        lv[i] = -1e30f;
        li[i] = 0x7fffffff;
    }
    const __nv_bfloat16 *rowp = y + (size_t)row * (size_t)cols;
    int tail0 = c0 + ((c1 - c0) & ~3);
    float cut = -1e30f;
    if ((((uintptr_t)(rowp + c0)) & 7u) == 0u) {
        for (int c = c0 + lane * 4; c < tail0; c += 512) {
            uint2 u = *reinterpret_cast<const uint2 *>(rowp + c);
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162 *>(&u.x);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162 *>(&u.y);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            if (f0.x >= cut) { consider(lv, li, f0.x, c); cut = lv[TOPK - 1]; }
            if (f0.y >= cut) { consider(lv, li, f0.y, c + 1); cut = lv[TOPK - 1]; }
            if (f1.x >= cut) { consider(lv, li, f1.x, c + 2); cut = lv[TOPK - 1]; }
            if (f1.y >= cut) { consider(lv, li, f1.y, c + 3); cut = lv[TOPK - 1]; }
        }
        for (int c = tail0 + lane; c < c1; c += 128) {
            float v = __bfloat162float(rowp[c]);
            if (v >= cut) { consider(lv, li, v, c); cut = lv[TOPK - 1]; }
        }
    } else {
        for (int c = c0 + lane; c < c1; c += 128) {
            float v = __bfloat162float(rowp[c]);
            if (v >= cut) { consider(lv, li, v, c); cut = lv[TOPK - 1]; }
        }
    }
    __shared__ float sv[128 * TOPK];
    __shared__ int si[128 * TOPK];
    for (int i = 0; i < TOPK; ++i) {
        sv[lane * TOPK + i] = lv[i];
        si[lane * TOPK + i] = li[i];
    }
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < step) {
            const float *ov = sv + (lane + step) * TOPK;
            const int *oi = si + (lane + step) * TOPK;
            for (int i = 0; i < TOPK; ++i) {
                float nv = ov[i];
                int ni = oi[i];
                if (nv < lv[TOPK - 1] || (nv == lv[TOPK - 1] && ni >= li[TOPK - 1])) break;
                consider(lv, li, nv, ni);
            }
            if (step > 1) {
                for (int i = 0; i < TOPK; ++i) {
                    sv[lane * TOPK + i] = lv[i];
                    si[lane * TOPK + i] = li[i];
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        int ob = (row * 8 + seg) * TOPK;
        for (int i = 0; i < TOPK; ++i) {
            p_ids[ob + i] = li[i];
            p_vals[ob + i] = lv[i];
        }
    }
}

static int df_span_segs(void) {
    static int cached = -1;
    if (cached < 0) {
        int v = 8;
        if (const char *e = std::getenv("QWEN4_DF_SPAN_SEGS")) {
            int p = std::atoi(e);
            if (p >= 2 && p <= 8) v = p;
        }
        cached = v;
        std::fprintf(stderr, "DFLASH_SPAN_SEGS %d (cols=%d)\n", cached, cached * 12288);
    }
    return cached;
}

static __global__ void topk_bf_span_part_k(
    const __nv_bfloat16 *__restrict__ y0,
    const __nv_bfloat16 *__restrict__ y1,
    int *__restrict__ p_ids,
    float *__restrict__ p_vals,
    int n_segs)
{
    int row = (int)blockIdx.x;
    int seg = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    float lv[TOPK];
    int li[TOPK];
    for (int i = 0; i < TOPK; ++i) {
        lv[i] = -1e30f;
        li[i] = 0x7fffffff;
    }
    float cut = -1e30f;
    if (seg < n_segs) {
        int c0 = seg * 12288;
        int c1 = c0 + 12288;
        const __nv_bfloat16 *rowp = y0 + (size_t)row * ((size_t)n_segs * 12288);
        for (int c = c0 + lane * 4; c < c1; c += 512) {
            uint2 u = *reinterpret_cast<const uint2 *>(rowp + c);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
            if (f0.x >= cut) { consider(lv, li, f0.x, c); cut = lv[TOPK - 1]; }
            if (f0.y >= cut) { consider(lv, li, f0.y, c + 1); cut = lv[TOPK - 1]; }
            if (f1.x >= cut) { consider(lv, li, f1.x, c + 2); cut = lv[TOPK - 1]; }
            if (f1.y >= cut) { consider(lv, li, f1.y, c + 3); cut = lv[TOPK - 1]; }
        }
    } else {
        const __nv_bfloat16 *rowp = y1 + (size_t)row * 320 + 32;
        if (lane < 72) {
            int c = 248032 + lane * 4;
            uint2 u = *reinterpret_cast<const uint2 *>(rowp + lane * 4);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
            if (f0.x >= cut) { consider(lv, li, f0.x, c); cut = lv[TOPK - 1]; }
            if (f0.y >= cut) { consider(lv, li, f0.y, c + 1); cut = lv[TOPK - 1]; }
            if (f1.x >= cut) { consider(lv, li, f1.x, c + 2); cut = lv[TOPK - 1]; }
            if (f1.y >= cut) { consider(lv, li, f1.y, c + 3); cut = lv[TOPK - 1]; }
        }
    }
    __shared__ float sv[128 * TOPK];
    __shared__ int si[128 * TOPK];
    for (int i = 0; i < TOPK; ++i) {
        sv[lane * TOPK + i] = lv[i];
        si[lane * TOPK + i] = li[i];
    }
    __syncthreads();
    for (int step = 64; step > 0; step >>= 1) {
        if (lane < step) {
            const float *ov = sv + (lane + step) * TOPK;
            const int *oi = si + (lane + step) * TOPK;
            for (int i = 0; i < TOPK; ++i) {
                float nv = ov[i];
                int ni = oi[i];
                if (nv < lv[TOPK - 1] || (nv == lv[TOPK - 1] && ni >= li[TOPK - 1])) break;
                consider(lv, li, nv, ni);
            }
            if (step > 1) {
                for (int i = 0; i < TOPK; ++i) {
                    sv[lane * TOPK + i] = lv[i];
                    si[lane * TOPK + i] = li[i];
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        int ob = (row * (n_segs + 1) + seg) * TOPK;
        for (int i = 0; i < TOPK; ++i) {
            p_ids[ob + i] = li[i];
            p_vals[ob + i] = lv[i];
        }
    }
}

static __global__ void topk_merge_parts_k(const int *__restrict__ p_ids, const float *__restrict__ p_vals,
                                            int *__restrict__ ids, float *__restrict__ vals, int nparts) {
    int row = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    __shared__ float sv[9 * TOPK];
    __shared__ int si[9 * TOPK];
    float lv[TOPK];
    int li[TOPK];
    if (lane < nparts) {
        int ib = (row * nparts + lane) * TOPK;
        for (int i = 0; i < TOPK; ++i) {
            lv[i] = p_vals[ib + i];
            li[i] = p_ids[ib + i];
            sv[lane * TOPK + i] = lv[i];
            si[lane * TOPK + i] = li[i];
        }
    } else if (lane < 9) {
        for (int i = 0; i < TOPK; ++i) {
            lv[i] = -1e30f;
            li[i] = 0x7fffffff;
            sv[lane * TOPK + i] = -1e30f;
            si[lane * TOPK + i] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (nparts > 8 && lane == 0) {
        const float *ov = sv + 8 * TOPK;
        const int *oi = si + 8 * TOPK;
        for (int i = 0; i < TOPK; ++i) {
            float nv = ov[i];
            int ni = oi[i];
            if (nv < lv[TOPK - 1] || (nv == lv[TOPK - 1] && ni >= li[TOPK - 1])) break;
            consider(lv, li, nv, ni);
        }
        for (int i = 0; i < TOPK; ++i) {
            sv[i] = lv[i];
            si[i] = li[i];
        }
    }
    __syncthreads();
    for (int step = 4; step > 0; step >>= 1) {
        if (lane < step) {
            const float *ov = sv + (lane + step) * TOPK;
            const int *oi = si + (lane + step) * TOPK;
            for (int i = 0; i < TOPK; ++i) {
                float nv = ov[i];
                int ni = oi[i];
                if (nv < lv[TOPK - 1] || (nv == lv[TOPK - 1] && ni >= li[TOPK - 1])) break;
                consider(lv, li, nv, ni);
            }
            if (step > 1) {
                for (int i = 0; i < TOPK; ++i) {
                    sv[lane * TOPK + i] = lv[i];
                    si[lane * TOPK + i] = li[i];
                }
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        for (int i = 0; i < TOPK; ++i) {
            ids[row * TOPK + i] = li[i];
            vals[row * TOPK + i] = lv[i];
        }
    }
}

static void launch_topk_bf(const __nv_bfloat16 *y, int rows, int cols, int *ids, float *vals) {
    if (cols >= 1024 && d_topk_p_ids && d_topk_p_vals && rows <= MAX_DF_M) {
        topk_bf_part_k<<<dim3(rows, 8), 128, 0, cudaStreamPerThread>>>(y, cols, d_topk_p_ids, d_topk_p_vals);
        topk_merge_parts_k<<<rows, 128, 0, cudaStreamPerThread>>>(d_topk_p_ids, d_topk_p_vals, ids, vals, 8);
    } else {
        topk_bf<<<rows, 128, 0, cudaStreamPerThread>>>(y, rows, cols, ids, vals);
    }
}

static __global__ void walk_k_dev(const float *hp, const int *ids, const float *vals, const __nv_bfloat16 *pred,
                                  const __nv_bfloat16 *succ, const int *anchor_p, int *tokens) {
    int lane = (int)threadIdx.x;
    int anchor = *anchor_p;
    __shared__ int prev_sm;
    if (lane == 0) prev_sm = 0;
    __syncwarp();
    for (int step = 0; step < BLOCK - 1; ++step) {
        int pred_id = (step == 0) ? anchor : ids[(step - 1) * TOPK + prev_sm];
        float h[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            h[i] = __bfloat162float(pred[(size_t)pred_id * 256 + d]) * hp[(size_t)step * 256 + d];
        }
        float best = -1e30f;
        int bi = 0;
        for (int c = 0; c < TOPK; ++c) {
            int sid = ids[step * TOPK + c];
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                dot += h[i] * __bfloat162float(succ[(size_t)sid * 256 + d]);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                float s = vals[step * TOPK + c] + dot;
                if (s > best) { best = s; bi = c; }
            }
        }
        if (lane == 0) {
            prev_sm = bi;
            tokens[step] = ids[step * TOPK + bi];
        }
        __syncwarp();
    }
}

static __global__ void walk_k(const float *hp, const int *ids, const float *vals, const __nv_bfloat16 *pred,
                       const __nv_bfloat16 *succ, int anchor, int *tokens) {
    if (threadIdx.x != 0) return;
    int prev = 0;
    for (int step = 0; step < BLOCK - 1; ++step) {
        int pred_id = step == 0 ? anchor : ids[(step - 1) * TOPK + prev];
        float best = -1e30f;
        int bi = 0;
        for (int c = 0; c < TOPK; ++c) {
            int sid = ids[step * TOPK + c];
            float dot = 0.f;
            for (int d = 0; d < 256; ++d) {
                float a = __bfloat162float(pred[(size_t)pred_id * 256 + d]) * hp[(size_t)step * 256 + d];
                float b = __bfloat162float(succ[(size_t)sid * 256 + d]);
                dot += a * b;
            }
            float s = vals[step * TOPK + c] + dot;
            if (s > best) {
                best = s;
                bi = c;
            }
        }
        prev = bi;
        tokens[step] = ids[step * TOPK + prev];
    }
}

static __device__ __forceinline__ uint4 ld4_cs(const uint4 *ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint32_t ld_u32(const uint8_t *p) { return *reinterpret_cast<const uint32_t *>(p); }

static __global__ void gemm_fp8_mma(const float *X, const uint8_t *W, const float *scale, float *Y, int nrows) {
    constexpr int K = 2048;
    constexpr int TILE = 512;
    extern __shared__ float smem[];
    __shared__ float xscale[8];
    uint8_t *xc = reinterpret_cast<uint8_t *>(smem);
    uint8_t *ws = xc + 8 * K;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * (int)blockDim.y + warp) * 16;
    for (int n = warp; n < 8; n += (int)blockDim.y) {
        float amax = 0.f;
        for (int k = lane; k < K; k += 32) amax = fmaxf(amax, fabsf(X[(size_t)n * K + k]));
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float inv = amax > 0.f ? 448.f / amax : 0.f;
        if (lane == 0) xscale[n] = amax > 0.f ? amax / 448.f : 1.f;
        for (int k = lane; k < K; k += 32)
            xc[(size_t)n * K + k] =
                (uint8_t)__nv_cvt_float_to_fp8(X[(size_t)n * K + k] * inv, __NV_SATFINITE, __NV_E4M3);
    }
    __syncthreads();
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    uint8_t *mine = ws + warp * 16 * TILE;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int r = 0; r < 16; ++r) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < nrows) v = ld4_cs(reinterpret_cast<const uint4 *>(W + ((size_t)row0 + r) * K + tile) + lane);
            *reinterpret_cast<uint4 *>(mine + r * TILE + lane * 16) = v;
        }
        __syncthreads();
        if (row0 < nrows) {
            for (int kk = 0; kk < TILE; kk += 32) {
                const uint8_t *ra = mine + group * TILE + kk;
                const uint8_t *rb = mine + (group + 8) * TILE + kk;
                const uint8_t *bc = xc + group * K + tile + kk;
                uint32_t a0 = ld_u32(ra + t * 4);
                uint32_t a1 = ld_u32(rb + t * 4);
                uint32_t a2 = ld_u32(ra + 16 + t * 4);
                uint32_t a3 = ld_u32(rb + 16 + t * 4);
                uint32_t b0 = ld_u32(bc + t * 4);
                uint32_t b1 = ld_u32(bc + 16 + t * 4);
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                             : "=f"(acc0), "=f"(acc1), "=f"(acc2), "=f"(acc3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(acc0), "f"(acc1), "f"(acc2),
                               "f"(acc3));
            }
        }
        __syncthreads();
    }
    if (row0 >= nrows) return;
    const int c0 = t * 2, c1 = c0 + 1;
    const float s0 = scale[row0 + group] * xscale[c0];
    const float s1 = scale[row0 + group] * xscale[c1];
    const float s2 = scale[row0 + group + 8] * xscale[c0];
    const float s3 = scale[row0 + group + 8] * xscale[c1];
    Y[(size_t)c0 * nrows + row0 + group] = acc0 * s0;
    Y[(size_t)c1 * nrows + row0 + group] = acc1 * s1;
    Y[(size_t)c0 * nrows + row0 + group + 8] = acc2 * s2;
    Y[(size_t)c1 * nrows + row0 + group + 8] = acc3 * s3;
}

static __device__ __forceinline__ void mma_bf16_k16(float &d0, float &d1, float &d2, float &d3, uint32_t a0, uint32_t a1,
                                                 uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
}

static __device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(unsigned short packed) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    float2 f = __half22float2(__half2(hr));
    union {
        __nv_bfloat162 b;
        uint32_t u;
    } p;
    p.b = __floats2bfloat162_rn(f.x, f.y);
    return p.u;
}

static __device__ __forceinline__ void mma_consume(const __nv_bfloat16 *wrow, const __nv_bfloat16 *xs, int group, int t, int tile,
                                            float &d0, float &d1, float &d2, float &d3) {
    for (int kk = 0; kk < tile; kk += 16) {
        const __nv_bfloat16 *ra = wrow + group * tile + kk;
        const __nv_bfloat16 *rb = wrow + (group + 8) * tile + kk;
        const __nv_bfloat16 *xb = xs + group * tile + kk;
        uint32_t a0 = *reinterpret_cast<const uint32_t *>(ra + t * 2);
        uint32_t a1 = *reinterpret_cast<const uint32_t *>(rb + t * 2);
        uint32_t a2 = *reinterpret_cast<const uint32_t *>(ra + 8 + t * 2);
        uint32_t a3 = *reinterpret_cast<const uint32_t *>(rb + 8 + t * 2);
        uint32_t b0 = *reinterpret_cast<const uint32_t *>(xb + t * 2);
        uint32_t b1 = *reinterpret_cast<const uint32_t *>(xb + 8 + t * 2);
        mma_bf16_k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
}

static __device__ __forceinline__ void store4(float *Y, int rows, int row0, int group, int t, int valid_m, float d0, float d1,
                                       float d2, float d3, float s0, float s1) {
    const int c0 = t * 2, c1 = c0 + 1;
    const int r0 = row0 + group, r1 = r0 + 8;
    if (r0 < rows && c0 < valid_m) Y[(size_t)c0 * rows + r0] = d0 * s0;
    if (r0 < rows && c1 < valid_m) Y[(size_t)c1 * rows + r0] = d1 * s0;
    if (r1 < rows && c0 < valid_m) Y[(size_t)c0 * rows + r1] = d2 * s1;
    if (r1 < rows && c1 < valid_m) Y[(size_t)c1 * rows + r1] = d3 * s1;
}

static __device__ __forceinline__ void stage_x_bf16(const float *X, __nv_bfloat16 *xs, int K, int tile, int TILE, int valid_m,
                                             int tid) {
    for (int i = tid; i < 8 * (TILE / 4); i += 128) {
        int elem = i * 4;
        int n = elem / TILE;
        int k = elem - n * TILE;
        float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n < valid_m) f = *reinterpret_cast<const float4 *>(X + ((size_t)n * K + tile + k));
        __nv_bfloat16 *dst = xs + elem;
        dst[0] = __float2bfloat16(f.x);
        dst[1] = __float2bfloat16(f.y);
        dst[2] = __float2bfloat16(f.z);
        dst[3] = __float2bfloat16(f.w);
    }
}

template <int CHUNKS>
static __global__ void gemm_bf16_m32(const float *X, const __nv_bfloat16 *W, float *Y, int rows, int K, int valid_m) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem_bf[];
    __nv_bfloat16 *xs_hi = reinterpret_cast<__nv_bfloat16 *>(smem_bf);
    __nv_bfloat16 *xs_lo = xs_hi + CHUNKS * 8 * TILE;
    __nv_bfloat16 *ws = xs_lo + CHUNKS * 8 * TILE;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = threadIdx.y * 32 + lane;
    const int nthreads = (int)blockDim.x * (int)blockDim.y;
    const int row0 = ((int)blockIdx.x * (int)blockDim.y + warp) * 16;
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    __nv_bfloat16 *mine = ws + warp * 16 * TILE;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int i = tid; i < CHUNKS * 8 * (TILE / 4); i += nthreads) {
            int elem = i * 4;
            int n = elem / TILE;
            int k = elem - n * TILE;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < valid_m) f = *reinterpret_cast<const float4 *>(X + ((size_t)n * K + tile + k));
            float fv[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                __nv_bfloat16 h = __float2bfloat16(fv[j]);
                xs_hi[elem + j] = h;
                xs_lo[elem + j] = __float2bfloat16(fv[j] - __bfloat162float(h));
            }
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < rows)
                v = ld4_cs(reinterpret_cast<const uint4 *>(W + ((size_t)row0 + r) * K + tile) + lane);
            *reinterpret_cast<uint4 *>(mine + r * TILE + lane * 8) = v;
        }
        __syncthreads();
        if (row0 < rows) {
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                mma_consume(mine, xs_hi + c * 8 * TILE, group, t, TILE, d[c][0], d[c][1], d[c][2], d[c][3]);
                mma_consume(mine, xs_lo + c * 8 * TILE, group, t, TILE, d[c][0], d[c][1], d[c][2], d[c][3]);
            }
        }
        __syncthreads();
    }
    if (row0 >= rows) return;
    const int c0 = t * 2, c1 = c0 + 1;
    const int r0 = row0 + group, r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int m0 = c * 8 + c0, m1 = c * 8 + c1;
        if (r0 < rows && m0 < valid_m) Y[(size_t)m0 * rows + r0] = d[c][0];
        if (r0 < rows && m1 < valid_m) Y[(size_t)m1 * rows + r0] = d[c][1];
        if (r1 < rows && m0 < valid_m) Y[(size_t)m0 * rows + r1] = d[c][2];
        if (r1 < rows && m1 < valid_m) Y[(size_t)m1 * rows + r1] = d[c][3];
    }
}

static __device__ __forceinline__ uint32_t e4pair(const uint8_t *p) {
    unsigned short packed = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return e4m3x2_to_bf16x2(packed);
}

static __global__ void gemm_fp8w_bf16x(const float *X, const uint8_t *W, const float *scale, float *Y, int nrows, int valid_m) {
    constexpr int K = 2048;
    constexpr int TILE = 512;
    extern __shared__ __align__(16) char smem_w[];
    __nv_bfloat16 *xs = reinterpret_cast<__nv_bfloat16 *>(smem_w);
    uint8_t *ws = reinterpret_cast<uint8_t *>(xs + 8 * K);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = warp * 32 + lane;
    const int row0 = ((int)blockIdx.x * (int)blockDim.y + warp) * 16;
    for (int i = tid; i < 8 * (K / 4); i += 128) {
        int elem = i * 4;
        int n = elem / K;
        int k = elem - n * K;
        float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n < valid_m) f = *reinterpret_cast<const float4 *>(X + ((size_t)n * K + k));
        xs[elem] = __float2bfloat16(f.x);
        xs[elem + 1] = __float2bfloat16(f.y);
        xs[elem + 2] = __float2bfloat16(f.z);
        xs[elem + 3] = __float2bfloat16(f.w);
    }
    __syncthreads();
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    uint8_t *mine = ws + warp * 16 * TILE;
    for (int tile = 0; tile < K; tile += TILE) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < nrows)
                v = ld4_cs(reinterpret_cast<const uint4 *>(W + ((size_t)row0 + r) * K + tile) + lane);
            *reinterpret_cast<uint4 *>(mine + r * TILE + lane * 16) = v;
        }
        __syncthreads();
        if (row0 < nrows) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const uint8_t *ra = mine + group * TILE + kk;
                const uint8_t *rb = mine + (group + 8) * TILE + kk;
                const __nv_bfloat16 *xb = xs + group * K + tile + kk;
                uint32_t a0 = e4pair(ra + t * 2);
                uint32_t a1 = e4pair(rb + t * 2);
                uint32_t a2 = e4pair(ra + 8 + t * 2);
                uint32_t a3 = e4pair(rb + 8 + t * 2);
                uint32_t b0 = *reinterpret_cast<const uint32_t *>(xb + t * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t *>(xb + 8 + t * 2);
                mma_bf16_k16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }
    if (row0 >= nrows) return;
    float s0 = 1.f, s1 = 1.f;
    if (row0 + group < nrows) s0 = scale[row0 + group];
    if (row0 + group + 8 < nrows) s1 = scale[row0 + group + 8];
    store4(Y, nrows, row0, group, t, valid_m, d0, d1, d2, d3, s0, s1);
}

#include "a4_snip.h"

static int gemv(const float *X, int id, float *Y, int M, bool fp8) {
    if (M < 1 || M > MAX_DF_M) {
        std::fprintf(stderr, "gemv M=%d\n", M);
        return 2;
    }
    DfMat &m = g_mat[id];
    bool use_fp8 = fp8 || (g_layer_fp8 && id != 6);
    if (!use_fp8 && use_a4(id, m) && M <= 64) return launch_a4_range(X, m, Y, M, 0, m.rows, 0, m.rows);
    if (M > 32) {
        for (int off = 0; off < M; off += 32) {
            int sub = M - off;
            if (sub > 32) sub = 32;
            int rc = gemv(X + (size_t)off * m.cols, id, Y + (size_t)off * m.rows, sub, fp8);
            if (rc) return rc;
        }
        return 0;
    }
    if (use_fp8 && m.fp8 && m.cols == 2048 && (m.rows % 16) == 0 && M <= 8) {
        int smem = 8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512;
        gemm_fp8w_bf16x<<<m.rows / 64, dim3(32, 4), smem, cudaStreamPerThread>>>(X, m.fp8, m.scale, Y, m.rows, M);
        return 0;
    }
    if (use_fp8 && m.fp8 && (m.cols % 512) == 0 && (m.rows % 16) == 0) {
        return qwen4_dense_fp8(X, m.fp8, m.scale, Y, M, m.rows, m.cols);
    }
    if (!use_fp8 && (m.cols % 256) == 0 && (m.rows % 16) == 0) {
        constexpr int TILE = 256;
        constexpr int WARPS = 2;
        int chunks = (M + 7) / 8;
        int sh = (2 * chunks * 8 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
        int grid = (m.rows + 16 * WARPS - 1) / (16 * WARPS);
        switch (chunks) {
        case 1: gemm_bf16_m32<1><<<grid, dim3(32, WARPS), sh, cudaStreamPerThread>>>(X, m.bf, Y, m.rows, m.cols, M); break;
        case 2: gemm_bf16_m32<2><<<grid, dim3(32, WARPS), sh, cudaStreamPerThread>>>(X, m.bf, Y, m.rows, m.cols, M); break;
        case 3: gemm_bf16_m32<3><<<grid, dim3(32, WARPS), sh, cudaStreamPerThread>>>(X, m.bf, Y, m.rows, m.cols, M); break;
        default: gemm_bf16_m32<4><<<grid, dim3(32, WARPS), sh, cudaStreamPerThread>>>(X, m.bf, Y, m.rows, m.cols, M); break;
        }
        return (int)cudaGetLastError();
    }
    dim3 block(32, 4);
    int grid = (m.rows + 3) / 4;
    for (int off = 0; off < M; off += 8) {
        int sub = M - off;
        if (sub > 8) sub = 8;
        const float *xp = X + (size_t)off * m.cols;
        float *yp = Y + (size_t)off * m.rows;
        if (use_fp8) gemv_fp8<<<grid, block, 0, cudaStreamPerThread>>>(xp, m.fp8, m.scale, yp, sub, m.rows, m.cols);
        else gemv_bf<<<grid, block, 0, cudaStreamPerThread>>>(xp, m.bf, yp, sub, m.rows, m.cols);
    }
    return 0;
}

static int sync_df_slot_table() {
    CK(cudaMemcpy(d_all_ck, g_slot_ck, MAX_DF_SLOTS * sizeof(float *), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_all_cv, g_slot_cv, MAX_DF_SLOTS * sizeof(float *), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_all_stride, g_slot_stride, MAX_DF_SLOTS * sizeof(size_t), cudaMemcpyHostToDevice));
    return 0;
}

static int scratch() {
    if (g_ready) return 0;
    CK(cudaMalloc(&d_h, (size_t)MAX_DF_M * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_r, (size_t)MAX_DF_M * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_t, (size_t)MAX_DF_M * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_u, (size_t)MAX_DF_M * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_ctx, MAXP * 5 * H * sizeof(float)));
    CK(cudaMalloc(&d_logits, 8ull * V * sizeof(float)));
    CK(cudaMalloc(&d_cache_k, 5ull * (size_t)DRAFT_RING * KVH * HD * sizeof(float)));
    CK(cudaMalloc(&d_cache_v, 5ull * (size_t)DRAFT_RING * KVH * HD * sizeof(float)));
    g_slot_ck[0] = d_cache_k;
    g_slot_cv[0] = d_cache_v;
    g_slot_stride[0] = (size_t)DRAFT_RING * KVH * HD;
    g_slot_max_seq[0] = DRAFT_MAX;
    CK(cudaMalloc(&d_all_ck, MAX_DF_SLOTS * sizeof(float *)));
    CK(cudaMalloc(&d_all_cv, MAX_DF_SLOTS * sizeof(float *)));
    CK(cudaMalloc(&d_all_stride, MAX_DF_SLOTS * sizeof(size_t)));
    CK(cudaMalloc(&d_b_slots, MAX_DF_B * sizeof(int)));
    CK(cudaMalloc(&d_b_nctx, MAX_DF_B * sizeof(int)));
    CK(cudaMalloc(&d_b_anchor_id, MAX_DF_B * sizeof(int)));
    CK(cudaMalloc(&d_ext_slots, (size_t)MAX_DF_M * sizeof(int)));
    CK(cudaMalloc(&d_ext_pos, (size_t)MAX_DF_M * sizeof(int)));
    CK(cudaMalloc(&d_anchor, (size_t)MAX_DF_B * H * sizeof(float)));
    CK(cudaMalloc(&d_mask, H * sizeof(float)));
    CK(cudaMalloc(&d_hp, (size_t)MAX_DF_M * 256 * sizeof(float)));
    CK(cudaMalloc(&d_ids, (size_t)MAX_DF_M * TOPK * sizeof(int)));
    CK(cudaMalloc(&d_vals, (size_t)MAX_DF_M * TOPK * sizeof(float)));
    CK(cudaMalloc(&d_topk_p_ids, (size_t)MAX_DF_M * 9 * TOPK * sizeof(int)));
    CK(cudaMalloc(&d_topk_p_vals, (size_t)MAX_DF_M * 9 * TOPK * sizeof(float)));
    CK(cudaMalloc(&d_attn_po, (size_t)MAX_DF_B * BLOCK * HEADS * ATTN_SPLITS * HD * sizeof(float)));
    CK(cudaMalloc(&d_attn_pm, (size_t)MAX_DF_B * BLOCK * HEADS * ATTN_SPLITS * sizeof(float)));
    CK(cudaMalloc(&d_attn_pl, (size_t)MAX_DF_B * BLOCK * HEADS * ATTN_SPLITS * sizeof(float)));
    CK(cudaMalloc(&d_tok, (size_t)MAX_DF_B * BLOCK * sizeof(int)));
    CK(cudaMalloc(&d_nctx, sizeof(int)));
    CK(cudaMalloc(&d_anchor_id, sizeof(int)));
    if (sync_df_slot_table()) return 1;
    a4_ybf();
    g_sh = 8 * 2048 + 4 * 16 * 512;
    CK(cudaFuncSetAttribute(gemm_fp8_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, g_sh));
    CK(cudaFuncSetAttribute(gemm_fp8w_bf16x, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512));
    CK(cudaFuncSetAttribute(gemm_bf16_m32<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CK(cudaFuncSetAttribute(gemm_bf16_m32<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CK(cudaFuncSetAttribute(gemm_bf16_m32<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    CK(cudaFuncSetAttribute(gemm_bf16_m32<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    g_ready = true;
    return 0;
}

extern "C" int dfa4_upload(int id, const void *host, int rows, int cols) {
    if (id < 0 || id >= 112) return 1;
    if (scratch()) return 1;
    DfMat &m = g_mat[id];
    size_t n = (size_t)rows * (size_t)cols;
    if (m.bf) cudaFree(m.bf);
    CK(cudaMalloc(&m.bf, n * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(m.bf, host, n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    m.rows = rows;
    m.cols = cols;
    m.npad = (rows + 127) / 128 * 128;
    if (quantize_id(id)) {
        if ((cols & 255) != 0) return 4;
        int kg = cols >> 6;
        size_t words = (size_t)m.npad * (size_t)(cols >> 1);
        size_t cells = (size_t)kg * (size_t)m.npad;
        if (m.a4) cudaFree(m.a4);
        if (m.a4s) cudaFree(m.a4s);
        if (m.a4b) cudaFree(m.a4b);
        CK(cudaMalloc(&m.a4, words));
        CK(cudaMalloc(&m.a4s, cells * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&m.a4b, cells * sizeof(__nv_bfloat16)));
        long long add = (long long)words + (long long)cells * (long long)sizeof(__nv_bfloat16) * 2;
        g_a4_bytes += add;
        if (id == 6) g_a4_bytes_head += add;
        uint32_t *row_words = nullptr;
        uint16_t *snk = nullptr, *bnk = nullptr;
        size_t word_bytes = (size_t)rows * (size_t)(cols >> 1);
        size_t nk = (size_t)rows * (size_t)(cols >> 6);
        CK(cudaMalloc(&row_words, word_bytes));
        CK(cudaMalloc(&snk, nk * sizeof(uint16_t)));
        CK(cudaMalloc(&bnk, nk * sizeof(uint16_t)));
        if (id != 6 && g_layer_fp8) {
            if (m.fp8) cudaFree(m.fp8);
            if (m.scale) cudaFree(m.scale);
            CK(cudaMalloc(&m.fp8, n));
            CK(cudaMalloc(&m.scale, (size_t)rows * sizeof(float)));
            quant_rows<<<rows, 256>>>(m.bf, m.fp8, m.scale, cols);
        }
        cudaEvent_t ea, eb;
        cudaEventCreate(&ea);
        cudaEventCreate(&eb);
        cudaEventRecord(ea);
        pack_affine4<<<rows, 128>>>(m.bf, reinterpret_cast<uint8_t *>(row_words), reinterpret_cast<__nv_bfloat16 *>(snk),
                                    reinterpret_cast<__nv_bfloat16 *>(bnk), cols, m.npad);
        if (a4_retile(row_words, snk, bnk, m.a4, m.a4s, m.a4b, rows, cols, m.npad)) return 1;
        cudaEventRecord(eb);
        CK(cudaEventSynchronize(eb));
        cudaFree(row_words);
        cudaFree(snk);
        cudaFree(bnk);
        float pms = 0.f;
        cudaEventElapsedTime(&pms, ea, eb);
        g_pack_ms += (double)pms;
        cudaEventDestroy(ea);
        cudaEventDestroy(eb);
        CK(cudaGetLastError());
        if (id == 6) {
            cudaFree(m.bf);
            m.bf = nullptr;
        }
    }
    return 0;
}

static __global__ void split_df_qkv_k(const float *__restrict__ qkv, float *__restrict__ q,
                                      float *__restrict__ k, float *__restrict__ v, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int m = (int)blockIdx.y;
    if (m >= M || i >= 2560) return;
    float val = qkv[(size_t)m * 2560 + i];
    if (i < 2048) q[(size_t)m * 2048 + i] = val;
    else if (i < 2304) k[(size_t)m * 256 + (i - 2048)] = val;
    else v[(size_t)m * 256 + (i - 2304)] = val;
}

static __global__ void split_df_kv_k(const float *__restrict__ kv, float *__restrict__ k,
                                     float *__restrict__ v, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int m = (int)blockIdx.y;
    if (m >= M || i >= 512) return;
    float val = kv[(size_t)m * 512 + i];
    if (i < 256) k[(size_t)m * 256 + i] = val;
    else v[(size_t)m * 256 + (i - 256)] = val;
}

static __global__ void split_df_kv_ring_k(const float *__restrict__ kv, float *__restrict__ k,
                                          float *__restrict__ v_cache, int pos0, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int m = (int)blockIdx.y;
    if (m >= M || i >= 512) return;
    float val = kv[(size_t)m * 512 + i];
    if (i < 256) k[(size_t)m * 256 + i] = val;
    else v_cache[(size_t)((pos0 + m) & DRAFT_RING_MASK) * 256 + (i - 256)] = val;
}

static __global__ void copy_ring_rows_k(float *__restrict__ cache, const float *__restrict__ src,
                                        int pos0, int n) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int row_elems = KVH * HD;
    if (idx >= n * row_elems) return;
    int m = idx / row_elems;
    int d = idx - m * row_elems;
    cache[(size_t)((pos0 + m) & DRAFT_RING_MASK) * row_elems + d] = src[idx];
}

static __global__ void silu_mul_fused_df_k(const float *__restrict__ gu, float *__restrict__ out, int M) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)M * 6144;
    if (i >= total) return;
    size_t m = i / 6144;
    size_t j = i - m * 6144;
    float g = gu[m * 12288 + j];
    float u = gu[m * 12288 + 6144 + j];
    out[i] = (g / (1.f + expf(-g))) * u;
}

static int fuse_df_mats(int dst_id, const int *src_ids, int cnt) {
    int rows = 0, cols = g_mat[src_ids[0]].cols;
    for (int i = 0; i < cnt; ++i) {
        const DfMat &s = g_mat[src_ids[i]];
        if (!s.bf || s.cols != cols || s.rows <= 0) return 0;
        rows += s.rows;
    }
    if ((cols & 255) != 0) return 0;
    DfMat &m = g_mat[dst_id];
    if (m.bf) cudaFree(m.bf);
    if (m.a4) cudaFree(m.a4);
    if (m.a4s) cudaFree(m.a4s);
    if (m.a4b) cudaFree(m.a4b);
    if (m.fp8) cudaFree(m.fp8);
    if (m.scale) cudaFree(m.scale);
    m = DfMat{};
    size_t n = (size_t)rows * (size_t)cols;
    CK(cudaMalloc(&m.bf, n * sizeof(__nv_bfloat16)));
    size_t off = 0;
    for (int i = 0; i < cnt; ++i) {
        const DfMat &s = g_mat[src_ids[i]];
        size_t sn = (size_t)s.rows * (size_t)cols;
        CK(cudaMemcpy(m.bf + off, s.bf, sn * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
        off += sn;
    }
    m.rows = rows;
    m.cols = cols;
    m.npad = (rows + 127) / 128 * 128;
    int kg = cols >> 6;
    size_t words = (size_t)m.npad * (size_t)(cols >> 1);
    size_t cells = (size_t)kg * (size_t)m.npad;
    CK(cudaMalloc(&m.a4, words));
    CK(cudaMalloc(&m.a4s, cells * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&m.a4b, cells * sizeof(__nv_bfloat16)));
    g_a4_bytes += (long long)words + (long long)cells * (long long)sizeof(__nv_bfloat16) * 2;
    uint32_t *row_words = nullptr;
    uint16_t *snk = nullptr, *bnk = nullptr;
    size_t word_bytes = (size_t)rows * (size_t)(cols >> 1);
    size_t nk = (size_t)rows * (size_t)(cols >> 6);
    CK(cudaMalloc(&row_words, word_bytes));
    CK(cudaMalloc(&snk, nk * sizeof(uint16_t)));
    CK(cudaMalloc(&bnk, nk * sizeof(uint16_t)));
    if (g_layer_fp8) {
        CK(cudaMalloc(&m.fp8, n));
        CK(cudaMalloc(&m.scale, (size_t)rows * sizeof(float)));
        quant_rows<<<rows, 256>>>(m.bf, m.fp8, m.scale, cols);
    }
    pack_affine4<<<rows, 128>>>(m.bf, reinterpret_cast<uint8_t *>(row_words), reinterpret_cast<__nv_bfloat16 *>(snk),
                                reinterpret_cast<__nv_bfloat16 *>(bnk), cols, m.npad);
    if (a4_retile(row_words, snk, bnk, m.a4, m.a4s, m.a4b, rows, cols, m.npad)) return 1;
    CK(cudaDeviceSynchronize());
    cudaFree(row_words);
    cudaFree(snk);
    cudaFree(bnk);
    return (int)cudaGetLastError();
}

extern "C" void dfa4_graph_reset(void);

extern "C" int dfa4_finalize_fusion(void) {
    if (scratch()) return 1;
    for (int layer = 0; layer < 5; ++layer) {
        int qkv_ids[3] = {lid(layer, 2), lid(layer, 3), lid(layer, 4)};
        if (fuse_df_mats(96 + layer, qkv_ids, 3)) return 1;
        int gu_ids[2] = {lid(layer, 8), lid(layer, 9)};
        if (fuse_df_mats(101 + layer, gu_ids, 2)) return 1;
        int kv_ids[2] = {lid(layer, 3), lid(layer, 4)};
        if (fuse_df_mats(106 + layer, kv_ids, 2)) return 1;
    }
    dfa4_graph_reset();
    return 0;
}

static int launch_rms(const float *x, int wid, float *y, int rows, int cols) {
    rms_k<<<rows, 32>>>(x, g_mat[wid].bf, y, cols);
    return 0;
}

static int launch_add_rms(const float *x, float *residual, int wid, float *y, int rows) {
    add_rms_k<<<rows, 256>>>(x, residual, g_mat[wid].bf, y, H);
    return 0;
}

static __global__ void set_i_k(int *p, int v) {
    if (threadIdx.x == 0) *p = v;
}
static __global__ void copy_plain_k(const float *a, float *b, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) b[i] = a[i];
}
static __global__ void store_kv_k(float *cache, const float *src, const int *nctxp, int stride, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n) return;
    int m = i / stride;
    int d = i - m * stride;
    cache[(size_t)((*nctxp + m) & DRAFT_RING_MASK) * stride + d] = src[i];
}
static void publish_nctx(int v) { set_i_k<<<1, 1>>>(d_nctx, v); }

static int launch_rope(float *x, int rows, int heads) {
    rope_k<<<dim3(rows, heads), 64>>>(x, heads, d_nctx);
    return 0;
}

static int launch_conv(const float *x, const float *raw, int base_id, int side, float *y) {
    const __nv_bfloat16 *base = g_mat[base_id].bf + side * 2 * H;
    conv_k<<<dim3(BLOCK, 8), 256>>>(x, raw, base, y, side);
    return 0;
}

static float *cache_k(int layer) { return g_slot_ck[g_cur_slot] + (size_t)layer * g_slot_stride[g_cur_slot]; }
static float *cache_v(int layer) { return g_slot_cv[g_cur_slot] + (size_t)layer * g_slot_stride[g_cur_slot]; }

static int inject_at(const float *ctx, int n, int pos0, bool fp8) {
    if (n < 1 || n > 8) return 2;
    if (pos0 < 0 || pos0 + n > g_slot_max_seq[g_cur_slot]) return 3;
    if (gemv(ctx, 0, d_t, n, fp8)) return 1;
    launch_rms(d_t, 1, d_h, n, H);
    publish_nctx(pos0);
    for (int layer = 0; layer < 5; ++layer) {
        bool fused_kv = (g_mat[106 + layer].bf != nullptr);
        if (fused_kv) {
            if (gemv(d_h, 106 + layer, d_logits, n, fp8)) return 1;
            split_df_kv_ring_k<<<dim3((512 + 255) / 256, n), 256, 0, cudaStreamPerThread>>>(
                d_logits, d_t, cache_v(layer), pos0, n);
        } else {
            if (gemv(d_h, lid(layer, 3), d_t, n, fp8)) return 1;
        }
        launch_rms(d_t, lid(layer, 7), d_u, n * KVH, HD);
        launch_rope(d_u, n, KVH);
        copy_ring_rows_k<<<(n * KVH * HD + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            cache_k(layer), d_u, pos0, n);
        if (!fused_kv) {
            if (gemv(d_h, lid(layer, 4), d_logits, n, fp8)) return 1;
            copy_ring_rows_k<<<(n * KVH * HD + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                cache_v(layer), d_logits, pos0, n);
        }
    }
    return 0;
}

static int inject(int nctx, bool fp8) {
    for (int off = 0; off < nctx; off += 8) {
        int m = nctx - off;
        if (m > 8) m = 8;
        int rc = inject_at(d_ctx + (size_t)off * 5 * H, m, off, fp8);
        if (rc) return rc;
    }
    return 0;
}

static int draft_body(bool fp8, float *post_host) {
    fill_block_k<<<(H + 255) / 256, 256>>>(d_h, d_anchor, d_mask);
    for (int layer = 0; layer < 5; ++layer) {
        float *h = d_h;
        if (layer == 0) {
            copy_plain_k<<<(BLOCK * H + 255) / 256, 256>>>(d_h, d_r, BLOCK * H);
            launch_rms(h, lid(layer, 0), d_t, BLOCK, H);
        } else {
            launch_add_rms(h, d_r, lid(layer, 0), d_t, BLOCK);
        }
        h = d_t;
        gemv(h, lid(layer, 12), d_u, BLOCK, fp8);
        launch_conv(h, d_u, lid(layer, 11), 0, d_h);
        h = d_h;
        float *q = d_logits;
        float *k = d_logits + BLOCK * H;
        float *v = k + BLOCK * KVH * HD;
        if (g_mat[96 + layer].bf) {
            float *qkv_tmp = d_logits + (size_t)BLOCK * 2560;
            gemv(h, 96 + layer, qkv_tmp, BLOCK, fp8);
            split_df_qkv_k<<<dim3((2560 + 255) / 256, BLOCK), 256, 0, cudaStreamPerThread>>>(qkv_tmp, q, k, v, BLOCK);
        } else {
            gemv(h, lid(layer, 2), q, BLOCK, fp8);
            gemv(h, lid(layer, 3), k, BLOCK, fp8);
            gemv(h, lid(layer, 4), v, BLOCK, fp8);
        }
        launch_rms(q, lid(layer, 6), q, BLOCK * HEADS, HD);
        launch_rms(k, lid(layer, 7), k, BLOCK * KVH, HD);
        launch_rope(q, BLOCK, HEADS);
        launch_rope(k, BLOCK, KVH);
        store_kv_k<<<(BLOCK * KVH * HD + 255) / 256, 256>>>(cache_k(layer), k, d_nctx, KVH * HD, BLOCK * KVH * HD);
        store_kv_k<<<(BLOCK * KVH * HD + 255) / 256, 256>>>(cache_v(layer), v, d_nctx, KVH * HD, BLOCK * KVH * HD);
        attn_split_k<false><<<dim3(4 * ATTN_SPLITS, KVH, 1), 256, 0, cudaStreamPerThread>>>(
            q, cache_k(layer), cache_v(layer), nullptr, nullptr, nullptr, nullptr, d_nctx, layer, d_attn_po, d_attn_pm, d_attn_pl);
        attn_merge_split_k<<<dim3(BLOCK, HEADS, 1), 32, 0, cudaStreamPerThread>>>(d_attn_po, d_attn_pm, d_attn_pl, d_t);
        gemv(d_t, lid(layer, 5), d_h, BLOCK, fp8);
        launch_conv(d_h, d_u, lid(layer, 11), 1, d_t);
        launch_add_rms(d_t, d_r, lid(layer, 1), d_h, BLOCK);
        gemv(d_h, lid(layer, 14), d_u, BLOCK, fp8);
        launch_conv(d_h, d_u, lid(layer, 13), 0, d_t);
        if (g_mat[101 + layer].bf) {
            gemv(d_t, 101 + layer, d_logits, BLOCK, fp8);
            silu_mul_fused_df_k<<<(BLOCK * 6144 + 255) / 256, 256, 0, cudaStreamPerThread>>>(d_logits, d_h, BLOCK);
        } else {
            float *gate = d_logits;
            float *up = d_logits + BLOCK * 6144;
            gemv(d_t, lid(layer, 8), gate, BLOCK, fp8);
            gemv(d_t, lid(layer, 9), up, BLOCK, fp8);
            silu_mul_k<<<(BLOCK * 6144 + 255) / 256, 256>>>(gate, up, d_h, BLOCK * 6144);
        }
        gemv(d_h, lid(layer, 10), d_t, BLOCK, fp8);
        launch_conv(d_t, d_u, lid(layer, 13), 1, d_h);
        if (post_host) {
            CK(cudaMemcpy(post_host + (size_t)layer * BLOCK * H, d_h, BLOCK * H * sizeof(float),
                          cudaMemcpyDeviceToHost));
        }
    }
    launch_add_rms(d_h, d_r, 2, d_t, BLOCK);
    copy_plain_k<<<(BLOCK * H + 255) / 256, 256>>>(d_t, d_h, BLOCK * H);
    return 0;
}

static int draft_block(int nctx, bool fp8, float *post_host) {
    publish_nctx(nctx);
    return draft_body(fp8, post_host);
}

static __global__ void bf_place(const __nv_bfloat16 *src, int src_cols, __nv_bfloat16 *dst, int dst_cols, int src0,
                                int width, int dst0, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int n = M * width;
    if (i >= n) return;
    int m = i / width;
    int c = i - m * width;
    dst[(size_t)m * (size_t)dst_cols + dst0 + c] = src[(size_t)m * (size_t)src_cols + src0 + c];
}

static int launch_head() {
    CK(cudaMemsetAsync(d_u, 0, BLOCK * H * sizeof(float), cudaStreamPerThread));
    copy_plain_k<<<((BLOCK - 1) * H + 255) / 256, 256>>>(d_h + H, d_u, (BLOCK - 1) * H);
    int rc;
    if (g_span) {
        int n_segs = df_span_segs();
        int span0_cols = n_segs * 12288;
        rc = a4_qmm_bf(d_u, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), 8, g_mat[6].cols, g_mat[6].npad, 0, span0_cols);
        if (rc) { std::fprintf(stderr, "a4 head span0 %d\n", rc); return 1; }
        rc = a4_qmm_bf(d_u, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ytmp(), 8, g_mat[6].cols, g_mat[6].npad, 248000, 320);
        if (rc) { std::fprintf(stderr, "a4 head span1 %d\n", rc); return 1; }
        topk_bf_span_part_k<<<dim3(BLOCK - 1, n_segs + 1), 128, 0, cudaStreamPerThread>>>(
            (const __nv_bfloat16 *)a4_ybf(), (const __nv_bfloat16 *)a4_ytmp(), d_topk_p_ids, d_topk_p_vals, n_segs);
        topk_merge_parts_k<<<BLOCK - 1, 128, 0, cudaStreamPerThread>>>(d_topk_p_ids, d_topk_p_vals, d_ids, d_vals, n_segs + 1);
    } else {
        rc = a4_qmm_bf(d_u, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), 8, g_mat[6].cols, g_mat[6].npad, 0, V);
        if (rc) { std::fprintf(stderr, "a4 head full %d\n", rc); return 1; }
        launch_topk_bf((const __nv_bfloat16 *)a4_ybf(), BLOCK - 1, V, d_ids, d_vals);
    }
    return 0;
}


static int draft_tail() {
    if (launch_head()) return 1;
    if (gemv(d_u, 3, d_hp, BLOCK - 1, false)) return 1;
    walk_k_dev<<<1, 32, 0, cudaStreamPerThread>>>(d_hp, d_ids, d_vals, g_mat[4].bf, g_mat[5].bf, d_anchor_id, d_tok);
    return (int)cudaGetLastError();
}

extern "C" void dfa4_graph_reset(void) {
    if (g_draft_gexec) {
        cudaGraphExecDestroy(g_draft_gexec);
        g_draft_gexec = nullptr;
    }
    g_draft_gstate = 0;
    for (int b = 0; b <= MAX_DF_B; ++b) {
        if (g_draft_b_gexec[b]) {
            cudaGraphExecDestroy(g_draft_b_gexec[b]);
            g_draft_b_gexec[b] = nullptr;
        }
        g_draft_b_gstate[b] = 0;
    }
    for (int k = 0; k < 16; ++k) {
        if (g_ext_gexec[k]) {
            cudaGraphExecDestroy(g_ext_gexec[k]);
            g_ext_gexec[k] = nullptr;
        }
        g_ext_gstate[k] = 0;
    }
}

static __global__ void fill_block_batch_k(float *h, const float *anchor, const float *mask) {
    int i = (int)threadIdx.x + (int)blockIdx.x * (int)blockDim.x;
    if (i >= H) return;
    int b = (int)blockIdx.y;
    float *hb = h + (size_t)b * BLOCK * H;
    hb[i] = anchor[(size_t)b * H + i];
    for (int t = 1; t < BLOCK; ++t) hb[(size_t)t * H + i] = mask[i];
}

static __global__ void rope_batch_k(float *x, int heads, const int *b_nctx) {
    int row = (int)blockIdx.x;
    int b = row / BLOCK;
    int t = row - b * BLOCK;
    int pos0 = b_nctx[b];
    int head = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (i >= 64) return;
    float *v = x + ((size_t)row * heads + head) * HD;
    double ang = (double)(pos0 + t) * pow(1e7, -(double)i / 64.0);
    float c = (float)cos(ang), s = (float)sin(ang);
    float x1 = v[i], x2 = v[64 + i];
    v[i] = x1 * c - x2 * s;
    v[64 + i] = x2 * c + x1 * s;
}

static __global__ void store_kv_batch_k(float *const *all_c, const size_t *all_stride, const int *b_slots,
                                        const int *b_nctx, int layer, const float *src) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int block_elems = BLOCK * KVH * HD;
    if (i >= block_elems) return;
    int b = (int)blockIdx.y;
    int sid = b_slots[b];
    float *cache = all_c[sid] + (size_t)layer * all_stride[sid];
    const int row_elems = KVH * HD;
    int t = i / row_elems;
    int d = i - t * row_elems;
    cache[(size_t)((b_nctx[b] + t) & DRAFT_RING_MASK) * row_elems + d] = src[(size_t)b * block_elems + i];
}

static __global__ void attn_batch_k(const float *q, float *const *all_ck, float *const *all_cv,
                                    const size_t *all_stride, const int *b_slots, const int *b_nctx,
                                    int layer, float *o) {
    int b = (int)blockIdx.z;
    int sid = b_slots[b];
    int nctx = b_nctx[b];
    const float *k = all_ck[sid] + (size_t)layer * all_stride[sid];
    const float *v = all_cv[sid] + (size_t)layer * all_stride[sid];
    int t = (int)blockIdx.x;
    int h = (int)blockIdx.y;
    int d = (int)threadIdx.x;
    int kvh = h >> 3;
    int qpos = nctx + t;
    int row = b * BLOCK + t;
    const float *qq = q + ((size_t)row * HEADS + h) * HD;
    float scale = rsqrtf((float)HD);
    int S = nctx + BLOCK;
    int s0 = qpos >= 2047 ? qpos - 2047 : 0;
    float qv = qq[d];
    float acc = 0.f;
    float maxs = -1e30f;
    float sum = 0.f;
    __shared__ float red[4];
    for (int s = s0; s <= qpos && s < S; ++s) {
        size_t rs = (size_t)(s & DRAFT_RING_MASK);
        const float *kk = k + (rs * KVH + kvh) * HD;
        float part = qv * kk[d];
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
        if ((d & 31) == 0) red[d >> 5] = part;
        __syncthreads();
        float dot = red[0] + red[1] + red[2] + red[3];
        float sc = dot * scale;
        float m2 = fmaxf(maxs, sc);
        float alpha = __expf(maxs - m2);
        float prob = __expf(sc - m2);
        sum = sum * alpha + prob;
        const float *vv = v + (rs * KVH + kvh) * HD;
        acc = acc * alpha + prob * vv[d];
        maxs = m2;
        __syncthreads();
    }
    float *oo = o + ((size_t)row * HEADS + h) * HD;
    oo[d] = sum > 0.f ? acc / sum : 0.f;
}

static __global__ void pack_non_anchor_k(const float *h, float *u) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= (BLOCK - 1) * H) return;
    int b = (int)blockIdx.y;
    int t = i / H;
    int d = i - t * H;
    u[((size_t)b * (BLOCK - 1) + t) * H + d] = h[((size_t)b * BLOCK + 1 + t) * H + d];
}

static __global__ void pack_non_anchor_kd_k(const float *h, float *u, int kd) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= kd * H) return;
    int b = (int)blockIdx.y;
    int t = i / H;
    int d = i - t * H;
    u[((size_t)b * kd + t) * H + d] = h[((size_t)b * BLOCK + 1 + t) * H + d];
}

static __global__ void walk_k_batch_dev_kd(const float *hp, const int *ids, const float *vals,
                                           const __nv_bfloat16 *pred, const __nv_bfloat16 *succ,
                                           const int *anchor_ids, int *tokens, int kd) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float *hp_b = hp + (size_t)b * kd * 256;
    const int *ids_b = ids + (size_t)b * kd * TOPK;
    const float *vals_b = vals + (size_t)b * kd * TOPK;
    int *tok_b = tokens + b * (BLOCK - 1);
    __shared__ float sa[256];
    __shared__ float w_best[8];
    __shared__ int w_bi[8];
    __shared__ int s_prev;
    if (tid == 0) s_prev = -1;
    __syncthreads();
    int anchor = anchor_ids[b];
    for (int step = 0; step < kd; ++step) {
        int pred_id = (step == 0) ? anchor : ids_b[(step - 1) * TOPK + s_prev];
        sa[tid] = __bfloat162float(pred[(size_t)pred_id * 256 + tid]) * hp_b[(size_t)step * 256 + tid];
        __syncthreads();
        float best = -1e30f;
        int bi = TOPK;
        const float4 a0 = reinterpret_cast<const float4*>(sa)[lane * 2 + 0];
        const float4 a1 = reinterpret_cast<const float4*>(sa)[lane * 2 + 1];
        for (int c = warp; c < TOPK; c += 8) {
            int sid = ids_b[step * TOPK + c];
            uint4 u = reinterpret_cast<const uint4*>(succ + (size_t)sid * 256)[lane];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            float pdot = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y,
                         fmaf(a0.z, f1.x, fmaf(a0.w, f1.y,
                         fmaf(a1.x, f2.x, fmaf(a1.y, f2.y,
                         fmaf(a1.z, f3.x, a1.w * f3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) pdot += __shfl_xor_sync(0xffffffffu, pdot, off);
            float s = vals_b[step * TOPK + c] + pdot;
            if (s > best || (s == best && c < bi)) {
                best = s;
                bi = c;
            }
        }
        if (lane == 0) {
            w_best[warp] = best;
            w_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gb = -1e30f;
            int gbi = 0;
            for (int w = 0; w < 8; ++w) {
                if (w_best[w] > gb || (w_best[w] == gb && w_bi[w] < gbi)) {
                    gb = w_best[w];
                    gbi = w_bi[w];
                }
            }
            s_prev = gbi;
            tok_b[step] = ids_b[step * TOPK + gbi];
        }
        __syncthreads();
    }
}

static __global__ void walk_k_batch_dev(const float *hp, const int *ids, const float *vals,
                                        const __nv_bfloat16 *pred, const __nv_bfloat16 *succ,
                                        const int *anchor_ids, int *tokens) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float *hp_b = hp + (size_t)b * (BLOCK - 1) * 256;
    const int *ids_b = ids + (size_t)b * (BLOCK - 1) * TOPK;
    const float *vals_b = vals + (size_t)b * (BLOCK - 1) * TOPK;
    int *tok_b = tokens + b * (BLOCK - 1);
    __shared__ float sa[256];
    __shared__ float w_best[8];
    __shared__ int w_bi[8];
    __shared__ int s_prev;
    if (tid == 0) s_prev = -1;
    __syncthreads();
    int anchor = anchor_ids[b];
    for (int step = 0; step < BLOCK - 1; ++step) {
        int pred_id = (step == 0) ? anchor : ids_b[(step - 1) * TOPK + s_prev];
        sa[tid] = __bfloat162float(pred[(size_t)pred_id * 256 + tid]) * hp_b[(size_t)step * 256 + tid];
        __syncthreads();
        float best = -1e30f;
        int bi = TOPK;
        const float4 a0 = reinterpret_cast<const float4*>(sa)[lane * 2 + 0];
        const float4 a1 = reinterpret_cast<const float4*>(sa)[lane * 2 + 1];
        for (int c = warp; c < TOPK; c += 8) {
            int sid = ids_b[step * TOPK + c];
            uint4 u = reinterpret_cast<const uint4*>(succ + (size_t)sid * 256)[lane];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
            float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
            float pdot = fmaf(a0.x, f0.x, fmaf(a0.y, f0.y,
                         fmaf(a0.z, f1.x, fmaf(a0.w, f1.y,
                         fmaf(a1.x, f2.x, fmaf(a1.y, f2.y,
                         fmaf(a1.z, f3.x, a1.w * f3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) pdot += __shfl_xor_sync(0xffffffffu, pdot, off);
            float s = vals_b[step * TOPK + c] + pdot;
            if (s > best || (s == best && c < bi)) {
                best = s;
                bi = c;
            }
        }
        if (lane == 0) {
            w_best[warp] = best;
            w_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gb = -1e30f;
            int gbi = 0;
            for (int w = 0; w < 8; ++w) {
                if (w_best[w] > gb || (w_best[w] == gb && w_bi[w] < gbi)) {
                    gb = w_best[w];
                    gbi = w_bi[w];
                }
            }
            s_prev = gbi;
            tok_b[step] = ids_b[step * TOPK + gbi];
        }
        __syncthreads();
    }
}

static int launch_conv_m(const float *x, const float *raw, int base_id, int side, float *y, int M) {
    const __nv_bfloat16 *base = g_mat[base_id].bf + side * 2 * H;
    conv_k<<<dim3(M, 8), 256, 0, cudaStreamPerThread>>>(x, raw, base, y, side);
    return 0;
}

static int draft_body_batch(int B) {
    int M = B * BLOCK;
    fill_block_batch_k<<<dim3((H + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(d_h, d_anchor, d_mask);
    for (int layer = 0; layer < 5; ++layer) {
        float *h = d_h;
        if (layer == 0) {
            copy_plain_k<<<(M * H + 255) / 256, 256, 0, cudaStreamPerThread>>>(d_h, d_r, M * H);
            rms_k<<<M, 32, 0, cudaStreamPerThread>>>(h, g_mat[lid(layer, 0)].bf, d_t, H);
        } else {
            add_rms_k<<<M, 256, 0, cudaStreamPerThread>>>(h, d_r, g_mat[lid(layer, 0)].bf, d_t, H);
        }
        h = d_t;
        if (gemv(h, lid(layer, 12), d_u, M, false)) return 1;
        launch_conv_m(h, d_u, lid(layer, 11), 0, d_h, M);
        h = d_h;
        float *q = d_logits;
        float *k = d_logits + (size_t)M * H;
        float *v = k + (size_t)M * KVH * HD;
        if (g_mat[96 + layer].bf) {
            float *qkv_tmp = d_logits + (size_t)M * 2560;
            if (gemv(h, 96 + layer, qkv_tmp, M, false)) return 1;
            split_df_qkv_k<<<dim3((2560 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(qkv_tmp, q, k, v, M);
        } else {
            if (gemv(h, lid(layer, 2), q, M, false)) return 1;
            if (gemv(h, lid(layer, 3), k, M, false)) return 1;
            if (gemv(h, lid(layer, 4), v, M, false)) return 1;
        }
        rms_k<<<M * HEADS, 32, 0, cudaStreamPerThread>>>(q, g_mat[lid(layer, 6)].bf, q, HD);
        rms_k<<<M * KVH, 32, 0, cudaStreamPerThread>>>(k, g_mat[lid(layer, 7)].bf, k, HD);
        rope_batch_k<<<dim3(M, HEADS), 64, 0, cudaStreamPerThread>>>(q, HEADS, d_b_nctx);
        rope_batch_k<<<dim3(M, KVH), 64, 0, cudaStreamPerThread>>>(k, KVH, d_b_nctx);
        store_kv_batch_k<<<dim3((BLOCK * KVH * HD + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(
            d_all_ck, d_all_stride, d_b_slots, d_b_nctx, layer, k);
        store_kv_batch_k<<<dim3((BLOCK * KVH * HD + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(
            d_all_cv, d_all_stride, d_b_slots, d_b_nctx, layer, v);
        attn_split_k<true><<<dim3(4 * ATTN_SPLITS, KVH, B), 256, 0, cudaStreamPerThread>>>(
            q, nullptr, nullptr, d_all_ck, d_all_cv, d_all_stride, d_b_slots, d_b_nctx, layer, d_attn_po, d_attn_pm, d_attn_pl);
        attn_merge_split_k<<<dim3(BLOCK, HEADS, B), 32, 0, cudaStreamPerThread>>>(d_attn_po, d_attn_pm, d_attn_pl, d_t);
        if (gemv(d_t, lid(layer, 5), d_h, M, false)) return 1;
        launch_conv_m(d_h, d_u, lid(layer, 11), 1, d_t, M);
        add_rms_k<<<M, 256, 0, cudaStreamPerThread>>>(d_t, d_r, g_mat[lid(layer, 1)].bf, d_h, H);
        if (gemv(d_h, lid(layer, 14), d_u, M, false)) return 1;
        launch_conv_m(d_h, d_u, lid(layer, 13), 0, d_t, M);
        if (g_mat[101 + layer].bf) {
            if (gemv(d_t, 101 + layer, d_logits, M, false)) return 1;
            silu_mul_fused_df_k<<<((size_t)M * 6144 + 255) / 256, 256, 0, cudaStreamPerThread>>>(d_logits, d_h, M);
        } else {
            float *gate = d_logits;
            float *up = d_logits + (size_t)M * 6144;
            if (gemv(d_t, lid(layer, 8), gate, M, false)) return 1;
            if (gemv(d_t, lid(layer, 9), up, M, false)) return 1;
            silu_mul_k<<<((size_t)M * 6144 + 255) / 256, 256, 0, cudaStreamPerThread>>>(gate, up, d_h, M * 6144);
        }
        if (gemv(d_h, lid(layer, 10), d_t, M, false)) return 1;
        launch_conv_m(d_t, d_u, lid(layer, 13), 1, d_h, M);
    }
    add_rms_k<<<M, 256, 0, cudaStreamPerThread>>>(d_h, d_r, g_mat[2].bf, d_t, H);
    copy_plain_k<<<(M * H + 255) / 256, 256, 0, cudaStreamPerThread>>>(d_t, d_h, M * H);
    return 0;
}

static int draft_tail_batch(int B) {
    int M_act = B * (BLOCK - 1);
    int M_head = (B == 1) ? BLOCK : M_act;
    pack_non_anchor_k<<<dim3(((BLOCK - 1) * H + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(d_h, d_u);
    if (B == 1) {
        CK(cudaMemsetAsync(d_u + (BLOCK - 1) * H, 0, H * sizeof(float), cudaStreamPerThread));
    }
    for (int off = 0; off < M_head; off += 64) {
        int sub_head = (M_head - off > 64) ? 64 : (M_head - off);
        int sub_act = (M_act - off > 64) ? 64 : (M_act - off);
        const float *up = d_u + (size_t)off * g_mat[6].cols;
        int *ip = d_ids + (size_t)off * TOPK;
        float *vp = d_vals + (size_t)off * TOPK;
        int rc;
        if (g_span) {
            int n_segs = df_span_segs();
            int span0_cols = n_segs * 12288;
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), sub_head, g_mat[6].cols, g_mat[6].npad, 0, span0_cols);
            if (rc) { std::fprintf(stderr, "a4 head span0 B=%d %d\n", B, rc); return 1; }
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ytmp(), sub_head, g_mat[6].cols, g_mat[6].npad, 248000, 320);
            if (rc) { std::fprintf(stderr, "a4 head span1 B=%d %d\n", B, rc); return 1; }
            topk_bf_span_part_k<<<dim3(sub_act, n_segs + 1), 128, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16 *)a4_ybf(), (const __nv_bfloat16 *)a4_ytmp(), d_topk_p_ids, d_topk_p_vals, n_segs);
            topk_merge_parts_k<<<sub_act, 128, 0, cudaStreamPerThread>>>(d_topk_p_ids, d_topk_p_vals, ip, vp, n_segs + 1);
        } else {
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), sub_head, g_mat[6].cols, g_mat[6].npad, 0, V);
            if (rc) { std::fprintf(stderr, "a4 head full B=%d %d\n", B, rc); return 1; }
            launch_topk_bf((const __nv_bfloat16 *)a4_ybf(), sub_act, V, ip, vp);
        }
    }
    if (gemv(d_u, 3, d_hp, M_act, false)) return 1;
    walk_k_batch_dev<<<B, 256, 0, cudaStreamPerThread>>>(d_hp, d_ids, d_vals, g_mat[4].bf, g_mat[5].bf, d_b_anchor_id, d_tok);
    return (int)cudaGetLastError();
}

static int draft_batch_gpu(int B) {
    if (a4_graph_on) {
        if (g_draft_b_gstate[B] == 0) {
            g_draft_b_gstate[B] = 1;
            if (draft_body_batch(B)) return 1;
            if (draft_tail_batch(B)) return 1;
            return 0;
        }
        if (g_draft_b_gstate[B] == 1 || g_draft_b_gstate[B] == 4) {
            const int retry_sk1 = (g_draft_b_gstate[B] == 4);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK draft_batch B %d begin %s\n", B, cudaGetErrorString(be));
                cudaGetLastError();
                g_draft_b_gstate[B] = 3;
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                int rc = draft_body_batch(B);
                if (!rc) rc = draft_tail_batch(B);
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (rc || ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        g_draft_b_gstate[B] = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK draft_batch B %d end %s\n", B, cudaGetErrorString(ee));
                        g_draft_b_gstate[B] = 3;
                    }
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&g_draft_b_gexec[B], g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            g_draft_b_gstate[B] = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK draft_batch B %d inst %s\n", B, cudaGetErrorString(ie));
                            g_draft_b_gstate[B] = 3;
                        }
                    } else {
                        g_draft_b_gstate[B] = 2;
                        fprintf(stderr, "GRAPH_CAPTURE draft_batch B %d\n", B);
                        CK(cudaGraphLaunch(g_draft_b_gexec[B], cudaStreamPerThread));
                        return 0;
                    }
                }
            }
        } else if (g_draft_b_gstate[B] == 2) {
            CK(cudaGraphLaunch(g_draft_b_gexec[B], cudaStreamPerThread));
            return 0;
        }
    }
    if (draft_body_batch(B)) return 1;
    return draft_tail_batch(B);
}

extern "C" void dfa4_set_graph(int on) { a4_graph_on = on ? 1 : 0; }

static int draft_gpu(int nctx) {
    (void)nctx;
    if (a4_graph_on) {
        if (g_draft_gstate == 0) {
            g_draft_gstate = 1;
            if (draft_body(false, nullptr)) return 1;
            if (draft_tail()) return 1;
            return 0;
        }
        if (g_draft_gstate == 1 || g_draft_gstate == 4) {
            const int retry_sk1 = (g_draft_gstate == 4);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK draft begin %s\n", cudaGetErrorString(be));
                cudaGetLastError();
                g_draft_gstate = 3;
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                int rc = draft_body(false, nullptr);
                if (!rc) rc = draft_tail();
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (rc || ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        g_draft_gstate = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK draft end %s\n", cudaGetErrorString(ee));
                        g_draft_gstate = 3;
                    }
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&g_draft_gexec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            g_draft_gstate = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK draft inst %s\n", cudaGetErrorString(ie));
                            g_draft_gstate = 3;
                        }
                    } else {
                        g_draft_gstate = 2;
                        fprintf(stderr, "GRAPH_CAPTURE draft\n");
                        CK(cudaGraphLaunch(g_draft_gexec, cudaStreamPerThread));
                        return 0;
                    }
                }
            }
        } else if (g_draft_gstate == 2) {
            CK(cudaGraphLaunch(g_draft_gexec, cudaStreamPerThread));
            return 0;
        }
    }
    if (draft_body(false, nullptr)) return 1;
    return draft_tail();
}

static int selector(bool fp8_proj, int anchor, int *tok_host, double *ms) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    gemv(d_u, 3, d_hp, BLOCK - 1, fp8_proj);
    walk_k<<<1, 32>>>(d_hp, d_ids, d_vals, g_mat[4].bf, g_mat[5].bf, anchor, d_tok);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms_f = 0.f;
    cudaEventElapsedTime(&ms_f, a, b);
    *ms = (double)ms_f;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    CK(cudaMemcpy(tok_host, d_tok, (BLOCK - 1) * sizeof(int), cudaMemcpyDeviceToHost));
    return 0;
}

static int head_and_sel(bool mma, bool fp8_proj, int anchor, int *top_ids, float *top_vals, int *tokens, double *head_ms,
                        double *sel_ms) {
    cudaMemset(d_u, 0, BLOCK * H * sizeof(float));
    cudaMemcpy(d_u, d_h + H, (BLOCK - 1) * H * sizeof(float), cudaMemcpyDeviceToDevice);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    if (mma) {
        int sh = 8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512;
        dim3 block(32, 4);
        gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, 8);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        for (int i = 0; i < 5; ++i)
            gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, 8);
    } else {
        gemv(d_u, 6, d_logits, BLOCK - 1, false);
        CK(cudaDeviceSynchronize());
        cudaEventRecord(a);
        for (int i = 0; i < 5; ++i) gemv(d_u, 6, d_logits, BLOCK - 1, false);
    }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    *head_ms = (double)ms / 5.0;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    topk_k<<<BLOCK - 1, 128>>>(d_logits, BLOCK - 1, V, d_ids, d_vals);
    CK(cudaMemcpy(top_ids, d_ids, (BLOCK - 1) * TOPK * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(top_vals, d_vals, (BLOCK - 1) * TOPK * sizeof(float), cudaMemcpyDeviceToHost));
    return selector(fp8_proj, anchor, tokens, sel_ms);
}

static double time_ms(void (*fn)(bool, int), bool fp8, int nctx, int iters) {
    for (int i = 0; i < 2; ++i) fn(fp8, nctx);
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) fn(fp8, nctx);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double)ms / (double)iters;
}

static void inject_wrap(bool fp8, int nctx) { inject(nctx, fp8); }
static void block_wrap(bool fp8, int nctx) { draft_block(nctx, fp8, nullptr); }

static double time_mixed(int valid, int iters) {
    int sh = 8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512;
    dim3 block(32, 4);
    for (int i = 0; i < 5; ++i)
        gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, valid);
    cudaDeviceSynchronize();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i)
        gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, valid);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double)ms / (double)iters;
}

static int bench_mixed_head() {
    const int rs[8] = {0, 123, 1000, 4096, 20000, 100000, 200000, 248319};
    double m7 = time_mixed(7, 20);
    float got[8], ref[8];
    for (int i = 0; i < 8; ++i)
        cudaMemcpy(got + i, d_logits + rs[i], sizeof(float), cudaMemcpyDeviceToHost);
    gemv_fp8<<<(V + 3) / 4, dim3(32, 4)>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, 7, V, H);
    cudaDeviceSynchronize();
    for (int i = 0; i < 8; ++i)
        cudaMemcpy(ref + i, d_logits + rs[i], sizeof(float), cudaMemcpyDeviceToHost);
    double m8 = time_mixed(8, 20);
    const double bytes = 248320.0 * 2048.0;
    std::fprintf(stderr, "mixed_m7_ms %.6f gbs %.2f\n", m7, bytes / (m7 * 1e-3) / 1e9);
    std::fprintf(stderr, "mixed_m8_ms %.6f gbs %.2f\n", m8, bytes / (m8 * 1e-3) / 1e9);
    float max_abs = 0.f, max_rel = 0.f;
    for (int i = 0; i < 8; ++i) {
        float ad = fabsf(got[i] - ref[i]);
        float rel = ad / fmaxf(1.f, fabsf(ref[i]));
        if (ad > max_abs) max_abs = ad;
        if (rel > max_rel) max_rel = rel;
        std::fprintf(stderr, "mixed_row %d ref %.6f got %.6f\n", rs[i], ref[i], got[i]);
    }
    std::fprintf(stderr, "mixed_vs_fp8gemv max_abs %.6f max_rel %.6f\n", max_abs, max_rel);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "bench_mixed %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

extern "C" int dfa4_run(const float *ctx, int nctx, int anchor, const float *emb_a, const float *emb_m, float *post_bf,
                      float *final_bf, float *post_fp, float *final_fp, int *top_bf, float *val_bf, int *tok_bf,
                      int *top_fp, float *val_fp, int *tok_fp, int *top_mma, float *val_mma, int *tok_mma, DfTimes *tm) {
    if (nctx < 1 || nctx > MAXP) return 2;
    if (scratch()) return 1;
    CK(cudaMemcpy(d_ctx, ctx, (size_t)nctx * 5 * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));

    inject(nctx, false);
    CK(cudaDeviceSynchronize());
    tm->inject_bf = time_ms(inject_wrap, false, nctx, 5);
    draft_block(nctx, false, post_bf);
    CK(cudaDeviceSynchronize());
    tm->draft_bf = time_ms(block_wrap, false, nctx, 5);
    CK(cudaMemcpy(final_bf, d_h, BLOCK * H * sizeof(float), cudaMemcpyDeviceToHost));
    if (head_and_sel(false, false, anchor, top_bf, val_bf, tok_bf, &tm->head_bf, &tm->sel_bf)) return 1;
    double sel_mma = 0, head_mma = 0;
    if (head_and_sel(true, false, anchor, top_mma, val_mma, tok_mma, &head_mma, &sel_mma)) return 1;
    tm->head_mma = head_mma;
    tm->sel_bf = sel_mma;
    if (bench_mixed_head()) return 1;

    inject(nctx, true);
    CK(cudaDeviceSynchronize());
    tm->inject_fp8 = time_ms(inject_wrap, true, nctx, 5);
    draft_block(nctx, true, post_fp);
    CK(cudaDeviceSynchronize());
    tm->draft_fp8 = time_ms(block_wrap, true, nctx, 5);
    CK(cudaMemcpy(final_fp, d_h, BLOCK * H * sizeof(float), cudaMemcpyDeviceToHost));
    if (head_and_sel(true, true, anchor, top_fp, val_fp, tok_fp, &head_mma, &tm->sel_fp8)) return 1;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "df_run %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

extern "C" int dfa4_infer(const float *ctx, int nctx, int anchor, const float *emb_a, const float *emb_m, int *tok_out) {
    if (nctx < 1 || nctx > MAXP) return 2;
    if (scratch()) return 1;
    CK(cudaMemcpy(d_ctx, ctx, (size_t)nctx * 5 * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));
    if (inject(nctx, false)) return 1;
    if (draft_block(nctx, false, nullptr)) return 1;
    launch_head();
    CK(cudaDeviceSynchronize());
    double ms = 0;
    return selector(false, anchor, tok_out, &ms);
}

extern "C" float *dfa4_ctx_dev(void) {
    if (scratch()) return nullptr;
    return d_ctx;
}

extern "C" int dfa4_init_slots(int max_batch, int slot_max_seq) {
    if (scratch()) return 1;
    if (max_batch < 1) max_batch = 1;
    if (max_batch > MAX_DF_SLOTS) max_batch = MAX_DF_SLOTS;
    if (slot_max_seq < 1024) slot_max_seq = 1024;
    if (slot_max_seq > DRAFT_MAX) slot_max_seq = DRAFT_MAX;
    slot_max_seq = (slot_max_seq + 3) & ~3;
    for (int s = 1; s < max_batch; ++s) {
        if (!g_slot_ck[s]) {
            size_t elems = 5ull * (size_t)DRAFT_RING * KVH * HD;
            CK(cudaMalloc(&g_slot_ck[s], elems * sizeof(float)));
            CK(cudaMalloc(&g_slot_cv[s], elems * sizeof(float)));
            g_slot_stride[s] = (size_t)DRAFT_RING * KVH * HD;
            g_slot_max_seq[s] = slot_max_seq;
        }
    }
    if (sync_df_slot_table()) return 1;
    fprintf(stderr, "DFA4_SLOTS_INIT max_batch %d slot_max_seq %d\n", max_batch, slot_max_seq);
    return 0;
}

extern "C" int dfa4_set_slot(int slot) {
    if (scratch()) return 1;
    if (slot < 0 || slot >= MAX_DF_SLOTS || !g_slot_ck[slot]) return 2;
    g_cur_slot = slot;
    return 0;
}

extern "C" int dfa4_extend_batch_dev(int total_n, const int *row_slots, const int *row_pos);

extern "C" int dfa4_extend_dev(int n, int pos0) {
    if (scratch()) return 1;
    if (n < 0 || n > MAXP || pos0 < 0 || pos0 + n > g_slot_max_seq[g_cur_slot]) return 2;
    if (n == 0) return 0;
    if (n <= MAX_DF_M && d_all_ck && g_slot_ck[g_cur_slot]) {
        int hs[MAX_DF_M], hp[MAX_DF_M];
        for (int i = 0; i < n; ++i) {
            hs[i] = g_cur_slot;
            hp[i] = pos0 + i;
        }
        return dfa4_extend_batch_dev(n, hs, hp);
    }
    for (int off = 0; off < n; off += 8) {
        int m = n - off;
        if (m > 8) m = 8;
        int rc = inject_at(d_ctx + (size_t)off * 5 * H, m, pos0 + off, false);
        if (rc) return rc;
    }
    return 0;
}

extern "C" int dfa4_extend(const float *ctx, int n, int pos0) {
    if (n < 0 || pos0 < 0 || pos0 + n > DRAFT_MAX) return 2;
    if (n == 0) return 0;
    if (scratch()) return 1;
    for (int off = 0; off < n; off += 8) {
        int m = n - off;
        if (m > 8) m = 8;
        CK(cudaMemcpy(d_ctx, ctx + (size_t)off * 5 * H, (size_t)m * 5 * H * sizeof(float), cudaMemcpyHostToDevice));
        int rc = inject_at(d_ctx, m, pos0 + off, false);
        if (rc) return rc;
    }
    return 0;
}

extern "C" int dfa4_draft(int pos0, int anchor, const float *emb_a, const float *emb_m, int *tok_out) {
    if (pos0 < 0 || pos0 + BLOCK > DRAFT_MAX + BLOCK) return 2;
    if (scratch()) return 1;
    g_cur_slot = 0;
    CK(cudaMemcpyAsync(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (!g_mask_uploaded) {
        CK(cudaMemcpyAsync(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
        g_mask_uploaded = true;
    }
    CK(cudaMemcpyAsync(d_anchor_id, &anchor, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CK(cudaMemcpyAsync(d_nctx, &pos0, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (draft_gpu(pos0)) return 1;
    CK(cudaMemcpyAsync(tok_out, d_tok, (BLOCK - 1) * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" float *dfa4_anchor_dev(void) {
    if (scratch()) return nullptr;
    return d_anchor;
}

extern "C" const int *dfa4_tok_dev(void) {
    if (scratch()) return nullptr;
    return d_tok;
}

static __global__ void rope_ext_batch_k(float *x, int heads, const int *ext_slots, const int *ext_pos) {
    int row = (int)blockIdx.x;
    int head = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (i >= 64 || ext_slots[row] < 0) return;
    int pos = ext_pos[row];
    float *v = x + ((size_t)row * heads + head) * HD;
    double ang = (double)pos * pow(1e7, -(double)i / 64.0);
    float c = (float)cos(ang), s = (float)sin(ang);
    float x1 = v[i], x2 = v[64 + i];
    v[i] = x1 * c - x2 * s;
    v[64 + i] = x2 * c + x1 * s;
}

static __global__ void split_df_kv_ext_ring_k(
    const float *__restrict__ kv, float *__restrict__ k_out,
    float *const *__restrict__ all_cv, const size_t *__restrict__ all_stride,
    const int *__restrict__ ext_slots, const int *__restrict__ ext_pos,
    int layer, int M_pad)
{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int row = (int)blockIdx.y;
    if (row >= M_pad || i >= 512) return;
    float val = kv[(size_t)row * 512 + i];
    if (i < 256) {
        k_out[(size_t)row * 256 + i] = val;
    } else {
        int sid = ext_slots[row];
        if (sid < 0) return;
        float *vc = all_cv[sid] + (size_t)layer * all_stride[sid];
        vc[(size_t)(ext_pos[row] & DRAFT_RING_MASK) * 256 + (i - 256)] = val;
    }
}

static __global__ void store_kv_ext_ring_k(
    float *const *__restrict__ all_c, const size_t *__restrict__ all_stride,
    const int *__restrict__ ext_slots, const int *__restrict__ ext_pos,
    int layer, const float *__restrict__ src, int M_pad)
{
    int row = (int)blockIdx.y;
    int i = (int)threadIdx.x;
    if (row >= M_pad || i >= 256) return;
    int sid = ext_slots[row];
    if (sid < 0) return;
    float *cache = all_c[sid] + (size_t)layer * all_stride[sid];
    cache[(size_t)(ext_pos[row] & DRAFT_RING_MASK) * 256 + i] = src[(size_t)row * 256 + i];
}

static int extend_batch_body(int M_pad) {
    if (gemv(d_ctx, 0, d_t, M_pad, false)) return 1;
    rms_k<<<M_pad, 32, 0, cudaStreamPerThread>>>(d_t, g_mat[1].bf, d_h, H);
    for (int layer = 0; layer < 5; ++layer) {
        bool fused_kv = (g_mat[106 + layer].bf != nullptr);
        if (fused_kv) {
            if (gemv(d_h, 106 + layer, d_logits, M_pad, false)) return 1;
            split_df_kv_ext_ring_k<<<dim3((512 + 255) / 256, M_pad), 256, 0, cudaStreamPerThread>>>(
                d_logits, d_t, d_all_cv, d_all_stride, d_ext_slots, d_ext_pos, layer, M_pad);
        } else {
            if (gemv(d_h, lid(layer, 3), d_t, M_pad, false)) return 1;
        }
        rms_k<<<M_pad * KVH, 32, 0, cudaStreamPerThread>>>(d_t, g_mat[lid(layer, 7)].bf, d_u, HD);
        rope_ext_batch_k<<<dim3(M_pad, KVH), 64, 0, cudaStreamPerThread>>>(d_u, KVH, d_ext_slots, d_ext_pos);
        store_kv_ext_ring_k<<<dim3(1, M_pad), 256, 0, cudaStreamPerThread>>>(
            d_all_ck, d_all_stride, d_ext_slots, d_ext_pos, layer, d_u, M_pad);
        if (!fused_kv) {
            if (gemv(d_h, lid(layer, 4), d_logits, M_pad, false)) return 1;
            store_kv_ext_ring_k<<<dim3(1, M_pad), 256, 0, cudaStreamPerThread>>>(
                d_all_cv, d_all_stride, d_ext_slots, d_ext_pos, layer, d_logits, M_pad);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int dfa4_extend_batch_dev(int total_n, const int *row_slots, const int *row_pos) {
    if (total_n <= 0) return 0;
    if (total_n > MAX_DF_M) return 2;
    if (scratch()) return 1;
    int bucket = (total_n - 1) / 16;
    int M_pad = (bucket + 1) * 16;
    int hs[MAX_DF_M], hp[MAX_DF_M];
    for (int i = 0; i < total_n; ++i) {
        int sid = row_slots[i];
        int pos = row_pos[i];
        if (sid < 0 || sid >= MAX_DF_SLOTS || !g_slot_ck[sid]) return 3;
        if (pos < 0 || pos >= g_slot_max_seq[sid]) return 4;
        hs[i] = sid;
        hp[i] = pos;
    }
    for (int i = total_n; i < M_pad; ++i) {
        hs[i] = -1;
        hp[i] = 0;
    }
    CK(cudaMemcpyAsync(d_ext_slots, hs, (size_t)M_pad * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CK(cudaMemcpyAsync(d_ext_pos, hp, (size_t)M_pad * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));

    if (a4_graph_on) {
        if (g_ext_gstate[bucket] == 0) {
            g_ext_gstate[bucket] = 1;
            return extend_batch_body(M_pad);
        }
        if (g_ext_gstate[bucket] == 1 || g_ext_gstate[bucket] == 4) {
            const int retry_sk1 = (g_ext_gstate[bucket] == 4);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK ext_batch M %d begin %s\n", M_pad, cudaGetErrorString(be));
                cudaGetLastError();
                g_ext_gstate[bucket] = 3;
            } else {
                const int prev_sk1 = a4_get_force_sk1();
                if (retry_sk1) a4_set_force_sk1(1);
                int rc = extend_batch_body(M_pad);
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (retry_sk1) a4_set_force_sk1(prev_sk1);
                if (rc || ee != cudaSuccess || !g) {
                    if (g) cudaGraphDestroy(g);
                    cudaGetLastError();
                    if (!retry_sk1) {
                        g_ext_gstate[bucket] = 4;
                    } else {
                        fprintf(stderr, "GRAPH_FALLBACK ext_batch M %d end %s\n", M_pad, cudaGetErrorString(ee));
                        g_ext_gstate[bucket] = 3;
                    }
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&g_ext_gexec[bucket], g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        cudaGetLastError();
                        if (!retry_sk1) {
                            g_ext_gstate[bucket] = 4;
                        } else {
                            fprintf(stderr, "GRAPH_FALLBACK ext_batch M %d inst %s\n", M_pad, cudaGetErrorString(ie));
                            g_ext_gstate[bucket] = 3;
                        }
                    } else {
                        g_ext_gstate[bucket] = 2;
                        fprintf(stderr, "GRAPH_CAPTURE ext_batch M %d\n", M_pad);
                        CK(cudaGraphLaunch(g_ext_gexec[bucket], cudaStreamPerThread));
                        return 0;
                    }
                }
            }
        } else if (g_ext_gstate[bucket] == 2) {
            CK(cudaGraphLaunch(g_ext_gexec[bucket], cudaStreamPerThread));
            return 0;
        }
    }
    return extend_batch_body(M_pad);
}

extern "C" int dfa4_draft_batch_prepare(int B, const int *slot_ids, const int *pos_arr,
                                        const int *anchor_ids, const float *emb_m) {
    if (B < 1 || B > MAX_DF_B) return 2;
    if (scratch()) return 1;
    for (int b = 0; b < B; ++b) {
        int sid = slot_ids[b];
        if (sid < 0 || sid >= MAX_DF_SLOTS || !g_slot_ck[sid]) return 3;
        if (pos_arr[b] < 0 || pos_arr[b] > g_slot_max_seq[sid]) return 4;
    }
    CK(cudaMemcpyAsync(d_b_slots, slot_ids, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CK(cudaMemcpyAsync(d_b_nctx, pos_arr, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    CK(cudaMemcpyAsync(d_b_anchor_id, anchor_ids, (size_t)B * sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (!g_mask_uploaded) {
        CK(cudaMemcpyAsync(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
        g_mask_uploaded = true;
    }
    return 0;
}

static int draft_tail_batch_kd(int B, int kd) {
    if (kd >= BLOCK - 1) return draft_tail_batch(B);
    if (kd < 1) kd = 1;
    int M_act = B * kd;
    int M_head = (M_act < 8) ? 8 : M_act;
    pack_non_anchor_kd_k<<<dim3((kd * H + 255) / 256, B), 256, 0, cudaStreamPerThread>>>(d_h, d_u, kd);
    if (M_head > M_act) {
        CK(cudaMemsetAsync(d_u + (size_t)M_act * H, 0, (size_t)(M_head - M_act) * H * sizeof(float), cudaStreamPerThread));
    }
    for (int off = 0; off < M_act; off += 64) {
        int sub_act = (M_act - off > 64) ? 64 : (M_act - off);
        int sub_head = (off == 0 && M_head > sub_act) ? M_head : sub_act;
        const float *up = d_u + (size_t)off * g_mat[6].cols;
        int *ip = d_ids + (size_t)off * TOPK;
        float *vp = d_vals + (size_t)off * TOPK;
        int rc;
        if (g_span) {
            int n_segs = df_span_segs();
            int span0_cols = n_segs * 12288;
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), sub_head, g_mat[6].cols, g_mat[6].npad, 0, span0_cols);
            if (rc) { std::fprintf(stderr, "a4 head span0 B=%d kd=%d %d\n", B, kd, rc); return 1; }
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ytmp(), sub_head, g_mat[6].cols, g_mat[6].npad, 248000, 320);
            if (rc) { std::fprintf(stderr, "a4 head span1 B=%d kd=%d %d\n", B, kd, rc); return 1; }
            topk_bf_span_part_k<<<dim3(sub_act, n_segs + 1), 128, 0, cudaStreamPerThread>>>(
                (const __nv_bfloat16 *)a4_ybf(), (const __nv_bfloat16 *)a4_ytmp(), d_topk_p_ids, d_topk_p_vals, n_segs);
            topk_merge_parts_k<<<sub_act, 128, 0, cudaStreamPerThread>>>(d_topk_p_ids, d_topk_p_vals, ip, vp, n_segs + 1);
        } else {
            rc = a4_qmm_bf(up, g_mat[6].a4, g_mat[6].a4s, g_mat[6].a4b, a4_ybf(), sub_head, g_mat[6].cols, g_mat[6].npad, 0, V);
            if (rc) { std::fprintf(stderr, "a4 head full B=%d kd=%d %d\n", B, kd, rc); return 1; }
            launch_topk_bf((const __nv_bfloat16 *)a4_ybf(), sub_act, V, ip, vp);
        }
    }
    if (gemv(d_u, 3, d_hp, M_act, false)) return 1;
    walk_k_batch_dev_kd<<<B, 256, 0, cudaStreamPerThread>>>(d_hp, d_ids, d_vals, g_mat[4].bf, g_mat[5].bf, d_b_anchor_id, d_tok, kd);
    return (int)cudaGetLastError();
}

extern "C" int dfa4_draft_batch_kernels_k(int B, int k_draft) {
    if (B < 1 || B > MAX_DF_B) return 2;
    if (draft_body_batch(B)) return 1;
    return draft_tail_batch_kd(B, k_draft);
}

extern "C" int dfa4_draft_batch_kernels(int B) {
    if (B < 1 || B > MAX_DF_B) return 2;
    if (draft_body_batch(B)) return 1;
    return draft_tail_batch(B);
}

extern "C" int dfa4_draft_batch_dev_async(int B, const int *slot_ids, const int *pos_arr,
                                          const int *anchor_ids, const float *emb_m) {
    int rc = dfa4_draft_batch_prepare(B, slot_ids, pos_arr, anchor_ids, emb_m);
    if (rc) return rc;
    if (draft_batch_gpu(B)) return 1;
    return 0;
}

extern "C" int dfa4_draft_batch(int B, const int *slot_ids, const int *pos_arr, const int *anchor_ids,
                                const float *emb_a_batch, const float *emb_m, int *tok_out_batch) {
    if (B < 1 || B > MAX_DF_B) return 2;
    if (scratch()) return 1;
    CK(cudaMemcpyAsync(d_anchor, emb_a_batch, (size_t)B * H * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (dfa4_draft_batch_dev_async(B, slot_ids, pos_arr, anchor_ids, emb_m)) return 1;
    CK(cudaMemcpyAsync(tok_out_batch, d_tok, (size_t)B * (BLOCK - 1) * sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}


extern "C" int dfa4_set_span(int v) {
    g_span = v ? 1 : 0;
    dfa4_graph_reset();
    return 0;
}
extern "C" int dfa4_set_layer_a4(int v) {
    g_layer_a4 = v ? 1 : 0;
    dfa4_graph_reset();
    return 0;
}
extern "C" int dfa4_set_conv_bf16(int v) {
    g_conv_bf16 = v ? 1 : 0;
    return 0;
}
extern "C" int dfa4_set_layer_fp8(int v) {
    g_layer_fp8 = v ? 1 : 0;
    return 0;
}
extern "C" long long dfa4_a4_bytes(void) { return g_a4_bytes; }
extern "C" long long dfa4_a4_bytes_head(void) { return g_a4_bytes_head; }
extern "C" double dfa4_pack_ms(void) { return g_pack_ms; }
extern "C" int dfa4_logit_cols(void) { return g_span ? 98592 : V; }

extern "C" int dfa4_reset(void) {
    if (scratch()) return 1;
    if (!g_slot_ck[g_cur_slot]) return 2;
    CK(cudaMemset(g_slot_ck[g_cur_slot], 0, 5ull * g_slot_stride[g_cur_slot] * sizeof(float)));
    CK(cudaMemset(g_slot_cv[g_cur_slot], 0, 5ull * g_slot_stride[g_cur_slot] * sizeof(float)));
    return 0;
}

extern "C" int dfa4_capture(int nctx, const float *emb_a, const float *emb_m, float *layers, float *logits) {
    if (scratch()) return 1;
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));
    if (draft_block(nctx, false, layers)) return 1;
    launch_head();
    CK(cudaDeviceSynchronize());
    int cols = g_span ? 98592 : V;
    if (logits)
        CK(cudaMemcpy(logits, d_logits, (size_t)(BLOCK - 1) * (size_t)cols * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int dfa4_bench(int nctx, const float *emb_a, const float *emb_m, int span, double *body_ms, double *head_ms,
                          double *graph_ms) {
    g_span = span ? 1 : 0;
    if (scratch()) return 1;
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));
    publish_nctx(nctx);
    for (int i = 0; i < 2; ++i) {
        if (draft_body(false, nullptr)) return 1;
        launch_head();
    }
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < 5; ++i)
        if (draft_body(false, nullptr)) return 1;
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    *body_ms = (double)ms / 5.0;
    cudaEventRecord(a);
    for (int i = 0; i < 5; ++i) launch_head();
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    cudaEventElapsedTime(&ms, a, b);
    *head_ms = (double)ms / 5.0;
    *graph_ms = -1.0;
    cudaGetLastError();
    cudaGraph_t g = nullptr;
    cudaStream_t s = cudaStreamPerThread;
    cudaError_t be = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    if (be == cudaSuccess) {
        int rc = draft_body(false, nullptr);
        launch_head();
        cudaError_t ee = cudaStreamEndCapture(s, &g);
        if (!rc && ee == cudaSuccess && g) {
            cudaGraphExec_t ex;
            if (cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0) == cudaSuccess) {
                cudaGraphLaunch(ex, s);
                cudaGraphLaunch(ex, s);
                CK(cudaStreamSynchronize(s));
                cudaEventRecord(a);
                for (int i = 0; i < 5; ++i) cudaGraphLaunch(ex, s);
                cudaEventRecord(b);
                CK(cudaEventSynchronize(b));
                cudaEventElapsedTime(&ms, a, b);
                *graph_ms = (double)ms / 5.0;
                cudaGraphExecDestroy(ex);
            }
            cudaGraphDestroy(g);
        } else {
            std::fprintf(stderr, "GRAPH_END %s rc %d\n", cudaGetErrorString(ee), rc);
            cudaGetLastError();
        }
    } else {
        std::fprintf(stderr, "GRAPH_BEGIN %s\n", cudaGetErrorString(be));
        cudaGetLastError();
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 0;
}

extern "C" int dfa4_check(void) {
    const int ids[4] = {0, 18, 26, 6};
    for (int t = 0; t < 4; ++t) {
        int id = ids[t];
        DfMat &m = g_mat[id];
        if (!m.a4 || !m.bf || m.cols < 256) continue;
        int M = 8;
        int nX = M * m.cols;
        int nY = M * m.rows;
        if (id == 6) nY = M * 4096;
        float *X = nullptr, *Y0 = nullptr, *Y1 = nullptr;
        cudaMalloc(&X, (size_t)nX * sizeof(float));
        cudaMalloc(&Y0, (size_t)(id == 6 ? M * m.rows : nY) * sizeof(float));
        cudaMalloc(&Y1, (size_t)(id == 6 ? M * m.rows : nY) * sizeof(float));
        float *hX = (float *)std::malloc((size_t)nX * sizeof(float));
        for (int i = 0; i < nX; ++i) hX[i] = ((i * 17) % 100) * 0.01f - 0.5f;
        cudaMemcpy(X, hX, (size_t)nX * sizeof(float), cudaMemcpyHostToDevice);
        int saved = g_layer_a4;
        if (id == 6) {
            constexpr int TILE = 256;
            constexpr int WARPS = 2;
            int sh = (2 * 8 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
            gemm_bf16_m32<1><<<(m.rows + 16 * WARPS - 1) / (16 * WARPS), dim3(32, WARPS), sh>>>(X, m.bf, Y0, m.rows, m.cols, M);
            launch_a4_range(X, m, Y1, M, 0, m.rows, 0, m.rows);
        } else {
            g_layer_a4 = 0;
            gemv(X, id, Y0, M, false);
            g_layer_a4 = 1;
            gemv(X, id, Y1, M, false);
        }
        g_layer_a4 = saved;
        cudaDeviceSynchronize();
        int ncmp = id == 6 ? 4096 : M * m.rows;
        float *a = (float *)std::malloc((size_t)ncmp * sizeof(float));
        float *b = (float *)std::malloc((size_t)ncmp * sizeof(float));
        cudaMemcpy(a, Y0, (size_t)ncmp * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(b, Y1, (size_t)ncmp * sizeof(float), cudaMemcpyDeviceToHost);
        double aa = 0, bb = 0, ab = 0;
        float mx = 0.f;
        for (int i = 0; i < ncmp; ++i) {
            aa += (double)a[i] * a[i];
            bb += (double)b[i] * b[i];
            ab += (double)a[i] * b[i];
            float d = fabsf(a[i] - b[i]);
            if (d > mx) mx = d;
        }
        double c = ab / (std::sqrt(aa) * std::sqrt(bb) + 1e-12);
        std::printf("RESULT gemm_id%d_cos %.6f abs %.6e rows %d cols %d\n", id, c, mx, m.rows, m.cols);
        std::free(hX);
        std::free(a);
        std::free(b);
        cudaFree(X);
        cudaFree(Y0);
        cudaFree(Y1);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "check %d %s\n", id, cudaGetErrorString(e));
            return 1;
        }
    }
    return 0;
}

extern "C" int dfa4_prefix_bytes(int pos) {
    if (pos < 0 || pos > DRAFT_MAX) return 0;
    int kept = pos < 2048 ? pos : 2048;
    return (int)(4 + 2ull * 5 * (size_t)kept * KVH * HD * sizeof(float));
}
extern "C" int dfa4_prefix_save(void* host, int pos) {
    if (!host || pos < 0 || pos > DRAFT_MAX) return 2;
    int kept = pos < 2048 ? pos : 2048;
    ((int*)host)[0] = pos;
    char* p = (char*)host + 4;
    size_t row = (size_t)kept * KVH * HD * sizeof(float);
    if (kept > 0) {
        int start = pos - kept;
        int tail_offs = start & DRAFT_RING_MASK;
        int first_rows = DRAFT_RING - tail_offs;
        if (first_rows > kept) first_rows = kept;
        int second_rows = kept - first_rows;
        size_t b1 = (size_t)first_rows * KVH * HD * sizeof(float);
        size_t b2 = (size_t)second_rows * KVH * HD * sizeof(float);
        for (int layer = 0; layer < 5; layer++) {
            CK(cudaMemcpyAsync(p, cache_k(layer) + (size_t)tail_offs * KVH * HD, b1, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(p + b1, cache_k(layer), b2, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            p += row;
            CK(cudaMemcpyAsync(p, cache_v(layer) + (size_t)tail_offs * KVH * HD, b1, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(p + b1, cache_v(layer), b2, cudaMemcpyDeviceToHost, cudaStreamPerThread));
            p += row;
        }
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return 0;
}
extern "C" int dfa4_prefix_load(const void* host, int pos) {
    if (!host || pos < 0 || pos > DRAFT_MAX || ((const int*)host)[0] != pos) return 2;
    int kept = pos < 2048 ? pos : 2048;
    const char* p = (const char*)host + 4;
    size_t row = (size_t)kept * KVH * HD * sizeof(float);
    if (kept > 0) {
        int start = pos - kept;
        int tail_offs = start & DRAFT_RING_MASK;
        int first_rows = DRAFT_RING - tail_offs;
        if (first_rows > kept) first_rows = kept;
        int second_rows = kept - first_rows;
        size_t b1 = (size_t)first_rows * KVH * HD * sizeof(float);
        size_t b2 = (size_t)second_rows * KVH * HD * sizeof(float);
        for (int layer = 0; layer < 5; layer++) {
            CK(cudaMemcpyAsync(cache_k(layer) + (size_t)tail_offs * KVH * HD, p, b1, cudaMemcpyHostToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(cache_k(layer), p + b1, b2, cudaMemcpyHostToDevice, cudaStreamPerThread));
            p += row;
            CK(cudaMemcpyAsync(cache_v(layer) + (size_t)tail_offs * KVH * HD, p, b1, cudaMemcpyHostToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(cache_v(layer), p + b1, b2, cudaMemcpyHostToDevice, cudaStreamPerThread));
            p += row;
        }
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return 0;
}

extern "C" int dfa4_prefix_save_dev(void* dev, int pos) {
    if (!dev || pos < 0 || pos > DRAFT_MAX) return 2;
    int kept = pos < 2048 ? pos : 2048;
    int hdr = pos;
    CK(cudaMemcpyAsync(dev, &hdr, sizeof(int), cudaMemcpyHostToDevice, cudaStreamPerThread));
    char* p = (char*)dev + 4;
    size_t row = (size_t)kept * KVH * HD * sizeof(float);
    if (kept > 0) {
        int start = pos - kept;
        int tail_offs = start & DRAFT_RING_MASK;
        int first_rows = DRAFT_RING - tail_offs;
        if (first_rows > kept) first_rows = kept;
        int second_rows = kept - first_rows;
        size_t b1 = (size_t)first_rows * KVH * HD * sizeof(float);
        size_t b2 = (size_t)second_rows * KVH * HD * sizeof(float);
        for (int layer = 0; layer < 5; layer++) {
            CK(cudaMemcpyAsync(p, cache_k(layer) + (size_t)tail_offs * KVH * HD, b1, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(p + b1, cache_k(layer), b2, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            p += row;
            CK(cudaMemcpyAsync(p, cache_v(layer) + (size_t)tail_offs * KVH * HD, b1, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(p + b1, cache_v(layer), b2, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            p += row;
        }
    }
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int dfa4_prefix_load_dev(const void* dev, int pos) {
    if (!dev || pos < 0 || pos > DRAFT_MAX) return 2;
    int hdr = -1;
    CK(cudaMemcpyAsync(&hdr, dev, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    if (hdr != pos) return 2;
    int kept = pos < 2048 ? pos : 2048;
    const char* p = (const char*)dev + 4;
    size_t row = (size_t)kept * KVH * HD * sizeof(float);
    if (kept > 0) {
        int start = pos - kept;
        int tail_offs = start & DRAFT_RING_MASK;
        int first_rows = DRAFT_RING - tail_offs;
        if (first_rows > kept) first_rows = kept;
        int second_rows = kept - first_rows;
        size_t b1 = (size_t)first_rows * KVH * HD * sizeof(float);
        size_t b2 = (size_t)second_rows * KVH * HD * sizeof(float);
        for (int layer = 0; layer < 5; layer++) {
            CK(cudaMemcpyAsync(cache_k(layer) + (size_t)tail_offs * KVH * HD, p, b1, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(cache_k(layer), p + b1, b2, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            p += row;
            CK(cudaMemcpyAsync(cache_v(layer) + (size_t)tail_offs * KVH * HD, p, b1, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            if (b2) CK(cudaMemcpyAsync(cache_v(layer), p + b1, b2, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            p += row;
        }
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return 0;
}
