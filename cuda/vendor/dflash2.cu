/* Standalone DFlash2 draft step. Formulas match tools/gen_dflash2_golden.py.
   nvcc -O3 -arch=sm_121. No external libraries. */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <algorithm>

enum { H = 2048, BLOCK = 8, HEADS = 16, KVH = 2, HD = 128, MAXP = 64, DRAFT_MAX = 65536, V = 248320, TOPK = 16 };

struct DfMat {
    __nv_bfloat16 *bf;
    uint8_t *fp8;
    float *scale;
    int rows, cols;
};

struct DfTimes {
    double inject_bf, draft_bf, inject_fp8, draft_fp8, head_mma, head_bf, sel_bf, sel_fp8;
};

static DfMat g_mat[96];
static float *d_h, *d_r, *d_t, *d_u, *d_ctx, *d_logits, *d_cache_k, *d_cache_v, *d_anchor, *d_mask, *d_hp;
static int *d_nctx = nullptr;
extern "C" int qwen4_graph_on;
static int *d_ids, *d_tok;
static float *d_vals;
static bool g_ready = false;
static int g_sh = 0;

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    std::fprintf(stderr, "cuda %s\n", cudaGetErrorString(_e)); return 1; } } while (0)

static bool quantize_id(int id) {
    if (id == 0 || id == 3 || id == 6) return true;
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
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float *res = residual + (size_t)row * cols;
    const float *src = x + (size_t)row * cols;
    float sum = 0.f;
    for (int i = lane; i < cols; i += 32) {
        float s = res[i] + src[i];
        res[i] = s;
        sum += s * s;
    }
    sum = warp_sum(sum);
    float inv = rsqrtf(sum / (float)cols + 1e-6f);
    float *dst = y + (size_t)row * cols;
    for (int i = lane; i < cols; i += 32) dst[i] = res[i] * inv * __bfloat162float(w[i]);
}

static __global__ void rope_k(float *x, int heads, const int *pos0p) {
    int pos0 = *pos0p;
    int row = blockIdx.x;
    int head = blockIdx.y;
    int i = threadIdx.x;
    if (i >= 64) return;
    float *v = x + ((size_t)row * heads + head) * HD;
    float ang = (float)(pos0 + row) * powf(1e7f, -(float)i / 64.f);
    float c = cosf(ang), s = sinf(ang);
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
        const float *kk = k + ((size_t)s * KVH + kvh) * HD;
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
        const float *vv = v + ((size_t)s * KVH + kvh) * HD;
        acc = acc * alpha + prob * vv[d];
        maxs = m2;
        __syncthreads();
    }
    float *oo = o + ((size_t)t * HEADS + h) * HD;
    oo[d] = sum > 0.f ? acc / sum : 0.f;
}

static __global__ void fill_block_k(float *h, const float *anchor, const float *mask) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= H) return;
    h[i] = anchor[i];
    for (int t = 1; t < BLOCK; ++t) h[(size_t)t * H + i] = mask[i];
}

static __device__ void consider(float *v, int *id, float nv, int ni) {
    int pos = -1;
    for (int i = 0; i < TOPK; ++i) {
        if (nv > v[i] || (nv == v[i] && ni < id[i])) {
            pos = i;
            break;
        }
    }
    if (pos < 0) return;
    for (int i = TOPK - 1; i > pos; --i) {
        v[i] = v[i - 1];
        id[i] = id[i - 1];
    }
    v[pos] = nv;
    id[pos] = ni;
}

static __global__ void topk_k(const float *y, int rows, int cols, int *ids, float *vals) {
    int row = blockIdx.x;
    int lane = threadIdx.x;
    float lv[TOPK];
    int li[TOPK];
    for (int i = 0; i < TOPK; ++i) {
        lv[i] = -1e30f;
        li[i] = 0x7fffffff;
    }
    const float *rowp = y + (size_t)row * cols;
    for (int c = lane; c < cols; c += blockDim.x) consider(lv, li, rowp[c], c);
    __shared__ float sv[128 * TOPK];
    __shared__ int si[128 * TOPK];
    for (int i = 0; i < TOPK; ++i) {
        sv[lane * TOPK + i] = lv[i];
        si[lane * TOPK + i] = li[i];
    }
    __syncthreads();
    if (lane == 0) {
        float bv[TOPK];
        int bi[TOPK];
        for (int i = 0; i < TOPK; ++i) {
            bv[i] = -1e30f;
            bi[i] = 0x7fffffff;
        }
        for (int t = 0; t < 128; ++t)
            for (int i = 0; i < TOPK; ++i) consider(bv, bi, sv[t * TOPK + i], si[t * TOPK + i]);
        for (int i = 0; i < TOPK; ++i) {
            ids[row * TOPK + i] = bi[i];
            vals[row * TOPK + i] = bv[i];
        }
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

static __global__ void gemm_bf16_m8(const float *X, const __nv_bfloat16 *W, float *Y, int rows, int K, int valid_m) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem_bf[];
    __nv_bfloat16 *xs_hi = reinterpret_cast<__nv_bfloat16 *>(smem_bf);
    __nv_bfloat16 *xs_lo = xs_hi + 8 * TILE;
    __nv_bfloat16 *ws = xs_lo + 8 * TILE;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = threadIdx.y * 32 + lane;
    const int nthreads = (int)blockDim.x * (int)blockDim.y;
    const int row0 = ((int)blockIdx.x * (int)blockDim.y + warp) * 16;
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    __nv_bfloat16 *mine = ws + warp * 16 * TILE;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int i = tid; i < 8 * (TILE / 4); i += nthreads) {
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
            mma_consume(mine, xs_hi, group, t, TILE, d0, d1, d2, d3);
            mma_consume(mine, xs_lo, group, t, TILE, d0, d1, d2, d3);
        }
        __syncthreads();
    }
    if (row0 >= rows) return;
    store4(Y, rows, row0, group, t, valid_m, d0, d1, d2, d3, 1.f, 1.f);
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

static int gemv(const float *X, int id, float *Y, int M, bool fp8) {
    if (M > 8) {
        std::fprintf(stderr, "gemv M=%d\n", M);
        return 2;
    }
    DfMat &m = g_mat[id];
    if (!fp8 && M > 0 && M <= 8 && (m.cols % 256) == 0 && (m.rows % 16) == 0) {
        constexpr int TILE = 256;
        constexpr int WARPS = 2;
        int sh = (2 * 8 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
        gemm_bf16_m8<<<(m.rows + 16 * WARPS - 1) / (16 * WARPS), dim3(32, WARPS), sh>>>(X, m.bf, Y, m.rows, m.cols, M);
        return 0;
    }
    dim3 block(32, 4);
    int grid = (m.rows + 3) / 4;
    if (fp8) gemv_fp8<<<grid, block>>>(X, m.fp8, m.scale, Y, M, m.rows, m.cols);
    else gemv_bf<<<grid, block>>>(X, m.bf, Y, M, m.rows, m.cols);
    return 0;
}

static int scratch() {
    if (g_ready) return 0;
    CK(cudaMalloc(&d_h, 8 * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_r, 8 * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_t, 8 * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_u, 8 * 10240 * sizeof(float)));
    CK(cudaMalloc(&d_ctx, MAXP * 5 * H * sizeof(float)));
    CK(cudaMalloc(&d_logits, 8ull * V * sizeof(float)));
    CK(cudaMalloc(&d_cache_k, 5ull * (DRAFT_MAX + BLOCK) * KVH * HD * sizeof(float)));
    CK(cudaMalloc(&d_cache_v, 5ull * (DRAFT_MAX + BLOCK) * KVH * HD * sizeof(float)));
    CK(cudaMalloc(&d_anchor, H * sizeof(float)));
    CK(cudaMalloc(&d_mask, H * sizeof(float)));
    CK(cudaMalloc(&d_hp, 8 * 256 * sizeof(float)));
    CK(cudaMalloc(&d_ids, 8 * TOPK * sizeof(int)));
    CK(cudaMalloc(&d_vals, 8 * TOPK * sizeof(float)));
    CK(cudaMalloc(&d_tok, 8 * sizeof(int)));
    CK(cudaMalloc(&d_nctx, sizeof(int)));
    g_sh = 8 * 2048 + 4 * 16 * 512;
    CK(cudaFuncSetAttribute(gemm_fp8_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, g_sh));
    CK(cudaFuncSetAttribute(gemm_fp8w_bf16x, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512));
    CK(cudaFuncSetAttribute(gemm_bf16_m8, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    g_ready = true;
    return 0;
}

extern "C" int df_upload(int id, const void *host, int rows, int cols) {
    if (id < 0 || id >= 96) return 1;
    if (scratch()) return 1;
    DfMat &m = g_mat[id];
    size_t n = (size_t)rows * (size_t)cols;
    if (m.bf) cudaFree(m.bf);
    CK(cudaMalloc(&m.bf, n * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(m.bf, host, n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    m.rows = rows;
    m.cols = cols;
    if (quantize_id(id)) {
        if (m.fp8) cudaFree(m.fp8);
        if (m.scale) cudaFree(m.scale);
        CK(cudaMalloc(&m.fp8, n));
        CK(cudaMalloc(&m.scale, (size_t)rows * sizeof(float)));
        quant_rows<<<rows, 256>>>(m.bf, m.fp8, m.scale, cols);
        CK(cudaDeviceSynchronize());
    }
    return 0;
}

static int launch_rms(const float *x, int wid, float *y, int rows, int cols) {
    rms_k<<<rows, 32>>>(x, g_mat[wid].bf, y, cols);
    return 0;
}

static int launch_add_rms(const float *x, float *residual, int wid, float *y, int rows) {
    add_rms_k<<<rows, 32>>>(x, residual, g_mat[wid].bf, y, H);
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
    cache[(size_t)(*nctxp) * stride + i] = src[i];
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

static float *cache_k(int layer) { return d_cache_k + (size_t)layer * (DRAFT_MAX + BLOCK) * KVH * HD; }
static float *cache_v(int layer) { return d_cache_v + (size_t)layer * (DRAFT_MAX + BLOCK) * KVH * HD; }

static int inject_at(const float *ctx, int n, int pos0, bool fp8) {
    if (n < 1 || n > 8) return 2;
    if (pos0 < 0 || pos0 + n > DRAFT_MAX) return 3;
    if (gemv(ctx, 0, d_t, n, fp8)) return 1;
    launch_rms(d_t, 1, d_h, n, H);
    publish_nctx(pos0);
    for (int layer = 0; layer < 5; ++layer) {
        if (gemv(d_h, lid(layer, 3), d_t, n, fp8)) return 1;
        launch_rms(d_t, lid(layer, 7), d_u, n * KVH, HD);
        launch_rope(d_u, n, KVH);
        cudaMemcpy(cache_k(layer) + (size_t)pos0 * KVH * HD, d_u, (size_t)n * KVH * HD * sizeof(float),
                   cudaMemcpyDeviceToDevice);
        if (gemv(d_h, lid(layer, 4), cache_v(layer) + (size_t)pos0 * KVH * HD, n, fp8)) return 1;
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
        gemv(h, lid(layer, 2), q, BLOCK, fp8);
        gemv(h, lid(layer, 3), k, BLOCK, fp8);
        gemv(h, lid(layer, 4), v, BLOCK, fp8);
        launch_rms(q, lid(layer, 6), q, BLOCK * HEADS, HD);
        launch_rms(k, lid(layer, 7), k, BLOCK * KVH, HD);
        launch_rope(q, BLOCK, HEADS);
        launch_rope(k, BLOCK, KVH);
        store_kv_k<<<(BLOCK * KVH * HD + 255) / 256, 256>>>(cache_k(layer), k, d_nctx, KVH * HD, BLOCK * KVH * HD);
        store_kv_k<<<(BLOCK * KVH * HD + 255) / 256, 256>>>(cache_v(layer), v, d_nctx, KVH * HD, BLOCK * KVH * HD);
        attn_k<<<dim3(BLOCK, HEADS), HD>>>(q, cache_k(layer), cache_v(layer), d_t, d_nctx);
        gemv(d_t, lid(layer, 5), d_h, BLOCK, fp8);
        launch_conv(d_h, d_u, lid(layer, 11), 1, d_t);
        launch_add_rms(d_t, d_r, lid(layer, 1), d_h, BLOCK);
        gemv(d_h, lid(layer, 14), d_u, BLOCK, fp8);
        launch_conv(d_h, d_u, lid(layer, 13), 0, d_t);
        float *gate = d_logits;
        float *up = d_logits + BLOCK * 6144;
        gemv(d_t, lid(layer, 8), gate, BLOCK, fp8);
        gemv(d_t, lid(layer, 9), up, BLOCK, fp8);
        silu_mul_k<<<(BLOCK * 6144 + 255) / 256, 256>>>(gate, up, d_h, BLOCK * 6144);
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

static void draft_tail() {
    cudaMemsetAsync(d_u, 0, BLOCK * H * sizeof(float), cudaStreamPerThread);
    copy_plain_k<<<((BLOCK - 1) * H + 255) / 256, 256>>>(d_h + H, d_u, (BLOCK - 1) * H);
    int sh = 8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512;
    dim3 block(32, 4);
    gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, 8);
    topk_k<<<BLOCK - 1, 128>>>(d_logits, BLOCK - 1, V, d_ids, d_vals);
}

static int draft_gpu(int nctx) {
    publish_nctx(nctx);
    if (qwen4_graph_on) {
        static int state = 0;
        static cudaGraphExec_t exec;
        if (state == 0) {
            state = 1;
            if (draft_body(false, nullptr)) return 1;
            draft_tail();
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            return 0;
        }
        if (state == 1) {
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            cudaError_t be = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
            if (be != cudaSuccess) {
                fprintf(stderr, "GRAPH_FALLBACK draft begin %s\n", cudaGetErrorString(be));
                state = 3;
            } else {
                int rc = draft_body(false, nullptr);
                draft_tail();
                cudaGraph_t g = nullptr;
                cudaError_t ee = cudaStreamEndCapture(cudaStreamPerThread, &g);
                if (rc || ee != cudaSuccess) {
                    fprintf(stderr, "GRAPH_FALLBACK draft end %s\n", cudaGetErrorString(ee));
                    cudaGetLastError();
                    state = 3;
                } else {
                    cudaError_t ie = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
                    cudaGraphDestroy(g);
                    if (ie != cudaSuccess) {
                        fprintf(stderr, "GRAPH_FALLBACK draft inst %s\n", cudaGetErrorString(ie));
                        state = 3;
                    } else {
                        state = 2;
                        fprintf(stderr, "GRAPH_CAPTURE draft\n");
                        CK(cudaGraphLaunch(exec, cudaStreamPerThread));
                        CK(cudaStreamSynchronize(cudaStreamPerThread));
                        return 0;
                    }
                }
            }
        }
        if (state == 2) {
            CK(cudaGraphLaunch(exec, cudaStreamPerThread));
            CK(cudaStreamSynchronize(cudaStreamPerThread));
            return 0;
        }
    }
    if (draft_body(false, nullptr)) return 1;
    draft_tail();
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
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

extern "C" int df_run(const float *ctx, int nctx, int anchor, const float *emb_a, const float *emb_m, float *post_bf,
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

extern "C" int df_infer(const float *ctx, int nctx, int anchor, const float *emb_a, const float *emb_m, int *tok_out) {
    if (nctx < 1 || nctx > MAXP) return 2;
    if (scratch()) return 1;
    CK(cudaMemcpy(d_ctx, ctx, (size_t)nctx * 5 * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));
    if (inject(nctx, false)) return 1;
    if (draft_block(nctx, false, nullptr)) return 1;
    cudaMemset(d_u, 0, BLOCK * H * sizeof(float));
    cudaMemcpy(d_u, d_h + H, (BLOCK - 1) * H * sizeof(float), cudaMemcpyDeviceToDevice);
    int sh = 8 * 2048 * (int)sizeof(__nv_bfloat16) + 4 * 16 * 512;
    dim3 block(32, 4);
    gemm_fp8w_bf16x<<<V / 64, block, sh>>>(d_u, g_mat[6].fp8, g_mat[6].scale, d_logits, V, 8);
    CK(cudaDeviceSynchronize());
    topk_k<<<BLOCK - 1, 128>>>(d_logits, BLOCK - 1, V, d_ids, d_vals);
    CK(cudaDeviceSynchronize());
    double ms = 0;
    return selector(false, anchor, tok_out, &ms);
}

extern "C" int df_extend(const float *ctx, int n, int pos0) {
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

extern "C" int df_draft(int pos0, int anchor, const float *emb_a, const float *emb_m, int *tok_out) {
    if (pos0 < 0 || pos0 + BLOCK > DRAFT_MAX + BLOCK) return 2;
    if (scratch()) return 1;
    CK(cudaMemcpy(d_anchor, emb_a, H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mask, emb_m, H * sizeof(float), cudaMemcpyHostToDevice));
    if (draft_gpu(pos0)) return 1;
    double ms = 0;
    return selector(false, anchor, tok_out, &ms);
}

extern "C" int df_prefix_bytes(int pos) {
    if (pos < 0 || pos > DRAFT_MAX) return 0;
    return (int)(4 + 2ull * 5 * (size_t)pos * KVH * HD * sizeof(float));
}
extern "C" int df_prefix_save(void* host, int pos) {
    if (!host || pos < 0 || pos > DRAFT_MAX) return 2;
    ((int*)host)[0] = pos;
    char* p = (char*)host + 4;
    size_t row = (size_t)pos * KVH * HD * sizeof(float);
    for (int layer = 0; layer < 5; layer++) {
        CK(cudaMemcpy(p, cache_k(layer), row, cudaMemcpyDeviceToHost));
        p += row;
        CK(cudaMemcpy(p, cache_v(layer), row, cudaMemcpyDeviceToHost));
        p += row;
    }
    return 0;
}
extern "C" int df_prefix_load(const void* host, int pos) {
    if (!host || pos < 0 || ((const int*)host)[0] != pos) return 2;
    const char* p = (const char*)host + 4;
    size_t row = (size_t)pos * KVH * HD * sizeof(float);
    for (int layer = 0; layer < 5; layer++) {
        CK(cudaMemcpy(cache_k(layer), p, row, cudaMemcpyHostToDevice));
        p += row;
        CK(cudaMemcpy(cache_v(layer), p, row, cudaMemcpyHostToDevice));
        p += row;
    }
    return 0;
}
