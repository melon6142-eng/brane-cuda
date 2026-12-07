/* Qwen4ExpMTP one-layer draft. Formulas match gen_mtp_golden.py.
   Weights stay BF16 on the host; device compute is FP32 (optional E4M3).
   No external Rust crates. nvcc -O3 -arch=sm_121. */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>

enum {
    ID_PRE_EMB = 0,
    ID_PRE_HID = 1,
    ID_FC_EMB = 2,
    ID_FC_HID = 3,
    ID_ATTN_NORM = 4,
    ID_ATTN_DOWN = 5,
    ID_ATTN_UP = 6,
    ID_ATTN_INJ = 7,
    ID_MLP_NORM = 8,
    ID_MLP_DOWN = 9,
    ID_MLP_UP = 10,
    ID_MLP_INJ = 11,
    ID_MIX_NORM = 12,
    ID_MIX_DOWN = 13,
    ID_MIX_UP = 14,
    ID_Q = 15,
    ID_K = 16,
    ID_V = 17,
    ID_O = 18,
    ID_QN = 19,
    ID_KN = 20,
    ID_ROUTER = 21,
    ID_GATE_UP = 22,
    ID_DOWN = 23,
    ID_SHARED_GATE = 24,
    ID_S_GATE = 25,
    ID_S_UP = 26,
    ID_S_DOWN = 27,
    ID_INDEX_QK = 28,
    ID_INDEX_KN = 29,
    ID_INDEX_QN = 30,
    ID_COUNT = 31
};

struct DevTensor {
    float *f;
    uint8_t *u8;
    float *scale;
    uint16_t *bf;
    size_t n;
};

static DevTensor T[ID_COUNT];
static int g_f64 = 0;
static int g_fp8 = 0;
static int g_cs = 1;
static int g_ready = 0;
static int cache_len = 0;

static float *d_emb_tmp;
static float *d_emb2;
static float *d_hid;
static float *d_hid2;
static float *d_xn;
static float *d_comb;
static float *d_comb2;
static float *d_block;
static float *d_block2;
static float *d_inj;
static float *d_inj2;
static float *d_qg;
static float *d_q;
static float *d_gate;
static float *d_k;
static float *d_v;
static float *d_heads;
static float *d_attn;
static float *d_low;
static float *d_hgate;
static float *d_logits;
static int *d_idx;
static float *d_topw;
static float *d_gu;
static float *d_hidden;
static float *d_sgate;
static float *d_sup;
static float *d_sh;
static float *d_ey;
static float *d_moe;
static float *d_sample;
static float *d_multi;
static float *d_sg;
static float *d_kc;
static float *d_vc;
static float *d_in_multi;
static float *d_in_embed;
static int *d_pos_i;
static int *d_cache_i;
static float *d_hid8;
static float *d_ey8;
static __nv_bfloat16 *d_embed_tab;
static int embed_rows = 0;
static int *d_chain_tok;
static int *d_chain_toks;
static cudaGraphExec_t g_draft_exec = nullptr;
static int g_draft_graph = -1;


extern "C" {

struct StageHost {
    float *emb_fc;
    float *hid_fc;
    float *attn_combined;
    float *attn_block;
    float *attn_inj;
    float *attn_out;
    float *mlp_combined;
    float *mlp_block;
    float *mlp_inj;
    float *moe;
    float *sample;
    float *multi;
    float *logits;
    int *idx;
    float *topw;
};

}  // extern C

static void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

static float *alloc_f(size_t n) {
    float *p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(float)), "malloc workspace");
    return p;
}

__device__ float warp_sum_f(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ double warp_sum_d(double val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        unsigned long long u = __double_as_longlong(val);
        unsigned lo = __shfl_xor_sync(0xffffffff, (unsigned)u, mask);
        unsigned hi = __shfl_xor_sync(0xffffffff, (unsigned)(u >> 32), mask);
        unsigned long long o = (unsigned long long)lo | ((unsigned long long)hi << 32);
        val += __longlong_as_double((long long)o);
    }
    return val;
}

__device__ float bf16_rn(float x) {
    unsigned u = __float_as_uint(x);
    unsigned bias = ((u >> 16) & 1u) + 0x7fffu;
    unsigned sum = u + bias;
    return __uint_as_float(sum & 0xffff0000u);
}

__device__ float d_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ float dec_e4m3(unsigned char b) {
    __half h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(h);
}

__device__ unsigned char enc_e4m3(float f) {
    return static_cast<unsigned char>(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3));
}

__global__ void bf16_to_f32_k(const uint16_t *in, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((unsigned)in[i] << 16);
}

__global__ void quant_e4m3_k(const float *in, uint8_t *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = enc_e4m3(in[i]);
}

__global__ void fill_f32_k(float *p, size_t n, float v) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

/* One block per row. Scale is max(|row|)/448 so the stored E4M3 code stays in range. */
__global__ void quant_rows_e4m3(const uint16_t *src, uint8_t *dst, float *scale, int cols) {
    const int row = (int)blockIdx.x;
    const uint16_t *srow = src + (size_t)row * (size_t)cols;
    float amax = 0.f;
    for (int c = (int)threadIdx.x; c < cols; c += (int)blockDim.x) {
        float v = fabsf(__uint_as_float((unsigned)srow[c] << 16));
        amax = fmaxf(amax, v);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    __shared__ float wmax[8];
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < ((int)blockDim.x >> 5)) ? wmax[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (lane == 0) wmax[0] = amax > 0.f ? amax / 448.f : 1.f;
    }
    __syncthreads();
    const float s = wmax[0];
    if (threadIdx.x == 0) scale[row] = s;
    const float inv = 1.f / s;
    uint8_t *drow = dst + (size_t)row * (size_t)cols;
    for (int c = (int)threadIdx.x; c < cols; c += (int)blockDim.x) {
        float q = __uint_as_float((unsigned)srow[c] << 16) * inv;
        drow[c] = enc_e4m3(q);
    }
}

static int cols_of(int id) {
    switch (id) {
    case ID_PRE_EMB:
        return 2048;
    case ID_PRE_HID:
    case ID_ATTN_NORM:
    case ID_MLP_NORM:
    case ID_MIX_NORM:
    case ID_ATTN_DOWN:
    case ID_MLP_DOWN:
    case ID_MIX_DOWN:
    case ID_ATTN_INJ:
    case ID_MLP_INJ:
        return 8192;
    case ID_FC_EMB:
    case ID_FC_HID:
    case ID_Q:
    case ID_K:
    case ID_V:
    case ID_ROUTER:
    case ID_GATE_UP:
    case ID_SHARED_GATE:
    case ID_S_GATE:
    case ID_S_UP:
    case ID_INDEX_QK:
        return 2048;
    case ID_O:
        return 4096;
    case ID_QN:
    case ID_KN:
    case ID_ATTN_UP:
    case ID_MLP_UP:
    case ID_MIX_UP:
        return 256;
    case ID_DOWN:
    case ID_S_DOWN:
        return 512;
    default:
        return 0;
    }
}

__global__ void sgemv32_k(const float *W, const float *x, float *y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const float *w = W + (size_t)row * (size_t)in;
    float acc = 0.f;
    for (int k = (int)threadIdx.x; k < in; k += 32) acc += w[k] * x[k];
    acc = warp_sum_f(acc);
    if (threadIdx.x == 0) y[row] = acc;
}

__global__ void sgemv64_k(const float *W, const float *x, float *y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const float *w = W + (size_t)row * (size_t)in;
    double acc = 0.0;
    for (int k = (int)threadIdx.x; k < in; k += 32) acc += (double)w[k] * (double)x[k];
    acc = warp_sum_d(acc);
    if (threadIdx.x == 0) y[row] = (float)acc;
}

__global__ void sgemv_fp8_k(const uint8_t *W, const float *x, float *y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const uint8_t *w = W + (size_t)row * (size_t)in;
    float acc = 0.f;
    for (int k = (int)threadIdx.x; k < in; k += 32) acc += dec_e4m3(w[k]) * x[k];
    acc = warp_sum_f(acc);
    if (threadIdx.x == 0) y[row] = acc;
}

__global__ void sgemv4_32_k(const float *W, const float *X, float *Y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const float *w = W + (size_t)row * (size_t)in;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = (int)threadIdx.x; k < in; k += 32) {
        float wv = w[k];
        a0 += wv * X[k];
        a1 += wv * X[in + k];
        a2 += wv * X[2 * in + k];
        a3 += wv * X[3 * in + k];
    }
    a0 = warp_sum_f(a0);
    a1 = warp_sum_f(a1);
    a2 = warp_sum_f(a2);
    a3 = warp_sum_f(a3);
    if (threadIdx.x == 0) {
        Y[row] = a0;
        Y[out + row] = a1;
        Y[2 * out + row] = a2;
        Y[3 * out + row] = a3;
    }
}

__global__ void sgemv4_64_k(const float *W, const float *X, float *Y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const float *w = W + (size_t)row * (size_t)in;
    double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int k = (int)threadIdx.x; k < in; k += 32) {
        double wv = (double)w[k];
        a0 += wv * (double)X[k];
        a1 += wv * (double)X[in + k];
        a2 += wv * (double)X[2 * in + k];
        a3 += wv * (double)X[3 * in + k];
    }
    a0 = warp_sum_d(a0);
    a1 = warp_sum_d(a1);
    a2 = warp_sum_d(a2);
    a3 = warp_sum_d(a3);
    if (threadIdx.x == 0) {
        Y[row] = (float)a0;
        Y[out + row] = (float)a1;
        Y[2 * out + row] = (float)a2;
        Y[3 * out + row] = (float)a3;
    }
}

__global__ void sgemv4_fp8_k(const uint8_t *W, const float *X, float *Y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const uint8_t *w = W + (size_t)row * (size_t)in;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = (int)threadIdx.x; k < in; k += 32) {
        float wv = dec_e4m3(w[k]);
        a0 += wv * X[k];
        a1 += wv * X[in + k];
        a2 += wv * X[2 * in + k];
        a3 += wv * X[3 * in + k];
    }
    a0 = warp_sum_f(a0);
    a1 = warp_sum_f(a1);
    a2 = warp_sum_f(a2);
    a3 = warp_sum_f(a3);
    if (threadIdx.x == 0) {
        Y[row] = a0;
        Y[out + row] = a1;
        Y[2 * out + row] = a2;
        Y[3 * out + row] = a3;
    }
}

__global__ void sgemv32_idx_k(const float *base, const int *idx, int e, int nexp, int out, int in,
                             const float *x, float *y) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    int id = idx[e];
    int ok = id >= 0 && id < nexp;
    const float *w = ok ? base + ((size_t)id * (size_t)out + (size_t)row) * (size_t)in : base;
    float acc = 0.f;
    if (ok) {
        for (int k = (int)threadIdx.x; k < in; k += 32) acc += w[k] * x[k];
    }
    acc = warp_sum_f(acc);
    if (threadIdx.x == 0) y[row] = ok ? acc : 0.f;
}

__global__ void sgemv64_idx_k(const float *base, const int *idx, int e, int nexp, int out, int in,
                             const float *x, float *y) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    int id = idx[e];
    int ok = id >= 0 && id < nexp;
    const float *w = ok ? base + ((size_t)id * (size_t)out + (size_t)row) * (size_t)in : base;
    double acc = 0.0;
    if (ok) {
        for (int k = (int)threadIdx.x; k < in; k += 32) acc += (double)w[k] * (double)x[k];
    }
    acc = warp_sum_d(acc);
    if (threadIdx.x == 0) y[row] = ok ? (float)acc : 0.f;
}

__global__ void sgemv_fp8_idx_k(const uint8_t *base, const int *idx, int e, int nexp, int out, int in,
                               const float *x, float *y) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    int id = idx[e];
    int ok = id >= 0 && id < nexp;
    const uint8_t *w = ok ? base + ((size_t)id * (size_t)out + (size_t)row) * (size_t)in : base;
    float acc = 0.f;
    if (ok) {
        for (int k = (int)threadIdx.x; k < in; k += 32) acc += dec_e4m3(w[k]) * x[k];
    }
    acc = warp_sum_f(acc);
    if (threadIdx.x == 0) y[row] = ok ? acc : 0.f;
}

__global__ void gemma_k(const float *x, const float *w, float *y, int n) {
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < n; i += 32) acc += x[i] * x[i];
    acc = warp_sum_f(acc);
    float inv = rsqrtf(acc / (float)n + 1e-6f);
    for (int i = (int)threadIdx.x; i < n; i += 32) y[i] = x[i] * inv * (1.f + w[i]);
}

__global__ void gemma_rows_k(float *x, const float *w, int cols) {
    int r = (int)blockIdx.x;
    float *row = x + (size_t)r * (size_t)cols;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < cols; i += 32) acc += row[i] * row[i];
    acc = warp_sum_f(acc);
    float inv = rsqrtf(acc / (float)cols + 1e-6f);
    for (int i = (int)threadIdx.x; i < cols; i += 32) row[i] = row[i] * inv * (1.f + w[i]);
}

__global__ void grouped_gemma_k(const float *x, const float *w, float *y) {
    int s = (int)blockIdx.x;
    const float *xs = x + s * 2048;
    const float *ws = w + s * 2048;
    float *ys = y + s * 2048;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < 2048; i += 32) acc += xs[i] * xs[i];
    acc = warp_sum_f(acc);
    float inv = rsqrtf(acc / 2048.f + 1e-6f);
    for (int i = (int)threadIdx.x; i < 2048; i += 32) ys[i] = xs[i] * inv * (1.f + ws[i]);
}

__global__ void combine_k(const float *residual, const float *block, const float *inj, float *out) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 8192) return;
    int s = i >> 11;
    int d = i & 2047;
    float v;
    if (inj == nullptr) {
        v = residual[i] + block[d];
    } else {
        float scale = 2.f * d_sigmoid(inj[s] * 0.25f);
        v = residual[i] + block[d] * scale;
    }
    out[i] = bf16_rn(v);
}

__global__ void hc_silu_k(float *x, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float z = x[i] * 0.25f;
        x[i] = z * d_sigmoid(z);
    }
}

__global__ void gate_mix_k(const float *xn, const float *gate, float *y) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= 2048) return;
    float acc = 0.f;
    for (int s = 0; s < 4; s++) {
        float g = gate[s * 2048 + d];
        acc += d_sigmoid(g) * xn[s * 2048 + d];
    }
    y[d] = acc * 0.25f;
}

__global__ void set_i(int* p, int v) { *p = v; }
__global__ void bump_i(int* p) { *p += 1; }
__global__ void rope_rows_k(float *x, int cols, const int* pos_p, float theta) {
    int pos = *pos_p;
    if (threadIdx.x != 0) return;
    float *row = x + (size_t)blockIdx.x * (size_t)cols;
    for (int i = 0; i < 32; i++) {
        float inv = 1.f / powf(theta, (float)i / 32.f);
        float freq = (float)pos * inv;
        float c = cosf(freq);
        float s = sinf(freq);
        float x1 = row[i];
        float x2 = row[32 + i];
        row[i] = x1 * c - x2 * s;
        row[32 + i] = x1 * s + x2 * c;
    }
}

__global__ void store_kv_k(const float *k, const float *v, float *kc, float *vc, const int* t_p) {
    int t = *t_p;
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 512) {
        kc[t * 512 + i] = k[i];
        vc[t * 512 + i] = v[i];
    }
}

__global__ void split_qg_k(const float* qg, float* q, float* gate) {
    int h = (int)blockIdx.x;
    int d = (int)threadIdx.x;
    if (h >= 16 || d >= 256) return;
    q[h * 256 + d] = qg[h * 512 + d];
    gate[h * 256 + d] = qg[h * 512 + 256 + d];
}

__global__ void attn_out_k(const float* q, const float* gate, const float* kc, const float* vc, const int* T_p, float* out) {
    int T = *T_p;
    int h = (int)blockIdx.x;
    if (h >= 16) return;
    int kv = h >> 3;
    int d = (int)threadIdx.x;
    const float* qh = q + h * 256;
    __shared__ float ss[256];
    __shared__ float red[256];
    float acc = 0.f;
    float m = -1e30f;
    float l = 0.f;
    for (int base = 0; base < T; base += 256) {
        int t = base + d;
        int ntile = T - base;
        if (ntile > 256) ntile = 256;
        float sc = -1e30f;
        if (t < T) {
            const float* kk = kc + ((size_t)t * 2 + kv) * 256;
            float dot = 0.f;
            for (int i = 0; i < 256; i++) dot += kk[i] * qh[i];
            sc = dot * 0.0625f;
        }
        red[d] = (d < ntile) ? sc : -1e30f;
        __syncthreads();
        if (d == 0) {
            float tile = -1e30f;
            for (int i = 0; i < ntile; i++) tile = fmaxf(tile, red[i]);
            red[0] = tile;
        }
        __syncthreads();
        float tile = red[0];
        float new_m = fmaxf(m, tile);
        float alpha = __expf(m - new_m);
        acc *= alpha;
        l *= alpha;
        float p = (t < T) ? __expf(sc - new_m) : 0.f;
        ss[d] = (d < ntile) ? p : 0.f;
        __syncthreads();
        if (d == 0) {
            float sum = 0.f;
            for (int i = 0; i < ntile; i++) sum += ss[i];
            red[0] = sum;
        }
        __syncthreads();
        l += red[0];
        float a = 0.f;
        for (int i = 0; i < ntile; i++) {
            const float* vv = vc + ((size_t)(base + i) * 2 + kv) * 256;
            a += ss[i] * vv[d];
        }
        acc += a;
        m = new_m;
        __syncthreads();
    }
    float inv = (l > 0.f) ? (1.f / l) : 0.f;
    out[h * 256 + d] = acc * inv * d_sigmoid(gate[h * 256 + d]);
}

__global__ void topk_softmax_k(const float *logits, int n, int *idx, float *w) {
    float probs[256];
    float m = logits[0];
    for (int i = 1; i < n; i++) m = fmaxf(m, logits[i]);
    float sum = 0.f;
    for (int i = 0; i < n; i++) {
        probs[i] = expf(logits[i] - m);
        sum += probs[i];
    }
    float inv = 1.f / sum;
    for (int i = 0; i < n; i++) probs[i] *= inv;
    int used[256];
    for (int i = 0; i < n; i++) used[i] = 0;
    float acc = 0.f;
    float raw[8];
    for (int r = 0; r < 8; r++) {
        int best = 0;
        float bv = -1.f;
        for (int i = 0; i < n; i++) {
            if (used[i]) continue;
            if (bv < 0.f || probs[i] > bv) {
                bv = probs[i];
                best = i;
            }
        }
        used[best] = 1;
        idx[r] = best;
        raw[r] = bv;
        acc += bv;
    }
    float rinv = 1.f / acc;
    for (int r = 0; r < 8; r++) w[r] = raw[r] * rinv;
}

__global__ void silu_mul_packed_k(const float *gu, float *h) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 512) {
        float g = gu[i];
        float u = gu[512 + i];
        h[i] = g * d_sigmoid(g) * u;
    }
}

__global__ void silu_mul_sep_k(const float *g, const float *u, float *o) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 512) o[i] = g[i] * d_sigmoid(g[i]) * u[i];
}

__global__ void axpy_k(float *y, const float *x, const float *a, int e, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y[i] += a[e] * x[i];
}

__global__ void add_sig_k(float *y, const float *sh, const float *sg, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y[i] += d_sigmoid(sg[0]) * sh[i];
}

__global__ void lmhead_fp8_k(const uint8_t *W, const float *x, float *y, int out, int in) {
    int row = (int)blockIdx.x;
    if (row >= out) return;
    const uint8_t *w = W + (size_t)row * (size_t)in;
    float acc = 0.f;
    for (int k = (int)threadIdx.x; k < in; k += 32) acc += dec_e4m3(w[k]) * x[k];
    acc = warp_sum_f(acc);
    if (threadIdx.x == 0) y[row] = acc;
}

__global__ void fill_bytes_k(uint8_t *p, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = (uint8_t)((i * 17u + 3u) & 0xffu);
}

__global__ void fill_varied_k(uint8_t *W, float *X, size_t nw, size_t nx) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nw) {
        unsigned code = (unsigned)((i * 17u + 3u) & 0x7eu);
        W[i] = (uint8_t)(code == 0u ? 0x38u : code);
    }
    if (i < nx) {
        int n = (int)(i / 2048u);
        int k = (int)(i % 2048u);
        X[i] = 0.02f * (float)((int)((k * 3 + n * 5) % 41) - 20);
    }
}

__device__ __forceinline__ uint4 ld4(const uint4 *ptr, int cs) {
    uint4 v;
    if (cs) {
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
    } else {
        asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(ptr));
    }
    return v;
}

__device__ __forceinline__ float bf16_u4(uint4 v, int lane) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[lane >> 1];
    uint16_t bits = (lane & 1) ? static_cast<uint16_t>(word >> 16) : static_cast<uint16_t>(word);
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float e4m3_u4(uint4 v, int lane) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[lane >> 2];
    uint8_t bits = static_cast<uint8_t>((word >> ((lane & 3) * 8)) & 0xff);
    return dec_e4m3(bits);
}

/* One warp per output row, 8 warps per block. X[M, K] is staged in shared memory.
   The weight row is a streaming or cache-all uint4 load. FP8 applies one f32 scale per row. */
template <int M, bool FP8>
__global__ void gemm_fast(const float *__restrict__ X, const void *__restrict__ W, const float *__restrict__ scale,
                          float *__restrict__ Y, int nrows, int kdim, int cs) {
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    const int xelems = M * kdim;
    for (int i = tid; i < xelems; i += nthreads) xs[i] = X[i];
    __syncthreads();
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    if (n >= nrows) return;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    if constexpr (FP8) {
        const uint4 *row = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(W) + (size_t)n * (size_t)kdim);
        for (int i = lane; i < (kdim / 16); i += 32) {
            uint4 v = ld4(row + i, cs);
            int k0 = i * 16;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                float w = e4m3_u4(v, t);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(xs[m * kdim + k0 + t], w, acc[m]);
            }
        }
    } else {
        const uint4 *row =
            reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(W) + (size_t)n * (size_t)kdim);
        for (int i = lane; i < (kdim / 8); i += 32) {
            uint4 v = ld4(row + i, cs);
            int k0 = i * 8;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float w = bf16_u4(v, t);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(xs[m * kdim + k0 + t], w, acc[m]);
            }
        }
    }
    float s = 1.f;
    if constexpr (FP8) s = scale ? scale[n] : 1.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) Y[m * nrows + n] = v * s;
    }
}

template <int M, bool FP8>
__global__ void gemm_fast_idx(const float *__restrict__ X, const void *__restrict__ base, const float *__restrict__ scale,
                              const int *__restrict__ idx, int e, int nexp, float *__restrict__ Y, int nrows, int kdim,
                              int cs) {
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    for (int i = tid; i < M * kdim; i += nthreads) xs[i] = X[i];
    __syncthreads();
    const int id = idx[e];
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    const int ok = id >= 0 && id < nexp;
    if (!ok || n >= nrows) {
        if (!ok && n < nrows && lane == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) Y[m * nrows + n] = 0.f;
        }
        return;
    }
    const size_t off = ((size_t)id * (size_t)nrows + (size_t)n) * (size_t)kdim;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    if constexpr (FP8) {
        const uint4 *row = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(base) + off);
        for (int i = lane; i < (kdim / 16); i += 32) {
            uint4 v = ld4(row + i, cs);
            int k0 = i * 16;
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                float w = e4m3_u4(v, t);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(xs[m * kdim + k0 + t], w, acc[m]);
            }
        }
    } else {
        const uint4 *row = reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(base) + off);
        for (int i = lane; i < (kdim / 8); i += 32) {
            uint4 v = ld4(row + i, cs);
            int k0 = i * 8;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float w = bf16_u4(v, t);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(xs[m * kdim + k0 + t], w, acc[m]);
            }
        }
    }
    float s = 1.f;
    if constexpr (FP8) s = scale ? scale[(size_t)id * (size_t)nrows + (size_t)n] : 1.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
#pragma unroll
        for (int offv = 16; offv > 0; offv >>= 1) v += __shfl_xor_sync(0xffffffff, v, offv);
        if (lane == 0) Y[m * nrows + n] = v * s;
    }
}

__device__ __forceinline__ __half2 e4m3_pair(uint4 v, int u) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[u >> 2];
    unsigned shift = (u & 2) * 8;
    unsigned short packed = static_cast<unsigned short>((word >> shift) & 0xffffu);
    return __half2(__nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3));
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t *p) {
    return *reinterpret_cast<const uint32_t *>(p);
}

/* 16 weight rows x 8 X rows via mma.m16n8k32.e4m3. X is quantized per row
   (scale = amax/448) so the tensor core sees two E4M3 operands; the scales are
   applied on the way out. Register layout checked on sm_121. */
__global__ void gemm_fp8_mma(const float *__restrict__ X, const uint8_t *__restrict__ W, const float *__restrict__ scale,
                             float *__restrict__ Y, int nrows, int cs) {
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
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float inv = amax > 0.f ? 448.f / amax : 0.f;
        if (lane == 0) xscale[n] = amax > 0.f ? amax / 448.f : 1.f;
        for (int k = lane; k < K; k += 32) {
            xc[(size_t)n * K + k] = (uint8_t)__nv_cvt_float_to_fp8(X[(size_t)n * K + k] * inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
    __syncthreads();
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    uint8_t *mine = ws + warp * 16 * TILE;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int r = 0; r < 16; ++r) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < nrows) {
                const uint4 *ptr = reinterpret_cast<const uint4 *>(W + ((size_t)row0 + r) * K + tile) + lane;
                v = ld4(ptr, cs);
            }
            *reinterpret_cast<uint4 *>(mine + r * TILE + lane * 16) = v;
        }
        __syncthreads();
        if (row0 < nrows) {
#pragma unroll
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
    const int c0 = t * 2;
    const int c1 = c0 + 1;
    const float s0 = (scale ? scale[row0 + group] : 1.f) * xscale[c0];
    const float s1 = (scale ? scale[row0 + group] : 1.f) * xscale[c1];
    const float s2 = (scale ? scale[row0 + group + 8] : 1.f) * xscale[c0];
    const float s3 = (scale ? scale[row0 + group + 8] : 1.f) * xscale[c1];
    Y[(size_t)c0 * (size_t)nrows + row0 + group] = acc0 * s0;
    Y[(size_t)c1 * (size_t)nrows + row0 + group] = acc1 * s1;
    Y[(size_t)c0 * (size_t)nrows + row0 + group + 8] = acc2 * s2;
    Y[(size_t)c1 * (size_t)nrows + row0 + group + 8] = acc3 * s3;
}

/* Same staging as gemm_fp8_m. The 16 codes in a uint4 are consumed as 8 half2
   FMAs and flushed to fp32, so M=8 stays inside the bandwidth budget without
   holding the whole K reduction in fp16. */
template <int M>
__global__ void gemm_fp8_hfma(const float *__restrict__ X, const uint8_t *__restrict__ W, const float *__restrict__ scale,
                              float *__restrict__ Y, int nrows, int cs) {
    constexpr int K = 2048;
    constexpr int TILE = 512;
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    const uint4 *row = (n < nrows) ? reinterpret_cast<const uint4 *>(W + (size_t)n * (size_t)K) : nullptr;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int i = tid; i < M * TILE; i += nthreads) {
            int m = i / TILE;
            int k = i - m * TILE;
            int u = k & 15;
            int owner = k >> 4;
            xs[(m * 16 + u) * 32 + owner] = X[(size_t)m * K + tile + k];
        }
        __syncthreads();
        if (n < nrows) {
            uint4 v = ld4(row + (tile >> 4) + lane, cs);
            __half2 hacc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) hacc[m] = __floats2half2_rn(0.f, 0.f);
#pragma unroll
            for (int u = 0; u < 16; u += 2) {
                __half2 w = e4m3_pair(v, u);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    __half2 xh = __floats2half2_rn(xs[(m * 16 + u) * 32 + lane], xs[(m * 16 + u + 1) * 32 + lane]);
                    hacc[m] = __hfma2(w, xh, hacc[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float2 p = __half22float2(hacc[m]);
                acc[m] += p.x + p.y;
            }
        }
        __syncthreads();
    }
    if (n >= nrows) return;
    const float s = scale ? scale[n] : 1.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
        if (lane == 0) Y[(size_t)m * (size_t)nrows + n] = a * s;
    }
}

/* K=2048 FP8, several X rows. Stage each 512-K tile as [m][byte][lane] so the
   M-way reuse reads shared memory without a 16-way bank conflict. */
template <int M>
__global__ void gemm_fp8_m(const float *__restrict__ X, const uint8_t *__restrict__ W, const float *__restrict__ scale,
                           float *__restrict__ Y, int nrows, int cs) {
    constexpr int K = 2048;
    constexpr int TILE = 512;
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    const uint4 *row = (n < nrows) ? reinterpret_cast<const uint4 *>(W + (size_t)n * (size_t)K) : nullptr;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int i = tid; i < M * TILE; i += nthreads) {
            int m = i / TILE;
            int k = i - m * TILE;
            int u = k & 15;
            int owner = k >> 4;
            xs[(m * 16 + u) * 32 + owner] = X[(size_t)m * K + tile + k];
        }
        __syncthreads();
        if (n < nrows) {
            uint4 v = ld4(row + (tile >> 4) + lane, cs);
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                float w = e4m3_u4(v, u);
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(xs[(m * 16 + u) * 32 + lane], w, acc[m]);
            }
        }
        __syncthreads();
    }
    if (n >= nrows) return;
    const float s = scale ? scale[n] : 1.f;
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
        if (lane == 0) Y[(size_t)m * (size_t)nrows + n] = a * s;
    }
}

template <int M, bool FP8>
static void launch_fast(const float *X, const void *W, const float *scale, float *Y, int rows, int cols) {
    dim3 block(32, 8);
    int grid = (rows + 7) / 8;
    size_t sh = (size_t)M * (size_t)cols * sizeof(float);
    gemm_fast<M, FP8><<<grid, block, sh>>>(X, W, scale, Y, rows, cols, g_cs);
}

template <int M, bool FP8>
static void launch_fast_idx(const float *X, const void *W, const float *scale, int e, int nexp, float *Y, int rows,
                            int cols) {
    dim3 block(32, 8);
    int grid = (rows + 7) / 8;
    size_t sh = (size_t)M * (size_t)cols * sizeof(float);
    gemm_fast_idx<M, FP8><<<grid, block, sh>>>(X, W, scale, d_idx, e, nexp, Y, rows, cols, g_cs);
}

static void sgemv(int id, int out, int in, const float *x, float *y) {
    if (g_fp8 && T[id].u8 && T[id].scale && (in % 16) == 0) {
        launch_fast<1, true>(x, T[id].u8, T[id].scale, y, out, in);
    } else if (T[id].bf && (in % 8) == 0) {
        launch_fast<1, false>(x, T[id].bf, nullptr, y, out, in);
    } else if (g_f64) {
        sgemv64_k<<<out, 32>>>(T[id].f, x, y, out, in);
    } else {
        sgemv32_k<<<out, 32>>>(T[id].f, x, y, out, in);
    }
}

static void sgemv_idx(int id, int e, int nexp, int out, int in, const float *x, float *y) {
    if (g_fp8 && T[id].u8 && T[id].scale && (in % 16) == 0) {
        launch_fast_idx<1, true>(x, T[id].u8, T[id].scale, e, nexp, y, out, in);
    } else if (T[id].bf && (in % 8) == 0) {
        launch_fast_idx<1, false>(x, T[id].bf, nullptr, e, nexp, y, out, in);
    } else if (g_f64) {
        sgemv64_idx_k<<<out, 32>>>(T[id].f, d_idx, e, nexp, out, in, x, y);
    } else {
        sgemv32_idx_k<<<out, 32>>>(T[id].f, d_idx, e, nexp, out, in, x, y);
    }
}

static void sgemv4(int id, const float *X, float *Y) {
    if (g_fp8 && T[id].u8 && T[id].scale) {
        launch_fast<4, true>(X, T[id].u8, T[id].scale, Y, 2048, 2048);
    } else if (T[id].bf) {
        launch_fast<4, false>(X, T[id].bf, nullptr, Y, 2048, 2048);
    } else if (g_f64) {
        sgemv4_64_k<<<2048, 32>>>(T[id].f, X, Y, 2048, 2048);
    } else {
        sgemv4_32_k<<<2048, 32>>>(T[id].f, X, Y, 2048, 2048);
    }
}

static void combine_and_mix(const float *residual, const float *block, const float *inj_in, int norm_id,
                            int down_id, int up_id, int inj_w_id, float *combined, float *block_out,
                            float *inj_out) {
    combine_k<<<32, 256>>>(residual, block, inj_in, combined);
    grouped_gemma_k<<<4, 32>>>(combined, T[norm_id].f, d_xn);
    sgemv(down_id, 256, 8192, d_xn, d_low);
    if (inj_w_id >= 0 && inj_out) sgemv(inj_w_id, 4, 8192, d_xn, inj_out);
    hc_silu_k<<<1, 256>>>(d_low, 256);
    sgemv(up_id, 8192, 256, d_low, d_hgate);
    gate_mix_k<<<8, 256>>>(d_xn, d_hgate, block_out);
}

static void attention(const float *block, int pos) {
    (void)pos;
    sgemv(ID_Q, 8192, 2048, block, d_qg);
    sgemv(ID_K, 512, 2048, block, d_k);
    sgemv(ID_V, 512, 2048, block, d_v);
    split_qg_k<<<16, 256>>>(d_qg, d_q, d_gate);
    gemma_rows_k<<<16, 32>>>(d_q, T[ID_QN].f, 256);
    gemma_rows_k<<<2, 32>>>(d_k, T[ID_KN].f, 256);
    rope_rows_k<<<16, 32>>>(d_q, 256, d_pos_i, 10000000.f);
    rope_rows_k<<<2, 32>>>(d_k, 256, d_pos_i, 10000000.f);
    if (cache_len >= 65536) return;
    store_kv_k<<<2, 256>>>(d_k, d_v, d_kc, d_vc, d_cache_i);
    bump_i<<<1, 1>>>(d_cache_i);
    attn_out_k<<<16, 256>>>(d_q, d_gate, d_kc, d_vc, d_cache_i, d_heads);
    sgemv(ID_O, 2048, 4096, d_heads, d_attn);
}

template <bool FP8>
__device__ float p5d3_dot(const float* xs, const void* base, const float* scale, int id, int nrows, int row, int kdim, int lane, int cs) {
    const size_t off = ((size_t)id * (size_t)nrows + (size_t)row) * (size_t)kdim;
    float acc = 0.f;
    if constexpr (FP8) {
        const uint4* r = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(base) + off);
        for (int i = lane; i < (kdim / 16); i += 32) {
            uint4 v = ld4(r + i, cs);
            int k0 = i * 16;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc = fmaf(xs[k0 + t], e4m3_u4(v, t), acc);
        }
    } else {
        const uint4* r = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(base) + off);
        for (int i = lane; i < (kdim / 8); i += 32) {
            uint4 v = ld4(r + i, cs);
            int k0 = i * 8;
#pragma unroll
            for (int t = 0; t < 8; ++t) acc = fmaf(xs[k0 + t], bf16_u4(v, t), acc);
        }
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, s);
    float sc = 1.f;
    if constexpr (FP8) sc = scale ? scale[(size_t)id * (size_t)nrows + (size_t)row] : 1.f;
    return acc * sc;
}

template <bool FP8>
__global__ void p5d3_up_silu(const float* X, const void* base, const float* scale, const int* idx, int nexp, float* hid, int cs) {
    constexpr int kdim = 2048;
    constexpr int nrows = 1024;
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    for (int i = tid; i < kdim; i += nthreads) xs[i] = X[i];
    __syncthreads();
    const int e = (int)blockIdx.y;
    const int id = idx[e];
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    if (n >= 512) return;
    float h = 0.f;
    if (id >= 0 && id < nexp) {
        float g = p5d3_dot<FP8>(xs, base, scale, id, nrows, n, kdim, lane, cs);
        float u = p5d3_dot<FP8>(xs, base, scale, id, nrows, n + 512, kdim, lane, cs);
        h = g * (1.f / (1.f + expf(-g))) * u;
    }
    if (lane == 0) hid[(size_t)e * 512 + n] = h;
}

template <bool FP8>
__global__ void p5d3_down(const float* hid, const void* base, const float* scale, const int* idx, int nexp, float* ey, int cs) {
    constexpr int kdim = 512;
    constexpr int nrows = 2048;
    extern __shared__ float xs[];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = blockDim.y * 32;
    const int e = (int)blockIdx.y;
    for (int i = tid; i < kdim; i += nthreads) xs[i] = hid[(size_t)e * kdim + i];
    __syncthreads();
    const int id = idx[e];
    const int n = (int)blockIdx.x * (int)blockDim.y + warp;
    if (n >= nrows) return;
    float a = 0.f;
    if (id >= 0 && id < nexp) a = p5d3_dot<FP8>(xs, base, scale, id, nrows, n, kdim, lane, cs);
    if (lane == 0) ey[(size_t)e * nrows + n] = a;
}

__global__ void p5d3_wsum(float* y, const float* ey, const float* w) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2048) return;
    float a = 0.f;
    for (int e = 0; e < 8; ++e) a += w[e] * ey[(size_t)e * 2048 + i];
    y[i] = a;
}

__global__ void p5d3_topk(const float* logits, int n, int* idx, float* w) {
    __shared__ float probs[256];
    __shared__ int used[256];
    __shared__ float rval[256];
    __shared__ int ridx[256];
    int tx = threadIdx.x;
    float mine = tx < n ? logits[tx] : -1.0e30f;
    rval[tx] = mine;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) rval[tx] = fmaxf(rval[tx], rval[tx + s]);
        __syncthreads();
    }
    float m = rval[0];
    float e = tx < n ? expf(logits[tx] - m) : 0.f;
    rval[tx] = e;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) rval[tx] += rval[tx + s];
        __syncthreads();
    }
    float inv = rval[0] > 0.f ? 1.f / rval[0] : 0.f;
    if (tx < n) probs[tx] = e * inv;
    if (tx < n) used[tx] = 0;
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        float v = (tx < n && !used[tx]) ? probs[tx] : -1.f;
        rval[tx] = v;
        ridx[tx] = tx;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tx < s) {
                float a = rval[tx], b = rval[tx + s];
                int ia = ridx[tx], ib = ridx[tx + s];
                if (b > a || (b == a && ib < ia)) { rval[tx] = b; ridx[tx] = ib; }
            }
            __syncthreads();
        }
        if (tx == 0) {
            idx[r] = ridx[0];
            w[r] = rval[0];
            used[ridx[0]] = 1;
        }
        __syncthreads();
    }
    if (tx == 0) {
        float acc = 0.f;
        for (int r = 0; r < 8; ++r) acc += w[r];
        float rinv = acc > 0.f ? 1.f / acc : 0.f;
        for (int r = 0; r < 8; ++r) w[r] *= rinv;
    }
}

static void p5d3_moe_fast(const float* x, float* y) {
    const bool fp8 = g_fp8 && T[ID_GATE_UP].u8 && T[ID_GATE_UP].scale && T[ID_DOWN].u8 && T[ID_DOWN].scale;
    dim3 block(32, 8);
    if (fp8) {
        p5d3_up_silu<true><<<dim3(64, 8), block, 2048 * sizeof(float)>>>(x, T[ID_GATE_UP].u8, T[ID_GATE_UP].scale, d_idx, 256, d_hid8, g_cs);
        p5d3_down<true><<<dim3(256, 8), block, 512 * sizeof(float)>>>(d_hid8, T[ID_DOWN].u8, T[ID_DOWN].scale, d_idx, 256, d_ey8, g_cs);
    } else {
        p5d3_up_silu<false><<<dim3(64, 8), block, 2048 * sizeof(float)>>>(x, T[ID_GATE_UP].bf, nullptr, d_idx, 256, d_hid8, g_cs);
        p5d3_down<false><<<dim3(256, 8), block, 512 * sizeof(float)>>>(d_hid8, T[ID_DOWN].bf, nullptr, d_idx, 256, d_ey8, g_cs);
    }
    p5d3_wsum<<<8, 256>>>(y, d_ey8, d_topw);
}

static void moe(const float *x, float *y) {
    sgemv(ID_ROUTER, 256, 2048, x, d_logits);
    p5d3_topk<<<1, 256>>>(d_logits, 256, d_idx, d_topw);
    if ((g_fp8 && T[ID_GATE_UP].u8 && T[ID_DOWN].u8) || (T[ID_GATE_UP].bf && T[ID_DOWN].bf)) {
        p5d3_moe_fast(x, y);
    } else {
        ck(cudaMemsetAsync(y, 0, 2048 * sizeof(float), 0), "memset moe");
        for (int e = 0; e < 8; e++) {
            sgemv_idx(ID_GATE_UP, e, 256, 1024, 2048, x, d_gu);
            silu_mul_packed_k<<<2, 256>>>(d_gu, d_hidden);
            sgemv_idx(ID_DOWN, e, 256, 2048, 512, d_hidden, d_ey);
            axpy_k<<<8, 256>>>(y, d_ey, d_topw, e, 2048);
        }
    }
    sgemv(ID_S_GATE, 512, 2048, x, d_sgate);
    sgemv(ID_S_UP, 512, 2048, x, d_sup);
    silu_mul_sep_k<<<2, 256>>>(d_sgate, d_sup, d_sh);
    sgemv(ID_S_DOWN, 2048, 512, d_sh, d_ey);
    sgemv(ID_SHARED_GATE, 1, 2048, x, d_sg);
    add_sig_k<<<8, 256>>>(y, d_ey, d_sg, 2048);
}

static void copy_f(float *host, const float *dev, int n) {
    if (!host) return;
    ck(cudaMemcpy(host, dev, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost), "D2H f");
}

static int draft_body(const float *d_multi_in, const float *d_embed_in, int pos, StageHost *dbg) {
    if (!g_ready) return 1;
    if (cache_len >= 65536) return 3;
    gemma_k<<<1, 32>>>(d_embed_in, T[ID_PRE_EMB].f, d_emb_tmp, 2048);
    sgemv(ID_FC_EMB, 2048, 2048, d_emb_tmp, d_emb2);
    if (dbg) copy_f(dbg->emb_fc, d_emb2, 2048);

    gemma_k<<<1, 32>>>(d_multi_in, T[ID_PRE_HID].f, d_hid, 8192);
    sgemv4(ID_FC_HID, d_hid, d_hid2);
    if (dbg) copy_f(dbg->hid_fc, d_hid2, 8192);

    combine_and_mix(d_hid2, d_emb2, nullptr, ID_ATTN_NORM, ID_ATTN_DOWN, ID_ATTN_UP, ID_ATTN_INJ, d_comb,
                    d_block, d_inj);
    if (dbg) {
        copy_f(dbg->attn_combined, d_comb, 8192);
        copy_f(dbg->attn_block, d_block, 2048);
        copy_f(dbg->attn_inj, d_inj, 4);
    }
    attention(d_block, pos);
    if (dbg) copy_f(dbg->attn_out, d_attn, 2048);

    combine_and_mix(d_comb, d_attn, d_inj, ID_MLP_NORM, ID_MLP_DOWN, ID_MLP_UP, ID_MLP_INJ, d_comb2, d_block2,
                    d_inj2);
    if (dbg) {
        copy_f(dbg->mlp_combined, d_comb2, 8192);
        copy_f(dbg->mlp_block, d_block2, 2048);
        copy_f(dbg->mlp_inj, d_inj2, 4);
    }
    moe(d_block2, d_moe);
    if (dbg) {
        copy_f(dbg->moe, d_moe, 2048);
        copy_f(dbg->logits, d_logits, 256);
        ck(cudaMemcpy(dbg->idx, d_idx, 8 * sizeof(int), cudaMemcpyDeviceToHost), "D2H idx");
        copy_f(dbg->topw, d_topw, 8);
    }
    combine_and_mix(d_comb2, d_moe, d_inj2, ID_MIX_NORM, ID_MIX_DOWN, ID_MIX_UP, -1, d_multi, d_sample, nullptr);
    if (dbg) {
        copy_f(dbg->sample, d_sample, 2048);
        copy_f(dbg->multi, d_multi, 8192);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "draft launch: %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

extern "C" int mtp_meminfo(unsigned long long *free_b, unsigned long long *total_b) {
    ck(cudaSetDevice(0), "set device");
    size_t f = 0, t = 0;
    cudaError_t e = cudaMemGetInfo(&f, &t);
    if (e != cudaSuccess) return (int)e;
    *free_b = (unsigned long long)f;
    *total_b = (unsigned long long)t;
    return 0;
}

extern "C" int mtp_init(void) {
    ck(cudaSetDevice(0), "set device");
    ck(cudaDeviceSetLimit(cudaLimitStackSize, 16384), "stack");
    d_emb_tmp = alloc_f(2048);
    d_emb2 = alloc_f(2048);
    d_hid = alloc_f(8192);
    d_hid2 = alloc_f(8192);
    d_xn = alloc_f(8192);
    d_comb = alloc_f(8192);
    d_comb2 = alloc_f(8192);
    d_block = alloc_f(2048);
    d_block2 = alloc_f(2048);
    d_inj = alloc_f(4);
    d_inj2 = alloc_f(4);
    d_qg = alloc_f(8192);
    d_q = alloc_f(4096);
    d_gate = alloc_f(4096);
    d_k = alloc_f(512);
    d_v = alloc_f(512);
    d_heads = alloc_f(4096);
    d_attn = alloc_f(2048);
    d_low = alloc_f(256);
    d_hgate = alloc_f(8192);
    d_logits = alloc_f(256);
    ck(cudaMalloc(&d_idx, 8 * sizeof(int)), "idx");
    d_topw = alloc_f(8);
    d_gu = alloc_f(1024);
    d_hidden = alloc_f(512);
    d_sgate = alloc_f(512);
    d_sup = alloc_f(512);
    d_sh = alloc_f(512);
    d_ey = alloc_f(2048);
    d_moe = alloc_f(2048);
    d_sample = alloc_f(2048);
    d_multi = alloc_f(8192);
    d_sg = alloc_f(1);
    d_kc = alloc_f(65536 * 512);
    d_vc = alloc_f(65536 * 512);
    d_in_multi = alloc_f(8192);
    d_in_embed = alloc_f(2048);
    d_pos_i = nullptr;
    ck(cudaMalloc(&d_pos_i, sizeof(int)), "pos i");
    ck(cudaMalloc(&d_cache_i, sizeof(int)), "cache i");
    d_hid8 = alloc_f(8 * 512);
    d_ey8 = alloc_f(8 * 2048);
    ck(cudaMalloc(&d_chain_tok, sizeof(int)), "chain tok");
    ck(cudaMalloc(&d_chain_toks, 8 * sizeof(int)), "chain toks");

    g_ready = 1;
    return 0;
}

extern "C" void mtp_set_acc64(int on) { g_f64 = on ? 1 : 0; }

extern "C" void mtp_set_streaming(int on) { g_cs = on ? 1 : 0; }

extern "C" int mtp_upload_bf16(int id, const uint16_t *host, size_t n) {
    if (id < 0 || id >= ID_COUNT || n == 0) return 1;
    uint16_t *d = nullptr;
    cudaError_t e = cudaMalloc(&d, n * sizeof(uint16_t));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc bf16 id %d: %s\n", id, cudaGetErrorString(e));
        return 2;
    }
    e = cudaMemcpy(d, host, n * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        cudaFree(d);
        return 2;
    }
    float *f = nullptr;
    e = cudaMalloc(&f, n * sizeof(float));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc f32 id %d n %zu: %s\n", id, n, cudaGetErrorString(e));
        cudaFree(d);
        return 2;
    }
    size_t threads = 256;
    size_t blocks = (n + threads - 1) / threads;
    bf16_to_f32_k<<<blocks, threads>>>(d, f, n);
    ck(cudaGetLastError(), "bf16 convert launch");
    ck(cudaDeviceSynchronize(), "bf16 convert sync");
    T[id].bf = d;
    T[id].f = f;
    T[id].n = n;
    std::fprintf(stderr, "uploaded id %d elems %zu\n", id, n);
    return 0;
}

extern "C" int mtp_enable_fp8(void) {
    for (int id = 0; id < ID_COUNT; id++) {
        if (!T[id].bf || T[id].n == 0) continue;
        int cols = cols_of(id);
        if (cols <= 0 || (T[id].n % (size_t)cols) != 0 || (cols % 16) != 0) continue;
        int rows = (int)(T[id].n / (size_t)cols);
        if (!T[id].u8) {
            cudaError_t e = cudaMalloc(&T[id].u8, T[id].n);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "fp8 malloc id %d: %s\n", id, cudaGetErrorString(e));
                return 2;
            }
        }
        if (!T[id].scale) {
            cudaError_t e = cudaMalloc(&T[id].scale, (size_t)rows * sizeof(float));
            if (e != cudaSuccess) {
                std::fprintf(stderr, "fp8 scale id %d: %s\n", id, cudaGetErrorString(e));
                return 2;
            }
        }
        quant_rows_e4m3<<<rows, 256>>>(T[id].bf, T[id].u8, T[id].scale, cols);
        ck(cudaGetLastError(), "fp8 quant");
    }
    ck(cudaDeviceSynchronize(), "fp8 sync");
    g_fp8 = 1;
    return 0;
}

extern "C" void mtp_disable_fp8(void) { g_fp8 = 0; }

extern "C" int mtp_reset_cache(void) {
    cache_len = 0;
    return 0;
}

extern "C" int mtp_selftest(double *max_abs) {
    const int out = 32, in = 64;
    float *hW = (float *)std::malloc(sizeof(float) * out * in);
    float *hx = (float *)std::malloc(sizeof(float) * in);
    float *hy = (float *)std::malloc(sizeof(float) * out);
    float *hg = (float *)std::malloc(sizeof(float) * out);
    for (int i = 0; i < out * in; i++) hW[i] = ((i * 17) % 100) / 50.f - 1.f;
    for (int i = 0; i < in; i++) hx[i] = ((i * 3) % 20) / 10.f - 1.f;
    for (int r = 0; r < out; r++) {
        double acc = 0;
        for (int k = 0; k < in; k++) acc += (double)hW[r * in + k] * (double)hx[k];
        hy[r] = (float)acc;
    }
    float *dW = nullptr, *dx = nullptr, *dy = nullptr;
    ck(cudaMalloc(&dW, sizeof(float) * out * in), "st W");
    ck(cudaMalloc(&dx, sizeof(float) * in), "st x");
    ck(cudaMalloc(&dy, sizeof(float) * out), "st y");
    ck(cudaMemcpy(dW, hW, sizeof(float) * out * in, cudaMemcpyHostToDevice), "st H2D W");
    ck(cudaMemcpy(dx, hx, sizeof(float) * in, cudaMemcpyHostToDevice), "st H2D x");
    sgemv32_k<<<out, 32>>>(dW, dx, dy, out, in);
    ck(cudaDeviceSynchronize(), "st sync");
    ck(cudaMemcpy(hg, dy, sizeof(float) * out, cudaMemcpyDeviceToHost), "st D2H");
    double m = 0;
    for (int r = 0; r < out; r++) {
        double d = std::fabs((double)hg[r] - (double)hy[r]);
        if (d > m) m = d;
    }
    *max_abs = m;
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    std::free(hW);
    std::free(hx);
    std::free(hy);
    std::free(hg);
    return m < 1e-4 ? 0 : 1;
}


__global__ void gemma_batch_k(const float* x, const float* w, float* y, int cols) {
    int r = (int)blockIdx.x;
    const float* row = x + (size_t)r * (size_t)cols;
    float* out = y + (size_t)r * (size_t)cols;
    float acc = 0.f;
    for (int i = (int)threadIdx.x; i < cols; i += 32) acc += row[i] * row[i];
    acc = warp_sum_f(acc);
    float inv = rsqrtf(acc / (float)cols + 1e-6f);
    for (int i = (int)threadIdx.x; i < cols; i += 32) out[i] = row[i] * inv * (1.f + w[i]);
}

extern "C" int qwen4_dense_bf16_mnk(const float* x, const unsigned short* w, float* y, int M, int N, int K);

static float* b_ein = nullptr;
static float* b_hin = nullptr;
static float* b_et = nullptr;
static float* b_ht = nullptr;
static float* b_e2 = nullptr;
static float* b_h2 = nullptr;
static int b_cap = 0;
static int g_fc_mode = -1;

static void grow_batch(int m) {
    if (m <= b_cap) return;
    if (b_ein) cudaFree(b_ein);
    if (b_hin) cudaFree(b_hin);
    if (b_et) cudaFree(b_et);
    if (b_ht) cudaFree(b_ht);
    if (b_e2) cudaFree(b_e2);
    if (b_h2) cudaFree(b_h2);
    b_ein = alloc_f((size_t)m * 2048);
    b_et = alloc_f((size_t)m * 2048);
    b_e2 = alloc_f((size_t)m * 2048);
    b_hin = alloc_f((size_t)m * 8192);
    b_ht = alloc_f((size_t)m * 8192);
    b_h2 = alloc_f((size_t)m * 8192);
    b_cap = m;
}

static int kv_only(const float* d_multi_in, const float* d_embed_in, int pos) {
    if (cache_len >= 65536) return 3;
    gemma_k<<<1, 32>>>(d_embed_in, T[ID_PRE_EMB].f, d_emb_tmp, 2048);
    sgemv(ID_FC_EMB, 2048, 2048, d_emb_tmp, d_emb2);
    gemma_k<<<1, 32>>>(d_multi_in, T[ID_PRE_HID].f, d_hid, 8192);
    sgemv4(ID_FC_HID, d_hid, d_hid2);
    combine_and_mix(d_hid2, d_emb2, nullptr, ID_ATTN_NORM, ID_ATTN_DOWN, ID_ATTN_UP, ID_ATTN_INJ, d_comb, d_block, d_inj);
    sgemv(ID_K, 512, 2048, d_block, d_k);
    sgemv(ID_V, 512, 2048, d_block, d_v);
    gemma_rows_k<<<2, 32>>>(d_k, T[ID_KN].f, 256);
    set_i<<<1, 1>>>(d_pos_i, pos);
    set_i<<<1, 1>>>(d_cache_i, cache_len);
    rope_rows_k<<<2, 32>>>(d_k, 256, d_pos_i, 10000000.f);
    store_kv_k<<<2, 256>>>(d_k, d_v, d_kc, d_vc, d_cache_i);
    cache_len += 1;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_only %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

static int kv_from_rows(int pos) {
    if (cache_len >= 65536) return 3;
    combine_and_mix(d_hid2, d_emb2, nullptr, ID_ATTN_NORM, ID_ATTN_DOWN, ID_ATTN_UP, ID_ATTN_INJ, d_comb, d_block, d_inj);
    sgemv(ID_K, 512, 2048, d_block, d_k);
    sgemv(ID_V, 512, 2048, d_block, d_v);
    gemma_rows_k<<<2, 32>>>(d_k, T[ID_KN].f, 256);
    set_i<<<1, 1>>>(d_pos_i, pos);
    set_i<<<1, 1>>>(d_cache_i, cache_len);
    rope_rows_k<<<2, 32>>>(d_k, 256, d_pos_i, 10000000.f);
    store_kv_k<<<2, 256>>>(d_k, d_v, d_kc, d_vc, d_cache_i);
    cache_len += 1;
    return 0;
}

static int fc_chunk(const float* h_multi, const float* h_embed, int n) {
    grow_batch(n);
    ck(cudaMemcpy(b_ein, h_embed, (size_t)n * 2048 * sizeof(float), cudaMemcpyHostToDevice), "kv emb");
    ck(cudaMemcpy(b_hin, h_multi, (size_t)n * 8192 * sizeof(float), cudaMemcpyHostToDevice), "kv hid");
    gemma_batch_k<<<n, 32>>>(b_ein, T[ID_PRE_EMB].f, b_et, 2048);
    gemma_batch_k<<<n, 32>>>(b_hin, T[ID_PRE_HID].f, b_ht, 8192);
    int rc = qwen4_dense_bf16_mnk(b_et, (const unsigned short*)T[ID_FC_EMB].bf, b_e2, n, 2048, 2048);
    if (rc) return rc;
    rc = qwen4_dense_bf16_mnk(b_ht, (const unsigned short*)T[ID_FC_HID].bf, b_h2, n * 4, 2048, 2048);
    return rc;
}

extern "C" int mtp_prefill_kv_batch(const float* h_multi, const float* h_embed, int pos0, int M) {
    if (!g_ready) return 1;
    if (M < 1) return 0;
    if (cache_len + M > 65536) return 3;
    int use_lt = 0;
    if (g_fc_mode != 0 && T[ID_FC_EMB].bf && T[ID_FC_HID].bf && M >= 64) use_lt = 1;
    if (!use_lt) {
        for (int i = 0; i < M; i++) {
            ck(cudaMemcpy(d_in_multi, h_multi + (size_t)i * 8192, 8192 * sizeof(float), cudaMemcpyHostToDevice), "kv m");
            ck(cudaMemcpy(d_in_embed, h_embed + (size_t)i * 2048, 2048 * sizeof(float), cudaMemcpyHostToDevice), "kv e");
            int rc = kv_only(d_in_multi, d_in_embed, pos0 + i);
            if (rc) return rc;
        }
        ck(cudaDeviceSynchronize(), "kv sync");
        std::fprintf(stderr, "MTP_KV_BATCH %d mode sgemv\n", M);
        return 0;
    }
    const int chunk = 64;
    int cache0 = cache_len;
    int rc = fc_chunk(h_multi, h_embed, chunk);
    if (rc) {
        std::fprintf(stderr, "MTP_FC_LT rc %d fallback\n", rc);
        g_fc_mode = 0;
        cache_len = cache0;
        return mtp_prefill_kv_batch(h_multi, h_embed, pos0, M);
    }
    if (g_fc_mode < 0) {
        ck(cudaMemcpy(d_in_embed, h_embed, 2048 * sizeof(float), cudaMemcpyHostToDevice), "cmp e");
        gemma_k<<<1, 32>>>(d_in_embed, T[ID_PRE_EMB].f, d_emb_tmp, 2048);
        sgemv(ID_FC_EMB, 2048, 2048, d_emb_tmp, d_emb2);
        ck(cudaDeviceSynchronize(), "cmp sync");
        float h1[2048], h2[2048];
        ck(cudaMemcpy(h1, d_emb2, sizeof(h1), cudaMemcpyDeviceToHost), "cmp d2h1");
        ck(cudaMemcpy(h2, b_e2, sizeof(h2), cudaMemcpyDeviceToHost), "cmp d2h2");
        float mx = 0.f;
        for (int i = 0; i < 2048; i++) {
            float d = h1[i] - h2[i];
            if (d < 0) d = -d;
            if (d > mx) mx = d;
        }
        g_fc_mode = (mx < 1e-2f) ? 1 : 0;
        std::fprintf(stderr, "MTP_FC_DIFF %.6g mode %d\n", mx, g_fc_mode);
        if (!g_fc_mode) {
            cache_len = cache0;
            return mtp_prefill_kv_batch(h_multi, h_embed, pos0, M);
        }
    }
    int done = 0;
    while (done < M) {
        int n = M - done;
        if (n > chunk) n = chunk;
        if (n < 64) {
            for (int i = 0; i < n; i++) {
                ck(cudaMemcpy(d_in_multi, h_multi + (size_t)(done + i) * 8192, 8192 * sizeof(float), cudaMemcpyHostToDevice), "tail m");
                ck(cudaMemcpy(d_in_embed, h_embed + (size_t)(done + i) * 2048, 2048 * sizeof(float), cudaMemcpyHostToDevice), "tail e");
                int trc = kv_only(d_in_multi, d_in_embed, pos0 + done + i);
                if (trc) return trc;
            }
            break;
        }
        if (done > 0) {
            rc = fc_chunk(h_multi + (size_t)done * 8192, h_embed + (size_t)done * 2048, n);
            if (rc) return rc;
        }
        for (int i = 0; i < n; i++) {
            ck(cudaMemcpy(d_emb2, b_e2 + (size_t)i * 2048, 2048 * sizeof(float), cudaMemcpyDeviceToDevice), "row e");
            ck(cudaMemcpy(d_hid2, b_h2 + (size_t)i * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice), "row h");
            kv_from_rows(pos0 + done + i);
        }
        done += n;
    }
    ck(cudaDeviceSynchronize(), "kv lt sync");
    std::fprintf(stderr, "MTP_KV_BATCH %d mode cublaslt\n", M);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}


static int p5d3_launch_body(const float* d_multi_in, const float* d_embed_in, int pos, StageHost* dbg) {
    if (dbg || g_draft_graph == 0) return draft_body(d_multi_in, d_embed_in, pos, dbg);
    if (g_draft_graph < 0) {
        cudaGraph_t graph;
        cudaError_t e = cudaStreamBeginCapture(0, cudaStreamCaptureModeRelaxed);
        if (e == cudaSuccess) {
            draft_body(d_multi_in, d_embed_in, pos, nullptr);
            e = cudaStreamEndCapture(0, &graph);
        }
        if (e == cudaSuccess) {
            e = cudaGraphInstantiate(&g_draft_exec, graph, 0);
            cudaGraphDestroy(graph);
        }
        if (e == cudaSuccess) {
            g_draft_graph = 1;
            std::fprintf(stderr, "MTP_GRAPH 1\n");
            ck(cudaGraphLaunch(g_draft_exec, 0), "mtp graph");
            return 0;
        }
        g_draft_graph = 0;
        std::fprintf(stderr, "MTP_GRAPH 0 %s\n", cudaGetErrorString(e));
        cudaGetLastError();
        return draft_body(d_multi_in, d_embed_in, pos, nullptr);
    }
    ck(cudaGraphLaunch(g_draft_exec, 0), "mtp graph replay");
    return 0;
}

static int draft_core(const float* d_multi_in, const float* d_embed_in, int pos, StageHost* dbg) {
    if (!g_ready) return 1;
    if (cache_len >= 65536) return 3;
    set_i<<<1, 1>>>(d_pos_i, pos);
    set_i<<<1, 1>>>(d_cache_i, cache_len);
    int rc = p5d3_launch_body(d_multi_in, d_embed_in, pos, dbg);
    if (rc) return rc;
    cache_len += 1;
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "draft launch: %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

__global__ void p5d3_gather(const __nv_bfloat16* table, int row, int dim, float* dst) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim && row >= 0) dst[i] = __bfloat162float(table[(size_t)row * dim + i]);
}

__global__ void p5d3_gather_tok(const __nv_bfloat16* table, const int* tok, int rows, int dim, float* dst) {
    int row = *tok;
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim && row >= 0 && row < rows) dst[i] = __bfloat162float(table[(size_t)row * dim + i]);
}

extern "C" int mtp_set_embed_bf16(const uint16_t* host, int rows, int dim) {
    if (!host || rows < 1 || dim != 2048) return 2;
    if (d_embed_tab) cudaFree(d_embed_tab);
    size_t n = (size_t)rows * (size_t)dim * sizeof(__nv_bfloat16);
    cudaError_t e = cudaMalloc(&d_embed_tab, n);
    if (e != cudaSuccess) return 3;
    e = cudaMemcpy(d_embed_tab, host, n, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return 4;
    embed_rows = rows;
    std::fprintf(stderr, "MTP_EMBED rows %d\n /* p5d3_chain */", rows);
    return 0;
}

extern "C" void qwen4_lm_argmax_dev(void* persist, const float* sample, int* tok_dev);

extern "C" int mtp_draft_chain(void* persist, const float* d_multi_src, int token, int pos, int n, int* h_toks) {
    if (!g_ready || !d_embed_tab || !d_multi_src || !h_toks || n < 1 || n > 8) return 2;
    ck(cudaMemcpyAsync(d_in_multi, d_multi_src, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, 0), "chain multi");
    p5d3_gather<<<8, 256>>>(d_embed_tab, token, 2048, d_in_embed);
    for (int s = 0; s < n; ++s) {
        int rc = draft_core(d_in_multi, d_in_embed, pos + s, nullptr);
        if (rc) return rc;
        qwen4_lm_argmax_dev(persist, d_sample, d_chain_tok);
        ck(cudaMemcpyAsync(d_chain_toks + s, d_chain_tok, sizeof(int), cudaMemcpyDeviceToDevice, 0), "chain tok");
        p5d3_gather_tok<<<8, 256>>>(d_embed_tab, d_chain_tok, embed_rows, 2048, d_in_embed);
        ck(cudaMemcpyAsync(d_in_multi, d_multi, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, 0), "chain next");
    }
    ck(cudaMemcpy(h_toks, d_chain_toks, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost), "chain d2h");
    return 0;
}

extern "C" int mtp_draft(const float *h_multi, const float *h_embed, int pos, StageHost *dbg) {
    ck(cudaMemcpy(d_in_multi, h_multi, 8192 * sizeof(float), cudaMemcpyHostToDevice), "H2D multi");
    ck(cudaMemcpy(d_in_embed, h_embed, 2048 * sizeof(float), cudaMemcpyHostToDevice), "H2D embed");
    int rc = draft_core(d_in_multi, d_in_embed, pos, dbg);
    if (rc) return rc;
    if (dbg) ck(cudaDeviceSynchronize(), "draft sync");
    return 0;
}

extern "C" int mtp_bench(const float *h_multi, const float *h_embed, int warmup, int iters, double *us) {
    ck(cudaMemcpy(d_in_multi, h_multi, 8192 * sizeof(float), cudaMemcpyHostToDevice), "bench H2D m");
    ck(cudaMemcpy(d_in_embed, h_embed, 2048 * sizeof(float), cudaMemcpyHostToDevice), "bench H2D e");
    for (int i = 0; i < warmup; i++) {
        cache_len = 0;
        int rc = draft_core(d_in_multi, d_in_embed, 0, nullptr);
        if (rc) return rc;
    }
    ck(cudaDeviceSynchronize(), "bench warmup");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "ev a");
    ck(cudaEventCreate(&b), "ev b");
    ck(cudaEventRecord(a, 0), "rec a");
    for (int i = 0; i < iters; i++) {
        cache_len = 0;
        int rc = draft_core(d_in_multi, d_in_embed, 0, nullptr);
        if (rc) return rc;
    }
    ck(cudaEventRecord(b, 0), "rec b");
    ck(cudaEventSynchronize(b), "sync b");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
    *us = (double)ms * 1000.0 / (double)iters;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "bench: %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

extern "C" int mtp_bench_lmhead_ex(int m, int streaming, int warmup, int iters, double *us, double *gbps) {
    if (m != 1 && m != 4 && m != 7 && m != 8) return 1;
    const int out = 248320;
    const int in = 2048;
    size_t bytes = (size_t)out * (size_t)in;
    uint8_t *W = nullptr;
    float *scale = nullptr;
    float *x = nullptr;
    float *y = nullptr;
    cudaError_t e = cudaMalloc(&W, bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "lmhead malloc: %s\n", cudaGetErrorString(e));
        return 2;
    }
    ck(cudaMalloc(&scale, (size_t)out * sizeof(float)), "lm scale");
    const int xrows = (m == 1) ? 1 : 8;
    const int valid = (m == 7) ? 7 : m;
    ck(cudaMalloc(&x, (size_t)xrows * in * sizeof(float)), "lm x");
    ck(cudaMalloc(&y, (size_t)xrows * out * sizeof(float)), "lm y");
    ck(cudaMemset(x, 0, (size_t)xrows * in * sizeof(float)), "lm x zero");
    fill_f32_k<<<(unsigned)(((size_t)valid * in + 255) / 256), 256>>>(x, (size_t)valid * in, 0.01f);
    fill_f32_k<<<(unsigned)((out + 255) / 256), 256>>>(scale, (size_t)out, 1.f);
    ck(cudaMemset(W, 0x38, bytes), "lm fill bytes");
    ck(cudaDeviceSynchronize(), "lm fill");
    int saved = g_cs;
    g_cs = streaming ? 1 : 0;
    auto launch = [&]() {
        if (m == 1) {
            launch_fast<1, true>(x, W, scale, y, out, in);
        } else {
            dim3 block(32, 4);
            constexpr int sh = 8 * 2048 + 4 * 16 * 512;
            cudaFuncSetAttribute(gemm_fp8_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, sh);
            gemm_fp8_mma<<<out / 64, block, sh>>>(x, W, scale, y, out, g_cs);
        }
    };
    if (m > 1) {
        launch_fast<1, true>(x, W, scale, y, out, in);
        ck(cudaDeviceSynchronize(), "lm ref");
        float ref = 0.f, got = 0.f;
        ck(cudaMemcpy(&ref, y + 123, sizeof(float), cudaMemcpyDeviceToHost), "lm ref d2h");
        launch();
        ck(cudaDeviceSynchronize(), "lm chk");
        ck(cudaMemcpy(&got, y + 123, sizeof(float), cudaMemcpyDeviceToHost), "lm chk d2h");
        float diff = fabsf(ref - got);
        if (!(diff <= 1e-2f * fmaxf(1.f, fabsf(ref)))) {
            std::fprintf(stderr, "lmhead M=%d mismatch ref=%g got=%g\n", m, ref, got);
            g_cs = saved;
            cudaFree(W);
            cudaFree(scale);
            cudaFree(x);
            cudaFree(y);
            return 3;
        }
    }
    for (int i = 0; i < warmup; i++) launch();
    ck(cudaDeviceSynchronize(), "lm warmup");
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "lm ev");
    ck(cudaEventCreate(&b), "lm ev");
    ck(cudaEventRecord(a, 0), "lm rec");
    for (int i = 0; i < iters; i++) launch();
    ck(cudaEventRecord(b, 0), "lm rec b");
    ck(cudaEventSynchronize(b), "lm sync");
    float ms = 0.f;
    ck(cudaEventElapsedTime(&ms, a, b), "lm elapsed");
    *us = (double)ms * 1000.0 / (double)iters;
    double seconds = *us * 1e-6;
    *gbps = seconds > 0.0 ? ((double)bytes / 1e9) / seconds : 0.0;
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    if (m == 8) {
        fill_varied_k<<<(unsigned)((bytes + 255) / 256), 256>>>(W, x, bytes, (size_t)xrows * in);
        ck(cudaDeviceSynchronize(), "varied fill");
        launch_fast<1, true>(x, W, scale, y, out, in);
        ck(cudaDeviceSynchronize(), "varied ref");
        float href[8], hgot[8];
        int rowsamp[8] = {0, 123, 1000, 4096, 20000, 100000, 200000, 248319};
        for (int i = 0; i < 8; ++i)
            ck(cudaMemcpy(href + i, y + rowsamp[i], sizeof(float), cudaMemcpyDeviceToHost), "varied ref d2h");
        launch();
        ck(cudaDeviceSynchronize(), "varied mma");
        for (int i = 0; i < 8; ++i)
            ck(cudaMemcpy(hgot + i, y + rowsamp[i], sizeof(float), cudaMemcpyDeviceToHost), "varied mma d2h");
        float max_abs = 0.f, max_rel = 0.f;
        for (int i = 0; i < 8; ++i) {
            float d = fabsf(href[i] - hgot[i]);
            max_abs = fmaxf(max_abs, d);
            max_rel = fmaxf(max_rel, d / fmaxf(1.f, fabsf(href[i])));
        }
        std::fprintf(stderr, "lmhead varied max_abs=%.6g max_rel=%.6g ref0=%.6g got0=%.6g\n", max_abs, max_rel, href[0],
                     hgot[0]);
    }
    g_cs = saved;
    cudaFree(W);
    cudaFree(scale);
    cudaFree(x);
    cudaFree(y);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "lmhead: %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

extern "C" int mtp_bench_lmhead(int warmup, int iters, double *us) {
    double gbps = 0.0;
    return mtp_bench_lmhead_ex(1, 1, warmup, iters, us, &gbps);
}

extern "C" int mtp_copy_sample_multi(float *sample, float *multi) {
    ck(cudaMemcpy(sample, d_sample, 2048 * sizeof(float), cudaMemcpyDeviceToHost), "sample D2H");
    ck(cudaMemcpy(multi, d_multi, 8192 * sizeof(float), cudaMemcpyDeviceToHost), "multi D2H");
    return 0;
}

extern "C" int mtp_cache_len(void) { return cache_len; }

extern "C" void mtp_cache_set(int n) {
    if (n < 0) n = 0;
    if (n > 65536) n = 65536;
    cache_len = n;
}

extern "C" int mtp_prefix_bytes(void) {
    int n = cache_len;
    if (n < 0) n = 0;
    if (n > 65536) n = 65536;
    return 4 + n * 512 * 2 * (int)sizeof(float);
}
extern "C" int mtp_prefix_save(void* host) {
    if (!host) return 2;
    int n = cache_len;
    if (n < 0) n = 0;
    if (n > 65536) n = 65536;
    ((int*)host)[0] = n;
    if (n == 0) return 0;
    char* p = (char*)host + 4;
    ck(cudaMemcpy(p, d_kc, (size_t)n * 512 * sizeof(float), cudaMemcpyDeviceToHost), "mtp prefix k");
    ck(cudaMemcpy(p + (size_t)n * 512 * sizeof(float), d_vc, (size_t)n * 512 * sizeof(float), cudaMemcpyDeviceToHost), "mtp prefix v");
    return 0;
}
extern "C" int mtp_prefix_load(const void* host) {
    if (!host) return 2;
    int n = ((const int*)host)[0];
    if (n < 0 || n > 65536) return 3;
    if (n > 0) {
        const char* p = (const char*)host + 4;
        ck(cudaMemcpy(d_kc, p, (size_t)n * 512 * sizeof(float), cudaMemcpyHostToDevice), "mtp prefix lk");
        ck(cudaMemcpy(d_vc, p + (size_t)n * 512 * sizeof(float), (size_t)n * 512 * sizeof(float), cudaMemcpyHostToDevice), "mtp prefix lv");
    }
    cache_len = n;
    return 0;
}
