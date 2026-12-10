#include "vendor/qwen4_kernels.h"

extern "C" int qwen4_nvfp4_swizzle_inplace(unsigned char* w, int E, int N, int K);
extern "C" int qwen4_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K);
extern "C" int qwen4_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K);
extern "C" int qwen4_launch_hc_wide(const Qwen4HcParams* params);
extern "C" int qwen4_tf_moe_prepare(int layer, unsigned char* gw, unsigned char* gs, float* gts,
    unsigned char* uw, unsigned char* us, float* uts, unsigned char* dw, unsigned char* ds, float* dts);
extern "C" int qwen4_tf_moe(int layer, const float* x, const int* ids, const float* topw, float* y, int M);
extern "C" int qwen4_tf_moe_shared(int layer, const float* x, const int* ids, const float* topw, const float* shared, const float* sig, float* y, int M);
extern "C" int qwen4_tf_moe_shared_bf(int layer, const float* x, const int* ids, const float* topw, const __nv_bfloat16* shared_bf, const float* sh_as, const float* sh_bs, const float* sig, float* y, int M);
extern "C" int qwen4_dense_bf16_get_xbuf(int M, int K, __nv_bfloat16** xbf_out);
extern "C" int qwen4_tf_moe_prep_all(int layer, const float* x, const float* gatew, float* sig, __nv_bfloat16* x_bf16, unsigned char* xq_fp8, float* xs_fp8, int M);
extern "C" int qwen4_tf_moe_shared_bf_prepped(int layer, const int* ids, const float* topw, const __nv_bfloat16* shared_bf, const float* sh_as, const float* sh_bs, const float* sig, float* y, int M);
extern "C" int qwen4_tf_moe_shared_bf_gw(int layer, const float* x, const int* ids, const float* topw, const __nv_bfloat16* shared_bf, const float* sh_as, const float* sh_bs, const float* gatew, float* sig, float* y, int M);
extern "C" int qwen4_dense_fp8_mnk_preq_raw_bf16(const unsigned char* xq, const unsigned char* w, __nv_bfloat16* y, int M, int N, int K);
extern "C" void qwen4_sub_begin(Persist* p, int code);
extern "C" void qwen4_sub_end(Persist* p);

extern "C" int qwen4_tf_qsa_dense(const float* q, const __nv_bfloat16* k, const __nv_bfloat16* v, float* out, int pos, int rows);
extern "C" int qwen4_tf_qsa_sparse(const float* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const int* ids, float* out, int pos, int rows);
extern "C" int qwen4_tf_qsa_dense_bf_fp8(const __nv_bfloat16* q_bf, const float* gate, const __nv_bfloat16* k, const __nv_bfloat16* v, unsigned char* out_xq, float* out_xs, int pos, int rows);
extern "C" int qwen4_tf_qsa_sparse_bf_fp8(const __nv_bfloat16* q_bf, const float* gate, const __nv_bfloat16* k, const __nv_bfloat16* v, const int* ids, unsigned char* out_xq, float* out_xs, int pos, int rows);
extern "C" int qwen4_dense_fp8_mnk_reuse(const unsigned char* w, const float* scale, float* y, int M, int N, int K);
extern "C" void qwen4_gdn_bind_wide(Qwen4GdnCoreParams* p, float* base);
extern "C" int qwen4_launch_gdn_wide(const Qwen4GdnCoreParams* params);
extern "C" int qwen4_launch_gdn_wide_bf16_qkvz(const Qwen4GdnCoreParams* params, const __nv_bfloat16* qkvz_bf, const float* as, const float* bs);
extern "C" int qwen4_launch_gdn_wide_bf16_qkvz_fp8(const Qwen4GdnCoreParams* params, const __nv_bfloat16* qkvz_bf, const float* as, const float* bs, unsigned char* out_xq, float* out_xs);
extern "C" int qwen4_dense_bf16_mnk_reuse(const unsigned short* w, float* y, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_reuse_raw_bf16(const unsigned char* w, __nv_bfloat16* y, const float** x_scale_out, int M, int N, int K);
extern "C" int qwen4_dense_fp8_get_xbuf(int M, int K, unsigned char** xq_out, float** xs_out);
extern "C" int qwen4_dense_fp8_mnk_preq(const unsigned char* xq, const float* xs, const unsigned char* w, const float* scale, float* y, int M, int N, int K);

#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>

extern "C" int qwen4_launch_qsa_score_topk_pos(
    const float* q, const float* k, float* scores, int* block_idx, int* expanded, const int* dpos, int m);
extern "C" int qwen4_launch_qsa_score_topk_pos_m(
    const float* q, const float* k, float* scores, int* block_idx, int* expanded,
    const int* dpos, int m_base, int mcount);
extern "C" int qwen4_launch_qsa_score_hostpos_m(
    const float* q, const float* k, float* scores,
    const int* dpos, int pos_start, int m_base, int mcount);
extern "C" int qwen4_launch_qsa_topk_m(
    const float* scores, int* block_idx, int* expanded,
    const int* dpos, int m_base, int mcount);
extern "C" int qwen4_launch_qsa_score_topk_hostpos_m(
    const float* q, const float* k, float* scores, int* block_idx, int* expanded,
    const int* dpos, int pos_start, int m_base, int mcount);

static void ck_launch(int rc, const char* what) {
    if (rc) {
        fprintf(stderr, "%s launch %d\n", what, rc);
        exit(3);
    }
}

__device__ void qsa_flash_one(const float* qq, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                             float* oo, int seq, int kv) {
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    float qv[8], acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
        qv[t] = qq[t * 32 + lane];
        acc[t] = 0.f;
    }
    float m_i = -1e30f, l_i = 0.f;
    for (int j = warp; j < seq; j += nwarps) {
        const __nv_bfloat16* krow = kc + ((size_t)j * 512 + kv * 256);
        const __nv_bfloat16* vrow = vc + ((size_t)j * 512 + kv * 256);
        float part = 0.f;
#pragma unroll
        for (int t = 0; t < 8; t++) part = fmaf(__bfloat162float(krow[t * 32 + lane]), qv[t], part);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
        float score = part * 0.0625f;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float prob = __expf(score - m_new);
#pragma unroll
        for (int t = 0; t < 8; t++) acc[t] = acc[t] * alpha + prob * __bfloat162float(vrow[t * 32 + lane]);
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float sacc[8][8][32];
    if (lane == 0) {
        sm[warp] = m_i;
        sl[warp] = l_i;
    }
#pragma unroll
    for (int t = 0; t < 8; t++) sacc[warp][t][lane] = acc[t];
    __syncthreads();
    if (warp == 0) {
        float mg = sm[0];
        for (int w = 1; w < nwarps; w++) mg = fmaxf(mg, sm[w]);
        float acc2[8];
#pragma unroll
        for (int t = 0; t < 8; t++) acc2[t] = 0.f;
        float lg = 0.f;
        for (int w = 0; w < nwarps; w++) {
            float alpha = __expf(sm[w] - mg);
            lg += sl[w] * alpha;
#pragma unroll
            for (int t = 0; t < 8; t++) acc2[t] += sacc[w][t][lane] * alpha;
        }
        float inv = 1.f / lg;
#pragma unroll
        for (int t = 0; t < 8; t++) oo[t * 32 + lane] = acc2[t] * inv;
    }
}

__global__ void qsa_flash_m_kernel(const float* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                   float* out, int base, int mcount) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (h >= 16 || m >= mcount) return;
    int seq = base + m + 1;
    int kv = h >> 3;
    qsa_flash_one(q + (size_t)m * 4096 + h * 256, kc, vc, out + (size_t)m * 4096 + h * 256, seq, kv);
}

__global__ void qsa_flash_pos_kernel(const float* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc,
                                     float* out, const int* dpos, int mcount) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (h >= 16 || m >= mcount) return;
    int seq = *dpos + m + 1;
    int kv = h >> 3;
    qsa_flash_one(q + (size_t)m * 4096 + h * 256, kc, vc, out + (size_t)m * 4096 + h * 256, seq, kv);
}

__global__ void rms_rope_pos_kernel(float* x, const float* w, const float* rope, const int* dpos, int mtok) {
    int h = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    int position = *dpos + mtok;
    const float* cos = rope + (size_t)position * 64;
    const float* sin = cos + 32;
    float* row = x + h * 256;
    __shared__ float red[256];
    __shared__ float tmp[256];
    float v = row[t];
    red[t] = v * v;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / 256.f + 1e-6f);
    tmp[t] = v * inv * (1.f + w[t]);
    __syncthreads();
    if (t < 32) {
        float r1 = tmp[t];
        float r2 = tmp[32 + t];
        float c = cos[t];
        float s = sin[t];
        tmp[t] = r1 * c - r2 * s;
        tmp[32 + t] = r2 * c + r1 * s;
    }
    __syncthreads();
    row[t] = tmp[t];
}

__global__ void cache_write_pos_kernel(const float* k, const float* v, __nv_bfloat16* dk, __nv_bfloat16* dv, int n, const int* dpos, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int seq = *dpos + m;
    dk[(size_t)seq * n + i] = __float2bfloat16(k[i]);
    dv[(size_t)seq * n + i] = __float2bfloat16(v[i]);
}

__global__ void copy_idx_pos_kernel(const float* src, float* raw, const int* dpos, int m) {
    int i = (int)threadIdx.x;
    if (i >= 128) return;
    int position = *dpos + m;
    raw[(size_t)(position & kIdxRawMask) * 128 + i] = src[i];
}

__global__ void idx_compress_pos_kernel(const float* raw, const float* k_ln, float* k_out, const int* dpos, int m) {
    int position = *dpos + m;
    if ((position + 1) % 4 != 0) return;
    int group = (position + 1) / 4 - 1;
    const int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = 0; t < 4; t++) {
        const float* src = raw + (size_t)((group * 4 + t) & kIdxRawMask) * 128;
        a0 += src[lane];
        a1 += src[lane + 32];
        a2 += src[lane + 64];
        a3 += src[lane + 96];
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    float* dst = k_out + (size_t)group * 128;
    dst[lane] = a0 * inv * (1.f + k_ln[lane]);
    dst[lane + 32] = a1 * inv * (1.f + k_ln[lane + 32]);
    dst[lane + 64] = a2 * inv * (1.f + k_ln[lane + 64]);
    dst[lane + 96] = a3 * inv * (1.f + k_ln[lane + 96]);
    __syncwarp();
    int pos = group * 4;
    double ang = (double)pos * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_snap_pos_kernel(const float* raw, float* dst, const int* dpos, int m) {
    int position = *dpos + m;
    int base = position & ~3;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= 512) return;
    dst[i] = raw[(size_t)base * 128 + i];
}

__global__ void idx_q_pos_kernel(const float* proj, const float* q_ln, float* q_post, const int* dpos, int m) {
    int position = *dpos + m;
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)threadIdx.x >> 5;
    if (h >= 4) return;
    const float* src = proj + h * 128;
    float* dst = q_post + h * 128;
    float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (1.f + q_ln[lane]);
    dst[lane + 32] = r1 * inv * (1.f + q_ln[lane + 32]);
    dst[lane + 64] = r2 * inv * (1.f + q_ln[lane + 64]);
    dst[lane + 96] = r3 * inv * (1.f + q_ln[lane + 96]);
    __syncwarp();
    double ang = (double)position * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_q_kernel(const float* proj, const float* q_ln, float* q_post, int position) {
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)threadIdx.x >> 5;
    if (h >= 4) return;
    const float* src = proj + h * 128;
    float* dst = q_post + h * 128;
    float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (1.f + q_ln[lane]);
    dst[lane + 32] = r1 * inv * (1.f + q_ln[lane + 32]);
    dst[lane + 64] = r2 * inv * (1.f + q_ln[lane + 64]);
    dst[lane + 96] = r3 * inv * (1.f + q_ln[lane + 96]);
    __syncwarp();
    double ang = (double)position * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_compress_one_kernel(const float* raw, const float* k_ln, float* k_out, int group) {
    const int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = 0; t < 4; t++) {
        const float* src = raw + ((size_t)group * 4 + t) * 128;
        a0 += src[lane];
        a1 += src[lane + 32];
        a2 += src[lane + 64];
        a3 += src[lane + 96];
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    float* dst = k_out + (size_t)group * 128;
    dst[lane] = a0 * inv * (1.f + k_ln[lane]);
    dst[lane + 32] = a1 * inv * (1.f + k_ln[lane + 32]);
    dst[lane + 64] = a2 * inv * (1.f + k_ln[lane + 64]);
    dst[lane + 96] = a3 * inv * (1.f + k_ln[lane + 96]);
    __syncwarp();
    int pos = group * 4;
    double ang = (double)pos * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__device__ __forceinline__ bool idx_worse(float sa, int ia, float sb, int ib) {
    if (sa != sb) return sa < sb;
    return ia > ib;
}

__global__ void idx_topk_fix_kernel(const float* scores, int* block_idx, int* expanded,
                                    int ncomp, int position, const int* dpos, int mtok) {
    if (dpos) {
        position = *dpos + mtok;
        ncomp = (position + 1) / 4;
        if (ncomp > 4096) ncomp = 4096;
    }
    if (ncomp <= 2048) return;
    __shared__ float sv[4096];
    __shared__ int si[4096];
    const int nt = (int)blockDim.x;
    const int topk = 512;
    const int ratio = 4;
    for (int i = (int)threadIdx.x; i < 4096; i += nt) {
        if (i < ncomp) {
            sv[i] = scores[i];
            si[i] = i;
        } else {
            sv[i] = -1.0e30f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    for (int k = 2; k <= 4096; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = (int)threadIdx.x; t < 4096; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0) ? idx_worse(sv[t], si[t], sv[ixj], si[ixj])
                                                   : idx_worse(sv[ixj], si[ixj], sv[t], si[t]);
                    if (swap_it) {
                        float tf = sv[t];
                        sv[t] = sv[ixj];
                        sv[ixj] = tf;
                        int ti = si[t];
                        si[t] = si[ixj];
                        si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    int limit = ncomp < 4096 ? ncomp : 4096;
    int nwrite = topk < limit ? topk : limit;
    if (threadIdx.x == 0) {
        for (int r = 0; r < topk; r++) block_idx[r] = (r < nwrite) ? si[r] : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int complete = nwrite;
        int expanded_count = complete * ratio;
        int tail_start = ((position + 1) / ratio) * ratio;
        int tail_count = (position + 1) - tail_start;
        int output_width = topk * ratio + ratio - 1;
        for (int col = 0; col < output_width; col++) {
            int token = -1;
            if (col < expanded_count) {
                int br = col / ratio;
                int off = col - br * ratio;
                int b = block_idx[br];
                token = (b >= 0) ? b * ratio + off : -1;
            } else {
                int tail_off = col - expanded_count;
                if (tail_off < tail_count && tail_off < ratio - 1) token = tail_start + tail_off;
            }
            expanded[col] = token;
        }
        expanded[output_width] = expanded_count + tail_count;
    }
}

__device__ __forceinline__ float spm_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float spm_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

/* Frozen sparse attention, one block per (head, query). Queries in a chunk do not share the index list. */
__global__ void qsa_sparse_m_kernel(
    const float* q_post, const float* gate,
    const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
    const int* expanded, float* attn_gated, const int* dpos, int m_base, int mcount) {
    const int h = (int)blockIdx.x;
    const int m = m_base + (int)blockIdx.y;
    if (h >= 16 || (int)blockIdx.y >= mcount) return;
    const int seq = *dpos + m + 1;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const int kv = h >> 3;
    const float* qh = q_post + (size_t)m * 4096;
    const float* gh = gate + (size_t)m * 4096;
    const int* exp = expanded + (size_t)m * 2052;
    float* out = attn_gated + (size_t)m * 4096;

    __shared__ float qsh[256];
    __shared__ float gsh[256];
    __shared__ float scores[2051];
    __shared__ float pacc[16][256];
    __shared__ float psum[16];
    __shared__ float mx_s;
    __shared__ int nsel_s;

    if (tid == 0) {
        int n = exp[2051];
        if (n < 0) n = 0;
        if (n > 2051) n = 2051;
        nsel_s = n;
    }
    if (tid < 256) {
        qsh[tid] = qh[h * 256 + tid];
        gsh[tid] = gh[h * 256 + tid];
    }
    __syncthreads();
    const int n_sel = nsel_s;
    for (int i = warp; i < n_sel; i += nwarps) {
        int idx = exp[i];
        float partial = 0.f;
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* k = k_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
            for (int t = 0; t < 8; ++t)
                partial += qsh[lane + t * 32] * __bfloat162float(k[lane + t * 32]);
        }
        float dot = spm_sum(partial);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (lane == 0) scores[i] = (idx >= 0 && idx < seq) ? dot * 0.0625f : -1.0e30f;
    }
    __syncthreads();
    float my = -1.0e30f;
    for (int i = tid; i < n_sel; i += (int)blockDim.x) my = fmaxf(my, scores[i]);
    my = spm_max(my);
    if (lane == 0) psum[warp] = my;
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < nwarps) ? psum[lane] : -1.0e30f;
        mx = spm_max(mx);
        if (lane == 0) mx_s = mx;
    }
    __syncthreads();
    const float mx = mx_s;
    for (int d = lane; d < 256; d += 32) pacc[warp][d] = 0.f;
    if (lane == 0) psum[warp] = 0.f;
    __syncwarp();
    for (int i = warp; i < n_sel; i += nwarps) {
        float w = expf(scores[i] - mx);
        if (lane == 0) psum[warp] += w;
        int idx = exp[i];
        if (idx >= 0 && idx < seq) {
            const __nv_bfloat16* v = v_cache + ((size_t)idx * 2 + (size_t)kv) * 256;
            for (int t = 0; t < 8; ++t) {
                int d = lane + t * 32;
                pacc[warp][d] += w * __bfloat162float(v[d]);
            }
        }
    }
    __syncthreads();
    if (tid < 256) {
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
        out[h * 256 + tid] = a * inv * sig;
    }
}

__global__ void add_shared_m_kernel(const float* routed, const float* shared, const float* sig, float* out, int n, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sv = 1.f / (1.f + expf(-sig[i / H]));
    out[i] = routed[i] + shared[i] * sv;
}

static inline bool brane_not_capturing() { cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone; cudaStreamIsCapturing(cudaStreamPerThread, &st); return st == cudaStreamCaptureStatusNone; }
static void run_hc(Persist* p, const float* h, const float* block, const float* prev_inj,
                   const float* norm, const unsigned short* down, const unsigned short* up,
                   float* h_out, float* y, float* inj_out, int M, int has_prev, int use_combine,
                   const unsigned char* down_fp8 = nullptr, const float* down_s = nullptr,
                   const unsigned char* up_fp8 = nullptr, const float* up_s = nullptr) {
    qwen4_sub_begin(p, 111);
    if (M >= 128 && brane_not_capturing()) {
        Qwen4HcParams hp{};
        hp.h_prev = h;
        hp.block_out = has_prev ? block : nullptr;
        hp.prev_inj = (has_prev && prev_inj) ? prev_inj : nullptr;
        hp.norm_w = norm;
        hp.w_down = down;
        hp.w_up = up;
        hp.h_out = h_out;
        hp.xn = p->bxn;
        hp.lowrank = p->blow;
        hp.inj = (use_combine && inj_out) ? inj_out : nullptr;
        hp.y = y;
        hp.M = M;
        hp.has_prev = has_prev;
        hp.use_combine = use_combine;
        hp.w_down_fp8 = down_fp8;
        hp.s_down_fp8 = down_s;
        hp.w_up_fp8 = up_fp8;
        hp.s_up_fp8 = up_s;
        if (qwen4_launch_hc_wide(&hp)) { fprintf(stderr, "hc-wide launch fail M=%d has_ple=%d\n", M, 0); exit(3); }
        qwen4_sub_end(p);
        return;
    }
    if (down_fp8 && up_fp8 && M <= 64) {
        Qwen4HcParams hp{};
        hp.h_prev = h;
        hp.block_out = has_prev ? block : nullptr;
        hp.prev_inj = (has_prev && prev_inj) ? prev_inj : nullptr;
        hp.norm_w = norm;
        hp.w_down = down;
        hp.w_up = up;
        hp.h_out = h_out;
        hp.xn = p->bxn;
        hp.lowrank = p->blow;
        hp.inj = (use_combine && inj_out) ? inj_out : nullptr;
        hp.y = y;
        hp.M = M;
        hp.has_prev = has_prev;
        hp.use_combine = use_combine;
        hp.w_down_fp8 = down_fp8;
        hp.s_down_fp8 = down_s;
        hp.w_up_fp8 = up_fp8;
        hp.s_up_fp8 = up_s;
        ck_launch(qwen4_launch_hc(&hp), "hc-fp8");
        qwen4_sub_end(p);
        return;
    }
    for (int off = 0; off < M; off += 8) {
        int m = M - off;
        if (m > 8) m = 8;
        Qwen4HcParams hp{};
        hp.h_prev = h + (size_t)off * 8192;
        hp.block_out = has_prev ? block + (size_t)off * 2048 : nullptr;
        hp.prev_inj = (has_prev && prev_inj) ? prev_inj + (size_t)off * 4 : nullptr;
        hp.norm_w = norm;
        hp.w_down = down;
        hp.w_up = up;
        hp.h_out = h_out + (size_t)off * 8192;
        hp.xn = p->bxn;
        hp.lowrank = p->blow;
        hp.w_down_fp8 = down_fp8;
        hp.s_down_fp8 = down_s;
        hp.w_up_fp8 = up_fp8;
        hp.s_up_fp8 = up_s;
        hp.inj = (use_combine && inj_out) ? inj_out + (size_t)off * 4 : nullptr;
        hp.y = y + (size_t)off * 2048;
        hp.M = m;
        hp.has_prev = has_prev;
        hp.use_combine = use_combine;
        hp.w_down_fp8 = down_fp8;
        hp.s_down_fp8 = down_s;
        hp.w_up_fp8 = up_fp8;
        hp.s_up_fp8 = up_s;
        ck_launch(qwen4_launch_hc(&hp), "hc");
    }
    qwen4_sub_end(p);
}

static int gdn_index(Persist* p, Layer& L) {
    int g = 0;
    for (int i = 0; i < kLayers; i++) {
        if (&p->layers[i] == &L) return g;
        if (!p->layers[i].is_qsa) g++;
    }
    return g;
}

static int qsa_index(Persist* p, Layer& L) {
    int q = 0;
    for (int i = 0; i < kLayers; i++) {
        if (&p->layers[i] == &L) return q;
        if (p->layers[i].is_qsa) q++;
    }
    return q;
}


extern "C" int qwen4_dense_fp8_mnk_raw(
    const float* x, const unsigned char* w, float* y, const float** x_scale_out, int M, int N, int K);
extern "C" int qwen4_dense_fp8_mnk_raw_bf16(
    const float* x, const unsigned char* w, __nv_bfloat16* y, const float** x_scale_out, int M, int N, int K);

static bool gemm_cs_raw(const Mat& m, const float* x, float* y, const float** x_scale_out, int M) {
    if (m.kind == 1 && M > 64 && m.w && m.scales && (m.K % 16) == 0 && m.N > 0) {
        int rc = qwen4_dense_fp8_mnk_raw(x, m.w, y, x_scale_out, M, m.N, m.K);
        if (rc) {
            fprintf(stderr, "dense fp8 raw rc %d N %d K %d M %d\n", rc, m.N, m.K, M);
            exit(3);
        }
        return true;
    }
    gemm_cs(m, x, y, M);
    *x_scale_out = nullptr;
    return false;
}

static bool gemm_cs_raw_bf16(const Mat& m, const float* x, __nv_bfloat16* y, const float** x_scale_out, int M) {
    if (m.kind == 1 && M > 64 && m.w && m.scales && (m.K % 16) == 0 && m.N > 0) {
        int rc = qwen4_dense_fp8_mnk_raw_bf16(x, m.w, y, x_scale_out, M, m.N, m.K);
        if (rc == 0) return true;
    }
    return false;
}

__global__ void split_gdn_qkvz_scaled_bf4(
    const __nv_bfloat16* __restrict__ qkvz, const float* __restrict__ as, const float* __restrict__ bs,
    float* __restrict__ qkv, float* __restrict__ z, int M) {
    int m = (int)blockIdx.y;
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx4 >= 3072) return;
    uint2 u = reinterpret_cast<const uint2*>(qkvz)[(size_t)m * 3072 + idx4];
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float4 b = reinterpret_cast<const float4*>(bs)[idx4];
    float a = as[m];
    float4 v = make_float4(f0.x * a * b.x, f0.y * a * b.y, f1.x * a * b.z, f1.y * a * b.w);
    if (idx4 < 2048) reinterpret_cast<float4*>(qkv)[(size_t)m * 2048 + idx4] = v;
    else reinterpret_cast<float4*>(z)[(size_t)m * 1024 + (idx4 - 2048)] = v;
}

__global__ void split_qsa_qkv_gate_scaled_bf4(
    const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ as, const float* __restrict__ bs,
    float* __restrict__ qh, float* __restrict__ gh, float* __restrict__ k, float* __restrict__ v, int M) {
    int m = (int)blockIdx.y;
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx4 >= 2304) return;
    uint2 u = reinterpret_cast<const uint2*>(qkv)[(size_t)m * 2304 + idx4];
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    float4 b = reinterpret_cast<const float4*>(bs)[idx4];
    float a = as[m];
    float4 x = make_float4(f0.x * a * b.x, f0.y * a * b.y, f1.x * a * b.z, f1.y * a * b.w);
    if (idx4 < 2048) {
        int h = idx4 >> 7;
        int j4 = idx4 & 127;
        if (j4 < 64) reinterpret_cast<float4*>(qh)[(size_t)m * 1024 + h * 64 + j4] = x;
        else reinterpret_cast<float4*>(gh)[(size_t)m * 1024 + h * 64 + (j4 - 64)] = x;
    } else if (idx4 < 2176) {
        reinterpret_cast<float4*>(k)[(size_t)m * 128 + (idx4 - 2048)] = x;
    } else {
        reinterpret_cast<float4*>(v)[(size_t)m * 128 + (idx4 - 2176)] = x;
    }
}

__global__ void split_gdn_qkvz_kernel(const float* __restrict__ qkvz, float* __restrict__ qkv, float* __restrict__ z, int M) {
    int m = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx >= 12288) return;
    float v = qkvz[(size_t)m * 12288 + idx];
    if (idx < 8192) qkv[(size_t)m * 8192 + idx] = v;
    else z[(size_t)m * 4096 + (idx - 8192)] = v;
}

__global__ void split_gdn_qkvz_scaled_f4(
    const float* __restrict__ qkvz, const float* __restrict__ as, const float* __restrict__ bs,
    float* __restrict__ qkv, float* __restrict__ z, int M) {
    int m = (int)blockIdx.y;
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx4 >= 3072) return;
    float4 v = reinterpret_cast<const float4*>(qkvz)[(size_t)m * 3072 + idx4];
    float4 b = reinterpret_cast<const float4*>(bs)[idx4];
    float a = as[m];
    v.x *= a * b.x; v.y *= a * b.y; v.z *= a * b.z; v.w *= a * b.w;
    if (idx4 < 2048) reinterpret_cast<float4*>(qkv)[(size_t)m * 2048 + idx4] = v;
    else reinterpret_cast<float4*>(z)[(size_t)m * 1024 + (idx4 - 2048)] = v;
}

__global__ void split_qsa_qkv_gate_scaled_f4(
    const float* __restrict__ qkv, const float* __restrict__ as, const float* __restrict__ bs,
    float* __restrict__ qh, float* __restrict__ gh, float* __restrict__ k, float* __restrict__ v, int M) {
    int m = (int)blockIdx.y;
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx4 >= 2304) return;
    float4 x = reinterpret_cast<const float4*>(qkv)[(size_t)m * 2304 + idx4];
    float4 b = reinterpret_cast<const float4*>(bs)[idx4];
    float a = as[m];
    x.x *= a * b.x; x.y *= a * b.y; x.z *= a * b.z; x.w *= a * b.w;
    if (idx4 < 2048) {
        int h = idx4 >> 7;
        int j4 = idx4 & 127;
        if (j4 < 64) reinterpret_cast<float4*>(qh)[(size_t)m * 1024 + h * 64 + j4] = x;
        else reinterpret_cast<float4*>(gh)[(size_t)m * 1024 + h * 64 + (j4 - 64)] = x;
    } else if (idx4 < 2176) {
        reinterpret_cast<float4*>(k)[(size_t)m * 128 + (idx4 - 2048)] = x;
    } else {
        reinterpret_cast<float4*>(v)[(size_t)m * 128 + (idx4 - 2176)] = x;
    }
}

__global__ void split_gdn_ab_kernel(const float* __restrict__ ab, float* __restrict__ a, float* __restrict__ b, int M) {
    int m = (int)blockIdx.y;
    int idx = (int)threadIdx.x;
    if (m >= M || idx >= 64) return;
    float v = ab[(size_t)m * 64 + idx];
    if (idx < 32) a[(size_t)m * 32 + idx] = v;
    else b[(size_t)m * 32 + (idx - 32)] = v;
}

__global__ void split_qsa_qkv_kernel(const float* __restrict__ qkv, float* __restrict__ q, float* __restrict__ k, float* __restrict__ v, int M) {
    int m = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || idx >= 9216) return;
    float x = qkv[(size_t)m * 9216 + idx];
    if (idx < 8192) q[(size_t)m * 8192 + idx] = x;
    else if (idx < 8704) k[(size_t)m * 512 + (idx - 8192)] = x;
    else v[(size_t)m * 512 + (idx - 8704)] = x;
}

__global__ void silu_mul_scaled_bf_quant_fp8_k(
    const __nv_bfloat16* __restrict__ gu_bf,
    const float* __restrict__ gu_xs,
    const float* __restrict__ gu_ws,
    unsigned char* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int M)
{
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x; // 0..127 -> 4 elements each = 512
    int lane = tid & 31;
    int warp = tid >> 5;
    float xs = gu_xs[m];
    uint2 ug = reinterpret_cast<const uint2*>(gu_bf + (size_t)m * 1024)[tid];
    uint2 uu = reinterpret_cast<const uint2*>(gu_bf + (size_t)m * 1024 + 512)[tid];
    float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.x));
    float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ug.y));
    float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.x));
    float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uu.y));
    float4 sg = reinterpret_cast<const float4*>(gu_ws)[tid];
    float4 su = reinterpret_cast<const float4*>(gu_ws + 512)[tid];
    float g0 = g01.x * (xs * sg.x), g1 = g01.y * (xs * sg.y), g2 = g23.x * (xs * sg.z), g3 = g23.y * (xs * sg.w);
    float u0 = u01.x * (xs * su.x), u1 = u01.y * (xs * su.y), u2 = u23.x * (xs * su.z), u3 = u23.y * (xs * su.w);
    float v0 = (g0 / (1.f + expf(-g0))) * u0;
    float v1 = (g1 / (1.f + expf(-g1))) * u1;
    float v2 = (g2 / (1.f + expf(-g2))) * u2;
    float v3 = (g3 / (1.f + expf(-g3))) * u3;
    float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    __shared__ float sm[4];
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (tid == 0) {
        float row_a = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float sc = row_a > 0.f ? (row_a / 448.f) : 1.f;
        sm[0] = sc;
        out_xs[m] = sc;
    }
    __syncthreads();
    float inv = 1.f / sm[0];
    uint32_t b0 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3);
    uint32_t b1 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3);
    uint32_t b2 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3);
    uint32_t b3 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<uint32_t*>(out_xq + (size_t)m * 512)[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ void qsa_sigmoid_mul_quant_fp8_k(
    const float* __restrict__ gate,
    const float* __restrict__ x,
    unsigned char* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int rows)
{
    int m = (int)blockIdx.x;
    if (m >= rows) return;
    int tid = (int)threadIdx.x; // 0..255 -> 4 float4s = 4096 floats
    int lane = tid & 31;
    int warp = tid >> 5;
    const float4* g4 = reinterpret_cast<const float4*>(gate + (size_t)m * 4096);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * 4096);
    float4 reg[4];
    float a = 0.f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = tid + r * 256;
        float4 gf = g4[i];
        float4 xf = x4[i];
        float4 vf;
        vf.x = xf.x / (1.f + expf(-gf.x));
        vf.y = xf.y / (1.f + expf(-gf.y));
        vf.z = xf.z / (1.f + expf(-gf.z));
        vf.w = xf.w / (1.f + expf(-gf.w));
        reg[r] = vf;
        a = fmaxf(a, fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        if (lane == 0) {
            float sc = v > 0.f ? (v / 448.f) : 1.f;
            sm[0] = sc;
            out_xs[m] = sc;
        }
    }
    __syncthreads();
    float inv = 1.f / sm[0];
    uint32_t* y4 = reinterpret_cast<uint32_t*>(out_xq + (size_t)m * 4096);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        int i = tid + r * 256;
        float4 f = reg[r];
        uint32_t b0 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.x * inv, __NV_SATFINITE, __NV_E4M3);
        uint32_t b1 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.y * inv, __NV_SATFINITE, __NV_E4M3);
        uint32_t b2 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.z * inv, __NV_SATFINITE, __NV_E4M3);
        uint32_t b3 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.w * inv, __NV_SATFINITE, __NV_E4M3);
        y4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

__global__ void rms_rope_k_cache_write_m_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ w, const float* __restrict__ rope,
    __nv_bfloat16* __restrict__ dk, __nv_bfloat16* __restrict__ dv,
    const int* __restrict__ dpos, int M)
{
    int h = (int)blockIdx.x; // 0..1
    int m = (int)blockIdx.y;
    if (m >= M) return;
    int t = (int)threadIdx.x; // 0..255
    int seq = *dpos + m;
    const float* cos = rope + (size_t)seq * 64;
    const float* sin = cos + 32;
    int off = h * 256 + t;
    float kv = k_in[(size_t)m * 512 + off];
    float vv = v_in[(size_t)m * 512 + off];
    __shared__ float red[256];
    __shared__ float tmp[256];
    red[t] = kv * kv;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / 256.f + 1e-6f);
    tmp[t] = kv * inv * (1.f + w[t]);
    __syncthreads();
    if (t < 32) {
        float r1 = tmp[t];
        float r2 = tmp[32 + t];
        float c = cos[t];
        float s = sin[t];
        tmp[t] = r1 * c - r2 * s;
        tmp[32 + t] = r2 * c + r1 * s;
    }
    __syncthreads();
    dk[(size_t)seq * 512 + off] = __float2bfloat16(tmp[t]);
    dv[(size_t)seq * 512 + off] = __float2bfloat16(vv);
}

__global__ void silu_mul_fused_kernel(const float* __restrict__ gu, float* __restrict__ out, int M) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * 512;
    if (idx >= total) return;
    int m = idx >> 9;
    int j = idx & 511;
    const float* row = gu + (size_t)m * 1024;
    float g = row[j];
    float u = row[512 + j];
    out[idx] = (g / (1.f + expf(-g))) * u;
}

static void run_gdn(Persist* p, Layer& L, int M) {
    const float *qkv_p = p->bqkv, *z_p = p->bz, *a_p = p->ba, *b_p = p->bpb;
    qwen4_sub_begin(p, 102);
    if (L.gdn_ab.w) {
        gemm_cs(L.gdn_ab, p->bblock, p->bgdn_ab, M);
        if (M == 1) {
            a_p = p->bgdn_ab;
            b_p = p->bgdn_ab + 32;
        } else {
            split_gdn_ab_kernel<<<dim3(1, M), 64, 0, cudaStreamPerThread>>>(p->bgdn_ab, p->ba, p->bpb, M);
        }
    } else {
        gemm_cs(L.a, p->bblock, p->ba, M);
        gemm_cs(L.b, p->bblock, p->bpb, M);
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 101);
    bool fused_bf_qkvz = false;
    const float* qkvz_xscale = nullptr;
    __nv_bfloat16* gdn_bf_buf = reinterpret_cast<__nv_bfloat16*>(p->bgdn_qkvz);
    if (L.gdn_qkvz.w) {
        const float* xscale = nullptr;
        bool reused_fp8 = (M > 64 && L.gdn_ab.w && L.gdn_ab.kind == 1 && L.gdn_qkvz.kind == 1 &&
                           L.gdn_qkvz.w && L.gdn_qkvz.scales && (L.gdn_qkvz.K % 16) == 0 &&
                           qwen4_dense_fp8_mnk_reuse_raw_bf16(L.gdn_qkvz.w, gdn_bf_buf, &xscale, M, L.gdn_qkvz.N, L.gdn_qkvz.K) == 0);
        if (reused_fp8 || gemm_cs_raw_bf16(L.gdn_qkvz, p->bblock, gdn_bf_buf, &xscale, M)) {
            if (M >= 64) {
                fused_bf_qkvz = true;
                qkvz_xscale = xscale;
            } else {
                split_gdn_qkvz_scaled_bf4<<<dim3((3072 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                    gdn_bf_buf, xscale, L.gdn_qkvz.scales, p->bqkv, p->bz, M);
            }
        } else if (gemm_cs_raw(L.gdn_qkvz, p->bblock, p->bgdn_qkvz, &xscale, M)) {
            split_gdn_qkvz_scaled_f4<<<dim3((3072 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                p->bgdn_qkvz, xscale, L.gdn_qkvz.scales, p->bqkv, p->bz, M);
        } else if (M == 1) {
            qkv_p = p->bgdn_qkvz;
            z_p = p->bgdn_qkvz + 8192;
        } else {
            split_gdn_qkvz_kernel<<<dim3((12288 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(p->bgdn_qkvz, p->bqkv, p->bz, M);
        }
    } else {
        gemm_cs(L.qkv, p->bblock, p->bqkv, M);
        gemm_cs(L.z, p->bblock, p->bz, M);
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 103);
    if (M > 8) {
        Qwen4GdnCoreParams gp{};
        gp.qkv = qkv_p;
        gp.z = z_p;
        gp.a = a_p;
        gp.b = b_p;
        gp.w_conv = L.conv_w;
        gp.A_log = L.A_log;
        gp.dt_bias = L.dt_bias;
        gp.norm_w = L.gdn_norm;
        gp.conv_state = L.conv_a;
        gp.temporal = L.tem_a;
        gp.gated_out = p->bncore;
        gp.M = M;
        gp.ssm_bf16 = p->ssm_bf16;
        qwen4_gdn_bind_wide(&gp, p->gdn_scratch_wide);
        unsigned char* out_xq = nullptr;
        float* out_xs = nullptr;
        bool direct_fp8_out = (fused_bf_qkvz && M > 64 && L.out_proj.kind == 1 && L.out_proj.w && L.out_proj.scales &&
                               qwen4_dense_fp8_get_xbuf(M, 4096, &out_xq, &out_xs) == 0);
        if (direct_fp8_out) {
            ck_launch(qwen4_launch_gdn_wide_bf16_qkvz_fp8(&gp, gdn_bf_buf, qkvz_xscale, L.gdn_qkvz.scales, out_xq, out_xs), "gdn-wide-fp8");
            qwen4_sub_end(p);
            qwen4_sub_begin(p, 104);
            ck_launch(qwen4_dense_fp8_mnk_preq(out_xq, out_xs, L.out_proj.w, L.out_proj.scales, p->battn, M, L.out_proj.N, L.out_proj.K), "gdn-out-preq");
            qwen4_sub_end(p);
            return;
        } else if (fused_bf_qkvz) {
            ck_launch(qwen4_launch_gdn_wide_bf16_qkvz(&gp, gdn_bf_buf, qkvz_xscale, L.gdn_qkvz.scales), "gdn-wide-bf");
        } else {
            ck_launch(qwen4_launch_gdn_wide(&gp), "gdn-wide");
        }
    } else for (int off = 0; off < M; off += 8) {
        int m = M - off;
        if (m > 8) m = 8;
        Qwen4GdnCoreParams gp{};
        gp.qkv = qkv_p + (size_t)off * 8192;
        gp.z = z_p + (size_t)off * 4096;
        gp.a = a_p + (size_t)off * 32;
        gp.b = b_p + (size_t)off * 32;
        gp.w_conv = L.conv_w;
        gp.A_log = L.A_log;
        gp.dt_bias = L.dt_bias;
        gp.norm_w = L.gdn_norm;
        gp.conv_state = L.conv_a;
        gp.temporal = L.tem_a;
        gp.gated_out = p->bncore + (size_t)off * 4096;
        gp.M = m;
        gp.ssm_bf16 = p->ssm_bf16;
        if (p->save_snaps && off == 0) {
            int g = gdn_index(p, L);
            gp.snap_conv = p->snap_conv + ((size_t)off * 30 + g) * kH4 * 3;
            gp.snap_conv_stride = (size_t)30 * kH4 * 3;
            gp.skip_tem_write = 1;
            gp.replay_k = p->gdn_replay_k + (size_t)g * 8 * 16 * 128;
            gp.replay_v = p->gdn_replay_v + (size_t)g * 8 * 32 * 128;
            gp.replay_a = p->gdn_replay_a + (size_t)g * 8 * 32;
            gp.replay_b = p->gdn_replay_b + (size_t)g * 8 * 32;
        }
        qwen4_gdn_core_bind_scratch(&gp, p->gdn_scratch);
        ck_launch(qwen4_launch_gdn_core(&gp), "gdn");
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 104);
    gemm_cs(L.out_proj, p->bncore, p->battn, M);
    qwen4_sub_end(p);
}

static int g_swizzled[40];

extern "C" int qwen4_nvfp4_swizzle_inplace(unsigned char* w, int E, int N, int K);
extern "C" int qwen4_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K);
extern "C" int qwen4_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K);
extern "C" int qwen4_launch_hc_wide(const Qwen4HcParams* params);
extern "C" int qwen4_gdn_scratch_wide(void);
extern "C" void qwen4_gdn_bind_wide(Qwen4GdnCoreParams* p, float* base);
extern "C" int qwen4_launch_gdn_wide(const Qwen4GdnCoreParams* params);

static int g_moe_cmp_done = 0;

static void moe_cmp_report(const float* got, const float* ref) {
    float* a = (float*)malloc((size_t)kH * 2 * sizeof(float));
    if (!a) return;
    CHECK_CUDA(cudaMemcpy(a, got, (size_t)kH * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(a + kH, ref, (size_t)kH * sizeof(float), cudaMemcpyDeviceToHost));
    float mx = 0.f;
    for (int i = 0; i < kH; i++) {
        float d = fabsf(a[i] - a[kH + i]);
        if (d > mx) mx = d;
    }
    fprintf(stderr, "MOE_CMP max_abs %.8g\n", mx);
    fflush(stderr);
    free(a);
}

static void moe_cos(const char* tag, const float* got, const float* ref, int n) {
    float* a = (float*)malloc((size_t)n * 2 * sizeof(float));
    if (!a) return;
    CHECK_CUDA(cudaMemcpy(a, got, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(a + n, ref, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    double dot = 0, ng = 0, nr = 0;
    float mx = 0.f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - a[n + i]);
        if (d > mx) mx = d;
        dot += (double)a[i] * (double)a[n + i];
        ng += (double)a[i] * (double)a[i];
        nr += (double)a[n + i] * (double)a[n + i];
    }
    double cos = (ng > 0 && nr > 0) ? dot / sqrt(ng * nr) : 0;
    fprintf(stderr, "MOE_CMP %s n %d cos %.8f max_abs %.6g\n", tag, n, cos, mx);
    fflush(stderr);
    free(a);
}


// ?? Brane-Worker MoE Expert Profiler & Static Mask (env-gated, 0 overhead when unset) ??
static int g_brane_exp_init = 0;
static unsigned long long* g_brane_exp_hist = nullptr;
static unsigned char* g_brane_exp_mask = nullptr;

__global__ void brane_apply_mask_kernel(float* logits, const unsigned char* mask, int n) {
    int e = (int)threadIdx.x;
    if (e < n && mask[e] == 0) {
        logits[(size_t)blockIdx.x * n + e] = -1e30f;
    }
}

__global__ void brane_record_hist_kernel(const int* ids, unsigned long long* hist) {
    int k = (int)threadIdx.x;
    if (k < 8) {
        int e = ids[(size_t)blockIdx.x * 8 + k];
        if (e >= 0 && e < 256) atomicAdd(&hist[e], 1ULL);
    }
}

static void brane_init_expert_hooks() {
    if (g_brane_exp_init) return;
    g_brane_exp_init = 1;
    const char* prof = getenv("BRANE_EXPERT_PROFILE");
    if (prof && prof[0] && strcmp(prof, "0") != 0) {
        if (cudaMalloc(&g_brane_exp_hist, 40 * 256 * sizeof(unsigned long long)) == cudaSuccess) {
            cudaMemset(g_brane_exp_hist, 0, 40 * 256 * sizeof(unsigned long long));
            fprintf(stderr, "BRANE_EXPERT_PROFILE enabled (40x256 GPU histogram)\n");
        }
    }
    const char* mpath = getenv("BRANE_EXPERT_MASK");
    if (mpath && mpath[0]) {
        FILE* f = fopen(mpath, "r");
        if (f) {
            unsigned char hmask[40 * 256];
            memset(hmask, 1, sizeof(hmask));
            char line[1024];
            int li = 0, kept = 0;
            while (li < 40 && fgets(line, sizeof(line), f)) {
                int col = 0;
                for (int i = 0; line[i] && col < 256; ++i) {
                    if (line[i] == '0' || line[i] == '1') {
                        hmask[li * 256 + col] = (unsigned char)(line[i] - '0');
                        if (line[i] == '1') kept++;
                        col++;
                    }
                }
                if (col > 0) li++;
            }
            fclose(f);
            if (cudaMalloc(&g_brane_exp_mask, sizeof(hmask)) == cudaSuccess) {
                cudaMemcpy(g_brane_exp_mask, hmask, sizeof(hmask), cudaMemcpyHostToDevice);
                fprintf(stderr, "BRANE_EXPERT_MASK loaded from %s: %d/%d experts active (%.1f%%)\n",
                        mpath, kept, 40 * 256, 100.0 * kept / (40.0 * 256.0));
            }
        }
    }
}

extern "C" int brane_dump_expert_profile(const char* path) {
    if (!g_brane_exp_hist || !path) return -1;
    unsigned long long h[40 * 256];
    cudaDeviceSynchronize();
    if (cudaMemcpy(h, g_brane_exp_hist, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) return -2;
    FILE* f = fopen(path, "w");
    if (!f) return -3;
    fprintf(f, "layer,expert,count\n");
    for (int l = 0; l < 40; ++l) {
        for (int e = 0; e < 256; ++e) {
            fprintf(f, "%d,%d,%llu\n", l, e, h[l * 256 + e]);
        }
    }
    fclose(f);
    return 0;
}


static int brane_topk() {
    static int k = -1;
    if (k < 0) {
        const char* e = getenv("BRANE_TOPK");
        int v = e ? atoi(e) : 8;
        k = (v >= 1 && v <= 8) ? v : 8;
        if (k < 8) fprintf(stderr, "BRANE_TOPK active: top-%d/8 experts per token\n", k);
    }
    return k;
}

__global__ void brane_apply_topk_kernel(int* ids, float* w, int topk) {
    int m = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    if (lane >= 8) return;
    __shared__ float sw[8];
    float my_w = (lane < topk) ? w[m * 8 + lane] : 0.f;
    sw[lane] = my_w;
    __syncthreads();
    float sum = 0.f;
    for (int i = 0; i < topk; ++i) sum += sw[i];
    if (lane < topk) {
        w[m * 8 + lane] = (sum > 0.f) ? (my_w / sum) : (1.f / (float)topk);
    } else {
        ids[m * 8 + lane] = -1;
        w[m * 8 + lane] = 0.f;
    }
}

static void moe_unified(Persist* p, Layer& L, int M) {
    int li = (int)(&L - p->layers);
    int do_cmp = 0;
    if (!g_moe_cmp_done) {
        const char* env = getenv("QWEN4_MOE_CMP");
        if (env && env[0] == '1' && li == 0 && !g_swizzled[0]) {
            moe_step(p, L, p->bblock, p->dbg_moe);
            do_cmp = 1;
            g_moe_cmp_done = 1;
        }
    }
    if (li >= 0 && li < 40 && !g_swizzled[li]) {
        const char* cmp_env = getenv("QWEN4_MOE_CMP");
        int do_cos = (li == 0 && M >= 8 && cmp_env && cmp_env[0] == '1');
        int ncmp = (M >= 128) ? 128 : 8;
        float* cmp_ref = nullptr;
        int* cmp_ids = nullptr;
        float* cmp_w = nullptr;
        if (do_cos) {
            cmp_ids = (int*)malloc((size_t)ncmp * 8 * sizeof(int));
            cmp_w = (float*)malloc((size_t)ncmp * 8 * sizeof(float));
            CHECK_CUDA(cudaMalloc(&cmp_ref, (size_t)ncmp * kH * sizeof(float)));
            for (int tok = 0; tok < ncmp; tok++) {
                moe_step(p, L, p->bblock + (size_t)tok * kH, p->dbg_moe);
                CHECK_CUDA(cudaMemcpy(cmp_ref + (size_t)tok * kH, p->wsum, (size_t)kH * sizeof(float), cudaMemcpyDeviceToDevice));
                CHECK_CUDA(cudaMemcpy(cmp_ids + tok * 8, p->top_ids, 8 * sizeof(int), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(cmp_w + tok * 8, p->top_w, 8 * sizeof(float), cudaMemcpyDeviceToHost));
            }
            CHECK_CUDA(cudaMemcpy(p->moe_ids, cmp_ids, (size_t)ncmp * 8 * sizeof(int), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(p->moe_wt, cmp_w, (size_t)ncmp * 8 * sizeof(float), cudaMemcpyHostToDevice));
        }
        int rc = qwen4_tf_moe_prepare(li, L.ex_gate_p, L.ex_gate_s, L.ex_gate_ts, L.ex_up_p, L.ex_up_s, L.ex_up_ts, L.ex_down_p, L.ex_down_s, L.ex_down_ts);
        if (rc) fprintf(stderr, "TF_MOE prepare %d rc %d\n", li, rc);
        cudaFree(L.ex_gate_p); cudaFree(L.ex_gate_s);
        cudaFree(L.ex_up_p); cudaFree(L.ex_up_s);
        cudaFree(L.ex_down_p); cudaFree(L.ex_down_s);
        L.ex_gate_p = L.ex_gate_s = L.ex_up_p = L.ex_up_s = L.ex_down_p = L.ex_down_s = nullptr;
        g_swizzled[li] = 1;
        fflush(stderr);
        if (do_cos) {
            float* got = nullptr;
            CHECK_CUDA(cudaMalloc(&got, (size_t)ncmp * kH * sizeof(float)));
            ck_launch(qwen4_tf_moe(0, p->bblock, p->moe_ids, p->moe_wt, got, 1), "tf-cmp-1");
            moe_cos("M1", got, cmp_ref, kH);
            ck_launch(qwen4_tf_moe(0, p->bblock, p->moe_ids, p->moe_wt, got, 8), "tf-cmp-8");
            moe_cos("M8", got, cmp_ref, 8 * kH);
            if (ncmp >= 128) {
                ck_launch(qwen4_tf_moe(0, p->bblock, p->moe_ids, p->moe_wt, got, 128), "tf-cmp-128");
                moe_cos("M128", got, cmp_ref, 128 * kH);
            }
            cudaFree(got);
            cudaFree(cmp_ref);
            free(cmp_ids);
            free(cmp_w);
        }
    }
    do_cmp = 0;
    bool moe_all_prepped = false;
    __nv_bfloat16* moe_xbf = nullptr;
    unsigned char* moe_xq_fp8 = nullptr;
    float* moe_xs_fp8 = nullptr;
    static float* g_se_gu_xs = nullptr;
    if (M > 64 && !g_se_gu_xs) cudaMalloc(&g_se_gu_xs, 8192 * sizeof(float));
    if (M > 64 && L.router.kind == 0 && L.se_gu.w && L.se_gu.kind == 1 && L.se_down.kind == 1 && g_se_gu_xs &&
        qwen4_dense_bf16_get_xbuf(M, 2048, &moe_xbf) == 0 &&
        qwen4_dense_fp8_get_xbuf(M, 2048, &moe_xq_fp8, &moe_xs_fp8) == 0 &&
        qwen4_tf_moe_prep_all(li, p->bblock, L.se_gatew, p->bsig, moe_xbf, moe_xq_fp8, g_se_gu_xs, M) == 0) {
        moe_all_prepped = true;
    }
    qwen4_sub_begin(p, 121);
    if (moe_all_prepped && qwen4_dense_bf16_mnk_reuse((const unsigned short*)L.router.w, p->blogits, M, L.router.N, L.router.K) == 0) {
    } else {
        gemm_cs(L.router, p->bblock, p->blogits, M);
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 122);
    bool se_bf_fused = false;
    bool se_gw_fused = false;
    const float* se_xscale = nullptr;
    __nv_bfloat16* se_bf_buf = reinterpret_cast<__nv_bfloat16*>(p->bshd);
    static float* g_se_mid_xs = nullptr;
    if (M > 64 && !g_se_mid_xs) cudaMalloc(&g_se_mid_xs, 8192 * sizeof(float));
    unsigned char* se_mid_xq = nullptr;
    float* se_mid_xs_tmp = nullptr;
    const float* gu_xs = nullptr;
    __nv_bfloat16* se_gu_bf = reinterpret_cast<__nv_bfloat16*>(p->bsh_gu);
    bool se_gu_ok = false;
    if (moe_all_prepped && qwen4_dense_fp8_mnk_preq_raw_bf16(moe_xq_fp8, L.se_gu.w, se_gu_bf, M, L.se_gu.N, L.se_gu.K) == 0) {
        gu_xs = g_se_gu_xs;
        se_gu_ok = true;
    } else if (M > 64 && L.se_gu.w && L.se_gu.kind == 1 && L.se_down.kind == 1 && g_se_mid_xs &&
               gemm_cs_raw_bf16(L.se_gu, p->bblock, se_gu_bf, &gu_xs, M)) {
        se_gu_ok = true;
    }
    if (se_gu_ok && g_se_mid_xs && qwen4_dense_fp8_get_xbuf(M, 512, &se_mid_xq, &se_mid_xs_tmp) == 0) {
        silu_mul_scaled_bf_quant_fp8_k<<<M, 128, 0, cudaStreamPerThread>>>(
            se_gu_bf, gu_xs, L.se_gu.scales, se_mid_xq, g_se_mid_xs, M);
        if (qwen4_dense_fp8_mnk_preq_raw_bf16(se_mid_xq, L.se_down.w, se_bf_buf, M, L.se_down.N, L.se_down.K) == 0) {
            se_bf_fused = true;
            se_gw_fused = true;
            se_xscale = g_se_mid_xs;
        }
    }
    if (!se_bf_fused) {
        if (L.se_gu.w) {
            if (M > 64 && L.router.kind == 0 && L.se_gu.kind == 0 &&
                qwen4_dense_bf16_mnk_reuse((const unsigned short*)L.se_gu.w, p->bsh_gu, M, L.se_gu.N, L.se_gu.K) == 0) {
            } else {
                gemm_cs(L.se_gu, p->bblock, p->bsh_gu, M);
            }
            silu_mul_fused_kernel<<<(M * kI + 255) / 256, 256, 0, cudaStreamPerThread>>>(p->bsh_gu, p->bshm, M);
        } else {
            gemm_cs(L.se_gate, p->bblock, p->bshg, M);
            gemm_cs(L.se_up, p->bblock, p->bshu, M);
            silu_mul_kernel<<<(M * kI + 255) / 256, 256>>>(p->bshg, p->bshu, p->bshm, M * kI);
        }
        if (M > 64 && L.se_down.kind == 1 && gemm_cs_raw_bf16(L.se_down, p->bshm, se_bf_buf, &se_xscale, M)) {
            se_bf_fused = true;
            se_gw_fused = true;
        } else {
            gemm_cs(L.se_down, p->bshm, p->bshd, M);
        }
    }
    if (!se_gw_fused) {
        gemv_fp32_kernel<<<dim3(1, M), 128, kH * sizeof(float)>>>(L.se_gatew, p->bblock, p->bsig, 1, kH);
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 123);
    if (!g_brane_exp_init) brane_init_expert_hooks();
    int n_exp = brane_layer_experts(li);
    if (g_brane_exp_mask && n_exp == kExperts) brane_apply_mask_kernel<<<M, 256>>>(p->blogits, g_brane_exp_mask + li * kExperts, kExperts);
    top8_kernel<<<M, 32>>>(p->blogits, p->moe_ids, p->moe_wt, n_exp);
    if (brane_topk() < 8) brane_apply_topk_kernel<<<M, 8>>>(p->moe_ids, p->moe_wt, brane_topk());
    if (g_brane_exp_hist) brane_record_hist_kernel<<<M, 8>>>(p->moe_ids, g_brane_exp_hist + li * kExperts);
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 124);
    if (moe_all_prepped && se_bf_fused &&
        qwen4_tf_moe_shared_bf_prepped(li, p->moe_ids, p->moe_wt, se_bf_buf, se_xscale, L.se_down.scales, p->bsig, p->bmoe, M) == 0) {
    } else if (se_bf_fused && se_gw_fused &&
        qwen4_tf_moe_shared_bf_gw(li, p->bblock, p->moe_ids, p->moe_wt, se_bf_buf, se_xscale, L.se_down.scales, L.se_gatew, p->bsig, p->bmoe, M) == 0) {
    } else if (se_bf_fused && !se_gw_fused &&
               qwen4_tf_moe_shared_bf(li, p->bblock, p->moe_ids, p->moe_wt, se_bf_buf, se_xscale, L.se_down.scales, p->bsig, p->bmoe, M) == 0) {
    } else {
        if (se_gw_fused) gemv_fp32_kernel<<<dim3(1, M), 128, kH * sizeof(float)>>>(L.se_gatew, p->bblock, p->bsig, 1, kH);
        if (se_bf_fused) gemm_cs(L.se_down, p->bshm, p->bshd, M);
        ck_launch(qwen4_tf_moe_shared(li, p->bblock, p->moe_ids, p->moe_wt, p->bshd, p->bsig, p->bmoe, M), "tf-moe-sh");
    }
    qwen4_sub_end(p);
}

static int g_moe1_v3 = -1;

static void moe_v3(Persist* p, Layer& L, int M) {
    gemm_cs(L.router, p->bblock, p->blogits, M);
    if (L.se_gu.w) {
        gemm_cs(L.se_gu, p->bblock, p->bsh_gu, M);
        silu_mul_fused_kernel<<<(M * kI + 255) / 256, 256, 0, cudaStreamPerThread>>>(p->bsh_gu, p->bshm, M);
    } else {
        gemm_cs(L.se_gate, p->bblock, p->bshg, M);
        gemm_cs(L.se_up, p->bblock, p->bshu, M);
        silu_mul_kernel<<<(M * kI + 255) / 256, 256>>>(p->bshg, p->bshu, p->bshm, M * kI);
    }
    gemm_cs(L.se_down, p->bshm, p->bshd, M);
    gemv_fp32_kernel<<<dim3(1, M), 128, kH * sizeof(float)>>>(L.se_gatew, p->bblock, p->bsig, 1, kH);
    for (int off = 0; off < M; off += 8) {
        int m = M - off;
        if (m > 8) m = 8;
        top8_kernel<<<m, 32>>>(p->blogits + (size_t)off * kExperts, p->moe_ids, p->moe_wt, kExperts);
        ck_launch(qwen4_launch_moe_gate_up_silu(
            p->bblock + (size_t)off * kH,
            L.ex_gate_p, L.ex_gate_s, L.ex_gate_ts,
            L.ex_up_p, L.ex_up_s, L.ex_up_ts,
            p->moe_ids, p->moe_inter, m, kExperts, kI, kH), "moe-up");
        ck_launch(qwen4_launch_moe_down_wsum(
            p->moe_inter, L.ex_down_p, L.ex_down_s, L.ex_down_ts,
            p->moe_ids, p->moe_wt, p->bmoe + (size_t)off * kH,
            m, kExperts, kH, kI), "moe-down");
    }
    add_shared_m_kernel<<<(M * kH + 255) / 256, 256>>>(p->bmoe, p->bshd, p->bsig, p->bmoe, M * kH, kH);
}

static void run_moe(Persist* p, Layer& L, int M) {
    moe_unified(p, L, M);
}

__global__ void qsa_split_m_kernel(const float* q, float* qh, float* gh, int M) {
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || i >= 4096) return;
    int h = i >> 8;
    int j = i & 255;
    const float* src = q + (size_t)m * kH4;
    qh[(size_t)m * 4096 + i] = src[h * 512 + j];
    gh[(size_t)m * 4096 + i] = src[h * 512 + 256 + j];
}

__global__ void rms_rope_m_kernel(float* x, const float* w, const float* rope, const int* dpos, int stride, int M) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= M) return;
    int t = (int)threadIdx.x;
    int position = *dpos + m;
    const float* cos = rope + (size_t)position * 64;
    const float* sin = cos + 32;
    float* row = x + (size_t)m * stride + h * 256;
    __shared__ float red[256];
    __shared__ float tmp[256];
    float v = row[t];
    red[t] = v * v;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / 256.f + 1e-6f);
    tmp[t] = v * inv * (1.f + w[t]);
    __syncthreads();
    if (t < 32) {
        float r1 = tmp[t];
        float r2 = tmp[32 + t];
        float c = cos[t];
        float s = sin[t];
        tmp[t] = r1 * c - r2 * s;
        tmp[32 + t] = r2 * c + r1 * s;
    }
    __syncthreads();
    row[t] = tmp[t];
}

__global__ void cache_write_m_kernel(const float* k, const float* v, __nv_bfloat16* dk, __nv_bfloat16* dv, const int* dpos, int M) {
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || i >= 512) return;
    int seq = *dpos + m;
    dk[(size_t)seq * 512 + i] = __float2bfloat16(k[(size_t)m * 512 + i]);
    dv[(size_t)seq * 512 + i] = __float2bfloat16(v[(size_t)m * 512 + i]);
}

__global__ void copy_idx_m_kernel(const float* src, float* raw, const int* dpos, int M) {
    int m = (int)blockIdx.x;
    int i = (int)threadIdx.x;
    if (m >= M || i >= 128) return;
    int position = *dpos + m;
    raw[(size_t)(position & kIdxRawMask) * 128 + i] = src[(size_t)m * 640 + 512 + i];
}

__global__ void idx_compress_m_kernel(const float* raw, const float* k_ln, float* k_out, const int* dpos, int M) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int position = *dpos + m;
    if ((position + 1) % 4 != 0) return;
    int group = (position + 1) / 4 - 1;
    const int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int t = 0; t < 4; t++) {
        const float* s = raw + (size_t)((group * 4 + t) & kIdxRawMask) * 128;
        a0 += s[lane];
        a1 += s[lane + 32];
        a2 += s[lane + 64];
        a3 += s[lane + 96];
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    float* dst = k_out + (size_t)group * 128;
    dst[lane] = a0 * inv * (1.f + k_ln[lane]);
    dst[lane + 32] = a1 * inv * (1.f + k_ln[lane + 32]);
    dst[lane + 64] = a2 * inv * (1.f + k_ln[lane + 64]);
    dst[lane + 96] = a3 * inv * (1.f + k_ln[lane + 96]);
    __syncwarp();
    int pos = group * 4;
    double ang = (double)pos * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_snap_m_kernel(const float* raw, float* dst, const int* dpos, int q, int n) {
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= n || i >= 512) return;
    int position = *dpos + m;
    int base = (position & ~3) & kIdxRawMask;
    dst[((size_t)m * 10 + q) * 4 * 128 + i] = raw[(size_t)base * 128 + i];
}

__global__ void idx_q_m_kernel(const float* proj, const float* q_ln, float* q_post, const int* dpos, int m_base, int mcount) {
    int m = m_base + (int)blockIdx.x;
    const int lane = (int)threadIdx.x & 31;
    const int h = (int)threadIdx.x >> 5;
    if (h >= 4) return;
    int position = *dpos + m;
    const float* src = proj + (size_t)m * 640 + h * 128;
    float* dst = q_post + (size_t)m * 512 + h * 128;
    float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
    float ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    dst[lane] = r0 * inv * (1.f + q_ln[lane]);
    dst[lane + 32] = r1 * inv * (1.f + q_ln[lane + 32]);
    dst[lane + 64] = r2 * inv * (1.f + q_ln[lane + 64]);
    dst[lane + 96] = r3 * inv * (1.f + q_ln[lane + 96]);
    __syncwarp();
    double ang = (double)position * pow(1e7, -((double)(2 * lane) / 64.0));
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = dst[lane];
    float x2 = dst[32 + lane];
    dst[lane] = x1 * c - x2 * s;
    dst[32 + lane] = x2 * c + x1 * s;
}

__global__ void idx_topk_fix_m_kernel(const float* scores, int* block_idx, int* expanded, const int* dpos, int m_base) {
    return;
    int m = m_base + (int)blockIdx.x;
    int position = *dpos + m;
    int ncomp = (position + 1) / 4;
    if (ncomp > 4096) ncomp = 4096;
    if (ncomp <= 2048) return;
    __shared__ float sv[4096];
    __shared__ int si[4096];
    const int nt = (int)blockDim.x;
    const int topk = 512;
    const int ratio = 4;
    const float* sc = scores + (size_t)m * 4096;
    int* bi = block_idx + (size_t)m * 512;
    int* ex = expanded + (size_t)m * 2052;
    for (int i = (int)threadIdx.x; i < 4096; i += nt) {
        if (i < ncomp) {
            sv[i] = sc[i];
            si[i] = i;
        } else {
            sv[i] = -1.0e30f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    for (int k = 2; k <= 4096; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = (int)threadIdx.x; t < 4096; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0) ? idx_worse(sv[t], si[t], sv[ixj], si[ixj])
                                                   : idx_worse(sv[ixj], si[ixj], sv[t], si[t]);
                    if (swap_it) {
                        float tf = sv[t];
                        sv[t] = sv[ixj];
                        sv[ixj] = tf;
                        int ti = si[t];
                        si[t] = si[ixj];
                        si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    int limit = ncomp < 4096 ? ncomp : 4096;
    int nwrite = topk < limit ? topk : limit;
    if (threadIdx.x == 0) {
        for (int r = 0; r < topk; r++) bi[r] = (r < nwrite) ? si[r] : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int complete = nwrite;
        int expanded_count = complete * ratio;
        int tail_start = ((position + 1) / ratio) * ratio;
        int tail_count = (position + 1) - tail_start;
        int output_width = topk * ratio + ratio - 1;
        for (int col = 0; col < output_width; col++) {
            int token = -1;
            if (col < expanded_count) {
                int br = col / ratio;
                int off = col - br * ratio;
                int b = bi[br];
                token = (b >= 0) ? b * ratio + off : -1;
            } else {
                int tail_off = col - expanded_count;
                if (tail_off < tail_count && tail_off < ratio - 1) token = tail_start + tail_off;
            }
            ex[col] = token;
        }
        ex[output_width] = expanded_count + tail_count;
    }
}

__global__ void repeat4_m_kernel(const float* e, float* h, int M) {
    int m = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (m >= M || i >= kH) return;
    float v = e[(size_t)m * kH + i];
    float* row = h + (size_t)m * kH4;
    row[i] = v;
    row[kH + i] = v;
    row[2 * kH + i] = v;
    row[3 * kH + i] = v;
}

__global__ void combine_4stream_m_kernel(const float* res, const float* blockv, const float* inj, float* out, int M) {
    int m = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int n = kHC * kH;
    if (m >= M || idx >= n) return;
    int s = idx / kH;
    int h = idx - s * kH;
    const float* r = res + (size_t)m * kH4;
    const float* b = blockv + (size_t)m * kH;
    const float* in = inj + (size_t)m * kHC;
    float* o = out + (size_t)m * kH4;
    float inj_gate = 2.0f / (1.0f + expf(-in[s] / (float)kHC));
    o[idx] = r[idx] + b[h] * inj_gate;
}

__global__ void combine_4stream_m_kernel_bf(const __nv_bfloat16* res, const float* blockv, const float* inj, __nv_bfloat16* out, int M) {
    int m = (int)blockIdx.y;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int n = kHC * kH;
    if (m >= M || idx >= n) return;
    int s = idx / kH;
    int h = idx - s * kH;
    const __nv_bfloat16* r = res + (size_t)m * kH4;
    const float* b = blockv + (size_t)m * kH;
    const float* in = inj + (size_t)m * kHC;
    __nv_bfloat16* o = out + (size_t)m * kH4;
    float inj_gate = 2.0f / (1.0f + expf(-in[s] / (float)kHC));
    o[idx] = __float2bfloat16(__bfloat162float(r[idx]) + b[h] * inj_gate);
}

static void qsa_attn_range(Persist* p, Layer& L, int m_base, int mcount, int sparse) {
    if (mcount < 1) return;
    if (!sparse) {
        qwen4_sub_begin(p, 132);
        qsa_flash_pos_kernel<<<dim3(16, mcount), 128>>>(
            p->bqrope + (size_t)m_base * 4096, L.k_cache, L.v_cache,
            p->bncore + (size_t)m_base * 4096, g_dpos, mcount);
        sigmoid_mul_vec_kernel<<<(mcount * 4096 + 255) / 256, 256>>>(
            p->bqgate + (size_t)m_base * 4096, p->bncore + (size_t)m_base * 4096,
            p->bahead + (size_t)m_base * 4096, mcount * 4096);
        qwen4_sub_end(p);
        return;
    }
    qwen4_sub_begin(p, 131);
    idx_q_m_kernel<<<mcount, 128>>>(p->bidx, L.idx_qln, p->idx_q, g_dpos, m_base, mcount);
    ck_launch(qwen4_launch_qsa_score_topk_pos_m(
        p->idx_q, L.idx_comp, p->idx_scores, p->idx_blocks, p->idx_exp, g_dpos, m_base, mcount), "qsa-score");
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 132);
    qsa_sparse_m_kernel<<<dim3(16, mcount), 512>>>(
        p->bqrope, p->bqgate, L.k_cache, L.v_cache, p->idx_exp, p->bahead, g_dpos, m_base, mcount);
    qwen4_sub_end(p);
}

static void run_hc_bf(Persist* p, const __nv_bfloat16* h, const float* block, const float* prev_inj,
                       const float* norm, const unsigned short* down, const unsigned short* up,
                       __nv_bfloat16* h_out, float* y, float* inj_out, int M, int has_prev, int use_combine,
                       const unsigned char* down_fp8 = nullptr, const float* down_s = nullptr,
                       const unsigned char* up_fp8 = nullptr, const float* up_s = nullptr) {
    qwen4_sub_begin(p, 111);
    Qwen4HcParamsBf hp{};
    hp.h_prev = h;
    hp.block_out = has_prev ? block : nullptr;
    hp.prev_inj = (has_prev && prev_inj) ? prev_inj : nullptr;
    hp.norm_w = norm;
    hp.w_down = down;
    hp.w_up = up;
    hp.h_out = h_out;
    hp.xn = p->bxn;
    hp.lowrank = p->blow;
    hp.inj = (use_combine && inj_out) ? inj_out : nullptr;
    hp.y = y;
    hp.M = M;
    hp.has_prev = has_prev;
    hp.use_combine = use_combine;
    hp.w_down_fp8 = down_fp8;
    hp.s_down_fp8 = down_s;
    hp.w_up_fp8 = up_fp8;
    hp.s_up_fp8 = up_s;
    ck_launch(qwen4_launch_hc_wide_bf(&hp), "hc-wide-bf");
    qwen4_sub_end(p);
}


__global__ void __launch_bounds__(256)
qsa_prep_fused_bf_k(
    const __nv_bfloat16* __restrict__ qkv_bf,
    const float* __restrict__ as,
    const float* __restrict__ bs,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope,
    const int* __restrict__ dpos,
    __nv_bfloat16* __restrict__ qbf_out,
    float* __restrict__ gh_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int M)
{
    const int blk = (int)blockIdx.x;
    const int m = (int)blockIdx.y;
    if (m >= M) return;
    const int d = (int)threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const float a = as[m];
    const int pos = *dpos + m;
    const float* cos = rope + (size_t)pos * 64;
    const float* sin = cos + 32;

    __shared__ float sm[8];
    __shared__ float tmp[256];

    if (blk < 16) {
        const int h = blk;
        const int q_col = h * 512 + d;
        const int g_col = q_col + 256;
        const float qv = __bfloat162float(qkv_bf[(size_t)m * 9216 + q_col]) * a * bs[q_col];
        const float gv = __bfloat162float(qkv_bf[(size_t)m * 9216 + g_col]) * a * bs[g_col];
        gh_out[(size_t)m * 4096 + h * 256 + d] = gv;

        float ss = qv * qv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) sm[0] = rsqrtf(v * (1.f / 256.f) + 1e-6f);
        }
        __syncthreads();
        const float qn = qv * sm[0] * (1.f + q_norm[d]);
        tmp[d] = qn;
        __syncthreads();

        float out_v = qn;
        if (d < 32) {
            out_v = tmp[d] * cos[d] - tmp[d + 32] * sin[d];
        } else if (d < 64) {
            int k = d - 32;
            out_v = tmp[d] * cos[k] + tmp[k] * sin[k];
        }
        qbf_out[(size_t)m * 4096 + h * 256 + d] = __float2bfloat16(out_v);
    } else {
        const int kh = blk - 16;
        const int k_col = 8192 + kh * 256 + d;
        const int v_col = 8704 + kh * 256 + d;
        const float kv = __bfloat162float(qkv_bf[(size_t)m * 9216 + k_col]) * a * bs[k_col];
        const float vv = __bfloat162float(qkv_bf[(size_t)m * 9216 + v_col]) * a * bs[v_col];
        v_cache[(size_t)pos * 512 + kh * 256 + d] = __float2bfloat16(vv);

        float ss = kv * kv;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) sm[0] = rsqrtf(v * (1.f / 256.f) + 1e-6f);
        }
        __syncthreads();
        const float kn = kv * sm[0] * (1.f + k_norm[d]);
        tmp[d] = kn;
        __syncthreads();

        float out_k = kn;
        if (d < 32) {
            out_k = tmp[d] * cos[d] - tmp[d + 32] * sin[d];
        } else if (d < 64) {
            int k = d - 32;
            out_k = tmp[d] * cos[k] + tmp[k] * sin[k];
        }
        k_cache[(size_t)pos * 512 + kh * 256 + d] = __float2bfloat16(out_k);
    }
}

static void run_qsa(Persist* p, Layer& L, int pos_start, int M) {
    qwen4_sub_begin(p, 130);
    const float* bq_p = p->bq;
    float* bk_p = p->bk;
    const float* bv_p = p->bv;
    bool qsa_split_done = false;
    bool qsa_bf_prep_done = false;
    __nv_bfloat16* qbf_direct = reinterpret_cast<__nv_bfloat16*>(p->bqrope);
    if (L.qsa_qkv.w) {
        const float* xscale = nullptr;
        __nv_bfloat16* qsa_bf_buf = reinterpret_cast<__nv_bfloat16*>(p->bqsa_qkv);
        if (M > 64 && !p->save_snaps && gemm_cs_raw_bf16(L.qsa_qkv, p->bblock, qsa_bf_buf, &xscale, M)) {
            qsa_prep_fused_bf_k<<<dim3(18, M), 256, 0, cudaStreamPerThread>>>(
                qsa_bf_buf, xscale, L.qsa_qkv.scales, L.q_norm, L.k_norm, p->rope, g_dpos,
                qbf_direct, p->bqgate, L.k_cache, L.v_cache, M);
            qsa_split_done = true;
            qsa_bf_prep_done = true;
        } else if (gemm_cs_raw_bf16(L.qsa_qkv, p->bblock, qsa_bf_buf, &xscale, M)) {
            split_qsa_qkv_gate_scaled_bf4<<<dim3((2304 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                qsa_bf_buf, xscale, L.qsa_qkv.scales, p->bqrope, p->bqgate, p->bk, p->bv, M);
            qsa_split_done = true;
        } else if (gemm_cs_raw(L.qsa_qkv, p->bblock, p->bqsa_qkv, &xscale, M)) {
            split_qsa_qkv_gate_scaled_f4<<<dim3((2304 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(
                p->bqsa_qkv, xscale, L.qsa_qkv.scales, p->bqrope, p->bqgate, p->bk, p->bv, M);
            qsa_split_done = true;
        } else if (M == 1) {
            bq_p = p->bqsa_qkv;
            bk_p = p->bqsa_qkv + 8192;
            bv_p = p->bqsa_qkv + 8704;
        } else {
            split_qsa_qkv_kernel<<<dim3((9216 + 255) / 256, M), 256, 0, cudaStreamPerThread>>>(p->bqsa_qkv, p->bq, p->bk, p->bv, M);
        }
    } else {
        gemm_cs(L.q, p->bblock, p->bq, M);
        gemm_cs(L.k, p->bblock, p->bk, M);
        gemm_cs(L.v, p->bblock, p->bv, M);
    }
    if (L.idx_qk.w) {
        if (qsa_bf_prep_done && L.idx_qk.kind == 1 && L.idx_qk.scales &&
            qwen4_dense_fp8_mnk_reuse(L.idx_qk.w, L.idx_qk.scales, p->bidx, M, L.idx_qk.N, L.idx_qk.K) == 0) {
        } else {
            gemm_cs(L.idx_qk, p->bblock, p->bidx, M);
        }
    }
    if (!qsa_bf_prep_done) {
        if (!qsa_split_done) qsa_split_m_kernel<<<dim3(16, M), 256>>>(bq_p, p->bqrope, p->bqgate, M);
        rms_rope_m_kernel<<<dim3(16, M), 256>>>(p->bqrope, L.q_norm, p->rope, g_dpos, 4096, M);
        if (M >= 64 && !p->save_snaps) {
            rms_rope_k_cache_write_m_kernel<<<dim3(2, M), 256, 0, cudaStreamPerThread>>>(
                bk_p, bv_p, L.k_norm, p->rope, L.k_cache, L.v_cache, g_dpos, M);
        } else {
            rms_rope_m_kernel<<<dim3(2, M), 256>>>(bk_p, L.k_norm, p->rope, g_dpos, 512, M);
            cache_write_m_kernel<<<dim3(2, M), 256>>>(bk_p, bv_p, L.k_cache, L.v_cache, g_dpos, M);
        }
    }
    qwen4_sub_end(p);
    qwen4_sub_begin(p, 131);
    if (L.idx_raw) {
        copy_idx_m_kernel<<<M, 128>>>(p->bidx, L.idx_raw, g_dpos, M);
        idx_compress_m_kernel<<<M, 32>>>(L.idx_raw, L.idx_kln, L.idx_comp, g_dpos, M);
        if (p->save_snaps) {
            int q = qsa_index(p, L);
            int n = M < 8 ? M : 8;
            idx_snap_m_kernel<<<dim3(2, n), 256>>>(L.idx_raw, p->snap_idx, g_dpos, q, n);
        }
    }
    qwen4_sub_end(p);
    unsigned char* qsa_out_xq = nullptr;
    float* qsa_out_xs = nullptr;
    bool qsa_direct_fp8 = (M > 64 && L.o.kind == 1 && L.o.w && L.o.scales &&
                           qwen4_dense_fp8_get_xbuf(M, 4096, &qsa_out_xq, &qsa_out_xs) == 0);
    if (M > 64) {
        auto one = [&](int base, int count, int sparse) {
            if (count < 1) return;
            if (sparse) {
                for (int sb = 0; sb < count; sb += 1024) {
                    int sc = count - sb;
                    if (sc > 1024) sc = 1024;
                    int sub_base = base + sb;
                    qwen4_sub_begin(p, 131);
                    idx_q_m_kernel<<<sc, 128>>>(p->bidx, L.idx_qln, p->idx_q, g_dpos, sub_base, sc);
                    ck_launch(qwen4_launch_qsa_score_hostpos_m(
                        p->idx_q, L.idx_comp, p->idx_scores, g_dpos, pos_start, sub_base, sc), "qsa-score");
                    qwen4_sub_end(p);
                    qwen4_sub_begin(p, 134);
                    ck_launch(qwen4_launch_qsa_topk_m(
                        p->idx_scores, p->idx_blocks, p->idx_exp, g_dpos, sub_base, sc), "qsa-topk");
                    qwen4_sub_end(p);
                    qwen4_sub_begin(p, 132);
                    if (qsa_bf_prep_done && qsa_direct_fp8) {
                        ck_launch(qwen4_tf_qsa_sparse_bf_fp8(
                            qbf_direct + (size_t)sub_base * 4096, p->bqgate + (size_t)sub_base * 4096,
                            L.k_cache, L.v_cache, p->idx_exp + (size_t)sub_base * 2052,
                            qsa_out_xq + (size_t)sub_base * 4096, qsa_out_xs + sub_base,
                            pos_start + sub_base, sc), "tf-qsa-sparse-bf");
                    } else {
                        ck_launch(qwen4_tf_qsa_sparse(
                            p->bqrope + (size_t)sub_base * 4096, L.k_cache, L.v_cache, p->idx_exp + (size_t)sub_base * 2052,
                            p->bncore + (size_t)sub_base * 4096, pos_start + sub_base, sc), "tf-qsa-sparse");
                        if (qsa_direct_fp8) {
                            qsa_sigmoid_mul_quant_fp8_k<<<sc, 256, 0, cudaStreamPerThread>>>(
                                p->bqgate + (size_t)sub_base * 4096, p->bncore + (size_t)sub_base * 4096,
                                qsa_out_xq + (size_t)sub_base * 4096, qsa_out_xs + sub_base, sc);
                        } else {
                            sigmoid_mul_vec_kernel<<<(sc * 4096 + 255) / 256, 256>>>(
                                p->bqgate + (size_t)sub_base * 4096, p->bncore + (size_t)sub_base * 4096,
                                p->bahead + (size_t)sub_base * 4096, sc * 4096);
                        }
                    }
                    qwen4_sub_end(p);
                }
            } else {
                qwen4_sub_begin(p, 132);
                if (qsa_bf_prep_done && qsa_direct_fp8) {
                    ck_launch(qwen4_tf_qsa_dense_bf_fp8(
                        qbf_direct + (size_t)base * 4096, p->bqgate + (size_t)base * 4096,
                        L.k_cache, L.v_cache,
                        qsa_out_xq + (size_t)base * 4096, qsa_out_xs + base,
                        pos_start + base, count), "tf-qsa-dense-bf");
                } else {
                    ck_launch(qwen4_tf_qsa_dense(
                        p->bqrope + (size_t)base * 4096, L.k_cache, L.v_cache,
                        p->bncore + (size_t)base * 4096, pos_start + base, count), "tf-qsa-dense");
                    if (qsa_direct_fp8) {
                        qsa_sigmoid_mul_quant_fp8_k<<<count, 256, 0, cudaStreamPerThread>>>(
                            p->bqgate + (size_t)base * 4096, p->bncore + (size_t)base * 4096,
                            qsa_out_xq + (size_t)base * 4096, qsa_out_xs + base, count);
                    } else {
                        sigmoid_mul_vec_kernel<<<(count * 4096 + 255) / 256, 256>>>(
                            p->bqgate + (size_t)base * 4096, p->bncore + (size_t)base * 4096,
                            p->bahead + (size_t)base * 4096, count * 4096);
                    }
                }
                qwen4_sub_end(p);
            }
        };
        if (pos_start + M <= 2048 || !L.idx_qk.w) one(0, M, 0);
        else if (pos_start >= 2048) one(0, M, 1);
        else {
            int n_lo = 2048 - pos_start;
            if (n_lo < 0) n_lo = 0;
            if (n_lo > M) n_lo = M;
            one(0, n_lo, 0);
            one(n_lo, M - n_lo, 1);
        }
        if (qsa_direct_fp8) {
            qwen4_sub_begin(p, 133);
            ck_launch(qwen4_dense_fp8_mnk_preq(qsa_out_xq, qsa_out_xs, L.o.w, L.o.scales, p->battn, M, L.o.N, L.o.K), "qsa-o-preq");
            qwen4_sub_end(p);
            L.cache_len = pos_start + M;
            return;
        }
    } else if (pos_start + M <= 2048 || !L.idx_qk.w) {
        qsa_attn_range(p, L, 0, M, 0);
    } else if (pos_start >= 2048) {
        qsa_attn_range(p, L, 0, M, 1);
    } else {
        int n_lo = 2048 - pos_start;
        if (n_lo < 0) n_lo = 0;
        if (n_lo > M) n_lo = M;
        qsa_attn_range(p, L, 0, n_lo, 0);
        qsa_attn_range(p, L, n_lo, M - n_lo, 1);
    }
    qwen4_sub_begin(p, 133);
    gemm_cs(L.o, p->bahead, p->battn, M);
    qwen4_sub_end(p);
    L.cache_len = pos_start + M;
}
