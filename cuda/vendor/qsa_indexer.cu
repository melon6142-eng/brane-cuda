#include "qwen4_kernels.h"
#include "common/topk_rows.cuh"
#include "common/qmm_frag.cuh"
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdlib>

namespace cg = cooperative_groups;

__device__ __forceinline__ float qsa_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ void qsa_gemv(const float* __restrict__ W, const float* __restrict__ x,
                         float* __restrict__ y, int N, int K) {
    const int lane = (int)threadIdx.x & 31;
    const int wpb = (int)blockDim.x >> 5;
    const int warp = (int)blockIdx.x * wpb + ((int)threadIdx.x >> 5);
    const int nwarps = (int)gridDim.x * wpb;
    for (int n = warp; n < N; n += nwarps) {
        const float* row = W + (size_t)n * (size_t)K;
        float acc = 0.f;
        for (int k = lane; k < K; k += 32) acc += row[k] * x[k];
        acc = qsa_warp_sum(acc);
        if (lane == 0) y[n] = acc;
    }
}

__device__ void rope_neox_warp(float* x, int pos, float theta) {
    const int i = (int)threadIdx.x & 31;
    double inv = pow((double)theta, -((double)(2 * i) / 64.0));
    double ang = (double)pos * inv;
    float c = (float)cos(ang);
    float s = (float)sin(ang);
    float x1 = x[i];
    float x2 = x[32 + i];
    x[i] = x1 * c - x2 * s;
    x[32 + i] = x2 * c + x1 * s;
}

__device__ void qsa_norm_rope_q(float* proj, const float* q_ln, float* q_post, int position, float theta) {
    const int lane = (int)threadIdx.x & 31;
    const int wpb = (int)blockDim.x >> 5;
    const int warp = (int)blockIdx.x * wpb + ((int)threadIdx.x >> 5);
    const int nwarps = (int)gridDim.x * wpb;
    for (int h = warp; h < 4; h += nwarps) {
        float* src = proj + h * 128;
        float* dst = q_post + h * 128;
        float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
        float ss = qsa_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
        dst[lane] = r0 * inv * (1.f + q_ln[lane]);
        dst[lane + 32] = r1 * inv * (1.f + q_ln[lane + 32]);
        dst[lane + 64] = r2 * inv * (1.f + q_ln[lane + 64]);
        dst[lane + 96] = r3 * inv * (1.f + q_ln[lane + 96]);
        __syncwarp();
        rope_neox_warp(dst, position, theta);
    }
}

__device__ void qsa_score_all(const float* q, const float* k, float* scores, int ncomp) {
    int stride = (int)gridDim.x * (int)blockDim.x;
    int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    for (int c = tid; c < ncomp; c += stride) {
        const float* kc = k + (size_t)c * 128;
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = q + h * 128;
            float d = 0.f;
            for (int i = 0; i < 128; ++i) d += qh[i] * kc[i];
            s += fmaxf(d, 0.f);
        }
        scores[c] = s;
    }
}

__device__ __forceinline__ bool qsa_worse(float sa, int ia, float sb, int ib) {
    if (sa != sb) return sa < sb;
    return ia > ib;
}

__device__ void qsa_topk_expand(const float* scores, int* block_idx, int* expanded,
                                int ncomp, int block_topk, int position) {
    __shared__ float sv[2048];
    __shared__ int si[2048];
    if (blockIdx.x != 0) return;
    const int nt = (int)blockDim.x;
    for (int i = (int)threadIdx.x; i < 2048; i += nt) {
        if (i < ncomp) {
            sv[i] = scores[i];
            si[i] = i;
        } else {
            sv[i] = -1.0e30f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = (int)threadIdx.x; t < 2048; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0) ? qsa_worse(sv[t], si[t], sv[ixj], si[ixj])
                                                   : qsa_worse(sv[ixj], si[ixj], sv[t], si[t]);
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
    if ((int)threadIdx.x == 0) {
        int nwrite = block_topk < ncomp ? block_topk : ncomp;
        for (int r = 0; r < block_topk; ++r) block_idx[r] = (r < nwrite) ? si[r] : -1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int ratio = 4;
        int complete = block_topk;
        if (complete > ncomp) complete = ncomp;
        int expanded_count = complete * ratio;
        int tail_start = ((position + 1) / ratio) * ratio;
        int tail_count = (position + 1) - tail_start;
        int output_width = block_topk * ratio + ratio - 1;
        for (int col = 0; col < output_width; ++col) {
            int token = -1;
            if (col < expanded_count) {
                int br = col / ratio;
                int off = col - br * ratio;
                int b = block_idx[br];
                token = (b >= 0) ? b * ratio + off : -1;
            } else {
                int tail_off = col - expanded_count;
                if (tail_off < tail_count && tail_off < ratio - 1)
                    token = tail_start + tail_off;
            }
            expanded[col] = token;
        }
        expanded[output_width] = expanded_count + tail_count;
    }
}

__global__ void qsa_compress_kernel(const float* raw, const float* k_ln, float* k_out,
                                    int ncomp, float theta) {
    int g = (int)blockIdx.x;
    if (g >= ncomp) return;
    const int lane = (int)threadIdx.x;
    if (lane >= 32) return;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int t = 0; t < 4; ++t) {
        const float* src = raw + ((size_t)g * 4 + (size_t)t) * 128;
        acc0 += src[lane];
        acc1 += src[lane + 32];
        acc2 += src[lane + 64];
        acc3 += src[lane + 96];
    }
    acc0 *= 0.25f;
    acc1 *= 0.25f;
    acc2 *= 0.25f;
    acc3 *= 0.25f;
    float ss = qsa_warp_sum(acc0 * acc0 + acc1 * acc1 + acc2 * acc2 + acc3 * acc3);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
    float* dst = k_out + (size_t)g * 128;
    dst[lane] = acc0 * inv * (1.f + k_ln[lane]);
    dst[lane + 32] = acc1 * inv * (1.f + k_ln[lane + 32]);
    dst[lane + 64] = acc2 * inv * (1.f + k_ln[lane + 64]);
    dst[lane + 96] = acc3 * inv * (1.f + k_ln[lane + 96]);
    __syncwarp();
    rope_neox_warp(dst, g * 4, theta);
}

__global__ void qsa_score_kernel(const float* q, const float* k, float* scores, int ncomp) {
    qsa_score_all(q, k, scores, ncomp);
}

__global__ void qsa_topk_kernel(const float* scores, int* block_idx, int* expanded,
                                int ncomp, int block_topk, int position) {
    qsa_topk_expand(scores, block_idx, expanded, ncomp, block_topk, position);
}

__global__ void qsa_decode_kernel(QsaDecodeParams p) {
    cg::grid_group grid = cg::this_grid();
    qsa_gemv(p.W, p.x, p.proj, 640, 2048);
    grid.sync();
    qsa_norm_rope_q(p.proj, p.q_ln, p.q_post, p.position, p.theta);
    grid.sync();
    qsa_score_all(p.q_post, p.k_cache, p.scores, p.ncomp);
    grid.sync();
    qsa_topk_expand(p.scores, p.block_idx, p.expanded, p.ncomp, p.block_topk, p.position);
    grid.sync();
}

extern "C" int qwen4_launch_qsa_compress(
    const float* raw, const float* k_ln, float* k_out, int ncomp, float theta) {
    qsa_compress_kernel<<<ncomp, 32>>>(raw, k_ln, k_out, ncomp, theta);
    return (int)cudaGetLastError();
}

static constexpr int kQsaMaxComp = 65536;

__device__ void qsa_topk512_exact(const float* __restrict__ sc, int* __restrict__ bi,
                                  int* __restrict__ ex, int ncomp, int position) {
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float cv[512];
    __shared__ int ci[512];
    __shared__ int ncand;
    const int tid = (int)threadIdx.x; // blockDim.x == 256
    const int nt = (int)blockDim.x;
    const int block_topk = 512;

    int init_n = ncomp < 512 ? ncomp : 512;
    for (int i = tid; i < 512; i += nt) {
        if (i < init_n) {
            sv[i] = sc[i];
            si[i] = i;
        } else {
            sv[i] = -1.0e30f;
            si[i] = 0x7fffffff;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < 512; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0) ? qsa_worse(sv[t], si[t], sv[ixj], si[ixj])
                                                   : qsa_worse(sv[ixj], si[ixj], sv[t], si[t]);
                    if (swap_it) {
                        float tf = sv[t]; sv[t] = sv[ixj]; sv[ixj] = tf;
                        int ti = si[t]; si[t] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    auto merge_cands = [&](int nc) {
        for (int i = tid; i < 512; i += nt) {
            if (i < nc) {
                sv[512 + i] = cv[i];
                si[512 + i] = ci[i];
            } else {
                sv[512 + i] = -1.0e30f;
                si[512 + i] = 0x7fffffff;
            }
        }
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int t = tid; t < 512; t += nt) {
                    int ixj = t ^ j;
                    if (ixj > t) {
                        int a = 512 + t, b = 512 + ixj;
                        bool swap_it = ((t & k) == 0) ? qsa_worse(sv[b], si[b], sv[a], si[a])
                                                       : qsa_worse(sv[a], si[a], sv[b], si[b]);
                        if (swap_it) {
                            float tf = sv[a]; sv[a] = sv[b]; sv[b] = tf;
                            int ti = si[a]; si[a] = si[b]; si[b] = ti;
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int t = tid; t < 512; t += nt) {
            int b = t + 512;
            if (qsa_worse(sv[t], si[t], sv[b], si[b])) {
                float tf = sv[t]; sv[t] = sv[b]; sv[b] = tf;
                int ti = si[t]; si[t] = si[b]; si[b] = ti;
            }
        }
        __syncthreads();
        for (int j = 256; j > 0; j >>= 1) {
            for (int t = tid; t < 512; t += nt) {
                int ixj = t ^ j;
                if (ixj > t && qsa_worse(sv[t], si[t], sv[ixj], si[ixj])) {
                    float tf = sv[t]; sv[t] = sv[ixj]; sv[ixj] = tf;
                    int ti = si[t]; si[t] = si[ixj]; si[ixj] = ti;
                }
            }
            __syncthreads();
        }
    };

    if (ncomp > 512) {
        if (tid == 0) ncand = 0;
        __syncthreads();
        for (int base = 512; base < ncomp; base += 256) {
            if (ncand > 256) {
                merge_cands(ncand);
                if (tid == 0) ncand = 0;
                __syncthreads();
            }
            float th_v = sv[511];
            int th_i = si[511];
            int idx = base + tid;
            if (idx < ncomp) {
                float v = sc[idx];
                if (!qsa_worse(v, idx, th_v, th_i)) {
                    int p = atomicAdd(&ncand, 1);
                    cv[p] = v;
                    ci[p] = idx;
                }
            }
            __syncthreads();
        }
        if (ncand > 0) {
            merge_cands(ncand);
        }
    }

    int nwrite = block_topk < ncomp ? block_topk : ncomp;
    for (int r = tid; r < block_topk; r += nt) {
        bi[r] = (r < nwrite) ? si[r] : -1;
    }
    const int ratio = 4;
    int expanded_count = nwrite * ratio;
    int tail_start = ((position + 1) / ratio) * ratio;
    int tail_count = (position + 1) - tail_start;
    int output_width = block_topk * ratio + ratio - 1;
    for (int col = tid; col < output_width; col += nt) {
        int token = -1;
        if (col < expanded_count) {
            int br = col >> 2;
            int off = col & 3;
            int b = si[br];
            token = (b >= 0) ? (b * ratio + off) : -1;
        } else {
            int tail_off = col - expanded_count;
            if (tail_off < tail_count && tail_off < ratio - 1) token = tail_start + tail_off;
        }
        ex[col] = token;
    }
    if (tid == 0) {
        ex[output_width] = expanded_count + tail_count;
    }
}

__global__ void qsa_score_pos_kernel(const float* q, const float* k, float* scores, const int* dpos, int m) {
    int position = *dpos + m;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    qsa_score_all(q, k, scores, ncomp);
}

__global__ void qsa_topk_pos_kernel(const float* scores, int* block_idx, int* expanded, const int* dpos, int m) {
    int position = *dpos + m;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    qsa_topk512_exact(scores, block_idx, expanded, ncomp, position);
}

extern "C" int qwen4_launch_qsa_score_topk_pos(
    const float* q, const float* k, float* scores,
    int* block_idx, int* expanded, const int* dpos, int m) {
    qsa_score_pos_kernel<<<128, 128>>>(q, k, scores, dpos, m);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    qsa_topk_pos_kernel<<<1, 256>>>(scores, block_idx, expanded, dpos, m);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_qsa_score_topk(
    const float* q, const float* k, float* scores,
    int* block_idx, int* expanded,
    int ncomp, int block_topk, int position) {
    int block = 128;
    int grid = (ncomp + block - 1) / block;
    if (grid < 1) grid = 1;
    qsa_score_kernel<<<grid, block>>>(q, k, scores, ncomp);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    qsa_topk_kernel<<<1, 128>>>(scores, block_idx, expanded, ncomp, block_topk, position);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_qsa_decode(const QsaDecodeParams* params) {
    int dev = 0;
    cudaGetDevice(&dev);
    int coop = 0;
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    if (!coop) return 1001;
    int block = 128;
    int per = 0;
    cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, qsa_decode_kernel, block, 0);
    if (oe != cudaSuccess) return (int)oe;
    int sms = 1;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = sms * per;
    if (grid < 1) grid = 1;
    QsaDecodeParams p = *params;
    void* args[] = {&p};
    cudaError_t e = cudaLaunchCooperativeKernel(
        (void*)qsa_decode_kernel, dim3(grid), dim3(block), args, 0, 0);
    return (int)e;
}

__global__ void qsa_score_pos_m_kernel(const float* q, const float* k, float* scores, const int* dpos, int m_base, int mcount) {
    int local = (int)blockIdx.y;
    if (local >= mcount) return;
    int m = m_base + local;
    int position = *dpos + m;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int nwarps = (int)blockDim.x >> 5;
    int stride = (int)gridDim.x * nwarps;
    const float* qq = q + (size_t)m * 512;
    for (int c = (int)blockIdx.x * nwarps + warp; c < ncomp; c += stride) {
        const float* kc = k + (size_t)c * 128;
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = qq + h * 128;
            float d = 0.f;
#pragma unroll
            for (int t = 0; t < 4; ++t) d += qh[lane + t * 32] * kc[lane + t * 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            s += fmaxf(d, 0.f);
        }
        if (lane == 0) scores[(size_t)local * kQsaMaxComp + c] = s;
    }
}

static int qsa_radix_enabled() {
    static int g_radix = -1;
    if (g_radix < 0) {
        const char* e = getenv("QWEN4_QSA_RADIX");
        g_radix = (e && e[0] == '0') ? 0 : 1;
    }
    return g_radix;
}

__global__ void qsa_topk_pos_m_kernel(const float* scores, int* block_idx, int* expanded, const int* dpos, int m_base, int mcount, int use_radix) {
    int local = (int)blockIdx.x;
    if (local >= mcount) return;
    int m = m_base + local;
    int position = *dpos + m;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    const float* sc = scores + (size_t)local * kQsaMaxComp;
    int* bi = block_idx + (size_t)m * 512;
    int* ex = expanded + (size_t)m * 2052;
    __shared__ int si[512];
    if (ncomp <= 512) {
        for (int r = threadIdx.x; r < 512; r += blockDim.x) si[r] = r;
        __syncthreads();
    } else {
        if (use_radix) {
            tf_topk::select_row<256, int>(sc, (int64_t)ncomp, 512, si);
        } else {
            qsa_topk512_exact(sc, bi, ex, ncomp, position);
            return;
        }
    }
    // reuse existing expansion logic (228-350), si[r] = best indices (ascending index order)
    int block_topk = 512;
    int nwrite = block_topk < ncomp ? block_topk : ncomp;
    for (int r = threadIdx.x; r < block_topk; r += (int)blockDim.x) {
        bi[r] = (r < nwrite) ? si[r] : -1;
    }
    const int ratio = 4;
    int expanded_count = nwrite * ratio;
    int tail_start = ((position + 1) / ratio) * ratio;
    int tail_count = (position + 1) - tail_start;
    int output_width = block_topk * ratio + ratio - 1;
    for (int col = threadIdx.x; col < output_width; col += (int)blockDim.x) {
        int token = -1;
        if (col < expanded_count) {
            int br = col >> 2;
            int off = col & 3;
            int b = si[br];
            token = (b >= 0) ? (b * ratio + off) : -1;
        } else {
            int tail_off = col - expanded_count;
            if (tail_off < tail_count && tail_off < ratio - 1) token = tail_start + tail_off;
        }
        ex[col] = token;
    }
    if (threadIdx.x == 0) {
        ex[output_width] = expanded_count + tail_count;
    }
}

__global__ void qsa_score_pos_m_tiled_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    float* __restrict__ scores, const int* __restrict__ dpos,
    int m_base, int mcount)
{
    __shared__ float4 qs[8][4][32];
    const int l0 = (int)blockIdx.y * 8;
    if (l0 >= mcount) return;
    int l_lim = l0 + 8;
    if (l_lim > mcount) l_lim = mcount;
    const int rows = l_lim - l0;
    const int tid = (int)threadIdx.x;
    for (int e = tid; e < rows * 128; e += 256) {
        int r = e >> 7;
        int hd4 = e & 127;
        int h = hd4 >> 5;
        int d4 = hd4 & 31;
        qs[r][h][d4] = reinterpret_cast<const float4*>(q + (size_t)(m_base + l0 + r) * 512)[hd4];
    }
    __syncthreads();
    const int pos_base = *dpos + m_base;
    int max_ncomp = (pos_base + l_lim) / 4;
    if (max_ncomp > kQsaMaxComp) max_ncomp = kQsaMaxComp;
    const int stride = (int)gridDim.x * 256;
    for (int c = (int)blockIdx.x * 256 + tid; c < max_ncomp; c += stride) {
        const float4* kc4 = reinterpret_cast<const float4*>(k + (size_t)c * 128);
        float dot[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int h = 0; h < 4; ++h)
                dot[r][h] = 0.f;
        for (int d4 = 0; d4 < 32; ++d4) {
            float4 kv = kc4[d4];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) break;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float4 qv = qs[r][h][d4];
                    dot[r][h] = fmaf(qv.x, kv.x, dot[r][h]);
                    dot[r][h] = fmaf(qv.y, kv.y, dot[r][h]);
                    dot[r][h] = fmaf(qv.z, kv.z, dot[r][h]);
                    dot[r][h] = fmaf(qv.w, kv.w, dot[r][h]);
                }
            }
        }
        for (int r = 0; r < rows; ++r) {
            int ncomp = (pos_base + l0 + r + 1) / 4;
            if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
            if (c < ncomp) {
                float s = 0.f;
#pragma unroll
                for (int h = 0; h < 4; ++h) s += fmaxf(dot[r][h], 0.f);
                scores[(size_t)(l0 + r) * kQsaMaxComp + c] = s;
            }
        }
    }
}

extern "C" int qwen4_launch_qsa_score_topk_pos_m(
    const float* q, const float* k, float* scores,
    int* block_idx, int* expanded, const int* dpos, int m_base, int mcount) {
    if (mcount < 1) return 0;
    if (mcount >= 16) {
        qsa_score_pos_m_tiled_kernel<<<dim3(64, (mcount + 7) / 8), 256>>>(q, k, scores, dpos, m_base, mcount);
    } else {
        qsa_score_pos_m_kernel<<<dim3(1024, mcount), 128>>>(q, k, scores, dpos, m_base, mcount);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    qsa_topk_pos_m_kernel<<<mcount, 256>>>(scores, block_idx, expanded, dpos, m_base, mcount, qsa_radix_enabled());
    return (int)cudaGetLastError();
}

/* ---- cuBLAS tensor-core score path (Sprint 3A) ---- */
static int g_qsa_cublas = -1;
static cublasHandle_t g_qsa_blas = nullptr;
static __nv_bfloat16* g_qsa_qbf = nullptr;
static __nv_bfloat16* g_qsa_kbf = nullptr;
static float* g_qsa_raw = nullptr;
static const float* g_qsa_k_cached_ptr = nullptr;
static int g_qsa_k_cached_ncomp = -1;

static void ensure_qsa_cublas_env(void) {
    if (g_qsa_cublas >= 0) return;
    const char* e = getenv("QWEN4_QSA_CUBLAS");
    g_qsa_cublas = (e && e[0] != '0' && e[0] != '\0') ? 1 : 0;
}

static bool ensure_qsa_buf(void) {
    if (g_qsa_qbf != nullptr && g_qsa_kbf != nullptr && g_qsa_raw != nullptr) return true;
    if (!g_qsa_qbf) {
        if (cudaMalloc(&g_qsa_qbf, (size_t)1024 * 512 * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    }
    if (!g_qsa_kbf) {
        if (cudaMalloc(&g_qsa_kbf, (size_t)65568 * 128 * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    }
    if (!g_qsa_raw) {
        if (cudaMalloc(&g_qsa_raw, (size_t)16777216 * sizeof(float)) != cudaSuccess) return false;
    }
    return true;
}

__global__ void qsa_bf16_convert_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n4) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n4) return;
    float4 f = reinterpret_cast<const float4*>(in)[i];
    __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
    __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
    reinterpret_cast<uint2*>(out)[i] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&p0),
        *reinterpret_cast<const uint32_t*>(&p1));
}

/* Thread c (consecutive) reads the 4 heads of strip-local row r and writes the
   ReLU sum into scores[(l0 + r) * kQsaMaxComp + c] for c < ncomp_r. */
__global__ void qsa_relu4_sum_kernel(const float* __restrict__ raw, float* __restrict__ scores,
                                     int max_ncomp, int rows, int l0, int pos_base) {
    int r = (int)blockIdx.x;
    if (r >= rows) return;
    int m_glob = l0 + r;
    int ncomp_r = (pos_base + l0 + r + 1) / 4;
    if (ncomp_r > kQsaMaxComp) ncomp_r = kQsaMaxComp;
    float* dst = scores + (size_t)m_glob * kQsaMaxComp;
    const float* head = raw + (size_t)(r * 4) * (size_t)max_ncomp;
    for (int c = (int)threadIdx.x; c < ncomp_r; c += (int)blockDim.x) {
        float s = fmaxf(head[c], 0.f);
        s += fmaxf(head[(size_t)max_ncomp + c], 0.f);
        s += fmaxf(head[(size_t)2 * max_ncomp + c], 0.f);
        s += fmaxf(head[(size_t)3 * max_ncomp + c], 0.f);
        dst[c] = s;
    }
}

/* Score-only hostpos path (cuBLAS tensor-core, legacy tiled-kernel fallback). */

static int qsa_tc_score_enabled(void) {
    static int g_tc = -1;
    if (g_tc < 0) {
        const char* e = getenv("QWEN4_QSA_TC_SCORE");
        g_tc = (e && e[0] == '0') ? 0 : 1;
    }
    return g_tc;
}

__global__ void __launch_bounds__(128, 2)
qsa_score_tc_bf16_k(
    const __nv_bfloat16* __restrict__ qbf,
    const __nv_bfloat16* __restrict__ kbf,
    float* __restrict__ scores,
    int pos_base,
    int mcount,
    int max_ncomp)
{
    __shared__ __align__(16) __nv_bfloat16 qs[64][136];
    __shared__ __align__(16) __nv_bfloat16 ks[64][136];

    const int c0 = (int)blockIdx.x * 64;
    const int l0 = (int)blockIdx.y * 16;
    if (c0 >= max_ncomp || l0 >= mcount) return;

    const int tid = (int)threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int t = lane & 3;

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int vec = idx >> 4;
        int d8 = idx & 15;
        int r = vec >> 2;
        int h = vec & 3;
        int w_dst = r >> 2;
        int tok = r & 3;
        int qrow = w_dst * 16 + ((h >= 2) ? 8 : 0) + 2 * tok + (h & 1);
        uint4 val = (l0 + r < mcount)
            ? *reinterpret_cast<const uint4*>(qbf + ((size_t)(l0 + r) * 4 + h) * 128 + d8 * 8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&qs[qrow][d8 * 8]) = val;
    }

    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int kb = idx >> 4;
        int d8 = idx & 15;
        uint4 val = (c0 + kb < max_ncomp)
            ? *reinterpret_cast<const uint4*>(kbf + (size_t)(c0 + kb) * 128 + d8 * 8)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&ks[kb][d8 * 8]) = val;
    }
    __syncthreads();

    uint32_t qa[8][4];
#pragma unroll
    for (int ks_step = 0; ks_step < 8; ++ks_step) {
        qmm_frag::ldmatrix4(qa[ks_step], &qs[w * 16 + (lane & 15)][ks_step * 16 + (lane >> 4) * 8]);
    }

#pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
        if (c0 + n8 * 8 >= max_ncomp) break;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks_step = 0; ks_step < 8; ks_step += 2) {
            uint32_t b[4];
            qmm_frag::ldmatrix4(b, &ks[n8 * 8 + (lane & 7)][ks_step * 16 + (lane >> 3) * 8]);
            qmm_frag::mma(acc, qa[ks_step], b[0], b[1]);
            qmm_frag::mma(acc, qa[ks_step + 1], b[2], b[3]);
        }
        float s0 = fmaxf(acc[0], 0.f) + fmaxf(acc[2], 0.f);
        float s1 = fmaxf(acc[1], 0.f) + fmaxf(acc[3], 0.f);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        if ((group & 1) == 0) {
            int r_loc = l0 + w * 4 + (group >> 1);
            if (r_loc < mcount) {
                int ncomp = (pos_base + r_loc + 1) / 4;
                if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
                int key0 = c0 + n8 * 8 + 2 * t;
                if (key0 < ncomp) scores[(size_t)r_loc * kQsaMaxComp + key0] = s0;
                if (key0 + 1 < ncomp) scores[(size_t)r_loc * kQsaMaxComp + key0 + 1] = s1;
            }
        }
    }
}

extern "C" int qwen4_launch_qsa_score_hostpos_m(const float* q, const float* k, float* scores,
                                               const int* dpos, int pos_start, int m_base, int mcount) {
    if (mcount < 1) return 0;
    ensure_qsa_cublas_env();
    int pos_base = pos_start + m_base;
    int max_ncomp = (pos_base + mcount) / 4;
    if (max_ncomp > kQsaMaxComp) max_ncomp = kQsaMaxComp;
    if (max_ncomp <= 0) return 0;
    if (qsa_tc_score_enabled() && mcount >= 16 && mcount <= 1024 && max_ncomp >= 16 && ensure_qsa_buf()) {
        const float* qslice = q + (size_t)m_base * 512;
        qsa_bf16_convert_kernel<<<(mcount * 128 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            qslice, g_qsa_qbf, mcount * 128);
        qsa_bf16_convert_kernel<<<(max_ncomp * 32 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
            k, g_qsa_kbf, max_ncomp * 32);
        qsa_score_tc_bf16_k<<<dim3((max_ncomp + 63) / 64, (mcount + 15) / 16), 128, 0, cudaStreamPerThread>>>(
            g_qsa_qbf, g_qsa_kbf, scores, pos_base, mcount, max_ncomp);
        return (int)cudaGetLastError();
    }
    int use_cublas = (g_qsa_cublas && mcount >= 16 && mcount <= 1024 && max_ncomp >= 16) ? 1 : 0;
    if (use_cublas && ensure_qsa_buf()) {
        if (!g_qsa_blas) {
            if (cublasCreate(&g_qsa_blas) != CUBLAS_STATUS_SUCCESS) g_qsa_blas = nullptr;
        }
        if (g_qsa_blas) {
            const float* qslice = q + (size_t)m_base * 512;
            qsa_bf16_convert_kernel<<<(mcount * 128 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                qslice, g_qsa_qbf, mcount * 128);
            if (k != g_qsa_k_cached_ptr || max_ncomp != g_qsa_k_cached_ncomp) {
                qsa_bf16_convert_kernel<<<(max_ncomp * 32 + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    k, g_qsa_kbf, max_ncomp * 32);
                g_qsa_k_cached_ptr = k;
                g_qsa_k_cached_ncomp = max_ncomp;
            }
            cublasSetStream(g_qsa_blas, (cudaStream_t)cudaStreamPerThread);
            float alpha = 1.0f, beta = 0.0f;
            int strip = 16777216 / (4 * max_ncomp);
            if (strip < 1) strip = 1;
            if (strip > mcount) strip = mcount;
            bool ok = true;
            for (int l0 = 0; l0 < mcount; l0 += strip) {
                int rows = mcount - l0;
                if (rows > strip) rows = strip;
                cublasStatus_t st = cublasGemmEx(
                    g_qsa_blas, CUBLAS_OP_T, CUBLAS_OP_N,
                    max_ncomp, rows * 4, 128,
                    &alpha, g_qsa_kbf, CUDA_R_16BF, 128,
                    g_qsa_qbf + (size_t)l0 * 512, CUDA_R_16BF, 128,
                    &beta, g_qsa_raw, CUDA_R_32F, max_ncomp,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    fprintf(stderr, "QSA cuBLAS gemm failed: %d\n", (int)st);
                    ok = false;
                    break;
                }
                qsa_relu4_sum_kernel<<<rows, 256, 0, cudaStreamPerThread>>>(
                    g_qsa_raw, scores, max_ncomp, rows, l0, pos_base);
            }
            if (ok) {
                return (int)cudaGetLastError();
            }
            fprintf(stderr, "QSA cuBLAS path failed; falling back to tiled kernel\n");
        }
    }
    if (mcount >= 16) {
        qsa_score_pos_m_tiled_kernel<<<dim3(64, (mcount + 7) / 8), 256>>>(q, k, scores, dpos, m_base, mcount);
    } else {
        qsa_score_pos_m_kernel<<<dim3(1024, mcount), 128>>>(q, k, scores, dpos, m_base, mcount);
    }
    return (int)cudaGetLastError();
}

/* Topk-only (shared between the legacy and the hostpos score paths). */
extern "C" int qwen4_launch_qsa_topk_pos_m_m(const float* scores, int* block_idx, int* expanded,
                                                const int* dpos, int m_base, int mcount) {
    if (mcount < 1) return 0;
    qsa_topk_pos_m_kernel<<<mcount, 256>>>(scores, block_idx, expanded, dpos, m_base, mcount, qsa_radix_enabled());
    return (int)cudaGetLastError();
}

/* Required hostpos entry: score (cuBLAS tensor-core, legacy fallback) + topk. */
extern "C" int qwen4_launch_qsa_topk_m(
    const float* scores, int* block_idx, int* expanded,
    const int* dpos, int m_base, int mcount) {
    if (mcount < 1) return 0;
    qsa_topk_pos_m_kernel<<<mcount, 256>>>(scores, block_idx, expanded, dpos, m_base, mcount, qsa_radix_enabled());
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_qsa_score_topk_hostpos_m(
    const float* q, const float* k, float* scores,
    int* block_idx, int* expanded, const int* dpos, int pos_start, int m_base, int mcount) {
    if (mcount < 1) return 0;
    int st = qwen4_launch_qsa_score_hostpos_m(q, k, scores, dpos, pos_start, m_base, mcount);
    if (st) return st;
    qsa_topk_pos_m_kernel<<<mcount, 256>>>(scores, block_idx, expanded, dpos, m_base, mcount, qsa_radix_enabled());
    return (int)cudaGetLastError();
}

__global__ void qsa_score_multi_kernel(
    const float* q, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids,
    int q_layer, float* scores, const int* dpos_slots, int K) {
    int t = (int)blockIdx.y;
    int b = (int)blockIdx.z;
    int position = dpos_slots[b] + t;
    if (position < 2048) return;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    int m = b * K + t;
    const float* k = tbl[d_slot_ids[b]].idx_comp[q_layer];
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int nwarps = (int)blockDim.x >> 5;
    int stride = (int)gridDim.x * nwarps;
    const float* qq = q + (size_t)m * 512;
    for (int c = (int)blockIdx.x * nwarps + warp; c < ncomp; c += stride) {
        const float* kc = k + (size_t)c * 128;
        float s = 0.f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = qq + h * 128;
            float d = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) d += qh[lane + u * 32] * kc[lane + u * 32];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            s += fmaxf(d, 0.f);
        }
        if (lane == 0) scores[(size_t)m * kQsaMaxComp + c] = s;
    }
}

__global__ void qsa_topk_multi_kernel(
    const float* scores, int* block_idx, int* expanded,
    const int* dpos_slots, int K, int use_radix) {
    int t = (int)blockIdx.x;
    int b = (int)blockIdx.y;
    int position = dpos_slots[b] + t;
    if (position < 2048) return;
    int ncomp = (position + 1) / 4;
    if (ncomp > kQsaMaxComp) ncomp = kQsaMaxComp;
    int m = b * K + t;
    const float* sc = scores + (size_t)m * kQsaMaxComp;
    int* bi = block_idx + (size_t)m * 512;
    int* ex = expanded + (size_t)m * 2052;
    __shared__ int si[512];
    if (ncomp <= 512) {
        for (int r = threadIdx.x; r < 512; r += blockDim.x) si[r] = r;
        __syncthreads();
    } else if (use_radix) {
        tf_topk::select_row<256, int>(sc, (int64_t)ncomp, 512, si);
    } else {
        qsa_topk512_exact(sc, bi, ex, ncomp, position);
        return;
    }
    int block_topk = 512;
    int nwrite = block_topk < ncomp ? block_topk : ncomp;
    for (int r = threadIdx.x; r < block_topk; r += (int)blockDim.x) {
        bi[r] = (r < nwrite) ? si[r] : -1;
    }
    const int ratio = 4;
    int expanded_count = nwrite * ratio;
    int tail_start = ((position + 1) / ratio) * ratio;
    int tail_count = (position + 1) - tail_start;
    int output_width = block_topk * ratio + ratio - 1;
    for (int col = threadIdx.x; col < output_width; col += (int)blockDim.x) {
        int token = -1;
        if (col < expanded_count) {
            int br = col >> 2;
            int off = col & 3;
            int blk = si[br];
            token = (blk >= 0) ? (blk * ratio + off) : -1;
        } else {
            int tail_off = col - expanded_count;
            if (tail_off < tail_count && tail_off < ratio - 1) token = tail_start + tail_off;
        }
        ex[col] = token;
    }
    if (threadIdx.x == 0) {
        ex[output_width] = expanded_count + tail_count;
    }
}

extern "C" int qwen4_launch_qsa_score_topk_multi(
    const float* q, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, int q_layer,
    float* scores, int* block_idx, int* expanded, const int* dpos_slots, int B, int K) {
    if (B < 1 || K < 1) return 0;
    qsa_score_multi_kernel<<<dim3(64, K, B), 128, 0, cudaStreamPerThread>>>(
        q, tbl, d_slot_ids, q_layer, scores, dpos_slots, K);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    qsa_topk_multi_kernel<<<dim3(K, B), 256, 0, cudaStreamPerThread>>>(
        scores, block_idx, expanded, dpos_slots, K, qsa_radix_enabled());
    return (int)cudaGetLastError();
}
