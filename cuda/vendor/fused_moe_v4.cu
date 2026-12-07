#include "mma16n8_v4.cuh"
#include "qwen4_kernels.h"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

/* In-place NVFP4 swizzle + grouped MoE.
   Native mma.m16n8k64 mxf4nvf4 is not usable on sm_121 (see the report).
   Each lane's 16 bytes are one K=64 tile of the two rows it feeds to
   mma.m16n8k16 after __nv_cvt_fp4x2_to_halfraw2. The permutation stays
   inside the original expert allocation. Scales stay row-major.
*/

static constexpr int kMaxE = 256;
static constexpr int kMaxT = 1024;
static constexpr int kPass = 32;

static __device__ __forceinline__ uint32_t e2pair(unsigned char packed, __half scale) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed), __NV_E2M1);
    __half2 h = __hmul2(__half2(hr), __half2half2(scale));
    union {
        __half2 h;
        uint32_t u;
    } bits;
    bits.h = h;
    return bits.u;
}

static __device__ __forceinline__ __half half_e4m3(unsigned char b) {
    return __half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3));
}

static __device__ __forceinline__ void mma_f16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                   "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

static __device__ __forceinline__ void mma_k64(
    float d[4], const unsigned char* bytes, const __half* xs, const __half slo[4], const __half shi[4], int lane) {
    const int group = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const unsigned char* p = bytes + sb * 4;
        const __half* xb = xs + group * 256 + sb * 16;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
        mma_f16(d, e2pair(p[0], slo[sb]), e2pair(p[2], shi[sb]), e2pair(p[1], slo[sb]), e2pair(p[3], shi[sb]), b0, b1);
    }
}

__global__ void swizzle_expert_kernel(const unsigned char* src, unsigned char* dst, int N, int K) {
    const int stride = K >> 1;
    const int ntiles_k = K >> 6;
    const size_t nbytes = (size_t)N * (size_t)stride;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < nbytes; idx += (size_t)gridDim.x * blockDim.x) {
        int row = (int)(idx / (size_t)stride);
        int kb = (int)(idx - (size_t)row * (size_t)stride);
        int tile_r = row >> 4;
        int tile_k = kb >> 5;
        int local_row = row & 15;
        int local_b = kb & 31;
        int sb = local_b >> 3;
        int within = local_b & 7;
        int t = within & 3;
        int is_hi_k = within >> 2;
        int row_hi = local_row >> 3;
        int group = local_row & 7;
        int lane = (group << 2) | t;
        int slot = sb * 4 + row_hi * 2 + is_hi_k;
        size_t tile = ((size_t)tile_r * (size_t)ntiles_k + (size_t)tile_k) * 512u;
        dst[tile + (size_t)lane * 16u + (size_t)slot] = src[idx];
    }
}

static unsigned char* g_scratch = nullptr;
static size_t g_scratch_n = 0;

extern "C" int qwen4_nvfp4_swizzle_inplace(unsigned char* w, int E, int N, int K) {
    if (!w || E < 1 || N < 16 || K < 64 || (N & 15) || (K & 63)) return 1;
    size_t one = (size_t)N * (size_t)(K >> 1);
    if (one > g_scratch_n) {
        if (g_scratch) cudaFree(g_scratch);
        if (cudaMalloc(&g_scratch, one) != cudaSuccess) return 2;
        g_scratch_n = one;
    }
    int blocks = 256;
    for (int e = 0; e < E; ++e) {
        unsigned char* src = w + (size_t)e * one;
        swizzle_expert_kernel<<<blocks, 256>>>(src, g_scratch, N, K);
        cudaError_t ce = cudaMemcpy(src, g_scratch, one, cudaMemcpyDeviceToDevice);
        if (ce != cudaSuccess) return (int)ce;
    }
    return (int)cudaGetLastError();
}

/* Expert id is the bucket. One thread used to scan every pair, which
   dominated M=128..512. Counts and slots are atomics over E=256. */
__global__ void moe_prep(int* ntok, int* cursor, int* elist, int* nused, int E) {
    int e = (int)threadIdx.x;
    if (e < kMaxE) {
        ntok[e] = 0;
        cursor[e] = 0;
        elist[e] = e;
    }
    if (e == 0) *nused = E < kMaxE ? E : kMaxE;
}

__global__ void moe_count(const int* ids, int pairs, int* ntok) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= pairs) return;
    int e = ids[i];
    if ((unsigned)e < (unsigned)kMaxE) atomicAdd(ntok + e, 1);
}

__global__ void moe_scatter(const int* ids, int pairs, int* cursor, int* pm, int* ps) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= pairs) return;
    int e = ids[i];
    if ((unsigned)e >= (unsigned)kMaxE) return;
    int t = atomicAdd(cursor + e, 1);
    if (t >= kMaxT) return;
    pm[(size_t)e * kMaxT + t] = i >> 3;
    ps[(size_t)e * kMaxT + t] = i & 7;
}

static __device__ void load_x8(
    __half* xs, const float* x, const int* pm, const int* ps, int slot, int base, int c, int K, int k0, int tid) {
    for (int i = tid; i < 8 * 256; i += 128) {
        int tok = i >> 8;
        int k = i & 255;
        float v = 0.f;
        if (tok < c) {
            int m = pm[slot * kMaxT + base + tok];
            v = x[(size_t)m * K + k0 + k];
        }
        xs[tok * 256 + k] = __float2half(v);
    }
}

static __device__ void load_scales(unsigned char* dst, const unsigned char* base, int scale_n, int row0, int k0, int lane) {
    if (lane < 16) {
        const unsigned char* src = base + ((size_t)(row0 + lane) * scale_n + (k0 >> 4));
        *reinterpret_cast<uint4*>(dst + lane * 16) = ldcs_v4(src);
    }
}

static __device__ void scales_of(const unsigned char* sc, int lane, __half slo[4], __half shi[4], int sb0) {
    const int group = lane >> 2;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        slo[s] = half_e4m3(sc[group * 16 + sb0 + s]);
        shi[s] = half_e4m3(sc[(group + 8) * 16 + sb0 + s]);
    }
}

static __device__ const unsigned char* tile_ptr(const unsigned char* w, int eid, int N, int K, int tile_r, int tile_k) {
    int ntiles_k = K >> 6;
    size_t one = (size_t)N * (size_t)(K >> 1);
    return w + (size_t)eid * one + (((size_t)tile_r * (size_t)ntiles_k + (size_t)tile_k) * 512u);
}

__global__ void __launch_bounds__(128, 4)
moe_gate_kernel(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w, const unsigned char* __restrict__ gate_s, const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w, const unsigned char* __restrict__ up_s, const float* __restrict__ up_ts,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ y, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs[8 * 256];
    __shared__ __align__(16) unsigned char sg[4][16 * 16];
    __shared__ __align__(16) unsigned char su[4][16 * 16];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* gs = gate_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const unsigned char* us = up_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += kPass) {
        int cpass = nt - base;
        if (cpass > kPass) cpass = kPass;
        int nchunk = (cpass + 7) >> 3;
        float dg[4][4], du[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dg[c][i] = 0.f;
                du[c][i] = 0.f;
            }
        for (int k0 = 0; k0 < K; k0 += 256) {
            for (int chunk = 0; chunk < nchunk; ++chunk) {
                int c = cpass - chunk * 8;
                if (c > 8) c = 8;
                load_x8(xs, x, pm, ps, slot, base + chunk * 8, c, K, k0, (int)threadIdx.x);
                if (chunk == 0) {
                    load_scales(sg[warp], gs, scale_n, row0, k0, lane);
                    load_scales(su[warp], us, scale_n, row0, k0, lane);
                }
                __syncthreads();
#pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    int kb = k0 + t4 * 64;
                    if (kb >= K) break;
                    unsigned char bg[16], bu[16];
                    uint4 vg = ldcs_v4(tile_ptr(gate_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                    uint4 vu = ldcs_v4(tile_ptr(up_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                    *reinterpret_cast<uint4*>(bg) = vg;
                    *reinterpret_cast<uint4*>(bu) = vu;
                    __half slo[4], shi[4], ulo[4], uhi[4];
                    scales_of(sg[warp], lane, slo, shi, t4 * 4);
                    scales_of(su[warp], lane, ulo, uhi, t4 * 4);
                    const __half* xbase = xs + t4 * 64;
                    /* xs is [tok][256], mma_k64 adds group*256 + sb*16. Shift by viewing a fake base. */
                    mma_k64(dg[chunk], bg, xbase - 0, slo, shi, lane);
                    mma_k64(du[chunk], bu, xbase, ulo, uhi, lane);
                }
                __syncthreads();
            }
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float gts = gate_ts[eid];
        float uts = up_ts[eid];
        for (int chunk = 0; chunk < nchunk; ++chunk) {
            int c = cpass - chunk * 8;
            if (c > 8) c = 8;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int tok = chunk * 8 + toks[i];
                if (tok >= cpass || rows[i] >= N) continue;
                int m = pm[slot * kMaxT + base + tok];
                int sl = ps[slot * kMaxT + base + tok];
                float g = dg[chunk][i] * gts;
                float u = du[chunk][i] * uts;
                y[((size_t)m * 8 + sl) * N + rows[i]] = (g / (1.f + expf(-g))) * u;
            }
        }
    }
}

/* mma_k64 indexes xs as group*256 + sb*16, but a K=64 slice lives at tok*256 + t4*64.
   Pass xs_tok0 = xs + t4*64 - group compensation is wrong.
   Fix: mma reads xb = xs + group*256 + sb*16. For that to hit tok=group, k=t4*64+sb*16,
   the array must be [tok][256] and we should call mma with the base of the full tile
   and bake t4 into sb offset. Rewrite call site by using a dedicated offset function.
   The call above passes xbase = xs + t4*64, then mma does group*256 which skips tokens.
   That is a bug. The kernel below replaces the call. This function is unused. */
static __device__ void mma_k64_at(
    float d[4], const unsigned char* bytes, const __half* xs256, int kbase, const __half slo[4], const __half shi[4], int lane) {
    const int group = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const unsigned char* p = bytes + sb * 4;
        const __half* xb = xs256 + group * 256 + kbase + sb * 16;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
        mma_f16(d, e2pair(p[0], slo[sb]), e2pair(p[2], shi[sb]), e2pair(p[1], slo[sb]), e2pair(p[3], shi[sb]), b0, b1);
    }
}

/* The gate kernel above calls mma_k64 with a bad base. Provide a corrected kernel. */
__global__ void __launch_bounds__(128, 4)
moe_gate_go(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w, const unsigned char* __restrict__ gate_s, const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w, const unsigned char* __restrict__ up_s, const float* __restrict__ up_ts,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ y, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs[8 * 256];
    __shared__ __align__(16) unsigned char sg[4][256];
    __shared__ __align__(16) unsigned char su[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* gs = gate_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const unsigned char* us = up_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += kPass) {
        int cpass = nt - base;
        if (cpass > kPass) cpass = kPass;
        int nchunk = (cpass + 7) >> 3;
        float dg[4][4], du[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dg[c][i] = 0.f;
                du[c][i] = 0.f;
            }
        for (int k0 = 0; k0 < K; k0 += 256) {
            load_scales(sg[warp], gs, scale_n, row0, k0, lane);
            load_scales(su[warp], us, scale_n, row0, k0, lane);
            for (int chunk = 0; chunk < nchunk; ++chunk) {
                int c = cpass - chunk * 8;
                if (c > 8) c = 8;
                load_x8(xs, x, pm, ps, slot, base + chunk * 8, c, K, k0, (int)threadIdx.x);
                __syncthreads();
#pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    int kb = k0 + t4 * 64;
                    if (kb >= K) break;
                    unsigned char bg[16], bu[16];
                    *reinterpret_cast<uint4*>(bg) = ldcs_v4(tile_ptr(gate_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                    *reinterpret_cast<uint4*>(bu) = ldcs_v4(tile_ptr(up_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                    __half slo[4], shi[4], ulo[4], uhi[4];
                    scales_of(sg[warp], lane, slo, shi, t4 * 4);
                    scales_of(su[warp], lane, ulo, uhi, t4 * 4);
                    mma_k64_at(dg[chunk], bg, xs, t4 * 64, slo, shi, lane);
                    mma_k64_at(du[chunk], bu, xs, t4 * 64, ulo, uhi, lane);
                }
                __syncthreads();
            }
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float gts = gate_ts[eid];
        float uts = up_ts[eid];
        for (int chunk = 0; chunk < nchunk; ++chunk) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int tok = chunk * 8 + toks[i];
                if (tok >= cpass || rows[i] >= N) continue;
                int m = pm[slot * kMaxT + base + tok];
                int sl = ps[slot * kMaxT + base + tok];
                float g = dg[chunk][i] * gts;
                float u = du[chunk][i] * uts;
                y[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = (g / (1.f + expf(-g))) * u;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 4)
moe_down_go(
    const float* __restrict__ inter,
    const unsigned char* __restrict__ down_w, const unsigned char* __restrict__ down_s, const float* __restrict__ down_ts,
    const float* __restrict__ top8_w,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ partial, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs[8 * 256];
    __shared__ __align__(16) unsigned char sd[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* ds = down_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += kPass) {
        int cpass = nt - base;
        if (cpass > kPass) cpass = kPass;
        int nchunk = (cpass + 7) >> 3;
        float dd[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) dd[c][i] = 0.f;
        for (int k0 = 0; k0 < K; k0 += 256) {
            load_scales(sd[warp], ds, scale_n, row0, k0, lane);
            for (int chunk = 0; chunk < nchunk; ++chunk) {
                int c = cpass - chunk * 8;
                if (c > 8) c = 8;
                for (int i = (int)threadIdx.x; i < 8 * 256; i += 128) {
                    int tok = i >> 8;
                    int k = i & 255;
                    float v = 0.f;
                    if (tok < c) {
                        int m = pm[slot * kMaxT + base + chunk * 8 + tok];
                        int sl = ps[slot * kMaxT + base + chunk * 8 + tok];
                        v = inter[((size_t)m * 8 + sl) * (size_t)K + k0 + k];
                    }
                    xs[tok * 256 + k] = __float2half(v);
                }
                __syncthreads();
#pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    int kb = k0 + t4 * 64;
                    if (kb >= K) break;
                    unsigned char bd[16];
                    *reinterpret_cast<uint4*>(bd) = ldcs_v4(tile_ptr(down_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                    __half slo[4], shi[4];
                    scales_of(sd[warp], lane, slo, shi, t4 * 4);
                    mma_k64_at(dd[chunk], bd, xs, t4 * 64, slo, shi, lane);
                }
                __syncthreads();
            }
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float dts = down_ts[eid];
        for (int chunk = 0; chunk < nchunk; ++chunk) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int tok = chunk * 8 + toks[i];
                if (tok >= cpass || rows[i] >= N) continue;
                int m = pm[slot * kMaxT + base + tok];
                int sl = ps[slot * kMaxT + base + tok];
                partial[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = top8_w[m * 8 + sl] * dd[chunk][i] * dts;
            }
        }
    }
}

__global__ void moe_down_sum(const float* partial, float* y, int M, int N) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int m = idx / N;
    int n = idx - m * N;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) a += partial[((size_t)m * 8 + s) * (size_t)N + n];
    y[idx] = a;
}

static int* g_nused = nullptr;
static int* g_elist = nullptr;
static int* g_ntok = nullptr;
static int* g_pm = nullptr;
static int* g_ps = nullptr;
static int* g_cursor = nullptr;
static float* g_partial = nullptr;
static size_t g_partial_n = 0;

static int ensure_groups(size_t partial_floats) {
    if (!g_nused) {
        cudaMalloc(&g_nused, 4);
        cudaMalloc(&g_elist, kMaxE * 4);
        cudaMalloc(&g_ntok, kMaxE * 4);
        cudaMalloc(&g_pm, (size_t)kMaxE * kMaxT * 4);
        cudaMalloc(&g_ps, (size_t)kMaxE * kMaxT * 4);
        cudaMalloc(&g_cursor, kMaxE * 4);
    }
    if (partial_floats > g_partial_n) {
        if (g_partial) cudaFree(g_partial);
        if (cudaMalloc(&g_partial, partial_floats * 4) != cudaSuccess) return 2;
        g_partial_n = partial_floats;
    }
    return 0;
}

static int launch_grouped(int M, int N, int gy_cap) {
    (void)M;
    (void)N;
    (void)gy_cap;
    return 0;
}

static int gy_for(int E) {
    int gy = E < kMaxE ? E : kMaxE;
    if (gy < 1) gy = 1;
    return gy;
}

__global__ void moe_build_fused(
    const int* ids, int pairs, int E, int* ntok, int* cursor, int* elist, int* nused, int* pm, int* ps) {
    int e = (int)threadIdx.x;
    if (e < kMaxE) {
        ntok[e] = 0;
        cursor[e] = 0;
        elist[e] = e;
    }
    if (e == 0) *nused = E < kMaxE ? E : kMaxE;
    __syncthreads();
    for (int i = (int)threadIdx.x; i < pairs; i += (int)blockDim.x) {
        int id = ids[i];
        if ((unsigned)id < (unsigned)kMaxE) atomicAdd(ntok + id, 1);
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < pairs; i += (int)blockDim.x) {
        int id = ids[i];
        if ((unsigned)id >= (unsigned)kMaxE) continue;
        int t = atomicAdd(cursor + id, 1);
        if (t < kMaxT) {
            pm[(size_t)id * kMaxT + t] = i >> 3;
            ps[(size_t)id * kMaxT + t] = i & 7;
        }
    }
}

static const int* g_last_ids = nullptr;
static int g_last_m = -1, g_last_e = -1;

static int build_groups(const int* ids, int M, int E) {
    int pairs = M * 8;
    moe_build_fused<<<1, 256>>>(ids, pairs, E, g_ntok, g_cursor, g_elist, g_nused, g_pm, g_ps);
    g_last_ids = ids;
    g_last_m = M;
    g_last_e = E;
    return (int)cudaGetLastError();
}

/* Decode path: one token-chunk, four accumulators, no 32-wide register tile. */
__global__ void __launch_bounds__(128, 8)
moe_gate_fast(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w, const unsigned char* __restrict__ gate_s, const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w, const unsigned char* __restrict__ up_s, const float* __restrict__ up_ts,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ y, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs[8 * 256];
    __shared__ __align__(16) unsigned char sg[4][256];
    __shared__ __align__(16) unsigned char su[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* gs = gate_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const unsigned char* us = up_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += 8) {
        int c = nt - base;
        if (c > 8) c = 8;
        float dg[4] = {0.f, 0.f, 0.f, 0.f};
        float du[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += 256) {
            load_x8(xs, x, pm, ps, slot, base, c, K, k0, (int)threadIdx.x);
            load_scales(sg[warp], gs, scale_n, row0, k0, lane);
            load_scales(su[warp], us, scale_n, row0, k0, lane);
            __syncthreads();
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                int kb = k0 + t4 * 64;
                if (kb >= K) break;
                unsigned char bg[16], bu[16];
                *reinterpret_cast<uint4*>(bg) = ldcs_v4(tile_ptr(gate_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                *reinterpret_cast<uint4*>(bu) = ldcs_v4(tile_ptr(up_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                __half slo[4], shi[4], ulo[4], uhi[4];
                scales_of(sg[warp], lane, slo, shi, t4 * 4);
                scales_of(su[warp], lane, ulo, uhi, t4 * 4);
                mma_k64_at(dg, bg, xs, t4 * 64, slo, shi, lane);
                mma_k64_at(du, bu, xs, t4 * 64, ulo, uhi, lane);
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float gts = gate_ts[eid];
        float uts = up_ts[eid];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] >= c || rows[i] >= N) continue;
            int m = pm[slot * kMaxT + base + toks[i]];
            int sl = ps[slot * kMaxT + base + toks[i]];
            float g = dg[i] * gts;
            float u = du[i] * uts;
            y[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = (g / (1.f + expf(-g))) * u;
        }
    }
}

__global__ void __launch_bounds__(128, 8)
moe_down_fast(
    const float* __restrict__ inter,
    const unsigned char* __restrict__ down_w, const unsigned char* __restrict__ down_s, const float* __restrict__ down_ts,
    const float* __restrict__ top8_w,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ partial, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs[8 * 256];
    __shared__ __align__(16) unsigned char sd[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* ds = down_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += 8) {
        int c = nt - base;
        if (c > 8) c = 8;
        float dd[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += 256) {
            for (int i = (int)threadIdx.x; i < 8 * 256; i += 128) {
                int tok = i >> 8;
                int k = i & 255;
                float v = 0.f;
                if (tok < c) {
                    int m = pm[slot * kMaxT + base + tok];
                    int sl = ps[slot * kMaxT + base + tok];
                    v = inter[((size_t)m * 8 + sl) * (size_t)K + k0 + k];
                }
                xs[tok * 256 + k] = __float2half(v);
            }
            load_scales(sd[warp], ds, scale_n, row0, k0, lane);
            __syncthreads();
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                int kb = k0 + t4 * 64;
                if (kb >= K) break;
                unsigned char bd[16];
                *reinterpret_cast<uint4*>(bd) = ldcs_v4(tile_ptr(down_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                __half slo[4], shi[4];
                scales_of(sd[warp], lane, slo, shi, t4 * 4);
                mma_k64_at(dd, bd, xs, t4 * 64, slo, shi, lane);
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float dts = down_ts[eid];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] >= c || rows[i] >= N) continue;
            int m = pm[slot * kMaxT + base + toks[i]];
            int sl = ps[slot * kMaxT + base + toks[i]];
            partial[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = top8_w[m * 8 + sl] * dd[i] * dts;
        }
    }
}

/* Prefill: 16 tokens share one K=64 weight load. Two named accumulators stay in registers. */
__global__ void __launch_bounds__(128, 2)
moe_gate_wide(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w, const unsigned char* __restrict__ gate_s, const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w, const unsigned char* __restrict__ up_s, const float* __restrict__ up_ts,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ y, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs0[8 * 256];
    __shared__ __align__(16) __half xs1[8 * 256];
    __shared__ __align__(16) unsigned char sg[4][256];
    __shared__ __align__(16) unsigned char su[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* gs = gate_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const unsigned char* us = up_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += 16) {
        int remain = nt - base;
        int c0 = remain > 8 ? 8 : remain;
        int c1 = remain > 8 ? remain - 8 : 0;
        if (c1 > 8) c1 = 8;
        float dg0[4] = {0.f, 0.f, 0.f, 0.f};
        float du0[4] = {0.f, 0.f, 0.f, 0.f};
        float dg1[4] = {0.f, 0.f, 0.f, 0.f};
        float du1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += 256) {
            load_x8(xs0, x, pm, ps, slot, base, c0, K, k0, (int)threadIdx.x);
            if (c1) load_x8(xs1, x, pm, ps, slot, base + 8, c1, K, k0, (int)threadIdx.x);
            load_scales(sg[warp], gs, scale_n, row0, k0, lane);
            load_scales(su[warp], us, scale_n, row0, k0, lane);
            __syncthreads();
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                int kb = k0 + t4 * 64;
                if (kb >= K) break;
                unsigned char bg[16], bu[16];
                *reinterpret_cast<uint4*>(bg) = ldcs_v4(tile_ptr(gate_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                *reinterpret_cast<uint4*>(bu) = ldcs_v4(tile_ptr(up_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                __half slo[4], shi[4], ulo[4], uhi[4];
                scales_of(sg[warp], lane, slo, shi, t4 * 4);
                scales_of(su[warp], lane, ulo, uhi, t4 * 4);
                mma_k64_at(dg0, bg, xs0, t4 * 64, slo, shi, lane);
                mma_k64_at(du0, bu, xs0, t4 * 64, ulo, uhi, lane);
                if (c1) {
                    mma_k64_at(dg1, bg, xs1, t4 * 64, slo, shi, lane);
                    mma_k64_at(du1, bu, xs1, t4 * 64, ulo, uhi, lane);
                }
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float gts = gate_ts[eid];
        float uts = up_ts[eid];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] < c0 && rows[i] < N) {
                int m = pm[slot * kMaxT + base + toks[i]];
                int sl = ps[slot * kMaxT + base + toks[i]];
                float g = dg0[i] * gts;
                float u = du0[i] * uts;
                y[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = (g / (1.f + expf(-g))) * u;
            }
            if (c1 && toks[i] < c1 && rows[i] < N) {
                int m = pm[slot * kMaxT + base + 8 + toks[i]];
                int sl = ps[slot * kMaxT + base + 8 + toks[i]];
                float g = dg1[i] * gts;
                float u = du1[i] * uts;
                y[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = (g / (1.f + expf(-g))) * u;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2)
moe_down_wide(
    const float* __restrict__ inter,
    const unsigned char* __restrict__ down_w, const unsigned char* __restrict__ down_s, const float* __restrict__ down_ts,
    const float* __restrict__ top8_w,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ partial, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int tile_r = (int)blockIdx.x * 4 + warp;
    const int row0 = tile_r * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __align__(16) __half xs0[8 * 256];
    __shared__ __align__(16) __half xs1[8 * 256];
    __shared__ __align__(16) unsigned char sd[4][256];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u || row0 >= N) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int scale_n = K >> 4;
    const unsigned char* ds = down_s + ((size_t)eid * (size_t)N * (size_t)scale_n);
    const int slot = (int)blockIdx.y;
    for (int base = 0; base < nt; base += 16) {
        int remain = nt - base;
        int c0 = remain > 8 ? 8 : remain;
        int c1 = remain > 8 ? remain - 8 : 0;
        if (c1 > 8) c1 = 8;
        float dd0[4] = {0.f, 0.f, 0.f, 0.f};
        float dd1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += 256) {
            for (int i = (int)threadIdx.x; i < 8 * 256; i += 128) {
                int tok = i >> 8;
                int k = i & 255;
                float v0 = 0.f, v1 = 0.f;
                if (tok < c0) {
                    int m = pm[slot * kMaxT + base + tok];
                    int sl = ps[slot * kMaxT + base + tok];
                    v0 = inter[((size_t)m * 8 + sl) * (size_t)K + k0 + k];
                }
                if (tok < c1) {
                    int m = pm[slot * kMaxT + base + 8 + tok];
                    int sl = ps[slot * kMaxT + base + 8 + tok];
                    v1 = inter[((size_t)m * 8 + sl) * (size_t)K + k0 + k];
                }
                xs0[tok * 256 + k] = __float2half(v0);
                xs1[tok * 256 + k] = __float2half(v1);
            }
            load_scales(sd[warp], ds, scale_n, row0, k0, lane);
            __syncthreads();
#pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                int kb = k0 + t4 * 64;
                if (kb >= K) break;
                unsigned char bd[16];
                *reinterpret_cast<uint4*>(bd) = ldcs_v4(tile_ptr(down_w, eid, N, K, tile_r, kb >> 6) + lane * 16);
                __half slo[4], shi[4];
                scales_of(sd[warp], lane, slo, shi, t4 * 4);
                mma_k64_at(dd0, bd, xs0, t4 * 64, slo, shi, lane);
                if (c1) mma_k64_at(dd1, bd, xs1, t4 * 64, slo, shi, lane);
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
        float dts = down_ts[eid];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] < c0 && rows[i] < N) {
                int m = pm[slot * kMaxT + base + toks[i]];
                int sl = ps[slot * kMaxT + base + toks[i]];
                partial[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = top8_w[m * 8 + sl] * dd0[i] * dts;
            }
            if (c1 && toks[i] < c1 && rows[i] < N) {
                int m = pm[slot * kMaxT + base + 8 + toks[i]];
                int sl = ps[slot * kMaxT + base + 8 + toks[i]];
                partial[((size_t)m * 8 + sl) * (size_t)N + rows[i]] = top8_w[m * 8 + sl] * dd1[i] * dts;
            }
        }
    }
}

extern "C" int qwen4_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K) {
    if (M < 1 || M > 1024) return 1;
    if (ensure_groups((size_t)M * 8u * (size_t)N) != 0) return 2;
    if (build_groups(expert_ids, M, E) != 0) return 3;
    dim3 grid((N + 63) / 64, gy_for(E));
    if (M <= 8)
        moe_gate_fast<<<grid, 128>>>(x, gate_w, gate_s, gate_ts, up_w, up_s, up_ts, g_nused, g_elist, g_ntok, g_pm, g_ps, y, N, K);
    else
        moe_gate_wide<<<grid, 128>>>(x, gate_w, gate_s, gate_ts, up_w, up_s, up_ts, g_nused, g_elist, g_ntok, g_pm, g_ps, y, N, K);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K) {
    if (M < 1 || M > 1024) return 1;
    if (ensure_groups((size_t)M * 8u * (size_t)N) != 0) return 2;
    if (build_groups(expert_ids, M, E) != 0) return 3;
    dim3 grid((N + 63) / 64, gy_for(E));
    if (M <= 8)
        moe_down_fast<<<grid, 128>>>(inter, down_w, down_s, down_ts, top8_w, g_nused, g_elist, g_ntok, g_pm, g_ps, g_partial, N, K);
    else
        moe_down_wide<<<grid, 128>>>(inter, down_w, down_s, down_ts, top8_w, g_nused, g_elist, g_ntok, g_pm, g_ps, g_partial, N, K);
    moe_down_sum<<<((size_t)M * (size_t)N + 127) / 128, 128>>>(g_partial, y, M, N);
    return (int)cudaGetLastError();
}
