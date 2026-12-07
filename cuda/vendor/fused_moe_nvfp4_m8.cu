#include "nvfp4.cuh"
#include "qwen4_kernels.h"
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

/* Expert-grouped NVFP4 MoE. One warp owns 16 output rows x 8 tokens.
   Each K=16 block matches one E4M3 scale. Weights are staged along K
   (coalesced ld.global.cs) then unpacked with __nv_cvt_fp4x2_to_halfraw2
   and accumulated by mma.m16n8k16.f16. Smem holds the half activation tile
   and the packed weight tile, not a decoded weight matrix.
*/

static constexpr int kTile = 256;
static constexpr int kWarps = 4;

static __device__ __forceinline__ uint4 moe_ldcs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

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

static __device__ __forceinline__ void mma_f16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}

static __device__ void mma_scaled(float d[4], const unsigned char* rows, const unsigned char* scales, const __half* xs, int kk, int lane) {
    const int group = lane >> 2;
    const int t = lane & 3;
    const unsigned char* lo = rows + group * 128 + (kk >> 1);
    const unsigned char* hi = rows + (group + 8) * 128 + (kk >> 1);
    const int sidx = kk >> 4;
    __half slo = half_e4m3(scales[group * 16 + sidx]);
    __half shi = half_e4m3(scales[(group + 8) * 16 + sidx]);
    uint32_t a0 = e2pair(lo[t], slo);
    uint32_t a2 = e2pair(lo[4 + t], slo);
    uint32_t a1 = e2pair(hi[t], shi);
    uint32_t a3 = e2pair(hi[4 + t], shi);
    const __half* xb = xs + group * kTile + kk;
    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
    mma_f16(d, a0, a1, a2, a3, b0, b1);
}

static __device__ void load_packed(unsigned char* dst, const unsigned char* base, int stride, int row0, int nrows, int byte_off, int lane) {
    for (int round = 0; round < 4; ++round) {
        int idx = round * 32 + lane;
        int r = idx >> 3;
        int vec = idx & 7;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < nrows) v = moe_ldcs_u4(base + ((size_t)(row0 + r) * stride + byte_off + vec * 16));
        *reinterpret_cast<uint4*>(dst + r * 128 + vec * 16) = v;
    }
}

static __device__ void load_scales(unsigned char* dst, const unsigned char* base, int stride, int row0, int nrows, int off, int lane) {
    if (lane < 16 && row0 + lane < nrows) {
        uint4 v = moe_ldcs_u4(base + ((size_t)(row0 + lane) * stride + off));
        *reinterpret_cast<uint4*>(dst + lane * 16) = v;
    }
}

__global__ void fp8_table_kernel(float* o) {
    int i = threadIdx.x;
    if (i < 256) o[i] = fp8_e4m3_dev((unsigned char)i);
}

extern "C" int qwen4_fp8_table(float* d_out256) {
    fp8_table_kernel<<<1, 256>>>(d_out256);
    return (int)cudaGetLastError();
}

__global__ void moe_build_groups(const int* ids, int M, int* nused, int* elist, int* ntok, int* pm, int* ps) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int u = 0;
    int pairs = M * 8;
    for (int i = 0; i < pairs; ++i) {
        int e = ids[i];
        int found = -1;
        for (int j = 0; j < u; ++j) {
            if (elist[j] == e) {
                found = j;
                break;
            }
        }
        if (found < 0) {
            found = u;
            elist[u] = e;
            ntok[u] = 0;
            ++u;
        }
        int t = ntok[found]++;
        pm[found * 64 + t] = i >> 3;
        ps[found * 64 + t] = i & 7;
    }
    *nused = u;
}

__global__ void __launch_bounds__(128, 6)
moe_gate_grouped(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w, const unsigned char* __restrict__ gate_s, const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w, const unsigned char* __restrict__ up_s, const float* __restrict__ up_ts,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ y, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row0 = ((int)blockIdx.x * kWarps + warp) * 16;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __half xs[8 * kTile];
    __shared__ __align__(16) unsigned char wg[kWarps][16 * 128];
    __shared__ __align__(16) unsigned char wu[kWarps][16 * 128];
    __shared__ __align__(16) unsigned char sg[kWarps][16 * 16];
    __shared__ __align__(16) unsigned char su[kWarps][16 * 16];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int packed = K >> 1;
    const int scale_n = K >> 4;
    const unsigned char* gw = gate_w + (size_t)eid * N * packed;
    const unsigned char* uw = up_w + (size_t)eid * N * packed;
    const unsigned char* gs = gate_s + (size_t)eid * N * scale_n;
    const unsigned char* us = up_s + (size_t)eid * N * scale_n;
    for (int base = 0; base < nt; base += 8) {
        int c = nt - base;
        if (c > 8) c = 8;
        float dg[4] = {0.f, 0.f, 0.f, 0.f};
        float du[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += kTile) {
            for (int i = (int)threadIdx.x; i < 8 * kTile; i += 128) {
                int t = i >> 8;
                int k = i & (kTile - 1);
                float v = 0.f;
                if (t < c) {
                    int m = pm[(int)blockIdx.y * 64 + base + t];
                    v = x[(size_t)m * K + k0 + k];
                }
                xs[i] = __float2half(v);
            }
            load_packed(wg[warp], gw, packed, row0, N, k0 >> 1, lane);
            load_packed(wu[warp], uw, packed, row0, N, k0 >> 1, lane);
            load_scales(sg[warp], gs, scale_n, row0, N, k0 >> 4, lane);
            load_scales(su[warp], us, scale_n, row0, N, k0 >> 4, lane);
            __syncthreads();
            for (int kk = 0; kk < kTile; kk += 16) {
                mma_scaled(dg, wg[warp], sg[warp], xs, kk, lane);
                mma_scaled(du, wu[warp], su[warp], xs, kk, lane);
            }
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        const int tok0 = t * 2;
        const int tok1 = tok0 + 1;
        const int row_lo = row0 + group;
        const int row_hi = row_lo + 8;
        float gts = gate_ts[eid];
        float uts = up_ts[eid];
        float gd[4] = {dg[0], dg[1], dg[2], dg[3]};
        float ud[4] = {du[0], du[1], du[2], du[3]};
        int toks[4] = {tok0, tok1, tok0, tok1};
        int rows[4] = {row_lo, row_lo, row_hi, row_hi};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] >= c || rows[i] >= N) continue;
            int m = pm[(int)blockIdx.y * 64 + base + toks[i]];
            int slot = ps[(int)blockIdx.y * 64 + base + toks[i]];
            float g = gd[i] * gts;
            float u = ud[i] * uts;
            y[((size_t)m * 8 + slot) * N + rows[i]] = (g / (1.f + expf(-g))) * u;
        }
    }
}

__global__ void __launch_bounds__(128, 6)
moe_down_grouped(
    const float* __restrict__ inter,
    const unsigned char* __restrict__ down_w, const unsigned char* __restrict__ down_s, const float* __restrict__ down_ts,
    const int* __restrict__ expert_ids, const float* __restrict__ top8_w,
    const int* __restrict__ nused, const int* __restrict__ elist, const int* __restrict__ ntok,
    const int* __restrict__ pm, const int* __restrict__ ps,
    float* __restrict__ partial, int N, int K) {
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row0 = ((int)blockIdx.x * kWarps + warp) * 16;
    (void)expert_ids;
    __shared__ int meta_eid, meta_nt, meta_u;
    __shared__ __half xs[8 * kTile];
    __shared__ __align__(16) unsigned char wd[kWarps][16 * 128];
    __shared__ __align__(16) unsigned char sd[kWarps][16 * 16];
    if (threadIdx.x == 0) {
        meta_u = *nused;
        if ((int)blockIdx.y < meta_u) {
            meta_eid = elist[blockIdx.y];
            meta_nt = ntok[blockIdx.y];
        }
    }
    __syncthreads();
    if ((int)blockIdx.y >= meta_u) return;
    const int eid = meta_eid;
    const int nt = meta_nt;
    const int packed = K >> 1;
    const int scale_n = K >> 4;
    const unsigned char* dw = down_w + (size_t)eid * N * packed;
    const unsigned char* ds = down_s + (size_t)eid * N * scale_n;
    for (int base = 0; base < nt; base += 8) {
        int c = nt - base;
        if (c > 8) c = 8;
        float dd[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k0 = 0; k0 < K; k0 += kTile) {
            for (int i = (int)threadIdx.x; i < 8 * kTile; i += 128) {
                int t = i >> 8;
                int k = i & (kTile - 1);
                float v = 0.f;
                if (t < c) {
                    int m = pm[(int)blockIdx.y * 64 + base + t];
                    int slot = ps[(int)blockIdx.y * 64 + base + t];
                    v = inter[((size_t)m * 8 + slot) * K + k0 + k];
                }
                xs[i] = __float2half(v);
            }
            load_packed(wd[warp], dw, packed, row0, N, k0 >> 1, lane);
            load_scales(sd[warp], ds, scale_n, row0, N, k0 >> 4, lane);
            __syncthreads();
            for (int kk = 0; kk < kTile; kk += 16) mma_scaled(dd, wd[warp], sd[warp], xs, kk, lane);
            __syncthreads();
        }
        const int group = lane >> 2;
        const int t = lane & 3;
        int toks[4] = {t * 2, t * 2 + 1, t * 2, t * 2 + 1};
        int rows[4] = {row0 + group, row0 + group, row0 + group + 8, row0 + group + 8};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (toks[i] >= c || rows[i] >= N) continue;
            int m = pm[(int)blockIdx.y * 64 + base + toks[i]];
            int slot = ps[(int)blockIdx.y * 64 + base + toks[i]];
            partial[((size_t)m * 8 + slot) * N + rows[i]] = top8_w[m * 8 + slot] * dd[i] * down_ts[eid];
        }
    }
}

__global__ void moe_down_sum(const float* partial, float* y, int M, int N) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= M * N) return;
    int m = idx / N;
    int n = idx - m * N;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) a += partial[((size_t)m * 8 + s) * N + n];
    y[idx] = a;
}

static int* g_nused = nullptr;
static int* g_elist = nullptr;
static int* g_ntok = nullptr;
static int* g_pm = nullptr;
static int* g_ps = nullptr;
static float* g_partial = nullptr;
static size_t g_partial_n = 0;

static int ensure_groups(int M, int Ndown) {
    if (!g_nused) {
        cudaMalloc(&g_nused, 4);
        cudaMalloc(&g_elist, 64 * 4);
        cudaMalloc(&g_ntok, 64 * 4);
        cudaMalloc(&g_pm, 64 * 64 * 4);
        cudaMalloc(&g_ps, 64 * 64 * 4);
    }
    size_t need = (size_t)M * 8 * (size_t)Ndown;
    if (need > g_partial_n) {
        if (g_partial) cudaFree(g_partial);
        if (cudaMalloc(&g_partial, need * 4) != cudaSuccess) return 2;
        g_partial_n = need;
    }
    return 0;
}

static void build(const int* ids, int M) {
    moe_build_groups<<<1, 1>>>(ids, M, g_nused, g_elist, g_ntok, g_pm, g_ps);
}

extern "C" int qwen4_launch_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K) {
    (void)E;
    if (M < 1 || M > 8) return 1;
    if (ensure_groups(M, 2048) != 0) return 2;
    build(expert_ids, M);
    int gy = E < 64 ? E : 64;
    if (gy < 1) gy = 1;
    moe_gate_grouped<<<dim3((N + 63) / 64, gy), 128>>>(
        x, gate_w, gate_s, gate_ts, up_w, up_s, up_ts, g_nused, g_elist, g_ntok, g_pm, g_ps, y, N, K);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K) {
    (void)E;
    if (M < 1 || M > 8) return 1;
    if (ensure_groups(M, N) != 0) return 2;
    build(expert_ids, M);
    int gy = E < 64 ? E : 64;
    if (gy < 1) gy = 1;
    moe_down_grouped<<<dim3((N + 63) / 64, gy), 128>>>(
        inter, down_w, down_s, down_ts, expert_ids, top8_w, g_nused, g_elist, g_ntok, g_pm, g_ps, g_partial, N, K);
    moe_down_sum<<<(M * N + 127) / 128, 128>>>(g_partial, y, M, N);
    return (int)cudaGetLastError();
}
