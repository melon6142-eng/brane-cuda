#include "mma16n8_v4.cuh"
#include "qwen4_kernels.h"
#include <cublasLt.h>
#include <cuda_fp8.h>

/* Strip-32 streaming GEMM. One warp owns 16 N-rows.
   A is loaded once per K-step and reused across the 4 token chunks in the strip,
   so each weight byte is read ceil(M/32) times, not ceil(M/8).
*/

static __device__ __forceinline__ uint32_t e4pair(const uint8_t* p, float scale) {
    unsigned short packed = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    float2 f = __half22float2(__half2(hr));
    unsigned lo = __bfloat16_as_ushort(__float2bfloat16(f.x * scale));
    unsigned hi = __bfloat16_as_ushort(__float2bfloat16(f.y * scale));
    return lo | (hi << 16);
}

static __device__ __forceinline__ void fill_b(
    __nv_bfloat16* Xs, const float* X, int M, int K, int mbase, int k0, int lane) {
#pragma unroll
    for (int i = lane; i < 16 * 8; i += 32) {
        int k = i >> 3;
        int m = i & 7;
        float v = 0.f;
        if (mbase + m < M) v = X[(size_t)(mbase + m) * (size_t)K + k0 + k];
        Xs[k * 8 + m] = __float2bfloat16(v);
    }
}

static __device__ __forceinline__ void b_regs(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* Xs, int lane) {
    int row = (lane & 3) * 2;
    int col = lane >> 2;
    b0 = (uint32_t)__bfloat16_as_ushort(Xs[row * 8 + col]) |
         ((uint32_t)__bfloat16_as_ushort(Xs[(row + 1) * 8 + col]) << 16);
    b1 = (uint32_t)__bfloat16_as_ushort(Xs[(row + 8) * 8 + col]) |
         ((uint32_t)__bfloat16_as_ushort(Xs[(row + 9) * 8 + col]) << 16);
}

static __device__ __forceinline__ void store_strip(
    float d[4], float* Y, int M, int N, int mbase, int n0, int lane) {
    int row = lane >> 2;
    int col = (lane & 3) * 2;
    int r0 = n0 + row;
    int r1 = r0 + 8;
    int m0 = mbase + col;
    int m1 = m0 + 1;
    if (m0 < M && r0 < N) Y[(size_t)m0 * (size_t)N + r0] = d[0];
    if (m1 < M && r0 < N) Y[(size_t)m1 * (size_t)N + r0] = d[1];
    if (m0 < M && r1 < N) Y[(size_t)m0 * (size_t)N + r1] = d[2];
    if (m1 < M && r1 < N) Y[(size_t)m1 * (size_t)N + r1] = d[3];
}

static __device__ __forceinline__ void accum_strip(
    float d[4], float* Y, int M, int N, int mbase, int n0, int lane) {
    int row = lane >> 2;
    int col = (lane & 3) * 2;
    int r0 = n0 + row;
    int r1 = r0 + 8;
    int m0 = mbase + col;
    int m1 = m0 + 1;
    if (m0 < M && r0 < N) Y[(size_t)m0 * (size_t)N + r0] += d[0];
    if (m1 < M && r0 < N) Y[(size_t)m1 * (size_t)N + r0] += d[1];
    if (m0 < M && r1 < N) Y[(size_t)m0 * (size_t)N + r1] += d[2];
    if (m1 < M && r1 < N) Y[(size_t)m1 * (size_t)N + r1] += d[3];
}

__global__ void __launch_bounds__(32, 8)
bf16_mnk_kernel(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int M, int N, int K) {
    const int n0 = (int)blockIdx.x * 16;
    const int lane = (int)threadIdx.x;
    const int mbase = (int)blockIdx.y * 32;
    if (n0 >= N || mbase >= M) return;
    __shared__ __align__(16) __nv_bfloat16 Xs[16 * 8];
    {
        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[c][i] = 0.f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            int src = lane >> 2;
            int g = lane & 3;
            uint4 lo0 = make_uint4(0, 0, 0, 0), lo1 = lo0, hi0 = lo0, hi1 = lo0;
            if (n0 + src < N) {
                const __nv_bfloat16* rp = W + ((size_t)(n0 + src) * (size_t)K + k0);
                lo0 = ldcs_v4(rp);
                lo1 = ldcs_v4(rp + 8);
            }
            if (n0 + src + 8 < N) {
                const __nv_bfloat16* hp = W + ((size_t)(n0 + src + 8) * (size_t)K + k0);
                hi0 = ldcs_v4(hp);
                hi1 = ldcs_v4(hp + 8);
            }
            uint32_t a0 = word8(lo0, lo1, g);
            uint32_t a1 = word8(hi0, hi1, g);
            uint32_t a2 = word8(lo0, lo1, g + 4);
            uint32_t a3 = word8(hi0, hi1, g + 4);
#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                if (mbase + chunk * 8 >= M) break;
                fill_b(Xs, X, M, K, mbase + chunk * 8, k0, lane);
                __syncwarp();
                uint32_t b0, b1;
                b_regs(b0, b1, Xs, lane);
                mma16n8k16_bf16(acc[chunk], a0, a1, a2, a3, b0, b1);
                __syncwarp();
            }
        }
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            if (mbase + chunk * 8 >= M) break;
            store_strip(acc[chunk], Y, M, N, mbase + chunk * 8, n0, lane);
        }
    }
}

__global__ void __launch_bounds__(32, 8)
fp8_mnk_kernel(
    const float* __restrict__ X, const unsigned char* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ Y, int M, int N, int K) {
    const int n0 = (int)blockIdx.x * 16;
    const int lane = (int)threadIdx.x;
    const int mbase = (int)blockIdx.y * 32;
    if (n0 >= N || mbase >= M) return;
    __shared__ __align__(16) __nv_bfloat16 Xs[16 * 8];
    const int group = lane >> 2;
    const int t = lane & 3;
    float slo = (n0 + group < N) ? scale[n0 + group] : 0.f;
    float shi = (n0 + group + 8 < N) ? scale[n0 + group + 8] : 0.f;
    {
        float acc[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[c][i] = 0.f;
        for (int k0 = 0; k0 < K; k0 += 16) {
            unsigned char lo[16], hi[16];
            if (n0 + group < N)
                *reinterpret_cast<uint4*>(lo) = ldcs_v4(W + ((size_t)(n0 + group) * (size_t)K + k0));
            else
                *reinterpret_cast<uint4*>(lo) = make_uint4(0, 0, 0, 0);
            if (n0 + group + 8 < N)
                *reinterpret_cast<uint4*>(hi) = ldcs_v4(W + ((size_t)(n0 + group + 8) * (size_t)K + k0));
            else
                *reinterpret_cast<uint4*>(hi) = make_uint4(0, 0, 0, 0);
            uint32_t a0 = e4pair(lo + t * 2, slo);
            uint32_t a2 = e4pair(lo + 8 + t * 2, slo);
            uint32_t a1 = e4pair(hi + t * 2, shi);
            uint32_t a3 = e4pair(hi + 8 + t * 2, shi);
#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                if (mbase + chunk * 8 >= M) break;
                fill_b(Xs, X, M, K, mbase + chunk * 8, k0, lane);
                __syncwarp();
                uint32_t b0, b1;
                b_regs(b0, b1, Xs, lane);
                mma16n8k16_bf16(acc[chunk], a0, a1, a2, a3, b0, b1);
                __syncwarp();
            }
        }
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            if (mbase + chunk * 8 >= M) break;
            store_strip(acc[chunk], Y, M, N, mbase + chunk * 8, n0, lane);
        }
    }
}

/* cuBLASLt: W is row-major [N,K], which is column-major K x N.
   C is column-major N x M, the same bytes as row-major Y[M,N]. */
static cublasLtHandle_t g_lt = nullptr;
static void* g_ws = nullptr;
static unsigned char* g_xq = nullptr;
static float* g_xs = nullptr;
static __nv_bfloat16* g_xbf = nullptr;
static size_t g_xqn = 0, g_xsm = 0, g_xbn = 0;

static int ensure_fp8_xbuf(int M, size_t n) {
    if (n > g_xqn || (size_t)M > g_xsm) {
        size_t alloc_n = n < (8192ull * 8192) ? (8192ull * 8192) : n;
        size_t alloc_m = (size_t)M < 8192 ? 8192 : (size_t)M;
        if (g_xq) cudaFree(g_xq);
        if (g_xs) cudaFree(g_xs);
        if (cudaMalloc(&g_xq, alloc_n) != cudaSuccess) return 3;
        if (cudaMalloc(&g_xs, alloc_m * 4) != cudaSuccess) return 3;
        g_xqn = alloc_n;
        g_xsm = alloc_m;
    }
    return 0;
}
struct LtEntry {
    int valid, kind, M, N, K;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t al, bl, dl;
    cublasLtMatmulAlgo_t algo;
};
static LtEntry g_lt_cache[128];
static int g_lt_cur = 0;
static int g_lt_next = 0;

__global__ void quant_rows_e4m3(const float* __restrict__ x, unsigned char* __restrict__ y, float* __restrict__ scale, int M, int K) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int k4 = K >> 2;
    bool cached = ((K & 3) == 0) && (k4 <= bdim * 4);
    float4 reg[4];
    float a = 0.f;
    if (cached) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = tid + r * bdim;
            if (i < k4) {
                float4 f = x4[i];
                reg[r] = f;
                a = fmaxf(a, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            }
        }
    } else if ((K & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
        for (int i = tid; i < k4; i += bdim) {
            float4 f = x4[i];
            a = fmaxf(a, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    } else {
        for (int k = tid; k < K; k += bdim)
            a = fmaxf(a, fabsf(x[(size_t)m * K + k]));
    }
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    __shared__ float sm[8];
    int warp = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sm[warp] = a;
    __syncthreads();
    if (warp == 0) {
        a = (lane < (bdim >> 5)) ? sm[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (lane == 0) sm[0] = a > 0.f ? a / 448.f : 1.f;
        if (lane == 0) scale[m] = sm[0];
    }
    __syncthreads();
    float inv = 1.f / sm[0];
    if (cached) {
        uint32_t* y4 = reinterpret_cast<uint32_t*>(y + (size_t)m * K);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = tid + r * bdim;
            if (i < k4) {
                float4 f = reg[r];
                uint32_t b0 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.x * inv, __NV_SATFINITE, __NV_E4M3);
                uint32_t b1 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.y * inv, __NV_SATFINITE, __NV_E4M3);
                uint32_t b2 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.z * inv, __NV_SATFINITE, __NV_E4M3);
                uint32_t b3 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.w * inv, __NV_SATFINITE, __NV_E4M3);
                y4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    } else if ((K & 3) == 0) {
        const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
        uint32_t* y4 = reinterpret_cast<uint32_t*>(y + (size_t)m * K);
        for (int i = tid; i < k4; i += bdim) {
            float4 f = x4[i];
            uint32_t b0 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint32_t b1 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.y * inv, __NV_SATFINITE, __NV_E4M3);
            uint32_t b2 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.z * inv, __NV_SATFINITE, __NV_E4M3);
            uint32_t b3 = (uint32_t)(unsigned char)__nv_cvt_float_to_fp8(f.w * inv, __NV_SATFINITE, __NV_E4M3);
            y4[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else {
        for (int k = tid; k < K; k += bdim) {
            float v = x[(size_t)m * K + k] * inv;
            y[(size_t)m * K + k] = (unsigned char)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

__global__ void scale_outer(float* __restrict__ y, const float* __restrict__ as, const float* __restrict__ bs, int M, int N) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total = M * N;
    if (i >= total) return;
    int m = i / N;
    int n = i - m * N;
    y[i] *= as[m] * bs[n];
}

__global__ void scale_outer_v4(float* __restrict__ y, const float* __restrict__ as, const float* __restrict__ bs, int M, int N4) {
    int i4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int total4 = M * N4;
    if (i4 >= total4) return;
    int m = i4 / N4;
    int n4 = i4 - m * N4;
    float4 yv = reinterpret_cast<float4*>(y)[i4];
    float4 bv = reinterpret_cast<const float4*>(bs)[n4];
    float a = as[m];
    yv.x *= a * bv.x;
    yv.y *= a * bv.y;
    yv.z *= a * bv.z;
    yv.w *= a * bv.w;
    reinterpret_cast<float4*>(y)[i4] = yv;
}

__global__ void x_to_bf16(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}

__global__ void x_to_bf16_v4(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int n4) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n4) {
        float4 f = reinterpret_cast<const float4*>(x)[i];
        __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
        __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
        reinterpret_cast<uint2*>(y)[i] = make_uint2(
            *reinterpret_cast<const uint32_t*>(&p0),
            *reinterpret_cast<const uint32_t*>(&p1));
    }
}

static int lt_ready(int kind, int M, int N, int K, cudaDataType_t a_ty, cudaDataType_t b_ty, cudaDataType_t d_ty = CUDA_R_32F) {
    if (!g_lt) {
        if (cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) return 2;
        if (cudaMalloc(&g_ws, 256ull << 20) != cudaSuccess) return 3;
    }
    for (int i = 0; i < 128; ++i) {
        if (g_lt_cache[i].valid && g_lt_cache[i].kind == kind &&
            g_lt_cache[i].M == M && g_lt_cache[i].N == N && g_lt_cache[i].K == K) {
            g_lt_cur = i;
            return 0;
        }
    }
    int slot = g_lt_next;
    g_lt_next = (g_lt_next + 1) & 127;
    LtEntry& e = g_lt_cache[slot];
    if (e.valid) {
        if (e.op) cublasLtMatmulDescDestroy(e.op);
        if (e.al) cublasLtMatrixLayoutDestroy(e.al);
        if (e.bl) cublasLtMatrixLayoutDestroy(e.bl);
        if (e.dl) cublasLtMatrixLayoutDestroy(e.dl);
        e.valid = 0;
    }
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t al = nullptr, bl = nullptr, dl = nullptr;
    auto cleanup = [&]() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (al) cublasLtMatrixLayoutDestroy(al);
        if (bl) cublasLtMatrixLayoutDestroy(bl);
        if (dl) cublasLtMatrixLayoutDestroy(dl);
    };
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) { cleanup(); return 4; }
    cublasOperation_t ta = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    if (cublasLtMatrixLayoutCreate(&al, a_ty, K, N, K) != CUBLAS_STATUS_SUCCESS) { cleanup(); return 5; }
    if (cublasLtMatrixLayoutCreate(&bl, b_ty, K, M, K) != CUBLAS_STATUS_SUCCESS) { cleanup(); return 6; }
    if (cublasLtMatrixLayoutCreate(&dl, d_ty, N, M, N) != CUBLAS_STATUS_SUCCESS) { cleanup(); return 7; }
    cublasLtMatmulPreference_t pref;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) { cleanup(); return 8; }
    size_t ws = 256ull << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    cublasLtMatmulHeuristicResult_t heur{};
    int got = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(g_lt, op, al, bl, dl, dl, pref, 1, &heur, &got);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || got < 1) { cleanup(); return 9; }
    e.op = op; e.al = al; e.bl = bl; e.dl = dl;
    e.algo = heur.algo;
    e.kind = kind; e.M = M; e.N = N; e.K = K;
    e.valid = 1;
    g_lt_cur = slot;
    return 0;
}

static int lt_run(const void* a, const void* b, void* y) {
    LtEntry& e = g_lt_cache[g_lt_cur];
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasLtMatmul(
        g_lt, e.op, &alpha, a, e.al, b, e.bl, &beta, y, e.dl, y, e.dl, &e.algo, g_ws, 256ull << 20, cudaStreamPerThread);
    if (st != CUBLAS_STATUS_SUCCESS) fprintf(stderr, "LT_RUN failed: code=%d algo_kind=%d\n", (int)st, e.kind);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : 10;
}

extern "C" int qwen4_dense_bf16_mnk(const float* x, const unsigned short* w, float* y, int M, int N, int K) {
    if (M < 1 || M > 8192 || N < 1 || K < 16) return 1;
    if (M <= 64) {
        bf16_mnk_kernel<<<dim3((N + 15) / 16, (M + 31) / 32), 32, 0, cudaStreamPerThread>>>(x, reinterpret_cast<const __nv_bfloat16*>(w), y, M, N, K);
        return (int)cudaGetLastError();
    }
    size_t n = (size_t)M * (size_t)K;
    if (n > g_xbn) {
        size_t alloc_n = n < (8192ull * 8192) ? (8192ull * 8192) : n;
        if (g_xbf) cudaFree(g_xbf);
        if (cudaMalloc(&g_xbf, alloc_n * sizeof(__nv_bfloat16)) != cudaSuccess) return 3;
        g_xbn = alloc_n;
    }
    if ((n & 3) == 0) {
        int n4 = (int)(n >> 2);
        x_to_bf16_v4<<<(n4 + 255) / 256, 256, 0, cudaStreamPerThread>>>(x, g_xbf, n4);
    } else {
        x_to_bf16<<<(int)((n + 255) / 256), 256, 0, cudaStreamPerThread>>>(x, g_xbf, (int)n);
    }
    int rc = lt_ready(1, M, N, K, CUDA_R_16BF, CUDA_R_16BF);
    if (rc) return rc;
    return lt_run(w, g_xbf, y);
}

/* Large N: one warp builds the m16n8k16 A fragments for a K panel once.
   The other warps reuse those fragments for every token tile. */
__global__ void __launch_bounds__(256, 2)
fp8_panel_kernel(
    const float* __restrict__ X, const unsigned char* __restrict__ W, const float* __restrict__ scale,
    float* __restrict__ Y, int M, int N, int K) {
    const int n0 = (int)blockIdx.x * 16;
    if (n0 >= N) return;
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int nwarps = 8;
    const int panel = 512;
    __shared__ __align__(16) uint32_t afrag[32][32][4];
    __shared__ __align__(16) __nv_bfloat16 Xs[8][16 * 8];
    const int group = lane >> 2;
    const int t = lane & 3;
    float slo = (n0 + group < N) ? scale[n0 + group] : 0.f;
    float shi = (n0 + group + 8 < N) ? scale[n0 + group + 8] : 0.f;
    const int niter = (M + nwarps * 32 - 1) / (nwarps * 32);
    for (int kbase = 0; kbase < K; kbase += panel) {
        int plen = K - kbase;
        if (plen > panel) plen = panel;
        if (warp == 0) {
            for (int k0 = 0; k0 < plen; k0 += 16) {
                unsigned char lo[16], hi[16];
                if (n0 + group < N)
                    *reinterpret_cast<uint4*>(lo) = ldcs_v4(W + ((size_t)(n0 + group) * (size_t)K + (size_t)kbase + (size_t)k0));
                else
                    *reinterpret_cast<uint4*>(lo) = make_uint4(0, 0, 0, 0);
                if (n0 + group + 8 < N)
                    *reinterpret_cast<uint4*>(hi) = ldcs_v4(W + ((size_t)(n0 + group + 8) * (size_t)K + (size_t)kbase + (size_t)k0));
                else
                    *reinterpret_cast<uint4*>(hi) = make_uint4(0, 0, 0, 0);
                int step = k0 >> 4;
                afrag[step][lane][0] = e4pair(lo + t * 2, slo);
                afrag[step][lane][1] = e4pair(hi + t * 2, shi);
                afrag[step][lane][2] = e4pair(lo + 8 + t * 2, slo);
                afrag[step][lane][3] = e4pair(hi + 8 + t * 2, shi);
            }
        }
        __syncthreads();
        for (int it = 0; it < niter; ++it) {
            int mbase = (it * nwarps + warp) * 32;
            if (mbase < M) {
                float acc0[4] = {0.f, 0.f, 0.f, 0.f};
                float acc1[4] = {0.f, 0.f, 0.f, 0.f};
                float acc2[4] = {0.f, 0.f, 0.f, 0.f};
                float acc3[4] = {0.f, 0.f, 0.f, 0.f};
                for (int k0 = 0; k0 < plen; k0 += 16) {
                    int step = k0 >> 4;
                    uint32_t a0 = afrag[step][lane][0];
                    uint32_t a1 = afrag[step][lane][1];
                    uint32_t a2 = afrag[step][lane][2];
                    uint32_t a3 = afrag[step][lane][3];
                    fill_b(Xs[warp], X, M, K, mbase, kbase + k0, lane);
                    __syncwarp();
                    uint32_t b0, b1;
                    b_regs(b0, b1, Xs[warp], lane);
                    mma16n8k16_bf16(acc0, a0, a1, a2, a3, b0, b1);
                    if (mbase + 8 < M) {
                        fill_b(Xs[warp], X, M, K, mbase + 8, kbase + k0, lane);
                        __syncwarp();
                        b_regs(b0, b1, Xs[warp], lane);
                        mma16n8k16_bf16(acc1, a0, a1, a2, a3, b0, b1);
                    }
                    if (mbase + 16 < M) {
                        fill_b(Xs[warp], X, M, K, mbase + 16, kbase + k0, lane);
                        __syncwarp();
                        b_regs(b0, b1, Xs[warp], lane);
                        mma16n8k16_bf16(acc2, a0, a1, a2, a3, b0, b1);
                    }
                    if (mbase + 24 < M) {
                        fill_b(Xs[warp], X, M, K, mbase + 24, kbase + k0, lane);
                        __syncwarp();
                        b_regs(b0, b1, Xs[warp], lane);
                        mma16n8k16_bf16(acc3, a0, a1, a2, a3, b0, b1);
                    }
                    __syncwarp();
                }
                if (kbase == 0) {
                    store_strip(acc0, Y, M, N, mbase, n0, lane);
                    if (mbase + 8 < M) store_strip(acc1, Y, M, N, mbase + 8, n0, lane);
                    if (mbase + 16 < M) store_strip(acc2, Y, M, N, mbase + 16, n0, lane);
                    if (mbase + 24 < M) store_strip(acc3, Y, M, N, mbase + 24, n0, lane);
                } else {
                    accum_strip(acc0, Y, M, N, mbase, n0, lane);
                    if (mbase + 8 < M) accum_strip(acc1, Y, M, N, mbase + 8, n0, lane);
                    if (mbase + 16 < M) accum_strip(acc2, Y, M, N, mbase + 16, n0, lane);
                    if (mbase + 24 < M) accum_strip(acc3, Y, M, N, mbase + 24, n0, lane);
                }
            }
        }
        __syncthreads();
    }
}

static int launch_scale_outer(float* y, const float* as, const float* bs, int M, int N) {
    if ((N & 3) == 0) {
        int N4 = N >> 2;
        scale_outer_v4<<<((size_t)M * (size_t)N4 + 255) / 256, 256, 0, cudaStreamPerThread>>>(y, as, bs, M, N4);
    } else {
        scale_outer<<<((size_t)M * (size_t)N + 255) / 256, 256, 0, cudaStreamPerThread>>>(y, as, bs, M, N);
    }
    return (int)cudaGetLastError();
}

extern "C" int qwen4_dense_fp8_mnk(
    const float* x, const unsigned char* w, const float* scale, float* y, int M, int N, int K) {
    if (M < 1 || M > 8192 || N < 1 || K < 16 || (K & 15)) return 1;
    if (M <= 64) {
        fp8_mnk_kernel<<<dim3((N + 15) / 16, (M + 31) / 32), 32, 0, cudaStreamPerThread>>>(x, w, scale, y, M, N, K);
        return (int)cudaGetLastError();
    }
    int rc = ensure_fp8_xbuf(M, (size_t)M * (size_t)K);
    if (rc) return rc;
    quant_rows_e4m3<<<M, (K >= 4096 ? 256 : 128), 0, cudaStreamPerThread>>>(x, g_xq, g_xs, M, K);
    rc = lt_ready(2, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3);
    if (rc) return rc;
    rc = lt_run(w, g_xq, y);
    if (rc) return rc;
    return launch_scale_outer(y, g_xs, scale, M, N);
}

extern "C" int qwen4_dense_fp8_mnk_preq(
    const unsigned char* xq, const float* xs, const unsigned char* w, const float* scale, float* y, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15)) return 1;
    int rc = lt_ready(2, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3);
    if (rc) return rc;
    rc = lt_run(w, xq, y);
    if (rc) return rc;
    return launch_scale_outer(y, xs, scale, M, N);
}

extern "C" int qwen4_dense_fp8_mnk_preq_raw_bf16(
    const unsigned char* xq, const unsigned char* w, __nv_bfloat16* y, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15)) return 1;
    int rc = lt_ready(3, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF);
    if (rc) return rc;
    return lt_run(w, xq, y);
}

extern "C" int qwen4_dense_fp8_mnk_raw(
    const float* x, const unsigned char* w, float* y, const float** x_scale_out, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15)) return 1;
    int rc = ensure_fp8_xbuf(M, (size_t)M * (size_t)K);
    if (rc) return rc;
    quant_rows_e4m3<<<M, (K >= 4096 ? 256 : 128), 0, cudaStreamPerThread>>>(x, g_xq, g_xs, M, K);
    rc = lt_ready(2, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3);
    if (rc) return rc;
    rc = lt_run(w, g_xq, y);
    if (rc) return rc;
    if (x_scale_out) *x_scale_out = g_xs;
    return (int)cudaGetLastError();
}

extern "C" int qwen4_dense_fp8_mnk_raw_bf16(
    const float* x, const unsigned char* w, __nv_bfloat16* y, const float** x_scale_out, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15)) return 1;
    int rc = ensure_fp8_xbuf(M, (size_t)M * (size_t)K);
    if (rc) return rc;
    quant_rows_e4m3<<<M, (K >= 4096 ? 256 : 128), 0, cudaStreamPerThread>>>(x, g_xq, g_xs, M, K);
    rc = lt_ready(3, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF);
    if (rc) return rc;
    rc = lt_run(w, g_xq, y);
    if (rc) return rc;
    if (x_scale_out) *x_scale_out = g_xs;
    return (int)cudaGetLastError();
}

extern "C" int qwen4_dense_bf16_mnk_reuse(const unsigned short* w, float* y, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || !g_xbf) return 1;
    int rc = lt_ready(1, M, N, K, CUDA_R_16BF, CUDA_R_16BF);
    if (rc) return rc;
    return lt_run(w, g_xbf, y);
}

extern "C" int qwen4_dense_fp8_mnk_reuse(
    const unsigned char* w, const float* scale, float* y, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15) || !g_xq || !g_xs) return 1;
    int rc = lt_ready(2, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3);
    if (rc) return rc;
    rc = lt_run(w, g_xq, y);
    if (rc) return rc;
    return launch_scale_outer(y, g_xs, scale, M, N);
}

extern "C" int qwen4_dense_fp8_mnk_reuse_raw_bf16(
    const unsigned char* w, __nv_bfloat16* y, const float** x_scale_out, int M, int N, int K) {
    if (M < 64 || M > 8192 || N < 1 || K < 16 || (K & 15) || !g_xq || !g_xs) return 1;
    int rc = lt_ready(3, M, N, K, CUDA_R_8F_E4M3, CUDA_R_8F_E4M3, CUDA_R_16BF);
    if (rc) return rc;
    rc = lt_run(w, g_xq, y);
    if (rc) return rc;
    if (x_scale_out) *x_scale_out = g_xs;
    return (int)cudaGetLastError();
}

extern "C" int qwen4_dense_bf16_get_xbuf(int M, int K, __nv_bfloat16** xbf_out) {
    if (M < 1 || M > 8192 || K < 16) return 1;
    size_t n = (size_t)M * (size_t)K;
    if (n > g_xbn) {
        size_t alloc_n = n < (8192ull * 8192) ? (8192ull * 8192) : n;
        if (g_xbf) cudaFree(g_xbf);
        if (cudaMalloc(&g_xbf, alloc_n * sizeof(__nv_bfloat16)) != cudaSuccess) return 3;
        g_xbn = alloc_n;
    }
    *xbf_out = g_xbf;
    return 0;
}

extern "C" int qwen4_dense_fp8_get_xbuf(int M, int K, unsigned char** xq_out, float** xs_out) {
    if (M < 1 || M > 8192 || K < 16) return 1;
    int rc = ensure_fp8_xbuf(M, (size_t)M * (size_t)K);
    if (rc) return rc;
    *xq_out = g_xq;
    *xs_out = g_xs;
    return 0;
}
