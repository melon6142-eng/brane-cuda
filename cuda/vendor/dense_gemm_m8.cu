#include <cstdlib>
#include "mma16n8.cuh"
#include "nvfp4.cuh"
#include "qwen4_kernels.h"
#include <cuda_fp8.h>

/* Y[m, n] = dot(X[m], W[n]). One warp: 16 N-rows x 8 tokens.
   W is loaded with ld.global.cs into registers. Smem holds the X k-tile only.
*/

static __device__ __forceinline__ void fill_x(__nv_bfloat16* Xs, const float* X, int M, int K, int k0, int lane) {
#pragma unroll
    for (int i = lane; i < 16 * 8; i += 32) {
        int k = i >> 3;
        int m = i & 7;
        float v = (m < M) ? X[(size_t)m * K + k0 + k] : 0.f;
        Xs[k * 8 + m] = __float2bfloat16(v);
    }
}

static __device__ __forceinline__ void b_from_x(uint32_t& b0, uint32_t& b1, const __nv_bfloat16* Xs, int lane) {
    int row = (lane & 3) * 2;
    int col = lane >> 2;
    __nv_bfloat16 x0 = Xs[row * 8 + col];
    __nv_bfloat16 x1 = Xs[(row + 1) * 8 + col];
    __nv_bfloat16 x2 = Xs[(row + 8) * 8 + col];
    __nv_bfloat16 x3 = Xs[(row + 9) * 8 + col];
    b0 = (uint32_t)__bfloat16_as_ushort(x0) | ((uint32_t)__bfloat16_as_ushort(x1) << 16);
    b1 = (uint32_t)__bfloat16_as_ushort(x2) | ((uint32_t)__bfloat16_as_ushort(x3) << 16);
}

static __device__ __forceinline__ void store_d(const float d[4], float* Y, int M, int N, int n0, int lane) {
    int row = lane >> 2;
    int col0 = (lane & 3) * 2;
    int col1 = col0 + 1;
    if (col0 < M) Y[(size_t)col0 * N + n0 + row] = d[0];
    if (col1 < M) Y[(size_t)col1 * N + n0 + row] = d[1];
    if (col0 < M) Y[(size_t)col0 * N + n0 + row + 8] = d[2];
    if (col1 < M) Y[(size_t)col1 * N + n0 + row + 8] = d[3];
}

__global__ void __launch_bounds__(32, 12)
dense_bf16_m16(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int M, int N, int K) {
    const int n0 = (int)blockIdx.x * 16;
    const int lane = (int)threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 Xs[16 * 8];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K; k0 += 16) {
        fill_x(Xs, X, M, K, k0, lane);
        __syncwarp();
        int src = lane >> 2;
        int g = lane & 3;
        const __nv_bfloat16* rp = W + ((size_t)(n0 + src) * K + k0);
        const __nv_bfloat16* hp = W + ((size_t)(n0 + src + 8) * K + k0);
        uint4 lo0 = ldcs_v4(rp);
        uint4 lo1 = ldcs_v4(rp + 8);
        uint4 hi0 = ldcs_v4(hp);
        uint4 hi1 = ldcs_v4(hp + 8);
        uint32_t b0, b1;
        b_from_x(b0, b1, Xs, lane);
        mma16n8k16(d, word8(lo0, lo1, g), word8(hi0, hi1, g), word8(lo0, lo1, g + 4), word8(hi0, hi1, g + 4), b0, b1);
        __syncwarp();
    }
    if (n0 < N) store_d(d, Y, M, N, n0, lane);
}

static __device__ __forceinline__ uint32_t e4m3x2_scaled_bf16(unsigned short packed, float scale) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    float2 f = __half22float2(__half2(hr));
    unsigned lo = __bfloat16_as_ushort(__float2bfloat16(f.x * scale));
    unsigned hi = __bfloat16_as_ushort(__float2bfloat16(f.y * scale));
    return lo | (hi << 16);
}

static __device__ __forceinline__ uint32_t e4pair_u16(const uint8_t* p) {
    unsigned short packed = *reinterpret_cast<const unsigned short*>(p);
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    __nv_bfloat162 bf = __float22bfloat162_rn(__half22float2(__half2(hr)));
    return *reinterpret_cast<const uint32_t*>(&bf);
}

/* M<=8 fast path: X stays in smem for the whole K (no per-tile barriers when K<=4096). */
__global__ void __launch_bounds__(128, 4)
dense_fp8_m16(const float* __restrict__ X, const unsigned char* __restrict__ W, const float* __restrict__ scale, float* __restrict__ Y, int M, int N, int K) {
    constexpr int TILE = 512;
    constexpr int WARPS = 4;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    uint8_t* ws = reinterpret_cast<uint8_t*>(xs + 8 * K);
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = warp * 32 + lane;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    for (int i = tid; i < 8 * (K / 4); i += WARPS * 32) {
        int elem = i * 4;
        int n = elem / K;
        int k = elem - n * K;
        float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n < M) f = *reinterpret_cast<const float4*>(X + ((size_t)n * K + k));
        xs[elem] = __float2bfloat16(f.x);
        xs[elem + 1] = __float2bfloat16(f.y);
        xs[elem + 2] = __float2bfloat16(f.z);
        xs[elem + 3] = __float2bfloat16(f.w);
    }
    __syncthreads();
    if (row0 >= N) return;
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    uint8_t* mine = ws + warp * 16 * TILE;
    float slo = scale[row0 + group];
    float shi = scale[row0 + group + 8];
    for (int tile = 0; tile < K; tile += TILE) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            uint4 v = ldcs_v4(reinterpret_cast<const uint4*>(W + ((size_t)row0 + r) * K + tile) + lane);
            *reinterpret_cast<uint4*>(mine + r * TILE + lane * 16) = v;
        }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < TILE; kk += 16) {
            const uint8_t* ra = mine + group * TILE + kk;
            const uint8_t* rb = mine + (group + 8) * TILE + kk;
            const __nv_bfloat16* xb = xs + group * K + tile + kk;
            uint32_t a0 = e4pair_u16(ra + t * 2);
            uint32_t a1 = e4pair_u16(rb + t * 2);
            uint32_t a2 = e4pair_u16(ra + 8 + t * 2);
            uint32_t a3 = e4pair_u16(rb + 8 + t * 2);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
            mma16n8k16(d, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    int col0 = t * 2;
    int col1 = col0 + 1;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    if (col0 < M && r0 < N) Y[(size_t)col0 * N + r0] = d[0] * slo;
    if (col1 < M && r0 < N) Y[(size_t)col1 * N + r0] = d[1] * slo;
    if (col0 < M && r1 < N) Y[(size_t)col0 * N + r1] = d[2] * shi;
    if (col1 < M && r1 < N) Y[(size_t)col1 * N + r1] = d[3] * shi;
}

/* SMEM-tiled FP8 weight x BF16-act MMA for M=1..32 (CHUNKS = ceil(M/8)).
   SMEM is independent of K (24-64 KB) so multiple CTAs stay resident per SM. */
template <int CHUNKS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 3)
dense_fp8_m32(const float* __restrict__ X, const unsigned char* __restrict__ W, const float* __restrict__ scale, float* __restrict__ Y, int M, int N, int K) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    uint8_t* ws = reinterpret_cast<uint8_t*>(xs + CHUNKS * 8 * TILE);
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = warp * 32 + lane;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c)
        d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    for (int tile = 0; tile < K; tile += TILE) {
        for (int i = tid; i < CHUNKS * 8 * (TILE / 4); i += WARPS * 32) {
            int elem = i * 4;
            int n = elem >> 8;
            int k = elem & 255;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < M) f = *reinterpret_cast<const float4*>(X + ((size_t)n * K + tile + k));
            xs[elem] = __float2bfloat16(f.x);
            xs[elem + 1] = __float2bfloat16(f.y);
            xs[elem + 2] = __float2bfloat16(f.z);
            xs[elem + 3] = __float2bfloat16(f.w);
        }
        if (row0 < N) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + rr < N)
                    v = ldcs_v4(reinterpret_cast<const uint4*>(W + ((size_t)(row0 + rr) * K + tile)) + w_l16);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 16) = v;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const uint8_t* ra = mine + group * TILE + kk;
                const uint8_t* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = e4pair_u16(ra + t * 2);
                uint32_t a1 = e4pair_u16(rb + t * 2);
                uint32_t a2 = e4pair_u16(ra + 8 + t * 2);
                uint32_t a3 = e4pair_u16(rb + 8 + t * 2);
#pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const __nv_bfloat16* xb = xs + (c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
                    mma16n8k16(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    float slo = (r0 < N) ? scale[r0] : 0.f;
    float shi = (r1 < N) ? scale[r1] : 0.f;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M && r0 < N) Y[(size_t)col0 * N + r0] = d[c][0] * slo;
        if (col1 < M && r0 < N) Y[(size_t)col1 * N + r0] = d[c][1] * slo;
        if (col0 < M && r1 < N) Y[(size_t)col0 * N + r1] = d[c][2] * shi;
        if (col1 < M && r1 < N) Y[(size_t)col1 * N + r1] = d[c][3] * shi;
    }
}


__global__ void __launch_bounds__(256, 4)
fp8_gemv_cs_v4(const float* __restrict__ X, const unsigned char* __restrict__ W,
               const float* __restrict__ scale, float* __restrict__ Y, int N, int K) {
    extern __shared__ float xs[];
    int tid = (int)threadIdx.y * 32 + (int)threadIdx.x;
    for (int i = tid; i < K / 4; i += (int)blockDim.y * 32) {
        *reinterpret_cast<float4*>(xs + i * 4) = *reinterpret_cast<const float4*>(X + i * 4);
    }
    __syncthreads();
    int n = (int)blockIdx.x * (int)blockDim.y + (int)threadIdx.y;
    if (n >= N) return;
    int lane = (int)threadIdx.x;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 512) {
        uint4 v = ldcs_v4(wrow + (k0 >> 4) + lane);
        uint32_t words[4] = {v.x, v.y, v.z, v.w};
        const float* xp = xs + k0 + lane * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t w = words[j];
            unsigned short p0 = (unsigned short)(w & 0xffffu);
            unsigned short p1 = (unsigned short)(w >> 16);
            __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0), __NV_E4M3);
            __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1), __NV_E4M3);
            float2 f0 = __half22float2(__half2(h0));
            float2 f1 = __half22float2(__half2(h1));
            float4 xv = *reinterpret_cast<const float4*>(xp + j * 4);
            acc = fmaf(f0.x, xv.x, acc);
            acc = fmaf(f0.y, xv.y, acc);
            acc = fmaf(f1.x, xv.z, acc);
            acc = fmaf(f1.y, xv.w, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) Y[n] = acc * scale[n];
}

extern "C" int qwen4_dense_bf16(const float* x, const unsigned short* w, float* y, int M, int N, int K) {
    if (M < 1 || M > 8 || N <= 0 || (N % 16) != 0 || K <= 0 || (K % 16) != 0) return 1;
    dense_bf16_m16<<<N / 16, 32>>>(x, reinterpret_cast<const __nv_bfloat16*>(w), y, M, N, K);
    return (int)cudaGetLastError();
}

static __device__ __forceinline__ void mma16n8k32_e4m3(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static float* g_sk_part = nullptr;
static uint8_t* g_xq = nullptr;
static float* g_xs = nullptr;
static int g_w8a8 = -1;

extern "C" void qwen4_set_w8a8(int on) {
    g_w8a8 = on ? 1 : 0;
}

extern "C" int qwen4_get_w8a8() {
    if (g_w8a8 < 0) {
        const char* e = getenv("QWEN4_W8A8");
        g_w8a8 = (e && e[0] == '1') ? 1 : 0;
    }
    return g_w8a8 > 0 ? 1 : 0;
}

template <int CHUNKS, int WARPS, int SK>
__global__ void __launch_bounds__(WARPS * 32, 3)
dense_fp8_m32_sk(const float* __restrict__ X, const unsigned char* __restrict__ W,
                 float* __restrict__ part, int M, int N, int K) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    uint8_t* ws = reinterpret_cast<uint8_t*>(xs + CHUNKS * 8 * TILE);
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int tid = warp * 32 + lane;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    const int sk = (int)blockIdx.y;
    const int k_per = (K / SK) & ~255;
    const int k0 = sk * k_per;
    const int k1 = (sk == SK - 1) ? K : (k0 + k_per);
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    for (int tile = k0; tile < k1; tile += TILE) {
        for (int i = tid; i < CHUNKS * 8 * (TILE / 4); i += WARPS * 32) {
            int elem = i * 4;
            int n = elem >> 8;
            int k = elem & 255;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < M) f = *reinterpret_cast<const float4*>(X + ((size_t)n * K + tile + k));
            xs[elem] = __float2bfloat16(f.x);
            xs[elem + 1] = __float2bfloat16(f.y);
            xs[elem + 2] = __float2bfloat16(f.z);
            xs[elem + 3] = __float2bfloat16(f.w);
        }
        if (row0 < N) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + rr < N)
                    v = ldcs_v4(reinterpret_cast<const uint4*>(W + ((size_t)(row0 + rr) * K + tile)) + w_l16);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 16) = v;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const uint8_t* ra = mine + group * TILE + kk;
                const uint8_t* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = e4pair_u16(ra + t * 2);
                uint32_t a1 = e4pair_u16(rb + t * 2);
                uint32_t a2 = e4pair_u16(ra + 8 + t * 2);
                uint32_t a3 = e4pair_u16(rb + 8 + t * 2);
#pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const __nv_bfloat16* xb = xs + (c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
                    mma16n8k16(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    float* pbase = part + (size_t)sk * M * N;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            if (r0 < N) pbase[(size_t)col0 * N + r0] = d[c][0];
            if (r1 < N) pbase[(size_t)col0 * N + r1] = d[c][2];
        }
        if (col1 < M) {
            if (r0 < N) pbase[(size_t)col1 * N + r0] = d[c][1];
            if (r1 < N) pbase[(size_t)col1 * N + r1] = d[c][3];
        }
    }
}

template <int SK>
__global__ void sk_reduce_fp8_k(const float* __restrict__ part, const float* __restrict__ scale,
                                float* __restrict__ Y, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx >= tot) return;
    int row = (int)(idx % (size_t)N);
    float s = 0.f;
#pragma unroll
    for (int sk = 0; sk < SK; ++sk) s += part[(size_t)sk * tot + idx];
    Y[idx] = s * scale[row];
}

template <int SK>
__global__ void sk_reduce_bf16_k(const float* __restrict__ part, float* __restrict__ Y, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx >= tot) return;
    float s = 0.f;
#pragma unroll
    for (int sk = 0; sk < SK; ++sk) s += part[(size_t)sk * tot + idx];
    Y[idx] = s;
}

template <int SK>
__global__ void sk_reduce_w8a8_k(const float* __restrict__ part, const float* __restrict__ xs,
                                 const float* __restrict__ ws, float* __restrict__ Y, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx >= tot) return;
    int m = (int)(idx / (size_t)N);
    int n = (int)(idx - (size_t)m * (size_t)N);
    float s = 0.f;
#pragma unroll
    for (int sk = 0; sk < SK; ++sk) s += part[(size_t)sk * tot + idx];
    Y[idx] = s * xs[m] * ws[n];
}

__global__ void quant_x_e4m3_k(const float* __restrict__ X, uint8_t* __restrict__ Xq,
                               float* __restrict__ xs, int M, int K) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = X + (size_t)m * K;
    uint8_t* out = Xq + (size_t)m * K;
    float mx = 0.f;
    if ((K & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int k4 = K >> 2;
        for (int i = tid; i < k4; i += (int)blockDim.x) {
            float4 v = row4[i];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = tid; i < K; i += (int)blockDim.x) mx = fmaxf(mx, fabsf(row[i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    __shared__ float s_inv;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        int nw = ((int)blockDim.x + 31) >> 5;
        float rmax = 0.f;
        for (int w = 0; w < nw; ++w) rmax = fmaxf(rmax, sm[w]);
        float sc = rmax > 0.f ? rmax * (1.f / 448.f) : 1.f;
        xs[m] = sc;
        s_inv = 1.f / sc;
    }
    __syncthreads();
    float inv = s_inv;
    if ((K & 3) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        uint32_t* out4 = reinterpret_cast<uint32_t*>(out);
        int k4 = K >> 2;
        for (int i = tid; i < k4; i += (int)blockDim.x) {
            float4 v = row4[i];
            uint8_t b0 = (uint8_t)__nv_cvt_float_to_fp8(v.x * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b1 = (uint8_t)__nv_cvt_float_to_fp8(v.y * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b2 = (uint8_t)__nv_cvt_float_to_fp8(v.z * inv, __NV_SATFINITE, __NV_E4M3);
            uint8_t b3 = (uint8_t)__nv_cvt_float_to_fp8(v.w * inv, __NV_SATFINITE, __NV_E4M3);
            out4[i] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    } else {
        for (int i = tid; i < K; i += (int)blockDim.x) {
            out[i] = (uint8_t)__nv_cvt_float_to_fp8(row[i] * inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

template <int CHUNKS, int WARPS, int SK>
__global__ void __launch_bounds__(WARPS * 32, 3)
w8a8_fp8_m32_k(const uint8_t* __restrict__ Xq, const float* __restrict__ xs,
               const unsigned char* __restrict__ W, const float* __restrict__ ws,
               float* __restrict__ Y_or_part, int M, int N, int K) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem[];
    uint8_t* xsm = reinterpret_cast<uint8_t*>(smem);
    uint8_t* wsm = xsm + CHUNKS * 8 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    const int sk = (SK > 1) ? (int)blockIdx.y : 0;
    const int k_per = (K / SK) & ~255;
    const int k0 = sk * k_per;
    const int k1 = (sk == SK - 1) ? K : (k0 + k_per);
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = wsm + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    for (int tile = k0; tile < k1; tile += TILE) {
        int x_vecs = (CHUNKS * 8 * TILE) >> 4;
        for (int i = tid; i < x_vecs; i += WARPS * 32) {
            int off = i << 4;
            int m_idx = off >> 8;
            int k_off = off & 255;
            uint4 xv = (m_idx < M) ? *reinterpret_cast<const uint4*>(Xq + (size_t)m_idx * K + tile + k_off) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(xsm + off) = xv;
        }
        if (row0 < N) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                uint4 wv = (row0 + rr < N)
                    ? ldcs_v4(reinterpret_cast<const uint4*>(W + (size_t)(row0 + rr) * K + tile) + w_l16)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 16) = wv;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 32) {
                const uint8_t* ra = mine + group * TILE + kk;
                const uint8_t* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 4);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 4);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16 + t * 4);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 16 + t * 4);
#pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const uint8_t* xb = xsm + (c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                    mma16n8k32_e4m3(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    if constexpr (SK == 1) {
        float slo = (r0 < N) ? ws[r0] : 0.f;
        float shi = (r1 < N) ? ws[r1] : 0.f;
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                float sx = xs[col0];
                if (r0 < N) Y_or_part[(size_t)col0 * N + r0] = d[c][0] * slo * sx;
                if (r1 < N) Y_or_part[(size_t)col0 * N + r1] = d[c][2] * shi * sx;
            }
            if (col1 < M) {
                float sx = xs[col1];
                if (r0 < N) Y_or_part[(size_t)col1 * N + r0] = d[c][1] * slo * sx;
                if (r1 < N) Y_or_part[(size_t)col1 * N + r1] = d[c][3] * shi * sx;
            }
        }
    } else {
        float* pbase = Y_or_part + (size_t)sk * M * N;
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                if (r0 < N) pbase[(size_t)col0 * N + r0] = d[c][0];
                if (r1 < N) pbase[(size_t)col0 * N + r1] = d[c][2];
            }
            if (col1 < M) {
                if (r0 < N) pbase[(size_t)col1 * N + r0] = d[c][1];
                if (r1 < N) pbase[(size_t)col1 * N + r1] = d[c][3];
            }
        }
    }
}

template <int CHUNKS, int WARPS, int SK>
__global__ void __launch_bounds__(WARPS * 32, 3)
dense_bf16_m32_k(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                 float* __restrict__ Y_or_part, int M, int N, int K) {
    constexpr int TILE = 128;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* ws = xs + CHUNKS * 8 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    const int sk = (SK > 1) ? (int)blockIdx.y : 0;
    const int k_per = (K / SK) & ~127;
    const int k0 = sk * k_per;
    const int k1 = (sk == SK - 1) ? K : (k0 + k_per);
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    __nv_bfloat16* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    for (int tile = k0; tile < k1; tile += TILE) {
        for (int i = tid; i < CHUNKS * 8 * (TILE / 4); i += WARPS * 32) {
            int elem = i * 4;
            int n = elem >> 7;
            int k = elem & 127;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < M) f = *reinterpret_cast<const float4*>(X + ((size_t)n * K + tile + k));
            xs[elem] = __float2bfloat16(f.x);
            xs[elem + 1] = __float2bfloat16(f.y);
            xs[elem + 2] = __float2bfloat16(f.z);
            xs[elem + 3] = __float2bfloat16(f.w);
        }
        if (row0 < N) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + rr < N)
                    v = ldcs_v4(reinterpret_cast<const uint4*>(W + ((size_t)(row0 + rr) * K + tile)) + w_l16);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 8) = v;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const __nv_bfloat16* ra = mine + group * TILE + kk;
                const __nv_bfloat16* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 8 + t * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 8 + t * 2);
#pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const __nv_bfloat16* xb = xs + (c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
                    mma16n8k16(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    float* dst = (SK > 1) ? (Y_or_part + (size_t)sk * M * N) : Y_or_part;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            if (r0 < N) dst[(size_t)col0 * N + r0] = d[c][0];
            if (r1 < N) dst[(size_t)col0 * N + r1] = d[c][2];
        }
        if (col1 < M) {
            if (r0 < N) dst[(size_t)col1 * N + r0] = d[c][1];
            if (r1 < N) dst[(size_t)col1 * N + r1] = d[c][3];
        }
    }
}

template <int WARPS, int SK>
__global__ void __launch_bounds__(WARPS * 64, 2)
w8a8_fp8_m64_k(const uint8_t* __restrict__ Xq, const float* __restrict__ xs,
               const unsigned char* __restrict__ W, const float* __restrict__ ws,
               float* __restrict__ Y_or_part, int M, int N, int K) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem[];
    uint8_t* xsm = reinterpret_cast<uint8_t*>(smem);
    uint8_t* wsm = xsm + 64 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int m_half = (int)threadIdx.z;
    const int tid = (m_half * WARPS + warp) * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    const int sk = (SK > 1) ? (int)blockIdx.y : 0;
    const int k_per = (K / SK) & ~255;
    const int k0 = sk * k_per;
    const int k1 = (sk == SK - 1) ? K : (k0 + k_per);
    float d[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = wsm + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    const int m_base = m_half * 32;
    for (int tile = k0; tile < k1; tile += TILE) {
        constexpr int x_vecs = (64 * TILE) >> 4;
        for (int i = tid; i < x_vecs; i += WARPS * 64) {
            int off = i << 4;
            int m_idx = off >> 8;
            int k_off = off & 255;
            uint4 xv = (m_idx < M) ? *reinterpret_cast<const uint4*>(Xq + (size_t)m_idx * K + tile + k_off) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(xsm + off) = xv;
        }
        if (row0 < N) {
#pragma unroll
            for (int r = m_half * 8; r < m_half * 8 + 8; r += 2) {
                int rr = r + w_sub;
                uint4 wv = (row0 + rr < N)
                    ? ldcs_v4(reinterpret_cast<const uint4*>(W + (size_t)(row0 + rr) * K + tile) + w_l16)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 16) = wv;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 32) {
                const uint8_t* ra = mine + group * TILE + kk;
                const uint8_t* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 4);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 4);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16 + t * 4);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 16 + t * 4);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* xb = xsm + (m_base + c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                    mma16n8k32_e4m3(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    if constexpr (SK == 1) {
        float slo = (r0 < N) ? ws[r0] : 0.f;
        float shi = (r1 < N) ? ws[r1] : 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col0 = m_base + c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                float sx = xs[col0];
                if (r0 < N) Y_or_part[(size_t)col0 * N + r0] = d[c][0] * slo * sx;
                if (r1 < N) Y_or_part[(size_t)col0 * N + r1] = d[c][2] * shi * sx;
            }
            if (col1 < M) {
                float sx = xs[col1];
                if (r0 < N) Y_or_part[(size_t)col1 * N + r0] = d[c][1] * slo * sx;
                if (r1 < N) Y_or_part[(size_t)col1 * N + r1] = d[c][3] * shi * sx;
            }
        }
    } else {
        float* pbase = Y_or_part + (size_t)sk * M * N;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col0 = m_base + c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                if (r0 < N) pbase[(size_t)col0 * N + r0] = d[c][0];
                if (r1 < N) pbase[(size_t)col0 * N + r1] = d[c][2];
            }
            if (col1 < M) {
                if (r0 < N) pbase[(size_t)col1 * N + r0] = d[c][1];
                if (r1 < N) pbase[(size_t)col1 * N + r1] = d[c][3];
            }
        }
    }
}

template <int WARPS, int SK>
__global__ void __launch_bounds__(WARPS * 64, 2)
dense_bf16_m64_k(const float* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                 float* __restrict__ Y_or_part, int M, int N, int K) {
    constexpr int TILE = 128;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* ws = xs + 64 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int m_half = (int)threadIdx.z;
    const int tid = (m_half * WARPS + warp) * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * WARPS + warp) * 16;
    const int sk = (SK > 1) ? (int)blockIdx.y : 0;
    const int k_per = (K / SK) & ~127;
    const int k0 = sk * k_per;
    const int k1 = (sk == SK - 1) ? K : (k0 + k_per);
    float d[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    __nv_bfloat16* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    const int m_base = m_half * 32;
    for (int tile = k0; tile < k1; tile += TILE) {
        for (int i = tid; i < 64 * (TILE / 4); i += WARPS * 64) {
            int elem = i * 4;
            int n = elem >> 7;
            int k = elem & 127;
            float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
            if (n < M) f = *reinterpret_cast<const float4*>(X + ((size_t)n * K + tile + k));
            xs[elem] = __float2bfloat16(f.x);
            xs[elem + 1] = __float2bfloat16(f.y);
            xs[elem + 2] = __float2bfloat16(f.z);
            xs[elem + 3] = __float2bfloat16(f.w);
        }
        if (row0 < N) {
#pragma unroll
            for (int r = m_half * 8; r < m_half * 8 + 8; r += 2) {
                int rr = r + w_sub;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + rr < N)
                    v = ldcs_v4(reinterpret_cast<const uint4*>(W + ((size_t)(row0 + rr) * K + tile)) + w_l16);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 8) = v;
            }
        }
        __syncthreads();
        if (row0 < N) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const __nv_bfloat16* ra = mine + group * TILE + kk;
                const __nv_bfloat16* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 2);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 2);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 8 + t * 2);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 8 + t * 2);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const __nv_bfloat16* xb = xs + (m_base + c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
                    mma16n8k16(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= N) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
    float* outp = (SK == 1) ? Y_or_part : (Y_or_part + (size_t)sk * M * N);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col0 = m_base + c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            if (r0 < N) outp[(size_t)col0 * N + r0] = d[c][0];
            if (r1 < N) outp[(size_t)col0 * N + r1] = d[c][2];
        }
        if (col1 < M) {
            if (r0 < N) outp[(size_t)col1 * N + r0] = d[c][1];
            if (r1 < N) outp[(size_t)col1 * N + r1] = d[c][3];
        }
    }
}

static int init_dense_fp8_smem() {
    static int ready = 0;
    if (ready) return 0;
    if (g_w8a8 < 0) {
        const char* e = getenv("QWEN4_W8A8");
        g_w8a8 = (e && e[0] == '1') ? 1 : 0;
    }
    if (!g_sk_part) {
        if (cudaMalloc(&g_sk_part, (size_t)8 * 64 * 4096 * sizeof(float)) != cudaSuccess) return 2;
    }
    if (!g_xq) {
        if (cudaMalloc(&g_xq, (size_t)64 * 8192) != cudaSuccess) return 2;
    }
    if (!g_xs) {
        if (cudaMalloc(&g_xs, (size_t)64 * sizeof(float)) != cudaSuccess) return 2;
    }
    constexpr int TILE = 512;
    cudaFuncSetAttribute(dense_fp8_m16, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 4096 * 2 + 4 * 16 * TILE);
    constexpr int TILE32 = 256;
    cudaFuncSetAttribute(dense_fp8_m32<1, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1 * 8 * TILE32 * 2 + 2 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 8 * TILE32 * 2 + 2 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 8 * TILE32 * 2 + 2 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 8 * TILE32 * 2 + 2 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 1 * 8 * TILE32 * 2 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 8 * TILE32 * 2 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<3, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 8 * TILE32 * 2 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(dense_fp8_m32<4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * 8 * TILE32 * 2 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(w8a8_fp8_m64_k<4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * TILE32 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(w8a8_fp8_m64_k<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * TILE32 + 4 * 16 * TILE32);
    cudaFuncSetAttribute(dense_bf16_m64_k<1, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 128 + 1 * 16 * 128) * (int)sizeof(__nv_bfloat16));
    cudaFuncSetAttribute(dense_bf16_m64_k<2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 128 + 2 * 16 * 128) * (int)sizeof(__nv_bfloat16));
    cudaFuncSetAttribute(dense_bf16_m64_k<4, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (64 * 128 + 4 * 16 * 128) * (int)sizeof(__nv_bfloat16));
    if (cudaGetLastError() != cudaSuccess) return 1;
    ready = 1;
    return 0;
}

extern "C" int qwen4_dense_bf16_m32(const float* x, const unsigned short* w, float* y, int M, int N, int K) {
    if (M < 1 || M > 64 || N <= 0 || (N % 16) != 0 || K <= 0 || (K % 256) != 0) return 1;
    if (init_dense_fp8_smem() != 0) return 1;
    constexpr int TILE = 128;
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w);
    if (M > 32) {
        if (N <= 256 && K >= 2048) {
            constexpr int WARPS = 1;
            constexpr int SK = 8;
            int sh = (64 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
            int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
            dense_bf16_m64_k<WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS, 2), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K);
            sk_reduce_bf16_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, y, M, N);
            return (int)cudaGetLastError();
        }
        if (N <= 4096 && K >= 2048) {
            constexpr int WARPS = 2;
            constexpr int SK = 4;
            int sh = (64 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
            int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
            dense_bf16_m64_k<WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS, 2), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K);
            sk_reduce_bf16_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, y, M, N);
            return (int)cudaGetLastError();
        }
        constexpr int WARPS = 4;
        int sh = (64 * TILE + WARPS * 16 * TILE) * (int)sizeof(__nv_bfloat16);
        int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
        dense_bf16_m64_k<WARPS, 1><<<blocks, dim3(32, WARPS, 2), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K);
        return (int)cudaGetLastError();
    }
    int chunks = (M + 7) / 8;
    if (N <= 256 && K >= 2048) {
        constexpr int WARPS = 1;
        constexpr int SK = 8;
        int sh = chunks * 8 * TILE * (int)sizeof(__nv_bfloat16) + WARPS * 16 * TILE * (int)sizeof(__nv_bfloat16);
        int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
        switch (chunks) {
            case 1: dense_bf16_m32_k<1, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            case 2: dense_bf16_m32_k<2, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            case 3: dense_bf16_m32_k<3, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            default: dense_bf16_m32_k<4, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
        }
        sk_reduce_bf16_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, y, M, N);
        return (int)cudaGetLastError();
    }
    if (N <= 4096 && K >= 2048) {
        constexpr int WARPS = 2;
        constexpr int SK = 4;
        int sh = chunks * 8 * TILE * (int)sizeof(__nv_bfloat16) + WARPS * 16 * TILE * (int)sizeof(__nv_bfloat16);
        int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
        switch (chunks) {
            case 1: dense_bf16_m32_k<1, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            case 2: dense_bf16_m32_k<2, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            case 3: dense_bf16_m32_k<3, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
            default: dense_bf16_m32_k<4, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, wb, g_sk_part, M, N, K); break;
        }
        sk_reduce_bf16_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, y, M, N);
        return (int)cudaGetLastError();
    }
    int warps = (N <= 4096) ? 2 : 4;
    int sh = chunks * 8 * TILE * (int)sizeof(__nv_bfloat16) + warps * 16 * TILE * (int)sizeof(__nv_bfloat16);
    int blocks = (N + 16 * warps - 1) / (16 * warps);
    if (warps == 2) {
        switch (chunks) {
            case 1: dense_bf16_m32_k<1, 2, 1><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            case 2: dense_bf16_m32_k<2, 2, 1><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            case 3: dense_bf16_m32_k<3, 2, 1><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            default: dense_bf16_m32_k<4, 2, 1><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
        }
    } else {
        switch (chunks) {
            case 1: dense_bf16_m32_k<1, 4, 1><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            case 2: dense_bf16_m32_k<2, 4, 1><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            case 3: dense_bf16_m32_k<3, 4, 1><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
            default: dense_bf16_m32_k<4, 4, 1><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, wb, y, M, N, K); break;
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int qwen4_dense_fp8(const float* x, const unsigned char* w, const float* scale, float* y, int M, int N, int K) {
    if (M < 1 || M > 64 || N <= 0 || (N % 16) != 0 || K <= 0 || (K % 256) != 0) return 1;
    static int use_v4 = -1;
    if (use_v4 < 0) {
        const char* e = getenv("QWEN4_M1_FP32_GEMV");
        use_v4 = (e && e[0] == '1') ? 1 : 0;
    }
    if (M == 1 && use_v4) {
        int sh_v4 = K * (int)sizeof(float);
        static int ready_v4_sh = 0;
        if (sh_v4 > ready_v4_sh) {
            cudaError_t attr = cudaFuncSetAttribute(fp8_gemv_cs_v4, cudaFuncAttributeMaxDynamicSharedMemorySize, sh_v4);
            if (attr != cudaSuccess) return (int)attr;
            ready_v4_sh = sh_v4;
        }
        fp8_gemv_cs_v4<<<(N + 7) / 8, dim3(32, 8), sh_v4, cudaStreamPerThread>>>(x, w, scale, y, N, K);
        return (int)cudaGetLastError();
    }
    if (init_dense_fp8_smem() != 0) return 1;
    constexpr int TILE32 = 256;
    int chunks = (M + 7) / 8;

    if (g_w8a8 && N < 100000 && K <= 8192 && (K % 256) == 0) {
        quant_x_e4m3_k<<<M, 256, 0, cudaStreamPerThread>>>(x, g_xq, g_xs, M, K);
        if (M > 32) {
            constexpr int WARPS = 4;
            int sh = 64 * TILE32 + WARPS * 16 * TILE32;
            int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
            if (N <= 4096 && K >= 2048) {
                constexpr int SK = 4;
                w8a8_fp8_m64_k<WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS, 2), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, g_sk_part, M, N, K);
                sk_reduce_w8a8_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, g_xs, scale, y, M, N);
            } else {
                w8a8_fp8_m64_k<WARPS, 1><<<blocks, dim3(32, WARPS, 2), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, y, M, N, K);
            }
            return (int)cudaGetLastError();
        }
        if (N <= 4096 && K >= 2048) {
            constexpr int WARPS = 4;
            constexpr int SK = 4;
            int sh = chunks * 8 * TILE32 + WARPS * 16 * TILE32;
            int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
            switch (chunks) {
                case 1: w8a8_fp8_m32_k<1, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, g_sk_part, M, N, K); break;
                case 2: w8a8_fp8_m32_k<2, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, g_sk_part, M, N, K); break;
                case 3: w8a8_fp8_m32_k<3, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, g_sk_part, M, N, K); break;
                default: w8a8_fp8_m32_k<4, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, g_sk_part, M, N, K); break;
            }
            sk_reduce_w8a8_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, g_xs, scale, y, M, N);
        } else {
            constexpr int WARPS = 4;
            int sh = chunks * 8 * TILE32 + WARPS * 16 * TILE32;
            int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
            switch (chunks) {
                case 1: w8a8_fp8_m32_k<1, WARPS, 1><<<blocks, dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, y, M, N, K); break;
                case 2: w8a8_fp8_m32_k<2, WARPS, 1><<<blocks, dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, y, M, N, K); break;
                case 3: w8a8_fp8_m32_k<3, WARPS, 1><<<blocks, dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, y, M, N, K); break;
                default: w8a8_fp8_m32_k<4, WARPS, 1><<<blocks, dim3(32, WARPS), sh, cudaStreamPerThread>>>(g_xq, g_xs, w, scale, y, M, N, K); break;
            }
        }
        return (int)cudaGetLastError();
    }
    if (M > 32) return 1;

    if (N <= 4096 && K >= 2048 && (K % 1024) == 0) {
        constexpr int WARPS = 2;
        constexpr int SK = 4;
        int sh = chunks * 8 * TILE32 * (int)sizeof(__nv_bfloat16) + WARPS * 16 * TILE32;
        int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
        switch (chunks) {
            case 1: dense_fp8_m32_sk<1, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, w, g_sk_part, M, N, K); break;
            case 2: dense_fp8_m32_sk<2, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, w, g_sk_part, M, N, K); break;
            case 3: dense_fp8_m32_sk<3, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, w, g_sk_part, M, N, K); break;
            default: dense_fp8_m32_sk<4, WARPS, SK><<<dim3(blocks, SK), dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, w, g_sk_part, M, N, K); break;
        }
        sk_reduce_fp8_k<SK><<<(M * N + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_sk_part, scale, y, M, N);
        return (int)cudaGetLastError();
    }

    if (M <= 8 && K <= 4096 && (K % 512) == 0) {
        constexpr int TILE16 = 512;
        constexpr int WARPS = 4;
        int sh = 8 * K * (int)sizeof(__nv_bfloat16) + WARPS * 16 * TILE16;
        int blocks = (N + 16 * WARPS - 1) / (16 * WARPS);
        dense_fp8_m16<<<blocks, dim3(32, WARPS), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K);
        return (int)cudaGetLastError();
    }
    int warps = (N <= 4096) ? 2 : 4;
    int sh = chunks * 8 * TILE32 * (int)sizeof(__nv_bfloat16) + warps * 16 * TILE32;
    int blocks = (N + 16 * warps - 1) / (16 * warps);
    if (warps == 2) {
        switch (chunks) {
            case 1: dense_fp8_m32<1, 2><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            case 2: dense_fp8_m32<2, 2><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            case 3: dense_fp8_m32<3, 2><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            default: dense_fp8_m32<4, 2><<<blocks, dim3(32, 2), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
        }
    } else {
        switch (chunks) {
            case 1: dense_fp8_m32<1, 4><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            case 2: dense_fp8_m32<2, 4><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            case 3: dense_fp8_m32<3, 4><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
            default: dense_fp8_m32<4, 4><<<blocks, dim3(32, 4), sh, cudaStreamPerThread>>>(x, w, scale, y, M, N, K); break;
        }
    }
    return (int)cudaGetLastError();
}
