#include "mma16n8.cuh"
#include "qwen4_kernels.h"
#include <cuda_fp8.h>

/* M=1..8 HyperConnection.
   combine+norm stays scalar. down is one launch: 4 warps split K inside the
   block and reduce in smem, so W is read once and nothing is spilled to DRAM.
   up is one m16n8k16 sweep over K=256.
*/

static __device__ __forceinline__ float sigmoidf_hc(float x) {
    return 1.f / (1.f + expf(-x));
}

__global__ void hc_combine_norm_kernel(Qwen4HcParams p) {
    const int m = (int)blockIdx.x >> 2;
    const int s = (int)blockIdx.x & 3;
    const int tid = (int)threadIdx.x;
    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + s] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const float* src = p.h_prev + ((size_t)m * 8192 + (size_t)s * 2048);
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)s * 2048;
    float* hout = p.h_out + ((size_t)m * 8192 + (size_t)s * 2048);
    float* xn = p.xn + ((size_t)m * 8192 + (size_t)s * 2048);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        float h = src[idx];
        if (p.has_prev) h += blk[idx] * scale;
        hout[idx] = h;
        ss += h * h;
    }
    __shared__ float red[128];
    red[tid] = ss;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] * (1.f / 2048.f) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int idx = tid + i * 128;
        float yv = hout[idx] * inv;
        xn[idx] = yv * (1.f + nw[idx]);
    }
}

static __device__ void mma_xt(
    float d[4],
    const float* X, int stride, int M, int k0,
    const __nv_bfloat16* W, int nrows, int n0, int lane, __nv_bfloat16* Xs) {
    for (int i = lane; i < 16 * 8; i += 32) {
        int k = i >> 3;
        int m = i & 7;
        float v = (m < M) ? X[(size_t)m * stride + k0 + k] : 0.f;
        Xs[k * 8 + m] = __float2bfloat16(v);
    }
    __syncwarp();
    int src = lane >> 2;
    int g = lane & 3;
    uint4 lo0 = make_uint4(0, 0, 0, 0), lo1 = lo0, hi0 = lo0, hi1 = lo0;
    if (n0 + src < nrows) {
        const __nv_bfloat16* rp = W + ((size_t)(n0 + src) * stride + k0);
        lo0 = ldcs_v4(rp);
        lo1 = ldcs_v4(rp + 8);
    }
    if (n0 + src + 8 < nrows) {
        const __nv_bfloat16* hp = W + ((size_t)(n0 + src + 8) * stride + k0);
        hi0 = ldcs_v4(hp);
        hi1 = ldcs_v4(hp + 8);
    }
    int brow = (lane & 3) * 2;
    int bcol = lane >> 2;
    uint32_t b0 = (uint32_t)__bfloat16_as_ushort(Xs[brow * 8 + bcol]) |
                  ((uint32_t)__bfloat16_as_ushort(Xs[(brow + 1) * 8 + bcol]) << 16);
    uint32_t b1 = (uint32_t)__bfloat16_as_ushort(Xs[(brow + 8) * 8 + bcol]) |
                  ((uint32_t)__bfloat16_as_ushort(Xs[(brow + 9) * 8 + bcol]) << 16);
    mma16n8k16(d, word8(lo0, lo1, g), word8(hi0, hi1, g), word8(lo0, lo1, g + 4), word8(hi0, hi1, g + 4), b0, b1);
    __syncwarp();
}

static __device__ void store_rows(const float d[4], float* out, int M, int n0, int nrows, int stride, int lane) {
    int row0 = n0 + (lane >> 2);
    int row1 = row0 + 8;
    int col = (lane & 3) * 2;
    if (col < M && row0 < nrows) out[(size_t)col * stride + row0] = d[0];
    if (col + 1 < M && row0 < nrows) out[(size_t)(col + 1) * stride + row0] = d[1];
    if (col < M && row1 < nrows) out[(size_t)col * stride + row1] = d[2];
    if (col + 1 < M && row1 < nrows) out[(size_t)(col + 1) * stride + row1] = d[3];
}

__global__ void __launch_bounds__(128, 8)
hc_down_stream(Qwen4HcParams p) {
    const int row = (int)blockIdx.x;
    const int rows = p.use_combine ? 260 : 256;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int M = p.M;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(p.w_down) + (size_t)row * 8192;
    for (int step = tid; step < 8192 / 8; step += 128) {
        int k = step * 8;
        uint4 raw = ldcs_v4(wrow + k);
        unsigned word[4] = {raw.x, raw.y, raw.z, raw.w};
        float wv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short bits = (j & 1) ? (unsigned short)(word[j >> 1] >> 16) : (unsigned short)word[j >> 1];
            wv[j] = __bfloat162float(__ushort_as_bfloat16(bits));
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) continue;
            float4 a = *reinterpret_cast<const float4*>(p.xn + ((size_t)m * 8192 + k));
            float4 b = *reinterpret_cast<const float4*>(p.xn + ((size_t)m * 8192 + k + 4));
            acc[m] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w;
            acc[m] += wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        acc[m] = v;
    }
    __shared__ float sm[4][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) sm[warp][m] = acc[m];
    }
    __syncthreads();
    if (tid != 0 || row >= rows) return;
    for (int m = 0; m < M; ++m) {
        float s = sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m];
        if (row < 256) {
            float x = s * 0.25f;
            p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
        } else if (p.inj) {
            p.inj[(size_t)m * 4 + (row - 256)] = s;
        }
    }
}

__global__ void __launch_bounds__(32, 8)
hc_up_mma(Qwen4HcParams p, float* gate) {
    const int n0 = (int)blockIdx.x * 16;
    const int lane = (int)threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 Xs[16 * 8];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < 256; k0 += 16)
        mma_xt(d, p.lowrank, 256, p.M, k0, reinterpret_cast<const __nv_bfloat16*>(p.w_up), 8192, n0, lane, Xs);
    store_rows(d, gate, p.M, n0, 8192, 8192, lane);
}

__global__ void hc_up_mix(Qwen4HcParams p, const float* gate) {
    int d = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (d >= 2048) return;
    for (int m = 0; m < p.M; ++m) {
        float mix = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int row = s * 2048 + d;
            float g = gate[(size_t)m * 8192 + row];
            float xn = p.xn[(size_t)m * 8192 + row];
            mix += sigmoidf_hc(g) * xn;
        }
        p.y[(size_t)m * 2048 + d] = 0.25f * mix;
    }
}


static __device__ __forceinline__ uint32_t e4pair_packed_hc(unsigned short packed) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
    __nv_bfloat162 bf = __float22bfloat162_rn(__half22float2(__half2(hr)));
    return *reinterpret_cast<const uint32_t*>(&bf);
}

__global__ void __launch_bounds__(128, 8)
hc_down_fp8_m8(Qwen4HcParams p) {
    const int row = (int)blockIdx.x;
    const int rows = p.use_combine ? 260 : 256;
    if (row >= rows) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int M = p.M;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned char* wrow = p.w_down_fp8 + (size_t)row * 8192;
    for (int step = tid; step < 8192 / 16; step += 128) {
        int k = step * 16;
        uint4 raw = ldcs_v4(wrow + k);
        unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
        float wv[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short packed = (j & 1)
                ? (unsigned short)(words[j >> 1] >> 16)
                : (unsigned short)(words[j >> 1] & 0xffffu);
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3);
            float2 f = __half22float2(__half2(hr));
            wv[j * 2] = f.x;
            wv[j * 2 + 1] = f.y;
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= M) continue;
            const float* xp = p.xn + ((size_t)m * 8192 + k);
            float4 a = *reinterpret_cast<const float4*>(xp);
            float4 b = *reinterpret_cast<const float4*>(xp + 4);
            float4 c = *reinterpret_cast<const float4*>(xp + 8);
            float4 d = *reinterpret_cast<const float4*>(xp + 12);
            acc[m] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w
                    + wv[4] * b.x + wv[5] * b.y + wv[6] * b.z + wv[7] * b.w
                    + wv[8] * c.x + wv[9] * c.y + wv[10] * c.z + wv[11] * c.w
                    + wv[12] * d.x + wv[13] * d.y + wv[14] * d.z + wv[15] * d.w;
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        acc[m] = v;
    }
    __shared__ float sm[4][8];
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) sm[warp][m] = acc[m];
    }
    __syncthreads();
    if (tid != 0) return;
    float scale = p.s_down_fp8[row];
    for (int m = 0; m < M; ++m) {
        float s = (sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m]) * scale;
        if (row < 256) {
            float x = s * 0.25f;
            p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
        } else if (p.inj) {
            p.inj[(size_t)m * 4 + (row - 256)] = s;
        }
    }
}

static __device__ __forceinline__ void mma16n8k32_hc(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int CHUNKS>
__global__ void __launch_bounds__(64, 4)
hc_down_fp8_mma(Qwen4HcParams p, float* __restrict__ part) {
    constexpr int TILE = 256;
    extern __shared__ __align__(16) char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    uint8_t* ws = reinterpret_cast<uint8_t*>(xs + CHUNKS * 8 * TILE);
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * 2 + warp) * 16;
    const int sk = (int)blockIdx.y;
    const int k_start = sk * 1024;
    const int M = p.M;
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;

    uint8_t* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;

    for (int kt = 0; kt < 1024; kt += TILE) {
        int tile = k_start + kt;
        for (int i = tid; i < CHUNKS * 8 * (TILE / 4); i += 64) {
            int elem = i * 4;
            int n = elem >> 8;
            int k = elem & 255;
            float4 f = (n < M)
                ? *reinterpret_cast<const float4*>(p.xn + ((size_t)n * 8192 + tile + k))
                : make_float4(0.f, 0.f, 0.f, 0.f);
            xs[elem] = __float2bfloat16(f.x);
            xs[elem + 1] = __float2bfloat16(f.y);
            xs[elem + 2] = __float2bfloat16(f.z);
            xs[elem + 3] = __float2bfloat16(f.w);
        }
        if (row0 < 272) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + rr < 272)
                    v = ldcs_v4(reinterpret_cast<const uint4*>(p.w_down_fp8 + ((size_t)(row0 + rr) * 8192 + tile)) + w_l16);
                *reinterpret_cast<uint4*>(mine + rr * TILE + w_l16 * 16) = v;
            }
        }
        __syncthreads();
        if (row0 < 272) {
#pragma unroll
            for (int kk = 0; kk < TILE; kk += 16) {
                const uint8_t* ra = mine + group * TILE + kk;
                const uint8_t* rb = mine + (group + 8) * TILE + kk;
                uint32_t a0 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(ra + t * 2));
                uint32_t a1 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(rb + t * 2));
                uint32_t a2 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(ra + 8 + t * 2));
                uint32_t a3 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(rb + 8 + t * 2));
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
    if (row0 >= 272) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M && r0 < 272) part[((size_t)sk * M + col0) * 272 + r0] = d[c][0];
        if (col1 < M && r0 < 272) part[((size_t)sk * M + col1) * 272 + r0] = d[c][1];
        if (col0 < M && r1 < 272) part[((size_t)sk * M + col0) * 272 + r1] = d[c][2];
        if (col1 < M && r1 < 272) part[((size_t)sk * M + col1) * 272 + r1] = d[c][3];
    }
}

__global__ void hc_down_reduce_kernel(Qwen4HcParams p, const float* __restrict__ part, int rows) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int M = p.M;
    if (idx >= M * rows) return;
    int m = idx / rows;
    int row = idx - m * rows;
    float s = 0.f;
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) s += part[((size_t)sk * M + m) * 272 + row];
    s *= p.s_down_fp8[row];
    if (row < 256) {
        float x = s * 0.25f;
        p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
    } else if (p.inj) {
        p.inj[(size_t)m * 4 + (row - 256)] = s;
    }
}

template <int CHUNKS, int MIN_BLOCKS>
__global__ void __launch_bounds__(32, MIN_BLOCKS)
hc_up_mix_fp8_m32(Qwen4HcParams p) {
    __shared__ __align__(16) __nv_bfloat16 xs[CHUNKS * 8 * 256];
    __shared__ __align__(16) uint8_t ws[16 * 256];
    const int lane = (int)threadIdx.x;
    const int M = p.M;
    for (int i = lane; i < CHUNKS * 8 * (256 / 4); i += 32) {
        int elem = i * 4;
        int m = elem >> 8;
        int k = elem & 255;
        float4 f = (m < M)
            ? *reinterpret_cast<const float4*>(p.lowrank + ((size_t)m * 256 + k))
            : make_float4(0.f, 0.f, 0.f, 0.f);
        xs[elem] = __float2bfloat16(f.x);
        xs[elem + 1] = __float2bfloat16(f.y);
        xs[elem + 2] = __float2bfloat16(f.z);
        xs[elem + 3] = __float2bfloat16(f.w);
    }
    const int d0 = (int)blockIdx.x * 16;
    if (d0 >= 2048) return;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int r0 = d0 + group;
    const int r1 = r0 + 8;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    float mix[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) mix[c][0] = mix[c][1] = mix[c][2] = mix[c][3] = 0.f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int sbase = s * 2048;
#pragma unroll
        for (int r = 0; r < 16; r += 2) {
            int rr = r + w_sub;
            uint4 v = ldcs_v4(reinterpret_cast<const uint4*>(p.w_up_fp8 + (size_t)(sbase + d0 + rr) * 256) + w_l16);
            *reinterpret_cast<uint4*>(ws + rr * 256 + w_l16 * 16) = v;
        }
        __syncwarp();
        float slo = p.s_up_fp8[sbase + r0];
        float shi = p.s_up_fp8[sbase + r1];
        float g[CHUNKS][4];
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) g[c][0] = g[c][1] = g[c][2] = g[c][3] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint8_t* ra = ws + group * 256 + k0;
            const uint8_t* rb = ws + (group + 8) * 256 + k0;
            uint32_t a0 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(ra + t * 2));
            uint32_t a1 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(rb + t * 2));
            uint32_t a2 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(ra + 8 + t * 2));
            uint32_t a3 = e4pair_packed_hc(*reinterpret_cast<const unsigned short*>(rb + 8 + t * 2));
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const __nv_bfloat16* xb = xs + (c * 8 + group) * 256 + k0;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 8 + t * 2);
                mma16n8k16(g[c], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            g[c][0] *= slo; g[c][1] *= slo; g[c][2] *= shi; g[c][3] *= shi;
            if (col0 < M) {
                mix[c][0] += sigmoidf_hc(g[c][0]) * p.xn[(size_t)col0 * 8192 + sbase + r0];
                mix[c][2] += sigmoidf_hc(g[c][2]) * p.xn[(size_t)col0 * 8192 + sbase + r1];
            }
            if (col1 < M) {
                mix[c][1] += sigmoidf_hc(g[c][1]) * p.xn[(size_t)col1 * 8192 + sbase + r0];
                mix[c][3] += sigmoidf_hc(g[c][3]) * p.xn[(size_t)col1 * 8192 + sbase + r1];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            p.y[(size_t)col0 * 2048 + r0] = 0.25f * mix[c][0];
            p.y[(size_t)col0 * 2048 + r1] = 0.25f * mix[c][2];
        }
        if (col1 < M) {
            p.y[(size_t)col1 * 2048 + r0] = 0.25f * mix[c][1];
            p.y[(size_t)col1 * 2048 + r1] = 0.25f * mix[c][3];
        }
    }
}

__global__ void quant_hc_rows_k(const float* __restrict__ X, uint8_t* __restrict__ Xq,
                                float* __restrict__ xs, int M, int K) {
    int m = (int)blockIdx.x;
    if (m >= M) return;
    const float* row = X + (size_t)m * K;
    float mx = 0.f;
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) mx = fmaxf(mx, fabsf(row[i]));
    __shared__ float sm[256];
    sm[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + s]);
        __syncthreads();
    }
    float sc = sm[0] > 0.f ? sm[0] * (1.f / 448.f) : 1.f;
    if (threadIdx.x == 0) xs[m] = sc;
    float inv = 1.f / sc;
    uint8_t* out = Xq + (size_t)m * K;
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) {
        out[i] = (uint8_t)__nv_cvt_float_to_fp8(row[i] * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

template <int CHUNKS>
__global__ void __launch_bounds__(64, 3)
hc_down_fp8_w8a8_mma(Qwen4HcParams p, const uint8_t* __restrict__ xq, float* __restrict__ part) {
    constexpr int TILE = 512;
    extern __shared__ __align__(16) char smem[];
    uint8_t* xs = reinterpret_cast<uint8_t*>(smem);
    uint8_t* ws = xs + CHUNKS * 8 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * 2 + warp) * 16;
    const int sk = (int)blockIdx.y;
    const int tile = sk * 512;
    const int M = p.M;
    float d[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    {
        int x_vecs = (CHUNKS * 8 * TILE) >> 4;
        for (int i = tid; i < x_vecs; i += 64) {
            int off = i << 4;
            int n = off >> 9;
            int k = off & 511;
            uint4 xv = (n < M) ? *reinterpret_cast<const uint4*>(xq + (size_t)n * 8192 + tile + k) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(xs + off) = xv;
        }
        if (row0 < 272) {
#pragma unroll
            for (int r = 0; r < 16; r += 2) {
                int rr = r + w_sub;
                const uint4* wptr = reinterpret_cast<const uint4*>(p.w_down_fp8 + ((size_t)(row0 + rr) * 8192 + tile));
                uint4* dst = reinterpret_cast<uint4*>(mine + rr * TILE);
                bool valid = (row0 + rr < 272);
                dst[w_l16] = valid ? ldcs_v4(wptr + w_l16) : make_uint4(0, 0, 0, 0);
                dst[16 + w_l16] = valid ? ldcs_v4(wptr + 16 + w_l16) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        if (row0 < 272) {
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
                    const uint8_t* xb = xs + (c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                    mma16n8k32_hc(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }
    if (row0 >= 272) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M && r0 < 272) part[((size_t)sk * M + col0) * 272 + r0] = d[c][0];
        if (col1 < M && r0 < 272) part[((size_t)sk * M + col1) * 272 + r0] = d[c][1];
        if (col0 < M && r1 < 272) part[((size_t)sk * M + col0) * 272 + r1] = d[c][2];
        if (col1 < M && r1 < 272) part[((size_t)sk * M + col1) * 272 + r1] = d[c][3];
    }
}

__global__ void hc_down_reduce_w8a8_kernel(Qwen4HcParams p, const float* __restrict__ xs,
                                           const float* __restrict__ part, int rows) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int M = p.M;
    if (idx >= M * rows) return;
    int m = idx / rows;
    int row = idx - m * rows;
    float s = 0.f;
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) s += part[((size_t)sk * M + m) * 272 + row];
    s *= p.s_down_fp8[row] * xs[m];
    if (row < 256) {
        float x = s * 0.25f;
        p.lowrank[(size_t)m * 256 + row] = x * sigmoidf_hc(x);
    } else if (p.inj) {
        p.inj[(size_t)m * 4 + (row - 256)] = s;
    }
}

template <int CHUNKS, int MIN_BLOCKS>
__global__ void __launch_bounds__(32, MIN_BLOCKS)
hc_up_mix_fp8_w8a8(Qwen4HcParams p, const uint8_t* __restrict__ lq, const float* __restrict__ ls) {
    __shared__ __align__(16) uint8_t xs[CHUNKS * 8 * 256];
    __shared__ __align__(16) uint8_t ws[16 * 256];
    const int lane = (int)threadIdx.x;
    const int M = p.M;
    int x_vecs = (CHUNKS * 8 * 256) >> 4;
    for (int i = lane; i < x_vecs; i += 32) {
        int off = i << 4;
        int m = off >> 8;
        int k = off & 255;
        uint4 xv = (m < M) ? *reinterpret_cast<const uint4*>(lq + (size_t)m * 256 + k) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(xs + off) = xv;
    }
    const int d0 = (int)blockIdx.x * 16;
    if (d0 >= 2048) return;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int r0 = d0 + group;
    const int r1 = r0 + 8;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    float mix[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) mix[c][0] = mix[c][1] = mix[c][2] = mix[c][3] = 0.f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int sbase = s * 2048;
#pragma unroll
        for (int r = 0; r < 16; r += 2) {
            int rr = r + w_sub;
            uint4 v = ldcs_v4(reinterpret_cast<const uint4*>(p.w_up_fp8 + (size_t)(sbase + d0 + rr) * 256) + w_l16);
            *reinterpret_cast<uint4*>(ws + rr * 256 + w_l16 * 16) = v;
        }
        __syncwarp();
        float slo = p.s_up_fp8[sbase + r0];
        float shi = p.s_up_fp8[sbase + r1];
        float g[CHUNKS][4];
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) g[c][0] = g[c][1] = g[c][2] = g[c][3] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 32) {
            const uint8_t* ra = ws + group * 256 + k0;
            const uint8_t* rb = ws + (group + 8) * 256 + k0;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 4);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16 + t * 4);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 16 + t * 4);
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const uint8_t* xb = xs + (c * 8 + group) * 256 + k0;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                mma16n8k32_hc(g[c], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                float sx = ls[col0];
                mix[c][0] += sigmoidf_hc(g[c][0] * slo * sx) * p.xn[(size_t)col0 * 8192 + sbase + r0];
                mix[c][2] += sigmoidf_hc(g[c][2] * shi * sx) * p.xn[(size_t)col0 * 8192 + sbase + r1];
            }
            if (col1 < M) {
                float sx = ls[col1];
                mix[c][1] += sigmoidf_hc(g[c][1] * slo * sx) * p.xn[(size_t)col1 * 8192 + sbase + r0];
                mix[c][3] += sigmoidf_hc(g[c][3] * shi * sx) * p.xn[(size_t)col1 * 8192 + sbase + r1];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int col0 = c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            p.y[(size_t)col0 * 2048 + r0] = 0.25f * mix[c][0];
            p.y[(size_t)col0 * 2048 + r1] = 0.25f * mix[c][2];
        }
        if (col1 < M) {
            p.y[(size_t)col1 * 2048 + r0] = 0.25f * mix[c][1];
            p.y[(size_t)col1 * 2048 + r1] = 0.25f * mix[c][3];
        }
    }
}

static float* g_hc_part = nullptr;
static uint8_t* g_hc_xq = nullptr;
static float* g_hc_xs = nullptr;
static uint8_t* g_hc_lq = nullptr;
static float* g_hc_ls = nullptr;
static int g_hc_w8a8 = -1;

extern "C" void qwen4_hc_set_w8a8(int on) {
    g_hc_w8a8 = on ? 1 : 0;
}

__global__ void hc_combine_norm_quant_kernel(Qwen4HcParams p, uint8_t* __restrict__ xq, float* __restrict__ xs) {
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int s = tid >> 6;
    const int lt = tid & 63;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int w_in_s = (tid >> 5) & 1;

    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        float z = p.prev_inj[(size_t)m * 4 + s] * 0.25f;
        scale = 2.f * sigmoidf_hc(z);
    }
    const size_t base_off = (size_t)m * 8192 + (size_t)s * 2048;
    const float* src = p.h_prev + base_off;
    const float* blk = p.block_out + (size_t)m * 2048;
    const float* nw = p.norm_w + (size_t)s * 2048;
    float* hout = p.h_out + base_off;
    float* xn = p.xn + base_off;

    float4 hv[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = (lt + i * 64) * 4;
        float4 h = *reinterpret_cast<const float4*>(src + idx);
        if (p.has_prev) {
            float4 b = *reinterpret_cast<const float4*>(blk + idx);
            h.x += b.x * scale;
            h.y += b.y * scale;
            h.z += b.z * scale;
            h.w += b.w * scale;
        }
        *reinterpret_cast<float4*>(hout + idx) = h;
        hv[i] = h;
        ss += h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_ss[4][2];
    if (lane == 0) s_ss[s][w_in_s] = ss;
    __syncthreads();

    float inv = rsqrtf((s_ss[s][0] + s_ss[s][1]) * (1.f / 2048.f) + 1e-6f);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = (lt + i * 64) * 4;
        float4 w4 = *reinterpret_cast<const float4*>(nw + idx);
        float4 xv;
        xv.x = hv[i].x * inv * (1.f + w4.x);
        xv.y = hv[i].y * inv * (1.f + w4.y);
        xv.z = hv[i].z * inv * (1.f + w4.z);
        xv.w = hv[i].w * inv * (1.f + w4.w);
        *reinterpret_cast<float4*>(xn + idx) = xv;
        hv[i] = xv;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float s_mx[8];
    __shared__ float s_inv_sc;
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float rmax = 0.f;
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, s_mx[w]);
        float sc = rmax > 0.f ? rmax * (1.f / 448.f) : 1.f;
        xs[m] = sc;
        s_inv_sc = 1.f / sc;
    }
    __syncthreads();

    float inv_sc = s_inv_sc;
    uint8_t* xq_s = xq + base_off;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = (lt + i * 64) * 4;
        float4 xv = hv[i];
        uint8_t b0 = (uint8_t)__nv_cvt_float_to_fp8(xv.x * inv_sc, __NV_SATFINITE, __NV_E4M3);
        uint8_t b1 = (uint8_t)__nv_cvt_float_to_fp8(xv.y * inv_sc, __NV_SATFINITE, __NV_E4M3);
        uint8_t b2 = (uint8_t)__nv_cvt_float_to_fp8(xv.z * inv_sc, __NV_SATFINITE, __NV_E4M3);
        uint8_t b3 = (uint8_t)__nv_cvt_float_to_fp8(xv.w * inv_sc, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(xq_s + idx) =
            (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }
}

__global__ void hc_down_reduce_quant_w8a8_kernel(
    Qwen4HcParams p, const float* __restrict__ xs, const float* __restrict__ part,
    uint8_t* __restrict__ lq, float* __restrict__ ls, int rows, int nsk)
{
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int row = (int)threadIdx.x;
    const int lane = row & 31;
    const int warp = row >> 5;

    float sx = xs[m];
    float s = 0.f;
    for (int sk = 0; sk < nsk; ++sk) s += part[((size_t)sk * p.M + m) * 272 + row];
    s *= p.s_down_fp8[row] * sx;
    float x = s * 0.25f;
    float val = x * sigmoidf_hc(x);
    p.lowrank[(size_t)m * 256 + row] = val;

    if (rows > 256 && row < (rows - 256) && p.inj) {
        int ri = 256 + row;
        float si = 0.f;
        for (int sk = 0; sk < nsk; ++sk) si += part[((size_t)sk * p.M + m) * 272 + ri];
        p.inj[(size_t)m * 4 + row] = si * p.s_down_fp8[ri] * sx;
    }

    float mx = fabsf(val);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    __shared__ float s_inv;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (row == 0) {
        float rmax = 0.f;
        for (int w = 0; w < 8; ++w) rmax = fmaxf(rmax, sm[w]);
        float sc = rmax > 0.f ? rmax * (1.f / 448.f) : 1.f;
        ls[m] = sc;
        s_inv = 1.f / sc;
    }
    __syncthreads();
    lq[(size_t)m * 256 + row] = (uint8_t)__nv_cvt_float_to_fp8(val * s_inv, __NV_SATFINITE, __NV_E4M3);
}

__global__ void __launch_bounds__(128, 2)
hc_down_fp8_w8a8_m64(Qwen4HcParams p, const uint8_t* __restrict__ xq, float* __restrict__ part) {
    constexpr int TILE = 512;
    extern __shared__ __align__(16) char smem[];
    uint8_t* xs = reinterpret_cast<uint8_t*>(smem);
    uint8_t* ws = xs + 64 * TILE;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int m_half = (int)threadIdx.z;
    const int tid = (m_half * 2 + warp) * 32 + lane;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int row0 = ((int)blockIdx.x * 2 + warp) * 16;
    const int sk = (int)blockIdx.y;
    const int k_start = sk * 1024;
    const int M = p.M;
    float d[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0.f;
    uint8_t* mine = ws + warp * 16 * TILE;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    const int m_base = m_half * 32;
    for (int kt = 0; kt < 1024; kt += TILE) {
        int tile = k_start + kt;
        constexpr int x_vecs = (64 * TILE) >> 4;
        for (int i = tid; i < x_vecs; i += 128) {
            int off = i << 4;
            int n = off >> 9;
            int k = off & 511;
            uint4 xv = (n < M) ? *reinterpret_cast<const uint4*>(xq + (size_t)n * 8192 + tile + k) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(xs + off) = xv;
        }
        if (row0 < 272) {
#pragma unroll
            for (int r = m_half * 8; r < m_half * 8 + 8; r += 2) {
                int rr = r + w_sub;
                const uint4* wptr = reinterpret_cast<const uint4*>(p.w_down_fp8 + ((size_t)(row0 + rr) * 8192 + tile));
                uint4* dst = reinterpret_cast<uint4*>(mine + rr * TILE);
                bool valid = (row0 + rr < 272);
                dst[w_l16] = valid ? ldcs_v4(wptr + w_l16) : make_uint4(0, 0, 0, 0);
                dst[16 + w_l16] = valid ? ldcs_v4(wptr + 16 + w_l16) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        if (row0 < 272) {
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
                    const uint8_t* xb = xs + (m_base + c * 8 + group) * TILE + kk;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                    mma16n8k32_hc(d[c], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    if (row0 >= 272) return;
    int r0 = row0 + group;
    int r1 = r0 + 8;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col0 = m_base + c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M && r0 < 272) part[((size_t)sk * M + col0) * 272 + r0] = d[c][0];
        if (col1 < M && r0 < 272) part[((size_t)sk * M + col1) * 272 + r0] = d[c][1];
        if (col0 < M && r1 < 272) part[((size_t)sk * M + col0) * 272 + r1] = d[c][2];
        if (col1 < M && r1 < 272) part[((size_t)sk * M + col1) * 272 + r1] = d[c][3];
    }
}

__global__ void __launch_bounds__(64, 4)
hc_up_mix_fp8_w8a8_m64(Qwen4HcParams p, const uint8_t* __restrict__ lq, const float* __restrict__ ls) {
    __shared__ __align__(16) uint8_t xs[64 * 256];
    __shared__ __align__(16) uint8_t ws[16 * 256];
    const int lane = (int)threadIdx.x;
    const int m_half = (int)threadIdx.y;
    const int tid = m_half * 32 + lane;
    const int M = p.M;
    constexpr int x_vecs = (64 * 256) >> 4;
    for (int i = tid; i < x_vecs; i += 64) {
        int off = i << 4;
        int m = off >> 8;
        int k = off & 255;
        uint4 xv = (m < M) ? *reinterpret_cast<const uint4*>(lq + (size_t)m * 256 + k) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(xs + off) = xv;
    }
    __syncthreads();
    const int d0 = (int)blockIdx.x * 16;
    if (d0 >= 2048) return;
    const int group = lane >> 2;
    const int t = lane & 3;
    const int r0 = d0 + group;
    const int r1 = r0 + 8;
    const int w_sub = lane >> 4;
    const int w_l16 = lane & 15;
    const int m_base = m_half * 32;
    float mix[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c) mix[c][0] = mix[c][1] = mix[c][2] = mix[c][3] = 0.f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        int sbase = s * 2048;
#pragma unroll
        for (int r = m_half * 8; r < m_half * 8 + 8; r += 2) {
            int rr = r + w_sub;
            uint4 v = ldcs_v4(reinterpret_cast<const uint4*>(p.w_up_fp8 + (size_t)(sbase + d0 + rr) * 256) + w_l16);
            *reinterpret_cast<uint4*>(ws + rr * 256 + w_l16 * 16) = v;
        }
        __syncthreads();
        float slo = p.s_up_fp8[sbase + r0];
        float shi = p.s_up_fp8[sbase + r1];
        float g[4][4];
#pragma unroll
        for (int c = 0; c < 4; ++c) g[c][0] = g[c][1] = g[c][2] = g[c][3] = 0.f;
#pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 32) {
            const uint8_t* ra = ws + group * 256 + k0;
            const uint8_t* rb = ws + (group + 8) * 256 + k0;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra + t * 4);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(rb + t * 4);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16 + t * 4);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(rb + 16 + t * 4);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t* xb = xs + (m_base + c * 8 + group) * 256 + k0;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + t * 4);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + 16 + t * 4);
                mma16n8k32_hc(g[c], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int col0 = m_base + c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                float sx = ls[col0];
                mix[c][0] += sigmoidf_hc(g[c][0] * slo * sx) * p.xn[(size_t)col0 * 8192 + sbase + r0];
                mix[c][2] += sigmoidf_hc(g[c][2] * shi * sx) * p.xn[(size_t)col0 * 8192 + sbase + r1];
            }
            if (col1 < M) {
                float sx = ls[col1];
                mix[c][1] += sigmoidf_hc(g[c][1] * slo * sx) * p.xn[(size_t)col1 * 8192 + sbase + r0];
                mix[c][3] += sigmoidf_hc(g[c][3] * shi * sx) * p.xn[(size_t)col1 * 8192 + sbase + r1];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int col0 = m_base + c * 8 + t * 2;
        int col1 = col0 + 1;
        if (col0 < M) {
            p.y[(size_t)col0 * 2048 + r0] = 0.25f * mix[c][0];
            p.y[(size_t)col0 * 2048 + r1] = 0.25f * mix[c][2];
        }
        if (col1 < M) {
            p.y[(size_t)col1 * 2048 + r0] = 0.25f * mix[c][1];
            p.y[(size_t)col1 * 2048 + r1] = 0.25f * mix[c][3];
        }
    }
}

extern "C" int qwen4_hc_get_w8a8() {
    if (g_hc_w8a8 < 0) {
        const char* e = getenv("QWEN4_W8A8");
        g_hc_w8a8 = (e && e[0] == '1') ? 1 : 0;
    }
    return g_hc_w8a8 > 0 ? 1 : 0;
}

static int init_hc_fp8_mma() {
    static int ready = 0;
    if (ready) return 0;
    if (g_hc_w8a8 < 0) {
        const char* e = getenv("QWEN4_W8A8");
        g_hc_w8a8 = (e && e[0] == '1') ? 1 : 0;
    }
    if (!g_hc_part) {
        if (cudaMalloc(&g_hc_part, (size_t)16 * 64 * 272 * sizeof(float)) != cudaSuccess) return 2;
    }
    if (!g_hc_xq) {
        if (cudaMalloc(&g_hc_xq, (size_t)64 * 8192) != cudaSuccess) return 2;
        if (cudaMalloc(&g_hc_xs, (size_t)64 * sizeof(float)) != cudaSuccess) return 2;
        if (cudaMalloc(&g_hc_lq, (size_t)64 * 256) != cudaSuccess) return 2;
        if (cudaMalloc(&g_hc_ls, (size_t)64 * sizeof(float)) != cudaSuccess) return 2;
    }
    cudaFuncSetAttribute(hc_down_fp8_w8a8_m64, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 512 + 2 * 16 * 512);
    if (cudaGetLastError() != cudaSuccess) return 1;
    ready = 1;
    return 0;
}

extern "C" int qwen4_launch_hc_nvfp4(const Qwen4HcParams* params);

extern "C" int qwen4_launch_hc(const Qwen4HcParams* params) {
    if (!params || params->M < 1 || params->M > 64) return 1;
    if (params->w_down_fp8 && params->w_up_fp8) {
        if (params->M <= 64 && qwen4_launch_hc_nvfp4(params) == 0) return 0;
        if (init_hc_fp8_mma() != 0) return 2;
        int rows = params->use_combine ? 260 : 256;
        int chunks = (params->M + 7) / 8;
        if (g_hc_w8a8) {
            constexpr int TILE = 512;
            hc_combine_norm_quant_kernel<<<params->M, 256, 0, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_xs);
            int nsk = 8;
            if (params->M > 32) {
                int sh = 64 * TILE + 2 * 16 * TILE;
                hc_down_fp8_w8a8_m64<<<dim3(9, 8), dim3(32, 2, 2), sh, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_part);
            } else {
                nsk = 16;
                int sh = chunks * 8 * TILE + 2 * 16 * TILE;
                switch (chunks) {
                    case 1: hc_down_fp8_w8a8_mma<1><<<dim3(9, 16), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_part); break;
                    case 2: hc_down_fp8_w8a8_mma<2><<<dim3(9, 16), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_part); break;
                    case 3: hc_down_fp8_w8a8_mma<3><<<dim3(9, 16), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_part); break;
                    default: hc_down_fp8_w8a8_mma<4><<<dim3(9, 16), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_xq, g_hc_part); break;
                }
            }
            hc_down_reduce_quant_w8a8_kernel<<<params->M, 256, 0, cudaStreamPerThread>>>(*params, g_hc_xs, g_hc_part, g_hc_lq, g_hc_ls, rows, nsk);
            if (params->M > 32) {
                hc_up_mix_fp8_w8a8_m64<<<128, dim3(32, 2), 0, cudaStreamPerThread>>>(*params, g_hc_lq, g_hc_ls);
            } else {
                switch (chunks) {
                    case 1: hc_up_mix_fp8_w8a8<1, 8><<<128, 32, 0, cudaStreamPerThread>>>(*params, g_hc_lq, g_hc_ls); break;
                    case 2: hc_up_mix_fp8_w8a8<2, 6><<<128, 32, 0, cudaStreamPerThread>>>(*params, g_hc_lq, g_hc_ls); break;
                    case 3: hc_up_mix_fp8_w8a8<3, 4><<<128, 32, 0, cudaStreamPerThread>>>(*params, g_hc_lq, g_hc_ls); break;
                    default: hc_up_mix_fp8_w8a8<4, 4><<<128, 32, 0, cudaStreamPerThread>>>(*params, g_hc_lq, g_hc_ls); break;
                }
            }
            return (int)cudaGetLastError();
        }
        if (params->M > 32) return 1;
        hc_combine_norm_kernel<<<params->M * 4, 128, 0, cudaStreamPerThread>>>(*params);
        constexpr int TILE = 256;
        int sh = chunks * 8 * TILE * (int)sizeof(__nv_bfloat16) + 2 * 16 * TILE;
        switch (chunks) {
            case 1: hc_down_fp8_mma<1><<<dim3(9, 8), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_part); break;
            case 2: hc_down_fp8_mma<2><<<dim3(9, 8), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_part); break;
            case 3: hc_down_fp8_mma<3><<<dim3(9, 8), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_part); break;
            default: hc_down_fp8_mma<4><<<dim3(9, 8), dim3(32, 2), sh, cudaStreamPerThread>>>(*params, g_hc_part); break;
        }
        hc_down_reduce_kernel<<<(params->M * rows + 127) / 128, 128, 0, cudaStreamPerThread>>>(*params, g_hc_part, rows);
        switch (chunks) {
            case 1: hc_up_mix_fp8_m32<1, 8><<<128, 32, 0, cudaStreamPerThread>>>(*params); break;
            case 2: hc_up_mix_fp8_m32<2, 4><<<128, 32, 0, cudaStreamPerThread>>>(*params); break;
            case 3: hc_up_mix_fp8_m32<3, 4><<<128, 32, 0, cudaStreamPerThread>>>(*params); break;
            default: hc_up_mix_fp8_m32<4, 4><<<128, 32, 0, cudaStreamPerThread>>>(*params); break;
        }
        return (int)cudaGetLastError();
    }
    if (params->M > 8) return 1;
    hc_combine_norm_kernel<<<params->M * 4, 128, 0, cudaStreamPerThread>>>(*params);
    static float* gate = nullptr;
    if (!gate) cudaMalloc(&gate, (size_t)8 * 8192 * sizeof(float));
    int rows = params->use_combine ? 260 : 256;
    hc_down_stream<<<rows, 128, 0, cudaStreamPerThread>>>(*params);
    hc_up_mma<<<8192 / 16, 32, 0, cudaStreamPerThread>>>(*params, gate);
    hc_up_mix<<<(2048 + 127) / 128, 128, 0, cudaStreamPerThread>>>(*params, gate);
    return (int)cudaGetLastError();
}
