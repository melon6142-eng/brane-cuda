#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "modelopt_pack.cu"
#include "nvfp4_experts.cu"
#include "prefill_attention.cu"
#include "flashnext_attn.cu"

static constexpr int kE = 256;
static constexpr int kH = 2048;
static constexpr int kI = 512;
static constexpr int kTop = 8;
static constexpr int kMaxM = 8192;

struct TfLayer {
    uint32_t *gu;
    uint32_t *dn;
    float *scale_gu;
    float *dts;
    int ready;
};

static TfLayer g_layer[40];
static int *g_counts;
static int *g_blk_counts;
static int *g_blk_offs;
static int *g_items;
static int *g_cursor;
static int *g_members;
static int *g_nitem;
static __nv_bfloat16 *g_xbf;
static __nv_bfloat16 *g_inter;
static float *g_down;
static uint8_t *g_w4_xq;
static uint8_t *g_w4_xsb;
static float *g_w4_xst;
static float *g_w4_inter;
static uint8_t *g_w4_iq;
static uint8_t *g_w4_isb;
static float *g_w4_ist;
static int g_moe_w4a4 = -1;
static int g_moe_buf;

extern "C" void qwen4_set_moe_w4a4(int on) {
    g_moe_w4a4 = (on >= 0 && on <= 2) ? on : 0;
}

static __nv_bfloat16 *g_qbf;
static __nv_bfloat16 *g_ybf;
static __nv_bfloat16 *g_kmaj;
static __nv_bfloat16 *g_vmaj;
static int *g_pos;
static int *g_nkeys;
static int *g_spr;
static int g_qsa_buf;
static int g_hp_ready;

static int tf_moe_buf(void) {
    if (g_moe_buf) return 0;
    if (cudaMalloc(&g_counts, kE * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_blk_counts, 32 * kE * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_blk_offs, 32 * kE * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_items, 4096 * 3 * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_cursor, kE * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_members, (size_t)kMaxM * kTop * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_nitem, sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_xbf, (size_t)kMaxM * kH * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_inter, (size_t)kMaxM * kTop * kI * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_down, (size_t)kMaxM * kTop * kH * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_xq, (size_t)kMaxM * (kH / 2)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_xsb, (size_t)kMaxM * (kH / 16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_xst, (size_t)kMaxM * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_inter, (size_t)64 * kTop * kI * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_iq, (size_t)kMaxM * kTop * (kI / 2)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_isb, (size_t)kMaxM * kTop * (kI / 16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_w4_ist, (size_t)kMaxM * kTop * sizeof(float)) != cudaSuccess) return 1;
    cudaFuncSetAttribute(tf_nvfp4_prompt_swiglu, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(tf_nvfp4_fact_swiglu, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(tf_nvfp4_fact_down_f32, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(tf_nvfp4_prompt_down, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    g_moe_buf = 1;
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

__global__ void tf_interleave_scales(const float *gts, const float *uts, float *o) {
    int e = (int)threadIdx.x;
    if (e < 256) {
        o[e * 2] = gts[e];
        o[e * 2 + 1] = uts[e];
    }
}

__global__ void tf_f32_bf(const float *__restrict__ x, __nv_bfloat16 *__restrict__ y, int n) {
    int tid = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
        int n4 = n >> 2;
        if (tid < n4) {
            float4 f = reinterpret_cast<const float4 *>(x)[tid];
            __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(f.x, f.y));
            __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(f.z, f.w));
            reinterpret_cast<uint2 *>(y)[tid] = make_uint2(
                *reinterpret_cast<const uint32_t *>(&p0),
                *reinterpret_cast<const uint32_t *>(&p1));
        }
        return;
    }
    if (tid < n) y[tid] = __float2bfloat16(x[tid]);
}

__global__ void tf_bf_f32(const __nv_bfloat16 *__restrict__ x, float *__restrict__ y, int n) {
    int tid = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if ((n & 3) == 0 && (((uintptr_t)x | (uintptr_t)y) & 15) == 0) {
        int n4 = n >> 2;
        if (tid < n4) {
            uint2 u = reinterpret_cast<const uint2 *>(x)[tid];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
            reinterpret_cast<float4 *>(y)[tid] = make_float4(f0.x, f0.y, f1.x, f1.y);
        }
        return;
    }
    if (tid < n) y[tid] = __bfloat162float(x[tid]);
}

__global__ void tf_sched_one(const int *ids, int *counts, int *items, int *cursor, int *members, int *nitem, int n) {
    __shared__ int sc[256];
    __shared__ int off[256];
    __shared__ int wc[8];
    __shared__ int wnc[8];
    __shared__ int wbase_c[8];
    __shared__ int wbase_nc[8];
    int tid = (int)threadIdx.x;
    int wlane = tid & 31;
    int warp = tid >> 5;
    sc[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) { int e = ids[i]; if (e >= 0) atomicAdd(sc + e, 1); }
    __syncthreads();
    int c = sc[tid];
    int nc = (c + 63) >> 6;
    int c_in = c;
    int nc_in = nc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int tc = __shfl_up_sync(0xffffffffu, c_in, d);
        int tnc = __shfl_up_sync(0xffffffffu, nc_in, d);
        if (wlane >= d) {
            c_in += tc;
            nc_in += tnc;
        }
    }
    if (wlane == 31) {
        wc[warp] = c_in;
        wnc[warp] = nc_in;
    }
    __syncthreads();
    if (tid < 8) {
        int vc = wc[tid];
        int vnc = wnc[tid];
        int sc_in = vc;
        int snc_in = vnc;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int tc = __shfl_up_sync(0xffu, sc_in, d);
            int tnc = __shfl_up_sync(0xffu, snc_in, d);
            if (tid >= d) {
                sc_in += tc;
                snc_in += tnc;
            }
        }
        wbase_c[tid] = sc_in - vc;
        wbase_nc[tid] = snc_in - vnc;
    }
    __syncthreads();
    int my_off = wbase_c[warp] + c_in - c;
    int my_item = wbase_nc[warp] + nc_in - nc;
    off[tid] = my_off;
    if (tid == 255) *nitem = my_item + nc;
    if (c > 0) {
        int base = my_off;
        int left = c;
        int it = my_item;
        while (left > 0) {
            int take = left > 64 ? 64 : left;
            items[it * 3] = tid;
            items[it * 3 + 1] = base;
            items[it * 3 + 2] = take;
            base += take;
            left -= take;
            it++;
        }
    }
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        int e = ids[i];
        if (e >= 0) { int at = atomicAdd(&off[e], 1); members[at] = i; }
    }
}

__global__ void tf_slot_sum(const float *part, const float *w, float *y, int M, int N) {
    int i = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (i >= M * N) return;
    int m = i / N;
    int n = i - m * N;
    float a = 0.f;
    for (int s = 0; s < 8; ++s) { float ws = w[m * 8 + s]; if (ws != 0.f) a += ws * part[((size_t)m * 8 + s) * N + n]; }
    y[i] = a;
}

__global__ void __launch_bounds__(256) tf_slot_sum_add_shared_f4(
    const float *__restrict__ part,
    const float *__restrict__ w,
    const float *__restrict__ shared,
    const float *__restrict__ sig,
    float *__restrict__ y,
    int M, int N)
{
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int N4 = N >> 2;
    if (idx4 >= M * N4) return;
    int m = idx4 / N4;
    int col4 = idx4 - m * N4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float *wm = w + m * 8;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float ws = wm[s];
        if (ws == 0.f) continue;
        float4 p4 = reinterpret_cast<const float4 *>(part + ((size_t)m * 8 + s) * N)[col4];
        acc.x += ws * p4.x;
        acc.y += ws * p4.y;
        acc.z += ws * p4.z;
        acc.w += ws * p4.w;
    }
    if (shared) {
        float sv = 1.f / (1.f + __expf(-sig[m]));
        float4 sh4 = reinterpret_cast<const float4 *>(shared + (size_t)m * N)[col4];
        acc.x += sh4.x * sv;
        acc.y += sh4.y * sv;
        acc.z += sh4.z * sv;
        acc.w += sh4.w * sv;
    }
    reinterpret_cast<float4 *>(y + (size_t)m * N)[col4] = acc;
}


__global__ void __launch_bounds__(256) tf_slot_sum_bf_shared_bf_scaled_f4(
    const __nv_bfloat16 *__restrict__ part,
    const float *__restrict__ w,
    const __nv_bfloat16 *__restrict__ shared_bf,
    const float *__restrict__ sh_as,
    const float *__restrict__ sh_bs,
    const float *__restrict__ sig,
    float *__restrict__ y,
    int M, int N)
{
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int N4 = N >> 2;
    if (idx4 >= M * N4) return;
    int m = idx4 / N4;
    int col4 = idx4 - m * N4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float *wm = w + m * 8;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float ws = wm[s];
        if (ws == 0.f) continue;
        uint2 u = reinterpret_cast<const uint2 *>(part + ((size_t)m * 8 + s) * N)[col4];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        acc.x += ws * f0.x;
        acc.y += ws * f0.y;
        acc.z += ws * f1.x;
        acc.w += ws * f1.y;
    }
    if (shared_bf) {
        float sv = (1.f / (1.f + __expf(-sig[m]))) * sh_as[m];
        uint2 su = reinterpret_cast<const uint2 *>(shared_bf + (size_t)m * N)[col4];
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&su.x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&su.y));
        float4 sb = reinterpret_cast<const float4 *>(sh_bs)[col4];
        acc.x += sf0.x * sv * sb.x;
        acc.y += sf0.y * sv * sb.y;
        acc.z += sf1.x * sv * sb.z;
        acc.w += sf1.y * sv * sb.w;
    }
    reinterpret_cast<float4 *>(y + (size_t)m * N)[col4] = acc;
}

__global__ void __launch_bounds__(256) tf_slot_sum_bf_shared_f4(
    const __nv_bfloat16 *__restrict__ part,
    const float *__restrict__ w,
    const float *__restrict__ shared,
    const float *__restrict__ sig,
    float *__restrict__ y,
    int M, int N)
{
    int idx4 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int N4 = N >> 2;
    if (idx4 >= M * N4) return;
    int m = idx4 / N4;
    int col4 = idx4 - m * N4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float *wm = w + m * 8;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        float ws = wm[s];
        if (ws == 0.f) continue;
        uint2 u = reinterpret_cast<const uint2 *>(part + ((size_t)m * 8 + s) * N)[col4];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        acc.x += ws * f0.x;
        acc.y += ws * f0.y;
        acc.z += ws * f1.x;
        acc.w += ws * f1.y;
    }
    if (shared) {
        float sv = 1.f / (1.f + __expf(-sig[m]));
        float4 sh4 = reinterpret_cast<const float4 *>(shared + (size_t)m * N)[col4];
        acc.x += sh4.x * sv;
        acc.y += sh4.y * sv;
        acc.z += sh4.z * sv;
        acc.w += sh4.w * sv;
    }
    reinterpret_cast<float4 *>(y + (size_t)m * N)[col4] = acc;
}

__global__ void tf_slot_sum_bf(const __nv_bfloat16 *part, const float *w, float *y, int M, int N) {
    int i = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (i >= M * N) return;
    int m = i / N;
    int n = i - m * N;
    float a = 0.f;
    for (int s = 0; s < 8; ++s) a += w[m * 8 + s] * __bfloat162float(part[((size_t)m * 8 + s) * N + n]);
    y[i] = a;
}

__global__ void tf_sched_hist32(const int *__restrict__ ids, int *__restrict__ blk_counts, int n) {
    __shared__ int sc[256];
    int tid = (int)threadIdx.x;
    int blk = (int)blockIdx.x;
    int nblk = (int)gridDim.x;
    sc[tid] = 0;
    __syncthreads();
    int chunk = (n + nblk - 1) / nblk;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > n) end = n;
    for (int i = start + tid; i < end; i += 256) {
        int e = ids[i];
        if ((unsigned)e < 256u) atomicAdd(sc + e, 1);
    }
    __syncthreads();
    blk_counts[blk * 256 + tid] = sc[tid];
}

__global__ void tf_sched_scan32(const int *__restrict__ blk_counts, int *__restrict__ blk_offs,
                                int *__restrict__ items, int *__restrict__ nitem, int nblk) {
    __shared__ int wc[8];
    __shared__ int wnc[8];
    __shared__ int wbase_c[8];
    __shared__ int wbase_nc[8];
    int tid = (int)threadIdx.x;
    int wlane = tid & 31;
    int warp = tid >> 5;
    int bc[32];
    int c = 0;
    for (int b = 0; b < nblk; ++b) {
        int v = blk_counts[b * 256 + tid];
        bc[b] = v;
        c += v;
    }
    int nc = (c + 63) >> 6;
    int c_in = c, nc_in = nc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int tc = __shfl_up_sync(0xffffffffu, c_in, d);
        int tnc = __shfl_up_sync(0xffffffffu, nc_in, d);
        if (wlane >= d) { c_in += tc; nc_in += tnc; }
    }
    if (wlane == 31) { wc[warp] = c_in; wnc[warp] = nc_in; }
    __syncthreads();
    if (tid < 8) {
        int vc = wc[tid], vnc = wnc[tid];
        int sc_in = vc, snc_in = vnc;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int tc = __shfl_up_sync(0xffu, sc_in, d);
            int tnc = __shfl_up_sync(0xffu, snc_in, d);
            if (tid >= d) { sc_in += tc; snc_in += tnc; }
        }
        wbase_c[tid] = sc_in - vc;
        wbase_nc[tid] = snc_in - vnc;
    }
    __syncthreads();
    int my_off = wbase_c[warp] + c_in - c;
    int my_item = wbase_nc[warp] + nc_in - nc;
    if (tid == 255) *nitem = my_item + nc;
    int run = my_off;
    for (int b = 0; b < nblk; ++b) {
        blk_offs[b * 256 + tid] = run;
        run += bc[b];
    }
    if (c > 0) {
        int base = my_off, left = c, it = my_item;
        while (left > 0) {
            int take = left > 64 ? 64 : left;
            items[it * 3] = tid;
            items[it * 3 + 1] = base;
            items[it * 3 + 2] = take;
            base += take;
            left -= take;
            it++;
        }
    }
}

__global__ void tf_sched_scatter32(const int *__restrict__ ids, const int *__restrict__ blk_offs,
                                   int *__restrict__ members, int n) {
    __shared__ int off[256];
    int tid = (int)threadIdx.x;
    int blk = (int)blockIdx.x;
    int nblk = (int)gridDim.x;
    off[tid] = blk_offs[blk * 256 + tid];
    __syncthreads();
    int chunk = (n + nblk - 1) / nblk;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > n) end = n;
    for (int i = start + tid; i < end; i += 256) {
        int e = ids[i];
        if ((unsigned)e < 256u) {
            int at = atomicAdd(off + e, 1);
            members[at] = i;
        }
    }
}

static int tf_sched(const int *ids, int M) {
    int n = M * kTop;
    if (M >= 512 && g_blk_counts && g_blk_offs) {
        int nblk = (M >= 2048) ? 32 : 16;
        tf_sched_hist32<<<nblk, 256, 0, cudaStreamPerThread>>>(ids, g_blk_counts, n);
        tf_sched_scan32<<<1, 256, 0, cudaStreamPerThread>>>(g_blk_counts, g_blk_offs, g_items, g_nitem, nblk);
        tf_sched_scatter32<<<nblk, 256, 0, cudaStreamPerThread>>>(ids, g_blk_offs, g_members, n);
    } else {
        tf_sched_one<<<1, 256, 0, cudaStreamPerThread>>>(ids, g_counts, g_items, g_cursor, g_members, g_nitem, n);
    }
    return 0;
}


static __device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float lo, float hi) {
    uint16_t out = 0;
    asm volatile(
        "{ .reg .b8 tmp;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n"
        "  mov.b16 %0, {tmp, tmp};\n"
        "}\n"
        : "=h"(out) : "f"(hi), "f"(lo));
    return (uint8_t)(out & 0xFFu);
}

static __device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__global__ void __launch_bounds__(48) tf_pack_w4a4_experts(
    const uint8_t *__restrict__ codes,
    const uint8_t *__restrict__ scales,
    uint32_t *__restrict__ out,
    int N, int K, int parts, int part_m)
{
    const int kt = (int)blockIdx.x;
    const int nt = (int)blockIdx.y;
    const int e = (int)blockIdx.z;
    const int w = (int)threadIdx.x;
    const int kg = K >> 6;
    uint32_t *base = out + ((size_t)e * (N >> 4) + nt) * (size_t)kg * parts * 144;
    const uint8_t *ce = codes + (size_t)e * N * (K >> 1);
    const uint8_t *se = scales + (size_t)e * N * (K >> 4);
    if (w < 32) {
        int g = w >> 2;
        int t = w & 3;
        size_t kbyte = (size_t)kt * 32 + (size_t)t * 4;
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t *>(ce + (size_t)(nt * 16 + g) * (K >> 1) + kbyte);
        v.y = *reinterpret_cast<const uint32_t *>(ce + (size_t)(nt * 16 + g + 8) * (K >> 1) + kbyte);
        v.z = *reinterpret_cast<const uint32_t *>(ce + (size_t)(nt * 16 + g) * (K >> 1) + kbyte + 16);
        v.w = *reinterpret_cast<const uint32_t *>(ce + (size_t)(nt * 16 + g + 8) * (K >> 1) + kbyte + 16);
        uint32_t *cdst = base + ((size_t)part_m * kg + kt) * 128;
        reinterpret_cast<uint4 *>(cdst)[w] = v;
    } else {
        int s = w - 32;
        uint32_t *sdst = base + (size_t)parts * kg * 128 + ((size_t)part_m * kg + kt) * 16;
        sdst[s] = *reinterpret_cast<const uint32_t *>(se + (size_t)(nt * 16 + s) * (K >> 4) + (size_t)kt * 4);
    }
}

template <int K_BLOCKS>
__global__ void tf_quant_x_nvfp4_k(
    const float *__restrict__ X,
    uint8_t *__restrict__ Xq,
    uint8_t *__restrict__ Xs_blk,
    float *__restrict__ Xs_tok,
    int R,
    const float *__restrict__ gatew = nullptr,
    float *__restrict__ sig_out = nullptr)
{
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float4 *row4 = reinterpret_cast<const float4 *>(X + (size_t)r * (K_BLOCKS * 16)) + tid * 4;
    float4 f0 = row4[0], f1 = row4[1], f2 = row4[2], f3 = row4[3];
    float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                   f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};
    float b_amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(v[i]));

    float wm = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));

    float row_amax = wm;
    if constexpr (K_BLOCKS > 32) {
        __shared__ float s_wm[8];
        if (lane == 0) s_wm[warp] = wm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            for (int w = 0; w < (K_BLOCKS >> 5); ++w) m = fmaxf(m, s_wm[w]);
            s_wm[0] = m;
        }
        __syncthreads();
        row_amax = s_wm[0];
    }

    float g_scale = (row_amax > 0.f) ? (row_amax * (1.f / (6.f * 448.f))) : 1.f;
    if (tid == 0) Xs_tok[r] = g_scale;

    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    Xs_blk[(size_t)r * K_BLOCKS + tid] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;

    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(Xq + (size_t)r * (K_BLOCKS * 8) + tid * 8) = u;

    if constexpr (K_BLOCKS == 128) {
        if (gatew && sig_out) {
            const float4 *gw4 = reinterpret_cast<const float4 *>(gatew) + tid * 4;
            float4 g0 = gw4[0], g1 = gw4[1], g2 = gw4[2], g3 = gw4[3];
            float d = v[0]*g0.x + v[1]*g0.y + v[2]*g0.z + v[3]*g0.w
                    + v[4]*g1.x + v[5]*g1.y + v[6]*g1.z + v[7]*g1.w
                    + v[8]*g2.x + v[9]*g2.y + v[10]*g2.z + v[11]*g2.w
                    + v[12]*g3.x + v[13]*g3.y + v[14]*g3.z + v[15]*g3.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);
            __shared__ float s_dot[4];
            if (lane == 0) s_dot[warp] = d;
            __syncthreads();
            if (tid == 0) {
                sig_out[r] = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
            }
        }
    }
}

template <int K_BLOCKS>
__global__ void tf_quant_x_nvfp4_bf_k(
    const __nv_bfloat16 *__restrict__ X,
    uint8_t *__restrict__ Xq,
    uint8_t *__restrict__ Xs_blk,
    float *__restrict__ Xs_tok,
    int R)
{
    int r = (int)blockIdx.x;
    if (r >= R) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const uint4 *row4 = reinterpret_cast<const uint4 *>(X + (size_t)r * (K_BLOCKS * 16)) + tid * 2;
    uint4 u0 = row4[0], u1 = row4[1];
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.y));
    float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.z));
    float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.w));
    float2 a4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.x));
    float2 a5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.y));
    float2 a6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.z));
    float2 a7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.w));
    float v[16] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y,
                   a4.x, a4.y, a5.x, a5.y, a6.x, a6.y, a7.x, a7.y};
    float b_amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(v[i]));

    float wm = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));

    float row_amax = wm;
    if constexpr (K_BLOCKS > 32) {
        __shared__ float s_wm[8];
        if (lane == 0) s_wm[warp] = wm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            for (int w = 0; w < (K_BLOCKS >> 5); ++w) m = fmaxf(m, s_wm[w]);
            s_wm[0] = m;
        }
        __syncthreads();
        row_amax = s_wm[0];
    }

    float g_scale = (row_amax > 0.f) ? (row_amax * (1.f / (6.f * 448.f))) : 1.f;
    if (tid == 0) Xs_tok[r] = g_scale;

    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    Xs_blk[(size_t)r * K_BLOCKS + tid] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;

    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(Xq + (size_t)r * (K_BLOCKS * 8) + tid * 8) = u;
}

template <typename OutT>
__device__ __forceinline__ OutT w4a4_cast_out(float v) {
    if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
        return __float2bfloat16(v);
    } else {
        return v;
    }
}

template <int M_PARTS, int EPI, int CHUNKS, typename OutT>
__device__ __forceinline__ void w4a4_step(
    int r0, int cnt, int first, int e, int nt, int N, int KG, int slots,
    int lane, int g, int t,
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const float *__restrict__ Xs_tok,
    const uint4 *__restrict__ blk,
    const float *__restrict__ scale_w,
    const int *__restrict__ members,
    OutT *__restrict__ out)
{
    int pr_g[CHUNKS];
    int xr_g[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int pos = r0 + c * 8 + g;
        if (pos < cnt) {
            int pr = __ldg(members + first + pos);
            pr_g[c] = pr;
            xr_g[c] = slots ? (pr / slots) : pr;
        } else {
            pr_g[c] = -1;
            xr_g[c] = 0;
        }
    }

    float dg[CHUNKS][4];
    float du[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;
        if constexpr (M_PARTS == 2) du[c][0] = du[c][1] = du[c][2] = du[c][3] = 0.f;
    }

    const uint4 *cg_base = blk;
    const uint4 *cu_base = blk + (size_t)KG * 32;
    const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + (size_t)M_PARTS * KG * 32);
    const uint32_t *su_base = sg_base + (size_t)KG * 16;

    int x_nbytes = KG * 32;
    int xs_nbytes = KG * 4;
    for (int kt = 0; kt < KG; ++kt) {
        uint4 wg = tf_common::ld_nc(cg_base + (size_t)kt * 32 + lane);
        uint32_t sfag = (t < 2) ? __ldg(sg_base + (size_t)kt * 16 + g + t * 8) : 0u;

        uint4 wu;
        uint32_t sfau = 0u;
        if constexpr (M_PARTS == 2) {
            wu = tf_common::ld_nc(cu_base + (size_t)kt * 32 + lane);
            sfau = (t < 2) ? __ldg(su_base + (size_t)kt * 16 + g + t * 8) : 0u;
        }

#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (pr_g[c] >= 0) {
                const uint8_t *xb = Xq + (size_t)xr_g[c] * x_nbytes + kt * 32;
                b0 = *reinterpret_cast<const uint32_t *>(xb + t * 4);
                b1 = *reinterpret_cast<const uint32_t *>(xb + 16 + t * 4);
                if (t == 0) {
                    sfb = *reinterpret_cast<const uint32_t *>(Xs_blk + (size_t)xr_g[c] * xs_nbytes + kt * 4);
                }
            }
            mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
            if constexpr (M_PARTS == 2) {
                mma_nvfp4_m16n8k64(du[c], wu.x, wu.y, wu.z, wu.w, b0, b1, sfau, sfb);
            }
        }
    }

    int row0 = nt * 16 + g;
    int row1 = row0 + 8;
    float sw0 = (M_PARTS == 2) ? __ldg(scale_w + e * 2 + 0) : __ldg(scale_w + e);
    float sw1 = (M_PARTS == 2) ? __ldg(scale_w + e * 2 + 1) : 0.f;

#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int p0 = r0 + c * 8 + t * 2;
        int p1 = p0 + 1;
        if (p0 < cnt) {
            int pr0 = __ldg(members + first + p0);
            int xr0 = slots ? (pr0 / slots) : pr0;
            float sx0 = __ldg(Xs_tok + xr0);
            if constexpr ((EPI == 2 || EPI == 3) && M_PARTS == 2) {
                float gv0 = dg[c][0] * sw0 * sx0, uv0 = du[c][0] * sw1 * sx0;
                float gv2 = dg[c][2] * sw0 * sx0, uv2 = du[c][2] * sw1 * sx0;
                out[(size_t)pr0 * N + row0] = w4a4_cast_out<OutT>((gv0 / (1.f + expf(-gv0))) * uv0);
                out[(size_t)pr0 * N + row1] = w4a4_cast_out<OutT>((gv2 / (1.f + expf(-gv2))) * uv2);
            } else {
                out[(size_t)pr0 * N + row0] = w4a4_cast_out<OutT>(dg[c][0] * sw0 * sx0);
                out[(size_t)pr0 * N + row1] = w4a4_cast_out<OutT>(dg[c][2] * sw0 * sx0);
            }
        }
        if (p1 < cnt) {
            int pr1 = __ldg(members + first + p1);
            int xr1 = slots ? (pr1 / slots) : pr1;
            float sx1 = __ldg(Xs_tok + xr1);
            if constexpr ((EPI == 2 || EPI == 3) && M_PARTS == 2) {
                float gv1 = dg[c][1] * sw0 * sx1, uv1 = du[c][1] * sw1 * sx1;
                float gv3 = dg[c][3] * sw0 * sx1, uv3 = du[c][3] * sw1 * sx1;
                out[(size_t)pr1 * N + row0] = w4a4_cast_out<OutT>((gv1 / (1.f + expf(-gv1))) * uv1);
                out[(size_t)pr1 * N + row1] = w4a4_cast_out<OutT>((gv3 / (1.f + expf(-gv3))) * uv3);
            } else {
                out[(size_t)pr1 * N + row0] = w4a4_cast_out<OutT>(dg[c][1] * sw0 * sx1);
                out[(size_t)pr1 * N + row1] = w4a4_cast_out<OutT>(dg[c][3] * sw0 * sx1);
            }
        }
    }
}

template <int M_PARTS, int EPI, int WARPS, typename OutT>
__global__ void __launch_bounds__(WARPS * 32)
w4a4_expert_kernel_c1(
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const float *__restrict__ Xs_tok,
    int slots,
    const uint4 *__restrict__ W,
    const float *__restrict__ scale_w,
    int KG, int NB,
    const int *__restrict__ items,
    const int *__restrict__ counts,
    const int *__restrict__ members,
    OutT *__restrict__ out,
    int N)
{
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int units = __ldg(counts) * NB;
    const int total_warps = gridDim.x * WARPS;
    for (int unit = (int)blockIdx.x * WARPS + (int)(threadIdx.x >> 5); unit < units; unit += total_warps) {
        int it = unit / NB;
        int nt = unit - it * NB;
        int e = __ldg(items + 3 * it);
        int first = __ldg(items + 3 * it + 1);
        int cnt = __ldg(items + 3 * it + 2);
        const uint4 *blk = W + ((size_t)e * NB + nt) * (size_t)KG * (M_PARTS * 36);
        w4a4_step<M_PARTS, EPI, 1, OutT>(0, cnt, first, e, nt, N, KG, slots, lane, g, t,
                                         Xq, Xs_blk, Xs_tok, blk, scale_w, members, out);
    }
}

template <int M_PARTS, int EPI, int WARPS, typename OutT>
__global__ void __launch_bounds__(WARPS * 32)
w4a4_expert_kernel(
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const float *__restrict__ Xs_tok,
    int slots,
    const uint4 *__restrict__ W,
    const float *__restrict__ scale_w,
    int KG, int NB,
    const int *__restrict__ items,
    const int *__restrict__ counts,
    const int *__restrict__ members,
    OutT *__restrict__ out,
    int N)
{
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int units = __ldg(counts) * NB;
    const int total_warps = gridDim.x * WARPS;
    for (int unit = (int)blockIdx.x * WARPS + (int)(threadIdx.x >> 5); unit < units; unit += total_warps) {
        int it = unit / NB;
        int nt = unit - it * NB;
        int e = __ldg(items + 3 * it);
        int first = __ldg(items + 3 * it + 1);
        int cnt = __ldg(items + 3 * it + 2);
        const uint4 *blk = W + ((size_t)e * NB + nt) * (size_t)KG * (M_PARTS * 36);
        int r0 = 0;
        while (r0 < cnt) {
            int rem = cnt - r0;
            if (rem <= 8) {
                w4a4_step<M_PARTS, EPI, 1, OutT>(r0, cnt, first, e, nt, N, KG, slots, lane, g, t,
                                                 Xq, Xs_blk, Xs_tok, blk, scale_w, members, out);
                r0 += 8;
            } else if (rem <= 16) {
                w4a4_step<M_PARTS, EPI, 2, OutT>(r0, cnt, first, e, nt, N, KG, slots, lane, g, t,
                                                 Xq, Xs_blk, Xs_tok, blk, scale_w, members, out);
                r0 += 16;
            } else {
                w4a4_step<M_PARTS, EPI, 4, OutT>(r0, cnt, first, e, nt, N, KG, slots, lane, g, t,
                                                 Xq, Xs_blk, Xs_tok, blk, scale_w, members, out);
                r0 += 32;
            }
        }
    }
}

__device__ __forceinline__ void p13_cp16(void *dst, const void *src) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sm), "l"(src));
}
__device__ __forceinline__ void p13_cp8(void *dst, const void *src) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(sm), "l"(src));
}
__device__ __forceinline__ void p13_cp4(void *dst, const void *src) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sm), "l"(src));
}
__device__ __forceinline__ void p13_cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N_WAIT>
__device__ __forceinline__ void p13_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N_WAIT));
}

template <int M_PARTS, int EPI, int WARPS, typename OutT>
__global__ void __launch_bounds__(WARPS * 32)
w4a4_prompt_kernel(
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const float *__restrict__ Xs_tok,
    int slots,
    const uint4 *__restrict__ W,
    const float *__restrict__ scale_w,
    int KG, int NB,
    const int *__restrict__ items,
    const int *__restrict__ counts,
    const int *__restrict__ members,
    OutT *__restrict__ out,
    int N)
{
    __shared__ int s_pr[64];
    __shared__ int s_xr[64];
    __shared__ float s_xt[64];
    __shared__ __align__(16) uint32_t s_xq[2][64][10];
    __shared__ __align__(16) uint32_t s_xsb[2][64];
    __shared__ __align__(16) uint4 s_wg[2][4][32];
    __shared__ __align__(16) uint4 s_wu[2][4][32];
    __shared__ __align__(16) uint32_t s_sfg[2][4][32];
    __shared__ __align__(16) uint32_t s_sfu[2][4][32];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp & 3;
    const int wm = warp >> 2;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_groups = (NB + 3) / 4;
    const int total_jobs = __ldg(counts) * n_groups;
    const int x_nbytes = KG * 32;
    const int xs_nbytes = KG * 4;

    for (int job = (int)blockIdx.x; job < total_jobs; job += (int)gridDim.x) {
        int it = job / n_groups;
        int ntg = job - it * n_groups;
        int nt = ntg * 4 + wn;
        bool valid_nt = (nt < NB);
        int e = __ldg(items + 3 * it);
        int first = __ldg(items + 3 * it + 1);
        int cnt = __ldg(items + 3 * it + 2);
        const uint4 *blk = valid_nt ? (W + ((size_t)e * NB + nt) * (size_t)KG * (M_PARTS * 36)) : nullptr;
        const uint4 *cg_base = blk;
        const uint4 *cu_base = blk + (size_t)KG * 32;
        const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + (size_t)M_PARTS * KG * 32);
        const uint32_t *su_base = sg_base + (size_t)KG * 16;

        float sw0 = (M_PARTS == 2) ? __ldg(scale_w + e * 2 + 0) : __ldg(scale_w + e);
        float sw1 = (M_PARTS == 2) ? __ldg(scale_w + e * 2 + 1) : 0.f;
        int row0 = nt * 16 + g;
        int row1 = row0 + 8;

        for (int r0 = 0; r0 < cnt; r0 += 64) {
            int rem = cnt - r0;
            bool two_chunk = (rem <= 32);
            int nc = two_chunk ? 2 : 4;
            int tok_base = two_chunk ? (wm * 16) : (wm * 32);

            if (tid < 64) {
                int pos = r0 + tid;
                int pr = (pos < cnt) ? __ldg(members + first + pos) : -1;
                int xr = (pr >= 0) ? (slots ? (pr / slots) : pr) : 0;
                s_pr[tid] = pr;
                s_xr[tid] = xr;
                s_xt[tid] = (pr >= 0) ? __ldg(Xs_tok + xr) : 0.f;
            }
            __syncthreads();

            float dg[4][4];
            float du[4][4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;
                if constexpr (M_PARTS == 2) du[c][0] = du[c][1] = du[c][2] = du[c][3] = 0.f;
            }

            int r_load = tid >> 2;
            int w2 = tid & 3;
            bool do_compute = valid_nt && (tok_base < rem);

            auto load_stage = [&](int st, int kt_idx) __attribute__((always_inline)) {
                if (s_pr[r_load] >= 0) {
                    p13_cp8(&s_xq[st][r_load][w2 * 2], Xq + (size_t)s_xr[r_load] * x_nbytes + kt_idx * 32 + w2 * 8);
                } else {
                    *reinterpret_cast<uint2 *>(&s_xq[st][r_load][w2 * 2]) = make_uint2(0u, 0u);
                }
                if (tid < 64) {
                    if (s_pr[tid] >= 0) {
                        p13_cp4(&s_xsb[st][tid], Xs_blk + (size_t)s_xr[tid] * xs_nbytes + kt_idx * 4);
                    } else {
                        s_xsb[st][tid] = 0u;
                    }
                }
                if (valid_nt) {
                    if constexpr (M_PARTS == 2) {
                        if (wm == 0) {
                            p13_cp16(&s_wg[st][wn][lane], cg_base + (size_t)kt_idx * 32 + lane);
                            if (t < 2) p13_cp4(&s_sfg[st][wn][lane], sg_base + (size_t)kt_idx * 16 + g + t * 8);
                            else s_sfg[st][wn][lane] = 0u;
                        } else {
                            p13_cp16(&s_wu[st][wn][lane], cu_base + (size_t)kt_idx * 32 + lane);
                            if (t < 2) p13_cp4(&s_sfu[st][wn][lane], su_base + (size_t)kt_idx * 16 + g + t * 8);
                            else s_sfu[st][wn][lane] = 0u;
                        }
                    } else {
                        if (wm == 0) {
                            p13_cp16(&s_wg[st][wn][lane], cg_base + (size_t)kt_idx * 32 + lane);
                            if (t < 2) p13_cp4(&s_sfg[st][wn][lane], sg_base + (size_t)kt_idx * 16 + g + t * 8);
                            else s_sfg[st][wn][lane] = 0u;
                        }
                    }
                }
            };

            load_stage(0, 0);
            p13_cp_commit();
            p13_cp_wait<0>();
            __syncthreads();

            for (int kt = 0; kt < KG; ++kt) {
                int cur = kt & 1;
                int nxt = cur ^ 1;
                if (kt + 1 < KG) {
                    load_stage(nxt, kt + 1);
                    p13_cp_commit();
                }

                if (do_compute) {
                    uint4 wg = s_wg[cur][wn][lane];
                    uint32_t sfag = s_sfg[cur][wn][lane];
                    uint4 wu;
                    uint32_t sfau = 0u;
                    if constexpr (M_PARTS == 2) {
                        wu = s_wu[cur][wn][lane];
                        sfau = s_sfu[cur][wn][lane];
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c >= nc || tok_base + c * 8 >= rem) break;
                        int tok = tok_base + c * 8 + g;
                        uint32_t b0 = s_xq[cur][tok][t];
                        uint32_t b1 = s_xq[cur][tok][4 + t];
                        uint32_t sfb = (t == 0) ? s_xsb[cur][tok] : 0u;
                        mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
                        if constexpr (M_PARTS == 2) {
                            mma_nvfp4_m16n8k64(du[c], wu.x, wu.y, wu.z, wu.w, b0, b1, sfau, sfb);
                        }
                    }
                }
                if (kt + 1 < KG) {
                    p13_cp_wait<0>();
                    __syncthreads();
                }
            }

            if (do_compute) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c >= nc || tok_base + c * 8 >= rem) break;
                    int p0_loc = tok_base + c * 8 + t * 2;
                    int p1_loc = p0_loc + 1;
                    int pr0 = s_pr[p0_loc];
                    int pr1 = s_pr[p1_loc];
                    if (pr0 >= 0) {
                        float sx0 = s_xt[p0_loc];
                        if constexpr ((EPI == 2 || EPI == 3) && M_PARTS == 2) {
                            float gv0 = dg[c][0] * sw0 * sx0, uv0 = du[c][0] * sw1 * sx0;
                            float gv2 = dg[c][2] * sw0 * sx0, uv2 = du[c][2] * sw1 * sx0;
                            out[(size_t)pr0 * N + row0] = w4a4_cast_out<OutT>((gv0 / (1.f + expf(-gv0))) * uv0);
                            out[(size_t)pr0 * N + row1] = w4a4_cast_out<OutT>((gv2 / (1.f + expf(-gv2))) * uv2);
                        } else {
                            out[(size_t)pr0 * N + row0] = w4a4_cast_out<OutT>(dg[c][0] * sw0 * sx0);
                            out[(size_t)pr0 * N + row1] = w4a4_cast_out<OutT>(dg[c][2] * sw0 * sx0);
                        }
                    }
                    if (pr1 >= 0) {
                        float sx1 = s_xt[p1_loc];
                        if constexpr ((EPI == 2 || EPI == 3) && M_PARTS == 2) {
                            float gv1 = dg[c][1] * sw0 * sx1, uv1 = du[c][1] * sw1 * sx1;
                            float gv3 = dg[c][3] * sw0 * sx1, uv3 = du[c][3] * sw1 * sx1;
                            out[(size_t)pr1 * N + row0] = w4a4_cast_out<OutT>((gv1 / (1.f + expf(-gv1))) * uv1);
                            out[(size_t)pr1 * N + row1] = w4a4_cast_out<OutT>((gv3 / (1.f + expf(-gv3))) * uv3);
                        } else {
                            out[(size_t)pr1 * N + row0] = w4a4_cast_out<OutT>(dg[c][1] * sw0 * sx1);
                            out[(size_t)pr1 * N + row1] = w4a4_cast_out<OutT>(dg[c][3] * sw0 * sx1);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}


extern "C" int qwen4_tf_moe_prepare(int layer, unsigned char *gw, unsigned char *gs, float *gts,
                                    unsigned char *uw, unsigned char *us, float *uts,
                                    unsigned char *dw, unsigned char *ds, float *dts) {
    if (layer < 0 || layer >= 40) return 1;
    if (g_layer[layer].ready) return 0;
    if (g_moe_w4a4 < 0) {
        const char *e = getenv("QWEN4_MOE_W4A4");
        int v = e ? atoi(e) : 0;
        g_moe_w4a4 = (v >= 0 && v <= 2) ? v : 0;
    }
    if (tf_moe_buf()) return 2;
    extern int brane_layer_experts(int li);
    int n_exp = brane_layer_experts(layer);
    size_t gu = (size_t)n_exp * (kI / 32) * (kH / 32) * 2 * 144 * 4;
    size_t dn = (size_t)n_exp * (kH / 32) * (kI / 32) * 1 * 144 * 4;
    TfLayer *L = &g_layer[layer];
    if (cudaMalloc(&L->gu, gu) != cudaSuccess) return 3;
    if (cudaMalloc(&L->dn, dn) != cudaSuccess) return 3;
    if (cudaMalloc(&L->scale_gu, kE * 2 * sizeof(float)) != cudaSuccess) return 3;
    L->dts = dts;
    if (g_moe_w4a4 == 1) {
        tf_pack_w4a4_experts<<<dim3(kH / 64, kI / 16, n_exp), 48>>>(gw, gs, L->gu, kI, kH, 2, 0);
        tf_pack_w4a4_experts<<<dim3(kH / 64, kI / 16, n_exp), 48>>>(uw, us, L->gu, kI, kH, 2, 1);
        tf_pack_w4a4_experts<<<dim3(kI / 64, kH / 16, n_exp), 48>>>(dw, ds, L->dn, kH, kI, 1, 0);
    } else if (g_moe_w4a4 == 2) {
        tf_pack_w4a4_experts<<<dim3(kH / 64, kI / 16, n_exp), 48>>>(gw, gs, L->gu, kI, kH, 2, 0);
        tf_pack_w4a4_experts<<<dim3(kH / 64, kI / 16, n_exp), 48>>>(uw, us, L->gu, kI, kH, 2, 1);
        tf_pack_fp4_experts<<<dim3(kI / 32, kH / 32, n_exp), 144>>>(dw, ds, L->dn, kH, kI, 0, kI, 1, 0);
    } else {
        tf_pack_fp4_experts<<<dim3(kH / 32, kI / 32, n_exp), 144>>>(gw, gs, L->gu, kI, kH, 0, kH, 2, 0);
        tf_pack_fp4_experts<<<dim3(kH / 32, kI / 32, n_exp), 144>>>(uw, us, L->gu, kI, kH, 0, kH, 2, 1);
        tf_pack_fp4_experts<<<dim3(kI / 32, kH / 32, n_exp), 144>>>(dw, ds, L->dn, kH, kI, 0, kI, 1, 0);
    }
    tf_interleave_scales<<<1, n_exp>>>(gts, uts, L->scale_gu);
    cudaDeviceSynchronize();
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        fprintf(stderr, "TF_MOE pack %d %s\n", layer, cudaGetErrorString(e));
        return 4;
    }
    L->ready = 1;
    const char *tag = (g_moe_w4a4 == 1) ? "TF_MOE_W4A4" : ((g_moe_w4a4 == 2) ? "TF_MOE_W4A4_HYBRID" : "TF_MOE");
    fprintf(stderr, "%s pack %d\n", tag, layer);
    return 0;
}

extern "C" int qwen4_tf_moe_shared(
    int layer, const float *x, const int *ids, const float *topw,
    const float *shared, const float *sig, float *y, int M)
{
    if (M < 1 || M > kMaxM || !g_layer[layer].ready) return 1;
    TfLayer *L = &g_layer[layer];
    if (g_moe_w4a4 == 1) {
        tf_sched(ids, M);
        tf_quant_x_nvfp4_k<kH / 16><<<M, kH / 16, 0, cudaStreamPerThread>>>(x, g_w4_xq, g_w4_xsb, g_w4_xst, M);
        if (M <= 8) {
            w4a4_expert_kernel_c1<2, 2, 4, float><<<512, 128, 0, cudaStreamPerThread>>>(
                g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
                reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
                kH / 64, kI / 16, g_items, g_nitem, g_members, g_w4_inter, kI);
            tf_quant_x_nvfp4_k<kI / 16><<<M * kTop, kI / 16, 0, cudaStreamPerThread>>>(
                g_w4_inter, g_w4_iq, g_w4_isb, g_w4_ist, M * kTop);
            w4a4_expert_kernel_c1<1, 0, 4, float><<<1024, 128, 0, cudaStreamPerThread>>>(
                g_w4_iq, g_w4_isb, g_w4_ist, 0,
                reinterpret_cast<const uint4 *>(L->dn), L->dts,
                kI / 64, kH / 16, g_items, g_nitem, g_members, g_down, kH);
            tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                g_down, topw, shared, sig, y, M, kH);
        } else if (M <= 64) {
            w4a4_expert_kernel<2, 2, 4, float><<<512, 128, 0, cudaStreamPerThread>>>(
                g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
                reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
                kH / 64, kI / 16, g_items, g_nitem, g_members, g_w4_inter, kI);
            tf_quant_x_nvfp4_k<kI / 16><<<M * kTop, kI / 16, 0, cudaStreamPerThread>>>(
                g_w4_inter, g_w4_iq, g_w4_isb, g_w4_ist, M * kTop);
            w4a4_expert_kernel<1, 0, 4, float><<<1024, 128, 0, cudaStreamPerThread>>>(
                g_w4_iq, g_w4_isb, g_w4_ist, 0,
                reinterpret_cast<const uint4 *>(L->dn), L->dts,
                kI / 64, kH / 16, g_items, g_nitem, g_members, g_down, kH);
            tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                g_down, topw, shared, sig, y, M, kH);
        } else {
            int gu_grid = M >= 4096 ? 4096 : (M >= 2048 ? 2048 : 1024);
            int dn_grid = M >= 4096 ? 8192 : (M >= 2048 ? 4096 : 2048);
            w4a4_prompt_kernel<2, 3, 8, __nv_bfloat16><<<gu_grid, 256, 0, cudaStreamPerThread>>>(
                g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
                reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
                kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
            tf_quant_x_nvfp4_bf_k<kI / 16><<<M * kTop, kI / 16, 0, cudaStreamPerThread>>>(
                g_inter, g_w4_iq, g_w4_isb, g_w4_ist, M * kTop);
            __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
            w4a4_prompt_kernel<1, 0, 8, __nv_bfloat16><<<dn_grid, 256, 0, cudaStreamPerThread>>>(
                g_w4_iq, g_w4_isb, g_w4_ist, 0,
                reinterpret_cast<const uint4 *>(L->dn), L->dts,
                kI / 64, kH / 16, g_items, g_nitem, g_members, down_bf, kH);
            tf_slot_sum_bf_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                down_bf, topw, shared, sig, y, M, kH);
        }
        return (int)cudaGetLastError();
    }
    if (g_moe_w4a4 == 2) {
        tf_sched(ids, M);
        tf_quant_x_nvfp4_k<kH / 16><<<M, kH / 16, 0, cudaStreamPerThread>>>(x, g_w4_xq, g_w4_xsb, g_w4_xst, M);
        if (M <= 8) {
            w4a4_expert_kernel_c1<2, 3, 4, __nv_bfloat16><<<512, 128, 0, cudaStreamPerThread>>>(
                g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
                reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
                kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
        } else {
            w4a4_expert_kernel<2, 3, 4, __nv_bfloat16><<<512, 128, 0, cudaStreamPerThread>>>(
                g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
                reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
                kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
        }
        const int KGd = kI / 32, NBd = kH / 32;
        if (M <= 8) {
            int dn = M <= 1 ? 512 : 1024;
            tf_nvfp4_experts::nvfp4_expert_waves<1, 0, 1><<<dn, 32, 0, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                g_down, kH, 0.f, -1);
            tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_down, topw, shared, sig, y, M, kH);
        } else if (M < 64) {
            tf_nvfp4_experts::nvfp4_expert_kernel<1, 0, 4><<<4096, 128, 0, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                g_down, kH, 0.f, -1);
            tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_down, topw, shared, sig, y, M, kH);
        } else {
            int nbtd = (NBd + 8 - 1) / 8;
            __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
            tf_nvfp4_prompt_down<<<512 * nbtd, 256, 34816, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                down_bf, kH, 0.f, -1);
            tf_slot_sum_bf_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(down_bf, topw, shared, sig, y, M, kH);
        }
        return (int)cudaGetLastError();
    }
    tf_f32_bf<<<(M * kH + 255) / 256, 256, 0, cudaStreamPerThread>>>(x, g_xbf, M * kH);
    tf_sched(ids, M);
    const int slots = kTop;
    float limit = 0.f;
    int skip = -1;
    if (M < 64) {
        const int KG = kH / 32, NB = kI / 32;
        const int KGd = kI / 32, NBd = kH / 32;
        if (M <= 8) {
            int up = M <= 1 ? 128 : 256;
            int dn = M <= 1 ? 512 : 1024;
            tf_nvfp4_experts::nvfp4_expert_waves<2, 2, 1><<<up, 32, 0, cudaStreamPerThread>>>(
                g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
                g_members, g_inter, kI, limit, skip);
            tf_nvfp4_experts::nvfp4_expert_waves<1, 0, 1><<<dn, 32, 0, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                g_down, kH, 0.f, -1);
        } else {
            static int m32_mode = -1;
            if (m32_mode < 0) {
                const char *e = getenv("QWEN4_MOE_M32");
                m32_mode = e ? atoi(e) : 0;
            }
            if (m32_mode == 1) {
                tf_nvfp4_experts::nvfp4_expert_waves<2, 2, 1><<<512, 32, 0, cudaStreamPerThread>>>(
                    g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
                    g_members, g_inter, kI, limit, skip);
                tf_nvfp4_experts::nvfp4_expert_waves<1, 0, 1><<<2048, 32, 0, cudaStreamPerThread>>>(
                    g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem,
                    g_members, g_down, kH, 0.f, -1);
            } else if (m32_mode == 2) {
                tf_nvfp4_experts::nvfp4_expert_waves<2, 2, 4><<<256, 128, 0, cudaStreamPerThread>>>(
                    g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
                    g_members, g_inter, kI, limit, skip);
                tf_nvfp4_experts::nvfp4_expert_waves<1, 0, 4><<<1024, 128, 0, cudaStreamPerThread>>>(
                    g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem,
                    g_members, g_down, kH, 0.f, -1);
            } else if (m32_mode == 3) {
                int nbt = (NB + 4 - 1) / 4;
                int nbtd = (NBd + 8 - 1) / 8;
                tf_nvfp4_fact_swiglu<<<512 * nbt, 128, 34816, cudaStreamPerThread>>>(
                    g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
                    g_members, g_inter, kI, limit, skip);
                tf_nvfp4_fact_down_f32<<<512 * nbtd, 256, 34816, cudaStreamPerThread>>>(
                    g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem,
                    g_members, g_down, kH, 0.f, -1);
            } else {
                tf_nvfp4_experts::nvfp4_expert_kernel<2, 2, 4><<<1024, 128, 0, cudaStreamPerThread>>>(
                    g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
                    g_members, g_inter, kI, limit, skip);
                tf_nvfp4_experts::nvfp4_expert_kernel<1, 0, 4><<<4096, 128, 0, cudaStreamPerThread>>>(
                    g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem,
                    g_members, g_down, kH, 0.f, -1);
            }
        }
        tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_down, topw, shared, sig, y, M, kH);
    } else {
        static int use_fact = -1;
        if (use_fact < 0) {
            const char *e = getenv("QWEN4_MOE_FACT");
            use_fact = (e && e[0] == '1') ? 1 : 0;
        }
        const int KG = kH / 32, NB = kI / 32;
        int nbt = (NB + 4 - 1) / 4;
        tf_nvfp4_prompt_swiglu<<<512 * nbt, 128, 34816, cudaStreamPerThread>>>(
            g_xbf, kH, slots, reinterpret_cast<const uint4 *>(L->gu), L->scale_gu, KG, NB, g_items, g_nitem,
            g_members, g_inter, kI, limit, skip);
        const int KGd = kI / 32, NBd = kH / 32;
        int nbtd = (NBd + 8 - 1) / 8;
        if (use_fact) {
            tf_nvfp4_fact_down_f32<<<512 * nbtd, 256, 34816, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                g_down, kH, 0.f, -1);
            tf_slot_sum_add_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_down, topw, shared, sig, y, M, kH);
        } else {
            __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
            tf_nvfp4_prompt_down<<<512 * nbtd, 256, 34816, cudaStreamPerThread>>>(
                g_inter, kI, 0, reinterpret_cast<const uint4 *>(L->dn), L->dts, KGd, NBd, g_items, g_nitem, g_members,
                down_bf, kH, 0.f, -1);
            tf_slot_sum_bf_shared_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(down_bf, topw, shared, sig, y, M, kH);
        }
    }
    return (int)cudaGetLastError();
}

/* Sprint 3B: pipelined sparse-attention variants of the existing fn_attn_fused
   (fn_attn_fused = attn_chunks<1, true, true>). ONE=false uses one buffer per
   (keys then values) with concurrent double-buffering; NB=2 prefetches the
   next tile's keys and values in flight. FUSE=true: merges a row's chunks in
   place, bf16 OUT in PO's place. */
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_k1(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
    float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
    const int* __restrict__ SPR, int H, int HK, int G, int CH,
    float SCALE, int IDW, int QSA) {
    attn_chunks<1, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR,
                                H, HK, G, CH, 1, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_nb2(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
    float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
    const int* __restrict__ SPR, int H, int HK, int G, int CH,
    float SCALE, int IDW, int QSA) {
    attn_chunks<2, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR,
                                H, HK, G, CH, 1, SCALE, IDW, QSA);
}



__global__ void __launch_bounds__(256)
tf_quant_x_nvfp4_bf_8w_k(
    const __nv_bfloat16 *__restrict__ X,
    uint8_t *__restrict__ Xq,
    uint8_t *__restrict__ Xs_blk,
    float *__restrict__ Xs_tok,
    int R)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int r = (int)blockIdx.x * 8 + warp;
    if (r >= R) return;
    const uint4 *row4 = reinterpret_cast<const uint4 *>(X + (size_t)r * 512) + lane * 2;
    uint4 u0 = row4[0], u1 = row4[1];
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.x));
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.y));
    float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.z));
    float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u0.w));
    float2 a4 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.x));
    float2 a5 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.y));
    float2 a6 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.z));
    float2 a7 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u1.w));
    float v[16] = {a0.x, a0.y, a1.x, a1.y, a2.x, a2.y, a3.x, a3.y,
                   a4.x, a4.y, a5.x, a5.y, a6.x, a6.y, a7.x, a7.y};
    float b_amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(v[i]));
    float row_amax = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));

    float g_scale = (row_amax > 0.f) ? (row_amax * (1.f / (6.f * 448.f))) : 1.f;
    if (lane == 0) Xs_tok[r] = g_scale;

    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    Xs_blk[(size_t)r * 32 + lane] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;

    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(Xq + (size_t)r * 256 + lane * 8) = u;
}

__global__ void __launch_bounds__(128)
tf_quant_x_moe_all_k(
    const float *__restrict__ X,
    uint8_t *__restrict__ Xq_nv4,
    uint8_t *__restrict__ Xs_blk,
    float *__restrict__ Xs_tok,
    __nv_bfloat16 *__restrict__ X_bf16,
    uint8_t *__restrict__ Xq_fp8,
    float *__restrict__ Xs_fp8,
    const float *__restrict__ gatew,
    float *__restrict__ sig_out,
    int R)
{
    const int r = (int)blockIdx.x;
    if (r >= R) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4 *row4 = reinterpret_cast<const float4 *>(X + (size_t)r * 2048) + tid * 4;
    float4 f0 = row4[0], f1 = row4[1], f2 = row4[2], f3 = row4[3];
    float v[16] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                   f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w};

    // 1. Write BF16 router input
    uint4 bf_u0, bf_u1;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 p3 = __floats2bfloat162_rn(v[6], v[7]);
    __nv_bfloat162 p4 = __floats2bfloat162_rn(v[8], v[9]);
    __nv_bfloat162 p5 = __floats2bfloat162_rn(v[10], v[11]);
    __nv_bfloat162 p6 = __floats2bfloat162_rn(v[12], v[13]);
    __nv_bfloat162 p7 = __floats2bfloat162_rn(v[14], v[15]);
    bf_u0 = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1),
                       *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));
    bf_u1 = make_uint4(*reinterpret_cast<uint32_t*>(&p4), *reinterpret_cast<uint32_t*>(&p5),
                       *reinterpret_cast<uint32_t*>(&p6), *reinterpret_cast<uint32_t*>(&p7));
    uint4 *bf_dst = reinterpret_cast<uint4 *>(X_bf16 + (size_t)r * 2048) + tid * 2;
    bf_dst[0] = bf_u0;
    bf_dst[1] = bf_u1;

    float b_amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(v[i]));
    float wm = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));

    __shared__ float s_wm[4];
    __shared__ float s_dot[4];
    const float4 *gw4 = reinterpret_cast<const float4 *>(gatew) + tid * 4;
    float4 g0 = gw4[0], g1 = gw4[1], g2 = gw4[2], g3 = gw4[3];
    float d = v[0]*g0.x + v[1]*g0.y + v[2]*g0.z + v[3]*g0.w
            + v[4]*g1.x + v[5]*g1.y + v[6]*g1.z + v[7]*g1.w
            + v[8]*g2.x + v[9]*g2.y + v[10]*g2.z + v[11]*g2.w
            + v[12]*g3.x + v[13]*g3.y + v[14]*g3.z + v[15]*g3.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) d += __shfl_down_sync(0xffffffffu, d, off);

    if (lane == 0) {
        s_wm[warp] = wm;
        s_dot[warp] = d;
    }
    __syncthreads();
    if (tid == 0) {
        float m = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
        s_wm[0] = m;
        sig_out[r] = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
    }
    __syncthreads();
    float row_amax = s_wm[0];

    // 2. Write FP8 se_gu input
    float fp8_sc = (row_amax > 0.f) ? (row_amax * (1.f / 448.f)) : 1.f;
    if (tid == 0) Xs_fp8[r] = fp8_sc;
    float fp8_inv = 1.f / fp8_sc;
    uint8_t q8[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        q8[i] = (uint8_t)__nv_cvt_float_to_fp8(v[i] * fp8_inv, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint4 *>(Xq_fp8 + (size_t)r * 2048 + tid * 16) = *reinterpret_cast<const uint4 *>(q8);

    // 3. Write NVFP4 routed-expert input
    float g_scale = fp8_sc * (1.f / 6.f);
    if (tid == 0) Xs_tok[r] = g_scale;
    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    Xs_blk[(size_t)r * 128 + tid] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;
    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(Xq_nv4 + (size_t)r * 1024 + tid * 8) = u;
}

extern "C" int qwen4_tf_moe_prep_all(
    int layer, const float *x, const float *gatew, float *sig,
    __nv_bfloat16 *x_bf16, unsigned char *xq_fp8, float *xs_fp8, int M)
{
    if (layer < 0 || layer >= 40 || M < 64 || M > kMaxM || !g_layer[layer].ready || g_moe_w4a4 != 1) return 1;
    tf_quant_x_moe_all_k<<<M, 128, 0, cudaStreamPerThread>>>(
        x, g_w4_xq, g_w4_xsb, g_w4_xst, x_bf16, xq_fp8, xs_fp8, gatew, sig, M);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_tf_moe_shared_bf_prepped(
    int layer, const int *ids, const float *topw,
    const __nv_bfloat16 *shared_bf, const float *sh_as, const float *sh_bs,
    const float *sig, float *y, int M)
{
    if (layer < 0 || layer >= 40 || M < 64 || M > kMaxM || !g_layer[layer].ready || g_moe_w4a4 != 1) return 1;
    TfLayer *L = &g_layer[layer];
    tf_sched(ids, M);
    int gu_grid = M >= 4096 ? 4096 : (M >= 2048 ? 2048 : 1024);
    int dn_grid = M >= 4096 ? 8192 : (M >= 2048 ? 4096 : 2048);
    w4a4_prompt_kernel<2, 3, 8, __nv_bfloat16><<<gu_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
        reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
        kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
    int R = M * kTop;
    tf_quant_x_nvfp4_bf_8w_k<<<(R + 7) / 8, 256, 0, cudaStreamPerThread>>>(
        g_inter, g_w4_iq, g_w4_isb, g_w4_ist, R);
    __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
    w4a4_prompt_kernel<1, 0, 8, __nv_bfloat16><<<dn_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_iq, g_w4_isb, g_w4_ist, 0,
        reinterpret_cast<const uint4 *>(L->dn), L->dts,
        kI / 64, kH / 16, g_items, g_nitem, g_members, down_bf, kH);
    tf_slot_sum_bf_shared_bf_scaled_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        down_bf, topw, shared_bf, sh_as, sh_bs, sig, y, M, kH);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_tf_moe_shared_bf_gw(
    int layer, const float *x, const int *ids, const float *topw,
    const __nv_bfloat16 *shared_bf, const float *sh_as, const float *sh_bs,
    const float *gatew, float *sig, float *y, int M)
{
    if (layer < 0 || layer >= 40 || M < 64 || M > kMaxM || !g_layer[layer].ready || g_moe_w4a4 != 1) return 1;
    TfLayer *L = &g_layer[layer];
    tf_sched(ids, M);
    tf_quant_x_nvfp4_k<kH / 16><<<M, kH / 16, 0, cudaStreamPerThread>>>(x, g_w4_xq, g_w4_xsb, g_w4_xst, M, gatew, sig);
    int gu_grid = M >= 4096 ? 4096 : (M >= 2048 ? 2048 : 1024);
    int dn_grid = M >= 4096 ? 8192 : (M >= 2048 ? 4096 : 2048);
    w4a4_prompt_kernel<2, 3, 8, __nv_bfloat16><<<gu_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
        reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
        kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
    tf_quant_x_nvfp4_bf_8w_k<<<(M * kTop + 7) / 8, 256, 0, cudaStreamPerThread>>>(
        g_inter, g_w4_iq, g_w4_isb, g_w4_ist, M * kTop);
    __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
    w4a4_prompt_kernel<1, 0, 8, __nv_bfloat16><<<dn_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_iq, g_w4_isb, g_w4_ist, 0,
        reinterpret_cast<const uint4 *>(L->dn), L->dts,
        kI / 64, kH / 16, g_items, g_nitem, g_members, down_bf, kH);
    tf_slot_sum_bf_shared_bf_scaled_f4<<<(M * (kH / 4) + 256 - 1) / 256, 256, 0, cudaStreamPerThread>>>(
        down_bf, topw, shared_bf, sh_as, sh_bs, sig, y, M, kH);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_tf_moe_shared_bf(
    int layer, const float *x, const int *ids, const float *topw,
    const __nv_bfloat16 *shared_bf, const float *sh_as, const float *sh_bs,
    const float *sig, float *y, int M)
{
    if (layer < 0 || layer >= 40 || M < 64 || M > kMaxM || !g_layer[layer].ready || g_moe_w4a4 != 1) return 1;
    TfLayer *L = &g_layer[layer];
    tf_sched(ids, M);
    tf_quant_x_nvfp4_k<kH / 16><<<M, kH / 16, 0, cudaStreamPerThread>>>(x, g_w4_xq, g_w4_xsb, g_w4_xst, M);
    int gu_grid = M >= 4096 ? 4096 : (M >= 2048 ? 2048 : 1024);
    int dn_grid = M >= 4096 ? 8192 : (M >= 2048 ? 4096 : 2048);
    w4a4_prompt_kernel<2, 3, 8, __nv_bfloat16><<<gu_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_xq, g_w4_xsb, g_w4_xst, kTop,
        reinterpret_cast<const uint4 *>(L->gu), L->scale_gu,
        kH / 64, kI / 16, g_items, g_nitem, g_members, g_inter, kI);
    tf_quant_x_nvfp4_bf_8w_k<<<(M * kTop + 7) / 8, 256, 0, cudaStreamPerThread>>>(
        g_inter, g_w4_iq, g_w4_isb, g_w4_ist, M * kTop);
    __nv_bfloat16 *down_bf = reinterpret_cast<__nv_bfloat16 *>(g_down);
    w4a4_prompt_kernel<1, 0, 8, __nv_bfloat16><<<dn_grid, 256, 0, cudaStreamPerThread>>>(
        g_w4_iq, g_w4_isb, g_w4_ist, 0,
        reinterpret_cast<const uint4 *>(L->dn), L->dts,
        kI / 64, kH / 16, g_items, g_nitem, g_members, down_bf, kH);
    tf_slot_sum_bf_shared_bf_scaled_f4<<<(M * (kH / 4) + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        down_bf, topw, shared_bf, sh_as, sh_bs, sig, y, M, kH);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_tf_moe(int layer, const float *x, const int *ids, const float *topw, float *y, int M) {
    return qwen4_tf_moe_shared(layer, x, ids, topw, nullptr, nullptr, y, M);
}


__global__ void __launch_bounds__(128, 4)
fn_attn_qsa_g8_pipe_k(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ KC,
    const __nv_bfloat16* __restrict__ VC,
    __nv_bfloat16* __restrict__ OUT,
    const int* __restrict__ IDS)
{
    extern __shared__ __align__(16) unsigned char smem_g8[];
    typedef __nv_bfloat16 Row[264];
    Row* qs = reinterpret_cast<Row*>(smem_g8);            // [8][264]  = 4224 B
    Row* tiles_kv = qs + 8;                                // [32][264] = 16896 B
    __nv_bfloat16 (*ps)[40] = reinterpret_cast<__nv_bfloat16 (*)[40]>(tiles_kv + 32); // [8][40] = 640 B

    __shared__ float red_m[4][8], red_l[4][8];
    __shared__ int key_ids[32];

    const int r = (int)blockIdx.x;
    const int hk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int n = IDS[(size_t)r * 2052 + 2051];
    if (n <= 0) return;
    const int n_it = (n + 31) >> 5;

    for (int e = tid; e < 8 * (256 / 8); e += 128) {
        const int i = e >> 5;
        const int v = e & 31;
        qmm_frag::cp16(&qs[i][v * 8], Q + ((long long)r * 16 + hk * 8 + i) * 256 + v * 8);
    }

    auto load_one = [&](const __nv_bfloat16* src) {
        for (int e = tid; e < 32 * (256 / 8); e += 128) {
            const int k = e >> 5;
            const int v = e & 31;
            const int key = key_ids[k];
            qmm_frag::cp16z(&tiles_kv[k][v * 8], src + ((long long)(key >= 0 ? key : 0) * 2 + hk) * 256 + v * 8, key >= 0);
        }
        qmm_frag::commit();
    };

    float m0 = -INFINITY;
    float l0 = 0.0f;
    float o[8][4] = {};

    for (int it = 0; it < n_it; ++it) {
        if (tid < 32) {
            int ki = (it << 5) + tid;
            key_ids[tid] = (ki < n) ? IDS[(size_t)r * 2052 + ki] : -1;
        }
        __syncthreads();
        load_one(KC);
        qmm_frag::wait<0>();
        __syncthreads();

        float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int ks = 0; ks < 16; ks += 2) {
            uint32_t a0[4], a1[4], b[4];
            qmm_frag::ldmatrix4(a0, &qs[lane & 7][ks * 16 + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(a1, &qs[lane & 7][(ks + 1) * 16 + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(b, &tiles_kv[warp * 8 + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
            qmm_frag::mma(sc, a0, b[0], b[1]);
            qmm_frag::mma(sc, a1, b[2], b[3]);
        }

        const int k0 = key_ids[warp * 8 + 2 * t];
        const int k1 = key_ids[warp * 8 + 2 * t + 1];
        __syncthreads();
        load_one(VC);

        sc[0] = (k0 >= 0) ? __fmul_rn(sc[0], 0.0625f) : -INFINITY;
        sc[1] = (k1 >= 0) ? __fmul_rn(sc[1], 0.0625f) : -INFINITY;
        float tile_m = fmaxf(sc[0], sc[1]);
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
        if (t == 0) red_m[warp][g] = tile_m;
        __syncthreads();

        const float tm = fmaxf(fmaxf(red_m[0][g], red_m[1][g]), fmaxf(red_m[2][g], red_m[3][g]));
        const bool active = (tm != -INFINITY);
        const float next_m = active ? fmaxf(m0, tm) : m0;
        const float alpha = active ? ((m0 == -INFINITY) ? 0.0f : tf_exp(__fsub_rn(m0, next_m))) : 1.0f;
        const float p0 = (sc[0] == -INFINITY) ? 0.0f : tf_exp(__fsub_rn(sc[0], next_m));
        const float p1 = (sc[1] == -INFINITY) ? 0.0f : tf_exp(__fsub_rn(sc[1], next_m));
        ps[g][warp * 8 + 2 * t] = __float2bfloat16_rn(p0);
        ps[g][warp * 8 + 2 * t + 1] = __float2bfloat16_rn(p1);

        float row_s = __fadd_rn(p0, p1);
        row_s = __fadd_rn(row_s, __shfl_xor_sync(0xffffffffu, row_s, 1));
        row_s = __fadd_rn(row_s, __shfl_xor_sync(0xffffffffu, row_s, 2));
        if (t == 0) red_l[warp][g] = row_s;

        qmm_frag::wait<0>();
        __syncthreads();

        const float sum_l = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][g], red_l[1][g]), red_l[2][g]), red_l[3][g]);
        l0 = __fmaf_rn(l0, alpha, sum_l);
        m0 = next_m;

#pragma unroll
        for (int q = 0; q < 8; ++q) {
            o[q][0] = __fmul_rn(o[q][0], alpha);
            o[q][1] = __fmul_rn(o[q][1], alpha);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[lane & 7][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];
                ldmatrix4t(b, &tiles_kv[ks * 16 + (lane & 15)][warp * 64 + q * 8 + (lane >> 4) * 8]);
                qmm_frag::mma(o[q], a, b[0], b[1]);
                qmm_frag::mma(o[q + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();
    }

    const long long out_row = ((long long)r * 16 + hk * 8 + g) * 256;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        OUT[out_row + warp * 64 + q * 8 + 2 * t] = __float2bfloat16_rn(__fdiv_rn(o[q][0], l0));
        OUT[out_row + warp * 64 + q * 8 + 2 * t + 1] = __float2bfloat16_rn(__fdiv_rn(o[q][1], l0));
    }
}

__global__ void qsa_sigmoid_mul_quant_fp8_bf_k(
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ y_bf,
    unsigned char* __restrict__ out_xq,
    float* __restrict__ out_xs,
    int M)
{
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* g_row = gate + (size_t)m * 4096;
    const __nv_bfloat16* y_row = y_bf + (size_t)m * 4096;
    float vals[16];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = i * 1024 + tid * 4;
        float4 gv = *reinterpret_cast<const float4*>(g_row + base);
        uint2 yu = *reinterpret_cast<const uint2*>(y_row + base);
        float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yu.x));
        float2 y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yu.y));
        float v0 = (1.f / (1.f + expf(-gv.x))) * y0.x;
        float v1 = (1.f / (1.f + expf(-gv.y))) * y0.y;
        float v2 = (1.f / (1.f + expf(-gv.z))) * y1.x;
        float v3 = (1.f / (1.f + expf(-gv.w))) * y1.y;
        vals[i * 4 + 0] = v0;
        vals[i * 4 + 1] = v1;
        vals[i * 4 + 2] = v2;
        vals[i * 4 + 3] = v3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        if (lane == 0) {
            float sc = (mv > 0.f) ? (mv * (1.f / 448.f)) : 1.f;
            sm[0] = sc;
            out_xs[m] = sc;
        }
    }
    __syncthreads();
    float inv = 1.f / sm[0];
    unsigned char* dst = out_xq + (size_t)m * 4096;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = i * 1024 + tid * 4;
        unsigned char qb[4];
        qb[0] = (unsigned char)__nv_cvt_float_to_fp8(vals[i * 4 + 0] * inv, __NV_SATFINITE, __NV_E4M3);
        qb[1] = (unsigned char)__nv_cvt_float_to_fp8(vals[i * 4 + 1] * inv, __NV_SATFINITE, __NV_E4M3);
        qb[2] = (unsigned char)__nv_cvt_float_to_fp8(vals[i * 4 + 2] * inv, __NV_SATFINITE, __NV_E4M3);
        qb[3] = (unsigned char)__nv_cvt_float_to_fp8(vals[i * 4 + 3] * inv, __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t*>(dst + base) = *reinterpret_cast<const uint32_t*>(qb);
    }
}

static int tf_qsa_buf(void) {
    if (g_qsa_buf) return 0;
    size_t tok = 262208;
    if (cudaMalloc(&g_qbf, (size_t)kMaxM * 16 * 256 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_ybf, (size_t)kMaxM * 16 * 256 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_kmaj, tok * 2 * 256 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_vmaj, tok * 2 * 256 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_pos, (size_t)kMaxM * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_nkeys, (size_t)kMaxM * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_spr, (size_t)kMaxM * sizeof(int)) != cudaSuccess) return 1;
    auto *fn = tf_prefill_attention::hpattn_kernel<256, 8, 2, 2>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(fn_attn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(fn_attn_fused_k1, cudaFuncAttributeMaxDynamicSharedMemorySize, 43520);
    cudaFuncSetAttribute(fn_attn_fused_nb2, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(fn_attn_qsa_g8_pipe_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 21760);
    g_hp_ready = 1;
    g_qsa_buf = 1;
    fprintf(stderr, "TF_QSA ready\n");
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

__global__ void tf_kmaj_v8(const __nv_bfloat16 *__restrict__ src, __nv_bfloat16 *__restrict__ dst, int seq) {
    int i = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    int n8 = seq * 64;
    if (i >= n8) return;
    int t = i >> 6;
    int inner8 = i & 63;
    int h = inner8 >> 5;
    int d8 = inner8 & 31;
    reinterpret_cast<uint4 *>(dst)[((size_t)h * seq + t) * 32 + d8] = reinterpret_cast<const uint4 *>(src)[i];
}

// Incremental variant: transposes only rows [pos, pos + rows) into [0, cap) layout.
// Valid only when the caller has verified the buffer holds this layer's rows [0, pos)
// (tracked via g_kmaj_last_* below).
__global__ void tf_kmaj_v8_incr(const __nv_bfloat16 *__restrict__ src, __nv_bfloat16 *__restrict__ dst, int seq, int pos, int rows) {
    int i = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    int n8 = rows * 64;
    if (i >= n8) return;
    int t = i >> 6;
    int inner8 = i & 63;
    int h = inner8 >> 5;
    int d8 = inner8 & 31;
    reinterpret_cast<uint4 *>(dst)[((size_t)h * seq + pos + t) * 32 + d8] = reinterpret_cast<const uint4 *>(src + (size_t)pos * 512)[i];
}

static const __nv_bfloat16* g_kmaj_last_ptr = nullptr;
static int g_kmaj_last_cap = 0;

__global__ void tf_pos_rows(int *p, int base, int rows) {
    int m = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (m < rows) p[m] = base + m;
}

__global__ void tf_nkeys(const int *ids, int *nkeys, int *spr, int rows) {
    int m = (int)blockIdx.x * blockDim.x + (int)threadIdx.x;
    if (m < rows) {
        nkeys[m] = ids[(size_t)m * 2052 + 2051];
        spr[m] = 1;
    }
}

extern "C" int qwen4_tf_qsa_dense(const float *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v, float *out,
                                  int pos, int rows) {
    if (rows < 1 || rows > kMaxM) return 1;
    if (tf_qsa_buf()) return 2;
    int cap = pos + rows;
    if (cap < 1 || cap > 262208) return 3;
    tf_f32_bf<<<(rows * 4096 + 255) / 256, 256>>>(q, g_qbf, rows * 4096);
    if (g_kmaj_last_ptr == k && g_kmaj_last_cap == pos) {
        // Buffer is verifiably this layer's rows [0, pos): only transpose the new rows.
        int n8 = rows * 64;
        tf_kmaj_v8_incr<<<(n8 + 255) / 256, 256>>>(k, g_kmaj, cap, pos, rows);
        tf_kmaj_v8_incr<<<(n8 + 255) / 256, 256>>>(v, g_vmaj, cap, pos, rows);
        g_kmaj_last_cap = cap;
    } else {
        // Full transpose: other layers (or slot transitions) may have overwritten the buffer.
        int n8 = cap * 64;
        tf_kmaj_v8<<<(n8 + 255) / 256, 256>>>(k, g_kmaj, cap);
        tf_kmaj_v8<<<(n8 + 255) / 256, 256>>>(v, g_vmaj, cap);
        g_kmaj_last_ptr = k;
        g_kmaj_last_cap = cap;
    }
    int gx = (rows + 63) / 64;
    auto *fn = tf_prefill_attention::hpattn_kernel<256, 8, 2, 2>;
    fn<<<dim3(gx, 8), 256, 98304>>>(g_qbf, g_kmaj, g_vmaj, g_ybf, pos, rows, 16, 2, 8, 0.0625f, cap, nullptr, 0, 1);
    tf_bf_f32<<<(rows * 4096 + 255) / 256, 256>>>(g_ybf, out, rows * 4096);
    return (int)cudaGetLastError();
}

static int qsa_attn_pipe_enabled() {
    static int g_pipe = -1;
    if (g_pipe < 0) {
        const char* e = getenv("QWEN4_QSA_ATTN_PIPE");
        if (e && e[0] >= '0' && e[0] <= '2') g_pipe = e[0] - '0';
        else g_pipe = 0;
    }
    return g_pipe;
}

extern "C" int qwen4_tf_qsa_sparse(const float *q, const __nv_bfloat16 *k, const __nv_bfloat16 *v, const int *ids,
                                   float *out, int pos, int rows) {
    if (rows < 1 || rows > kMaxM) return 1;
    if (tf_qsa_buf()) return 2;
    tf_f32_bf<<<(rows * 4096 + 255) / 256, 256>>>(q, g_qbf, rows * 4096);
    tf_pos_rows<<<(rows + 255) / 256, 256>>>(g_pos, pos, rows);
    tf_nkeys<<<(rows + 255) / 256, 256>>>(ids, g_nkeys, g_spr, rows);
    int pipe = qsa_attn_pipe_enabled();
    if (pipe == 0) {
        fn_attn_qsa_g8_pipe_k<<<dim3(rows, 2, 1), 128, 21760, cudaStreamPerThread>>>(
            g_qbf, k, v, g_ybf, ids);
    } else if (pipe == 1) {
        fn_attn_fused_k1<<<dim3(rows, 2, 1), 128, 43520>>>(
            g_qbf, k, v, g_pos, reinterpret_cast<float *>(g_ybf), ids, g_nkeys, g_spr, 16, 2, 8, 512, 0.0625f, 2052, 1);
    } else {
        fn_attn_fused_nb2<<<dim3(rows, 2, 1), 128, 77312>>>(
            g_qbf, k, v, g_pos, reinterpret_cast<float *>(g_ybf), ids, g_nkeys, g_spr, 16, 2, 8, 512, 0.0625f, 2052, 1);
        int e = (int)cudaGetLastError();
        if (e) fprintf(stderr, "QSA-NB2 launch err=%d rows=%d\n", e, rows);
    }
    tf_bf_f32<<<(rows * 4096 + 255) / 256, 256>>>(g_ybf, out, rows * 4096);
    return (int)cudaGetLastError();
}


extern "C" int qwen4_tf_qsa_dense_bf_fp8(
    const __nv_bfloat16* q_bf, const float* gate, const __nv_bfloat16* k, const __nv_bfloat16* v,
    unsigned char* out_xq, float* out_xs, int pos, int rows)
{
    if (rows < 1 || rows > kMaxM) return 1;
    if (tf_qsa_buf()) return 2;
    int cap = pos + rows;
    if (cap < 1 || cap > 262208) return 3;
    if (g_kmaj_last_ptr == k && g_kmaj_last_cap == pos) {
        int n8 = rows * 64;
        tf_kmaj_v8_incr<<<(n8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(k, g_kmaj, cap, pos, rows);
        tf_kmaj_v8_incr<<<(n8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(v, g_vmaj, cap, pos, rows);
        g_kmaj_last_cap = cap;
    } else {
        int n8 = cap * 64;
        tf_kmaj_v8<<<(n8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(k, g_kmaj, cap);
        tf_kmaj_v8<<<(n8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(v, g_vmaj, cap);
        g_kmaj_last_ptr = k;
        g_kmaj_last_cap = cap;
    }
    int gx = (rows + 63) / 64;
    auto* fn = tf_prefill_attention::hpattn_kernel<256, 8, 2, 2>;
    fn<<<dim3(gx, 8), 256, 98304, cudaStreamPerThread>>>(q_bf, g_kmaj, g_vmaj, g_ybf, pos, rows, 16, 2, 8, 0.0625f, cap, nullptr, 0, 1);
    qsa_sigmoid_mul_quant_fp8_bf_k<<<rows, 256, 0, cudaStreamPerThread>>>(gate, g_ybf, out_xq, out_xs, rows);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_tf_qsa_sparse_bf_fp8(
    const __nv_bfloat16* q_bf, const float* gate, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* ids, unsigned char* out_xq, float* out_xs, int pos, int rows)
{
    (void)pos;
    if (rows < 1 || rows > kMaxM) return 1;
    if (tf_qsa_buf()) return 2;
    fn_attn_qsa_g8_pipe_k<<<dim3(rows, 2, 1), 128, 21760, cudaStreamPerThread>>>(q_bf, k, v, g_ybf, ids);
    qsa_sigmoid_mul_quant_fp8_bf_k<<<rows, 256, 0, cudaStreamPerThread>>>(gate, g_ybf, out_xq, out_xs, rows);
    return (int)cudaGetLastError();
}

// ==================== Native Blackwell NVFP4 (W4A4) Dense GEMM ====================
template <int K_BLOCKS>
__global__ void tf_quant_fp8_w_nvfp4_k(
    const uint8_t *__restrict__ W_fp8,
    const float *__restrict__ W_scales,
    uint8_t *__restrict__ Wq,
    uint8_t *__restrict__ Ws_blk,
    float *__restrict__ Ws_row,
    int N)
{
    int r = (int)blockIdx.x;
    if (r >= N) return;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    float rsc = W_scales[r];
    float v[16];
    float b_amax = 0.f;
    if (tid < K_BLOCKS) {
        const uint8_t *row = W_fp8 + (size_t)r * (K_BLOCKS * 16) + tid * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)row[i], __NV_E4M3);
            float fv = __half2float(__half(hr)) * rsc;
            v[i] = fv;
            b_amax = fmaxf(b_amax, fabsf(fv));
        }
    }
    float wm = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));

    float row_amax = wm;
    if constexpr (K_BLOCKS > 32) {
        __shared__ float s_wm[16];
        if (lane == 0) s_wm[warp] = wm;
        __syncthreads();
        if (tid == 0) {
            float m = 0.f;
            for (int w = 0; w < (K_BLOCKS >> 5); ++w) m = fmaxf(m, s_wm[w]);
            s_wm[0] = m;
        }
        __syncthreads();
        row_amax = s_wm[0];
    }

    float g_scale = (row_amax > 0.f) ? (row_amax * (1.f / (6.f * 448.f))) : 1.f;
    if (tid == 0) Ws_row[r] = g_scale;
    if (tid >= K_BLOCKS) return;

    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    Ws_blk[(size_t)r * K_BLOCKS + tid] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;

    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv, v[2 * j + 1] * inv);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(Wq + (size_t)r * (K_BLOCKS * 8) + tid * 8) = u;
}

template <int CHUNKS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
tf_dense_nvfp4_w4a4_k(
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const float *__restrict__ Xs_tok,
    const uint4 *__restrict__ W,
    const float *__restrict__ Ws_row,
    float *__restrict__ Y,
    int M, int N, int KG)
{
    const int nt = (int)blockIdx.x * WARPS + (int)(threadIdx.x >> 5);
    if (nt >= (N >> 4)) return;
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;

    float dg[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;
    }

    const uint4 *blk = W + (size_t)nt * (size_t)KG * 36;
    const uint4 *cg_base = blk;
    const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + (size_t)KG * 32);

    const int x_nbytes = KG * 32;
    const int xs_nbytes = KG * 4;
    for (int kt = 0; kt < KG; ++kt) {
        uint4 wg = tf_common::ld_nc(cg_base + (size_t)kt * 32 + lane);
        uint32_t sfag = (t < 2) ? __ldg(sg_base + (size_t)kt * 16 + g + t * 8) : 0u;
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int mr = c * 8 + g;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (mr < M) {
                const uint8_t *xb = Xq + (size_t)mr * x_nbytes + kt * 32;
                b0 = *reinterpret_cast<const uint32_t *>(xb + t * 4);
                b1 = *reinterpret_cast<const uint32_t *>(xb + 16 + t * 4);
                if (t == 0) {
                    sfb = *reinterpret_cast<const uint32_t *>(Xs_blk + (size_t)mr * xs_nbytes + kt * 4);
                }
            }
            mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
        }
    }

    const int row0 = nt * 16 + g;
    const int row1 = row0 + 8;
    const float sw0 = __ldg(Ws_row + row0);
    const float sw1 = __ldg(Ws_row + row1);

#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int p0 = c * 8 + t * 2;
        int p1 = p0 + 1;
        if (p0 < M) {
            float sx0 = __ldg(Xs_tok + p0);
            Y[(size_t)p0 * N + row0] = dg[c][0] * sw0 * sx0;
            Y[(size_t)p0 * N + row1] = dg[c][2] * sw1 * sx0;
        }
        if (p1 < M) {
            float sx1 = __ldg(Xs_tok + p1);
            Y[(size_t)p1 * N + row0] = dg[c][1] * sw0 * sx1;
            Y[(size_t)p1 * N + row1] = dg[c][3] * sw1 * sx1;
        }
    }
}

static uint8_t *g_dnv_xq = nullptr;
static uint8_t *g_dnv_xsb = nullptr;
static float *g_dnv_xst = nullptr;

static int tf_dense_nvfp4_init_scratch() {
    if (g_dnv_xq) return 0;
    if (cudaMalloc(&g_dnv_xq, (size_t)64 * 4096 / 2) != cudaSuccess) return 1;
    if (cudaMalloc(&g_dnv_xsb, (size_t)64 * 256) != cudaSuccess) return 2;
    if (cudaMalloc(&g_dnv_xst, (size_t)64 * sizeof(float)) != cudaSuccess) return 3;
    return 0;
}

extern "C" size_t qwen4_pack_dense_nvfp4(
    const unsigned char *w_fp8, const float *w_scales, int N, int K,
    void **out_w, float **out_rs)
{
    if (!w_fp8 || !w_scales || N <= 0 || K <= 0 || (N & 15) != 0) return 0;
    if (K != 256 && K != 512 && K != 1024 && K != 2048 && K != 4096 && K != 8192) return 0;
    if (tf_dense_nvfp4_init_scratch() != 0) return 0;
    const int nb = N >> 4;
    const int kg = K >> 6;
    const size_t packed_bytes = (size_t)nb * (size_t)kg * 144 * sizeof(uint32_t);
    const size_t rs_bytes = (size_t)N * sizeof(float);
    uint8_t *tmp_q = nullptr;
    uint8_t *tmp_s = nullptr;
    uint32_t *d_packed = nullptr;
    float *d_rs = nullptr;
    if (cudaMalloc(&tmp_q, (size_t)N * (K >> 1)) != cudaSuccess) goto fail;
    if (cudaMalloc(&tmp_s, (size_t)N * (K >> 4)) != cudaSuccess) goto fail;
    if (cudaMalloc(&d_packed, packed_bytes) != cudaSuccess) goto fail;
    if (cudaMalloc(&d_rs, rs_bytes) != cudaSuccess) goto fail;

    if (K == 256) tf_quant_fp8_w_nvfp4_k<16><<<N, 32>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);
    else if (K == 512) tf_quant_fp8_w_nvfp4_k<32><<<N, 32>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);
    else if (K == 1024) tf_quant_fp8_w_nvfp4_k<64><<<N, 64>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);
    else if (K == 2048) tf_quant_fp8_w_nvfp4_k<128><<<N, 128>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);
    else if (K == 4096) tf_quant_fp8_w_nvfp4_k<256><<<N, 256>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);
    else tf_quant_fp8_w_nvfp4_k<512><<<N, 512>>>(w_fp8, w_scales, tmp_q, tmp_s, d_rs, N);

    tf_pack_w4a4_experts<<<dim3(kg, nb, 1), 48>>>(tmp_q, tmp_s, d_packed, N, K, 1, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) goto fail;
    cudaFree(tmp_q);
    cudaFree(tmp_s);
    *out_w = d_packed;
    *out_rs = d_rs;
    return packed_bytes + rs_bytes;
fail:
    if (tmp_q) cudaFree(tmp_q);
    if (tmp_s) cudaFree(tmp_s);
    if (d_packed) cudaFree(d_packed);
    if (d_rs) cudaFree(d_rs);
    return 0;
}

extern "C" int qwen4_dense_nvfp4(
    const float *x, const void *w_packed, const float *w_rs, float *y, int M, int N, int K)
{
    if (!x || !w_packed || !w_rs || !y || M < 1 || M > 64 || (N & 15) != 0) return 1;
    if (K != 512 && K != 1024 && K != 2048 && K != 4096) return 1;
    if (K == 512) tf_quant_x_nvfp4_k<32><<<M, 32, 0, cudaStreamPerThread>>>(x, g_dnv_xq, g_dnv_xsb, g_dnv_xst, M);
    else if (K == 1024) tf_quant_x_nvfp4_k<64><<<M, 64, 0, cudaStreamPerThread>>>(x, g_dnv_xq, g_dnv_xsb, g_dnv_xst, M);
    else if (K == 2048) tf_quant_x_nvfp4_k<128><<<M, 128, 0, cudaStreamPerThread>>>(x, g_dnv_xq, g_dnv_xsb, g_dnv_xst, M);
    else tf_quant_x_nvfp4_k<256><<<M, 256, 0, cudaStreamPerThread>>>(x, g_dnv_xq, g_dnv_xsb, g_dnv_xst, M);

    const int nb = N >> 4;
    const int kg = K >> 6;
    const uint4 *wp = reinterpret_cast<const uint4 *>(w_packed);
    if (nb >= 192) {
        int g = (nb + 3) >> 2;
        if (M <= 8) tf_dense_nvfp4_w4a4_k<1, 4><<<g, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else if (M <= 16) tf_dense_nvfp4_w4a4_k<2, 4><<<g, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else if (M <= 32) tf_dense_nvfp4_w4a4_k<4, 4><<<g, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else tf_dense_nvfp4_w4a4_k<8, 4><<<g, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
    } else {
        if (M <= 8) tf_dense_nvfp4_w4a4_k<1, 1><<<nb, 32, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else if (M <= 16) tf_dense_nvfp4_w4a4_k<2, 1><<<nb, 32, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else if (M <= 32) tf_dense_nvfp4_w4a4_k<4, 1><<<nb, 32, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
        else tf_dense_nvfp4_w4a4_k<8, 1><<<nb, 32, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, g_dnv_xst, wp, w_rs, y, M, N, kg);
    }
    return (int)cudaGetLastError();
}

// ==================== Native Blackwell NVFP4 Hyper-Connection ====================
#include "qwen4_kernels.h"

static __device__ __forceinline__ float sigmoidf_nv(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void hc_combine_norm_nvfp4_k(
    Qwen4HcParams p, uint8_t *__restrict__ xq, uint8_t *__restrict__ xsb, float *__restrict__ xst)
{
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const int s = tid >> 7;
    const int lt = tid & 127;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int w_in_s = warp & 3;

    float scale = 1.f;
    if (p.has_prev && p.prev_inj) {
        scale = 2.f * sigmoidf_nv(p.prev_inj[(size_t)m * 4 + s] * 0.25f);
    }
    const size_t base_off = (size_t)m * 8192 + (size_t)s * 2048;
    const int idx = lt * 16;
    const float *src = p.h_prev + base_off + idx;
    const float *blk = p.block_out + (size_t)m * 2048 + idx;
    const float *nw = p.norm_w + (size_t)s * 2048 + idx;
    float *hout = p.h_out + base_off + idx;
    float *xn = p.xn + base_off + idx;

    float4 hv[4];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 h = reinterpret_cast<const float4 *>(src)[i];
        if (p.has_prev) {
            float4 b = reinterpret_cast<const float4 *>(blk)[i];
            h.x += b.x * scale;
            h.y += b.y * scale;
            h.z += b.z * scale;
            h.w += b.w * scale;
        }
        reinterpret_cast<float4 *>(hout)[i] = h;
        hv[i] = h;
        ss += h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float s_ss[4][4];
    if (lane == 0) s_ss[s][w_in_s] = ss;
    __syncthreads();

    float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.f / 2048.f) + 1e-6f);
    float v[16];
    float b_amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 w4 = reinterpret_cast<const float4 *>(nw)[i];
        float4 xv;
        xv.x = hv[i].x * inv * (1.f + w4.x);
        xv.y = hv[i].y * inv * (1.f + w4.y);
        xv.z = hv[i].z * inv * (1.f + w4.z);
        xv.w = hv[i].w * inv * (1.f + w4.w);
        reinterpret_cast<float4 *>(xn)[i] = xv;
        v[i * 4 + 0] = xv.x;
        v[i * 4 + 1] = xv.y;
        v[i * 4 + 2] = xv.z;
        v[i * 4 + 3] = xv.w;
        b_amax = fmaxf(b_amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
    }

    float wm = b_amax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    __shared__ float s_wm[16];
    if (lane == 0) s_wm[warp] = wm;
    __syncthreads();
    if (tid == 0) {
        float rm = 0.f;
        for (int w = 0; w < 16; ++w) rm = fmaxf(rm, s_wm[w]);
        float gs = (rm > 0.f) ? (rm * (1.f / (6.f * 448.f))) : 1.f;
        xst[m] = gs;
        s_wm[0] = gs;
    }
    __syncthreads();
    float g_scale = s_wm[0];

    float sb_raw = b_amax / (6.f * g_scale);
    uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
    xsb[(size_t)m * 512 + tid] = sb_u8;
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
    float sb_f = __half2float(__half(hr));
    float inv_q = (sb_f > 0.f) ? (1.f / (sb_f * g_scale)) : 0.f;

    uint8_t b_out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        b_out[j] = f32x2_to_e2m1x2(v[2 * j] * inv_q, v[2 * j + 1] * inv_q);
    }
    uint2 u;
    u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
    u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
    *reinterpret_cast<uint2 *>(xq + (size_t)m * 4096 + tid * 8) = u;
}

template <int CHUNKS>
__global__ void __launch_bounds__(32, 8)
hc_down_nvfp4_w4a4_k(
    const uint8_t *__restrict__ xq,
    const uint8_t *__restrict__ xsb,
    const uint4 *__restrict__ w_down,
    float *__restrict__ part,
    int M)
{
    const int nt = (int)blockIdx.x;
    const int sk = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;

    float dg[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;

    const uint4 *blk = w_down + (size_t)nt * 128 * 36;
    const uint4 *cg_base = blk;
    const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + (size_t)128 * 32);

    const int k0 = sk * 16;
    for (int kt = k0; kt < k0 + 16; ++kt) {
        uint4 wg = tf_common::ld_nc(cg_base + (size_t)kt * 32 + lane);
        uint32_t sfag = (t < 2) ? __ldg(sg_base + (size_t)kt * 16 + g + t * 8) : 0u;
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int mr = c * 8 + g;
            uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
            if (mr < M) {
                const uint8_t *xb = xq + (size_t)mr * 4096 + kt * 32;
                b0 = *reinterpret_cast<const uint32_t *>(xb + t * 4);
                b1 = *reinterpret_cast<const uint32_t *>(xb + 16 + t * 4);
                if (t == 0) {
                    sfb = *reinterpret_cast<const uint32_t *>(xsb + (size_t)mr * 512 + kt * 4);
                }
            }
            mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
        }
    }

    const int row0 = nt * 16 + g;
    const int row1 = row0 + 8;
    float *pbase = part + (size_t)sk * 64 * 272;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        int p0 = c * 8 + t * 2;
        int p1 = p0 + 1;
        if (p0 < M) {
            pbase[(size_t)p0 * 272 + row0] = dg[c][0];
            pbase[(size_t)p0 * 272 + row1] = dg[c][2];
        }
        if (p1 < M) {
            pbase[(size_t)p1 * 272 + row0] = dg[c][1];
            pbase[(size_t)p1 * 272 + row1] = dg[c][3];
        }
    }
}

__global__ void hc_down_reduce_nvfp4_k(
    Qwen4HcParams p,
    const float *__restrict__ xst,
    const float *__restrict__ s_down_nv4,
    const float *__restrict__ part,
    uint8_t *__restrict__ lq,
    uint8_t *__restrict__ lsb,
    float *__restrict__ lst)
{
    const int m = (int)blockIdx.x;
    if (m >= p.M) return;
    const int tid = (int)threadIdx.x;
    const float sx = xst[m];

    if (p.use_combine && p.inj && tid < 4) {
        int r = 256 + tid;
        float acc = 0.f;
#pragma unroll
        for (int sk = 0; sk < 8; ++sk) acc += part[((size_t)sk * 64 + m) * 272 + r];
        p.inj[(size_t)m * 4 + tid] = acc * s_down_nv4[r] * sx;
    }

    float acc = 0.f;
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) acc += part[((size_t)sk * 64 + m) * 272 + tid];
    float v = acc * s_down_nv4[tid] * sx * 0.25f;
    float lr = v * sigmoidf_nv(v);
    p.lowrank[(size_t)m * 256 + tid] = lr;

    __shared__ float s_lr[256];
    s_lr[tid] = lr;
    __syncthreads();

    if (tid < 32) {
        float lv[16];
        float b_amax = 0.f;
        if (tid < 16) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float fv = s_lr[tid * 16 + i];
                lv[i] = fv;
                b_amax = fmaxf(b_amax, fabsf(fv));
            }
        }
        float wm = b_amax;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
        float gs = (wm > 0.f) ? (wm * (1.f / (6.f * 448.f))) : 1.f;
        if (tid == 0) lst[m] = gs;
        if (tid < 16) {
            float sb_raw = b_amax / (6.f * gs);
            uint8_t sb_u8 = (uint8_t)__nv_cvt_float_to_fp8(sb_raw, __NV_SATFINITE, __NV_E4M3);
            lsb[(size_t)m * 16 + tid] = sb_u8;
            __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)sb_u8, __NV_E4M3);
            float sb_f = __half2float(__half(hr));
            float inv_q = (sb_f > 0.f) ? (1.f / (sb_f * gs)) : 0.f;
            uint8_t b_out[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b_out[j] = f32x2_to_e2m1x2(lv[2 * j] * inv_q, lv[2 * j + 1] * inv_q);
            }
            uint2 u;
            u.x = (uint32_t)b_out[0] | ((uint32_t)b_out[1] << 8) | ((uint32_t)b_out[2] << 16) | ((uint32_t)b_out[3] << 24);
            u.y = (uint32_t)b_out[4] | ((uint32_t)b_out[5] << 8) | ((uint32_t)b_out[6] << 16) | ((uint32_t)b_out[7] << 24);
            *reinterpret_cast<uint2 *>(lq + (size_t)m * 128 + tid * 8) = u;
        }
    }
}

template <int CHUNKS>
__global__ void __launch_bounds__(32, 8)
hc_up_mix_nvfp4_w4a4_k(
    Qwen4HcParams p,
    const uint4 *__restrict__ w_up,
    const float *__restrict__ s_up_nv4,
    const uint8_t *__restrict__ lq,
    const uint8_t *__restrict__ lsb,
    const float *__restrict__ lst)
{
    const int d0 = (int)blockIdx.x * 16;
    if (d0 >= 2048) return;
    const int lane = (int)threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = d0 + g;
    const int r1 = r0 + 8;
    const int M = p.M;

    float mix[CHUNKS][4];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) mix[c][0] = mix[c][1] = mix[c][2] = mix[c][3] = 0.f;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int nt = s * 128 + (int)blockIdx.x;
        const uint4 *blk = w_up + (size_t)nt * 4 * 36;
        const uint4 *cg_base = blk;
        const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + 4 * 32);

        float dg[CHUNKS][4];
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 wg = tf_common::ld_nc(cg_base + kt * 32 + lane);
            uint32_t sfag = (t < 2) ? __ldg(sg_base + kt * 16 + g + t * 8) : 0u;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                int mr = c * 8 + g;
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (mr < M) {
                    const uint8_t *xb = lq + (size_t)mr * 128 + kt * 32;
                    b0 = *reinterpret_cast<const uint32_t *>(xb + t * 4);
                    b1 = *reinterpret_cast<const uint32_t *>(xb + 16 + t * 4);
                    if (t == 0) {
                        sfb = *reinterpret_cast<const uint32_t *>(lsb + (size_t)mr * 16 + kt * 4);
                    }
                }
                mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
            }
        }

        const int sbase = s * 2048;
        const float slo = __ldg(s_up_nv4 + sbase + r0);
        const float shi = __ldg(s_up_nv4 + sbase + r1);
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            if (col0 < M) {
                float sx = __ldg(lst + col0);
                mix[c][0] += sigmoidf_nv(dg[c][0] * slo * sx) * p.xn[(size_t)col0 * 8192 + sbase + r0];
                mix[c][2] += sigmoidf_nv(dg[c][2] * shi * sx) * p.xn[(size_t)col0 * 8192 + sbase + r1];
            }
            if (col1 < M) {
                float sx = __ldg(lst + col1);
                mix[c][1] += sigmoidf_nv(dg[c][1] * slo * sx) * p.xn[(size_t)col1 * 8192 + sbase + r0];
                mix[c][3] += sigmoidf_nv(dg[c][3] * shi * sx) * p.xn[(size_t)col1 * 8192 + sbase + r1];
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

struct HcNvfp4Entry {
    const unsigned char *key_down;
    void *w_down;
    float *s_down;
    void *w_up;
    float *s_up;
};
static HcNvfp4Entry g_hc_nv_tbl[128];
static int g_hc_nv_cnt = 0;
static uint8_t *g_hc_nv_xq = nullptr;
static uint8_t *g_hc_nv_xsb = nullptr;
static float *g_hc_nv_xst = nullptr;
static float *g_hc_nv_part = nullptr;
static uint8_t *g_hc_nv_lq = nullptr;
static uint8_t *g_hc_nv_lsb = nullptr;
static float *g_hc_nv_lst = nullptr;

static int init_hc_nv_scratch() {
    if (g_hc_nv_xq) return 0;
    if (cudaMalloc(&g_hc_nv_xq, (size_t)64 * 4096) != cudaSuccess) return 1;
    if (cudaMalloc(&g_hc_nv_xsb, (size_t)64 * 512) != cudaSuccess) return 2;
    if (cudaMalloc(&g_hc_nv_xst, (size_t)64 * sizeof(float)) != cudaSuccess) return 3;
    if (cudaMalloc(&g_hc_nv_part, (size_t)8 * 64 * 272 * sizeof(float)) != cudaSuccess) return 4;
    if (cudaMalloc(&g_hc_nv_lq, (size_t)64 * 128) != cudaSuccess) return 5;
    if (cudaMalloc(&g_hc_nv_lsb, (size_t)64 * 16) != cudaSuccess) return 6;
    if (cudaMalloc(&g_hc_nv_lst, (size_t)64 * sizeof(float)) != cudaSuccess) return 7;
    return 0;
}

extern "C" size_t qwen4_register_hc_nvfp4(
    const unsigned char *w_down_fp8, const float *s_down_fp8,
    const unsigned char *w_up_fp8, const float *s_up_fp8)
{
    if (g_hc_nv_cnt >= 128 || !w_down_fp8 || !s_down_fp8 || !w_up_fp8 || !s_up_fp8) return 0;
    if (init_hc_nv_scratch() != 0) return 0;
    void *wd = nullptr, *wu = nullptr;
    float *sd = nullptr, *su = nullptr;
    size_t bd = qwen4_pack_dense_nvfp4(w_down_fp8, s_down_fp8, 272, 8192, &wd, &sd);
    size_t bu = qwen4_pack_dense_nvfp4(w_up_fp8, s_up_fp8, 8192, 256, &wu, &su);
    if (!bd || !bu) return 0;
    g_hc_nv_tbl[g_hc_nv_cnt++] = {w_down_fp8, wd, sd, wu, su};
    return bd + bu;
}

extern "C" int qwen4_launch_hc_nvfp4(const Qwen4HcParams *params) {
    if (g_hc_nv_cnt == 0 || !params || !params->w_down_fp8 || params->M < 1 || params->M > 64) return 1;
    const HcNvfp4Entry *e = nullptr;
    for (int i = 0; i < g_hc_nv_cnt; ++i) {
        if (g_hc_nv_tbl[i].key_down == params->w_down_fp8) { e = &g_hc_nv_tbl[i]; break; }
    }
    if (!e) return 1;
    int chunks = (params->M + 7) >> 3;
    hc_combine_norm_nvfp4_k<<<params->M, 512, 0, cudaStreamPerThread>>>(*params, g_hc_nv_xq, g_hc_nv_xsb, g_hc_nv_xst);
    const uint4 *wd = reinterpret_cast<const uint4 *>(e->w_down);
    switch (chunks) {
        case 1: hc_down_nvfp4_w4a4_k<1><<<dim3(17, 8), 32, 0, cudaStreamPerThread>>>(g_hc_nv_xq, g_hc_nv_xsb, wd, g_hc_nv_part, params->M); break;
        case 2: hc_down_nvfp4_w4a4_k<2><<<dim3(17, 8), 32, 0, cudaStreamPerThread>>>(g_hc_nv_xq, g_hc_nv_xsb, wd, g_hc_nv_part, params->M); break;
        case 3: hc_down_nvfp4_w4a4_k<3><<<dim3(17, 8), 32, 0, cudaStreamPerThread>>>(g_hc_nv_xq, g_hc_nv_xsb, wd, g_hc_nv_part, params->M); break;
        case 4: hc_down_nvfp4_w4a4_k<4><<<dim3(17, 8), 32, 0, cudaStreamPerThread>>>(g_hc_nv_xq, g_hc_nv_xsb, wd, g_hc_nv_part, params->M); break;
        default: hc_down_nvfp4_w4a4_k<8><<<dim3(17, 8), 32, 0, cudaStreamPerThread>>>(g_hc_nv_xq, g_hc_nv_xsb, wd, g_hc_nv_part, params->M); break;
    }
    hc_down_reduce_nvfp4_k<<<params->M, 256, 0, cudaStreamPerThread>>>(*params, g_hc_nv_xst, e->s_down, g_hc_nv_part, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst);
    const uint4 *wu = reinterpret_cast<const uint4 *>(e->w_up);
    switch (chunks) {
        case 1: hc_up_mix_nvfp4_w4a4_k<1><<<128, 32, 0, cudaStreamPerThread>>>(*params, wu, e->s_up, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst); break;
        case 2: hc_up_mix_nvfp4_w4a4_k<2><<<128, 32, 0, cudaStreamPerThread>>>(*params, wu, e->s_up, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst); break;
        case 3: hc_up_mix_nvfp4_w4a4_k<3><<<128, 32, 0, cudaStreamPerThread>>>(*params, wu, e->s_up, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst); break;
        case 4: hc_up_mix_nvfp4_w4a4_k<4><<<128, 32, 0, cudaStreamPerThread>>>(*params, wu, e->s_up, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst); break;
        default: hc_up_mix_nvfp4_w4a4_k<8><<<128, 32, 0, cudaStreamPerThread>>>(*params, wu, e->s_up, g_hc_nv_lq, g_hc_nv_lsb, g_hc_nv_lst); break;
    }
    return (int)cudaGetLastError();
}

// ==================== Fused Blackwell NVFP4 LM-Head Argmax (Full 248,320 Vocab) ====================
static __device__ __forceinline__ bool lm_better(float v, int id, float bv, int bi) {
    return (v > bv) || (v == bv && id < bi);
}

template <int CHUNKS>
__global__ void __launch_bounds__(128, 4)
tf_lm_nvfp4_argmax_part_k(
    const uint8_t *__restrict__ Xq,
    const uint8_t *__restrict__ Xs_blk,
    const uint4 *__restrict__ W,
    const float *__restrict__ Ws_row,
    float *__restrict__ part_v,
    int *__restrict__ part_i,
    int M, int NB)
{
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wid = (int)blockIdx.x * 4 + warp;
    const int nwarps = (int)gridDim.x * 4;

    float bv0[CHUNKS], bv1[CHUNKS];
    int bi0[CHUNKS], bi1[CHUNKS];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        bv0[c] = -1.0e30f; bi0[c] = 0x7fffffff;
        bv1[c] = -1.0e30f; bi1[c] = 0x7fffffff;
    }

    constexpr int KG = 32; // K = 2048
    constexpr int X_NBYTES = 1024;
    constexpr int XS_NBYTES = 128;

    for (int nt = wid; nt < NB; nt += nwarps) {
        float dg[CHUNKS][4];
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) dg[c][0] = dg[c][1] = dg[c][2] = dg[c][3] = 0.f;

        const uint4 *blk = W + (size_t)nt * KG * 36;
        const uint4 *cg_base = blk;
        const uint32_t *sg_base = reinterpret_cast<const uint32_t *>(blk + KG * 32);

        for (int kt = 0; kt < KG; ++kt) {
            uint4 wg = tf_common::ld_nc(cg_base + kt * 32 + lane);
            uint32_t sfag = (t < 2) ? __ldg(sg_base + kt * 16 + g + t * 8) : 0u;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                int mr = c * 8 + g;
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (mr < M) {
                    const uint8_t *xb = Xq + (size_t)mr * X_NBYTES + kt * 32;
                    b0 = *reinterpret_cast<const uint32_t *>(xb + t * 4);
                    b1 = *reinterpret_cast<const uint32_t *>(xb + 16 + t * 4);
                    if (t == 0) {
                        sfb = *reinterpret_cast<const uint32_t *>(Xs_blk + (size_t)mr * XS_NBYTES + kt * 4);
                    }
                }
                mma_nvfp4_m16n8k64(dg[c], wg.x, wg.y, wg.z, wg.w, b0, b1, sfag, sfb);
            }
        }

        const int row0 = nt * 16 + g;
        const int row1 = row0 + 8;
        const float sw0 = __ldg(Ws_row + row0);
        const float sw1 = __ldg(Ws_row + row1);
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            float v0 = dg[c][0] * sw0;
            float v2 = dg[c][2] * sw1;
            if (lm_better(v0, row0, bv0[c], bi0[c])) { bv0[c] = v0; bi0[c] = row0; }
            if (lm_better(v2, row1, bv0[c], bi0[c])) { bv0[c] = v2; bi0[c] = row1; }
            float v1 = dg[c][1] * sw0;
            float v3 = dg[c][3] * sw1;
            if (lm_better(v1, row0, bv1[c], bi1[c])) { bv1[c] = v1; bi1[c] = row0; }
            if (lm_better(v3, row1, bv1[c], bi1[c])) { bv1[c] = v3; bi1[c] = row1; }
        }
    }

    __shared__ float sv[4][64];
    __shared__ int si[4][64];
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float v0 = bv0[c], v1 = bv1[c];
        int i0 = bi0[c], i1 = bi1[c];
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xffffffffu, v0, off);
            int oi0 = __shfl_xor_sync(0xffffffffu, i0, off);
            if (lm_better(ov0, oi0, v0, i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xffffffffu, v1, off);
            int oi1 = __shfl_xor_sync(0xffffffffu, i1, off);
            if (lm_better(ov1, oi1, v1, i1)) { v1 = ov1; i1 = oi1; }
        }
        if (g == 0) {
            int col0 = c * 8 + t * 2;
            int col1 = col0 + 1;
            sv[warp][col0] = v0; si[warp][col0] = i0;
            sv[warp][col1] = v1; si[warp][col1] = i1;
        }
    }
    __syncthreads();

    int tid = (int)threadIdx.x;
    if (tid < M) {
        float bv = sv[0][tid]; int bi = si[0][tid];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (lm_better(sv[w][tid], si[w][tid], bv, bi)) { bv = sv[w][tid]; bi = si[w][tid]; }
        }
        part_v[(size_t)tid * gridDim.x + blockIdx.x] = bv;
        part_i[(size_t)tid * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void tf_lm_argmax_finish_k(
    const float *__restrict__ part_v, const int *__restrict__ part_i,
    int *__restrict__ out, int nparts)
{
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    float bv = -1.0e30f;
    int bi = 0x7fffffff;
    if (tid < nparts) {
        bv = part_v[(size_t)m * nparts + tid];
        bi = part_i[(size_t)m * nparts + tid];
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (lm_better(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[m] = (si[0] == 0x7fffffff) ? 0 : si[0];
}

static void *g_lm_nv_w = nullptr;
static float *g_lm_nv_rs = nullptr;
static int g_lm_nv_N = 0;
static float *g_lm_nv_pv = nullptr;
static int *g_lm_nv_pi = nullptr;

extern "C" size_t qwen4_pack_lm_nvfp4(const unsigned char *w_fp8, const float *w_scales, int N, int K) {
    if (!w_fp8 || !w_scales || K != 2048 || (N & 15) != 0) return 0;
    size_t b = qwen4_pack_dense_nvfp4(w_fp8, w_scales, N, K, &g_lm_nv_w, &g_lm_nv_rs);
    if (!b) return 0;
    if (!g_lm_nv_pv) {
        if (cudaMalloc(&g_lm_nv_pv, (size_t)64 * 192 * sizeof(float)) != cudaSuccess) return 0;
        if (cudaMalloc(&g_lm_nv_pi, (size_t)64 * 192 * sizeof(int)) != cudaSuccess) return 0;
    }
    g_lm_nv_N = N;
    return b;
}

extern "C" int qwen4_lm_nvfp4_active(void) { return g_lm_nv_w != nullptr ? 1 : 0; }

extern "C" int qwen4_lm_nvfp4_argmax(const float *x, int *tok_out, int M) {
    if (!g_lm_nv_w || !x || !tok_out || M < 1 || M > 256) return 1;
    const int nb = g_lm_nv_N >> 4;
    const uint4 *wp = reinterpret_cast<const uint4 *>(g_lm_nv_w);
    for (int off = 0; off < M; off += 64) {
        int sub = (M - off > 64) ? 64 : (M - off);
        tf_quant_x_nvfp4_k<128><<<sub, 128, 0, cudaStreamPerThread>>>(x + (size_t)off * 2048, g_dnv_xq, g_dnv_xsb, g_dnv_xst, sub);
        if (sub <= 8) tf_lm_nvfp4_argmax_part_k<1><<<192, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, wp, g_lm_nv_rs, g_lm_nv_pv, g_lm_nv_pi, sub, nb);
        else if (sub <= 16) tf_lm_nvfp4_argmax_part_k<2><<<192, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, wp, g_lm_nv_rs, g_lm_nv_pv, g_lm_nv_pi, sub, nb);
        else if (sub <= 32) tf_lm_nvfp4_argmax_part_k<4><<<192, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, wp, g_lm_nv_rs, g_lm_nv_pv, g_lm_nv_pi, sub, nb);
        else tf_lm_nvfp4_argmax_part_k<8><<<192, 128, 0, cudaStreamPerThread>>>(g_dnv_xq, g_dnv_xsb, wp, g_lm_nv_rs, g_lm_nv_pv, g_lm_nv_pi, sub, nb);
        tf_lm_argmax_finish_k<<<sub, 256, 0, cudaStreamPerThread>>>(g_lm_nv_pv, g_lm_nv_pi, tok_out + off, 192);
    }
    return (int)cudaGetLastError();
}
