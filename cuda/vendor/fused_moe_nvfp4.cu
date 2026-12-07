#include "nvfp4.cuh"
#include "qwen4_kernels.h"
#include <cuda_runtime.h>

extern __shared__ float qwen4_smem[];

__global__ void fp8_table_kernel(float* o) {
    int i = threadIdx.x;
    if (i < 256) o[i] = fp8_e4m3_dev((unsigned char)i);
}

extern "C" int qwen4_fp8_table(float* d_out256) {
    fp8_table_kernel<<<1, 256>>>(d_out256);
    return (int)cudaGetLastError();
}

/* One launch: M tokens x 8 experts, gate and up, silu(gate)*up in registers. */
__global__ void fused_moe_gate_up_silu_nvfp4(
    const float* __restrict__ x,
    const unsigned char* __restrict__ gate_w,
    const unsigned char* __restrict__ gate_s,
    const float* __restrict__ gate_ts,
    const unsigned char* __restrict__ up_w,
    const unsigned char* __restrict__ up_s,
    const float* __restrict__ up_ts,
    const int* __restrict__ expert_ids,
    float* __restrict__ y,
    int N, int K) {
    const int m = (int)blockIdx.z;
    const int slot = (int)blockIdx.y;
    const int eid = expert_ids[m * 8 + slot];
    const float* xm = x + (size_t)m * (size_t)K;
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) qwen4_smem[i] = xm[i];
    __syncthreads();

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 4;
    const unsigned char* grow = gate_w + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 2);
    const unsigned char* gs = gate_s + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 16);
    const unsigned char* urow = up_w + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 2);
    const unsigned char* us = up_s + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 16);

    float gacc = 0.f, uacc = 0.f;
    for (int b = lane; b < nb; b += 32) {
        uint64_t gp, upv;
        gp = *reinterpret_cast<const uint64_t*>(grow + (size_t)b * 8);
        upv = *reinterpret_cast<const uint64_t*>(urow + (size_t)b * 8);
        float gpart = 0.f, upart = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            float xv = qwen4_smem[b * 16 + e];
            gpart += xv * e2m1_decode((int)((gp >> (e * 4)) & 0xF));
            upart += xv * e2m1_decode((int)((upv >> (e * 4)) & 0xF));
        }
        gacc += gpart * fp8_e4m3_dev(gs[b]);
        uacc += upart * fp8_e4m3_dev(us[b]);
    }
    gacc = warp_sum(gacc);
    uacc = warp_sum(uacc);
    if (lane == 0) {
        float g = gacc * gate_ts[eid];
        float u = uacc * up_ts[eid];
        float silu = g / (1.f + expf(-g));
        y[((size_t)m * 8 + (size_t)slot) * (size_t)N + (size_t)n] = silu * u;
    }
}

/* One launch: down_proj of 8 experts plus router weighted sum -> [M, N]. */
__global__ void fused_moe_down_wsum_nvfp4(
    const float* __restrict__ inter,
    const unsigned char* __restrict__ down_w,
    const unsigned char* __restrict__ down_s,
    const float* __restrict__ down_ts,
    const int* __restrict__ expert_ids,
    const float* __restrict__ top8_w,
    float* __restrict__ y,
    int N, int K) {
    const int m = (int)blockIdx.y;
    const float* src = inter + (size_t)m * 8 * (size_t)K;
    const int ninter = 8 * K;
    for (int i = (int)threadIdx.x; i < ninter; i += (int)blockDim.x) qwen4_smem[i] = src[i];
    __syncthreads();

    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int n = (int)blockIdx.x * 4 + warp;
    if (n >= N) return;

    const int nb = K >> 4;
    float acc = 0.f;
    for (int slot = 0; slot < 8; ++slot) {
        int eid = expert_ids[m * 8 + slot];
        const unsigned char* row = down_w + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 2);
        const unsigned char* sc = down_s + ((size_t)eid * (size_t)N + (size_t)n) * (size_t)(K / 16);
        const float* iv = qwen4_smem + slot * K;
        float part = 0.f;
        for (int b = lane; b < nb; b += 32) {
            uint64_t p = *reinterpret_cast<const uint64_t*>(row + (size_t)b * 8);
            float loc = 0.f;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                loc += iv[b * 16 + e] * e2m1_decode((int)((p >> (e * 4)) & 0xF));
            }
            part += loc * fp8_e4m3_dev(sc[b]);
        }
        part = warp_sum(part);
        if (lane == 0) acc += top8_w[m * 8 + slot] * part * down_ts[eid];
    }
    if (lane == 0) y[(size_t)m * (size_t)N + (size_t)n] = acc;
}

extern "C" int qwen4_launch_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K) {
    (void)E;
    dim3 block(128);
    dim3 grid((N + 3) / 4, 8, M);
    fused_moe_gate_up_silu_nvfp4<<<grid, block, (size_t)K * sizeof(float)>>>(
        x, gate_w, gate_s, gate_ts, up_w, up_s, up_ts, expert_ids, y, N, K);
    return (int)cudaGetLastError();
}

extern "C" int qwen4_launch_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K) {
    (void)E;
    dim3 block(128);
    dim3 grid((N + 3) / 4, M);
    fused_moe_down_wsum_nvfp4<<<grid, block, (size_t)8 * (size_t)K * sizeof(float)>>>(
        inter, down_w, down_s, down_ts, expert_ids, top8_w, y, N, K);
    return (int)cudaGetLastError();
}
