/* Integrated copy: gated RMS uses checkpoint w, matching the greedy engine. */
#include "qwen4_kernels.h"
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace cg = cooperative_groups;

__device__ __forceinline__ float core_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float core_softplus(float x) {
    return (x > 20.f) ? x : log1pf(expf(x));
}

__global__ void fused_gdn_core_m4_kernel(Qwen4GdnCoreParams p) {
    cg::grid_group grid = cg::this_grid();
    const int lane = (int)threadIdx.x & 31;
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int nthreads = (int)gridDim.x * (int)blockDim.x;
    const int wpb = (int)blockDim.x >> 5;
    const int warp = (int)blockIdx.x * wpb + ((int)threadIdx.x >> 5);
    const int nwarps = (int)gridDim.x * wpb;

    for (int t = 0; t < p.M; ++t) {
        const float* qkv_t = p.qkv + (size_t)t * 8192;
        for (int c = tid; c < 8192; c += nthreads) {
            float xcur = qkv_t[c];
            float s0 = p.conv_state[(size_t)c * 3 + 0];
            float s1 = p.conv_state[(size_t)c * 3 + 1];
            float s2 = p.conv_state[(size_t)c * 3 + 2];
            const float* w = p.w_conv + (size_t)c * 4;
            float yv = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * xcur;
            p.conv_out[c] = yv / (1.f + expf(-yv));
            p.conv_state[(size_t)c * 3 + 0] = s1;
            p.conv_state[(size_t)c * 3 + 1] = s2;
            p.conv_state[(size_t)c * 3 + 2] = xcur;
        }
        grid.sync();

        for (int job = warp; job < 32; job += nwarps) {
            int is_k = job >= 16;
            int h = job & 15;
            const float* src = p.conv_out + (is_k ? 2048 : 0) + h * 128;
            float* dst = (is_k ? p.kn : p.qn) + h * 128;
            float r0 = src[lane], r1 = src[lane + 32], r2 = src[lane + 64], r3 = src[lane + 96];
            float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = 1.f / sqrtf(ss + 1e-6f);
            float scale = is_k ? inv : inv / sqrtf(128.f);
            dst[lane] = r0 * scale;
            dst[lane + 32] = r1 * scale;
            dst[lane + 64] = r2 * scale;
            dst[lane + 96] = r3 * scale;
        }
        grid.sync();

        const float* a_t = p.a + (size_t)t * 32;
        const float* b_t = p.b + (size_t)t * 32;
        const float* vbase = p.conv_out + 4096;
        for (int job = warp; job < 32 * 128; job += nwarps) {
            int h = job >> 7;
            int row = job & 127;
            int ih = h >> 1;
            float sp = core_softplus(a_t[h] + p.dt_bias[h]);
            float g = -expf(p.A_log[h]) * sp;
            float eg = expf(g);
            float beta = 1.f / (1.f + expf(-b_t[h]));
            const float* kk = p.kn + ih * 128;
            const float* qq = p.qn + ih * 128;
            float* S = p.temporal + ((size_t)h * 128 + (size_t)row) * 128;
            float s0 = S[lane] * eg, s1 = S[lane + 32] * eg, s2 = S[lane + 64] * eg, s3 = S[lane + 96] * eg;
            float k0 = kk[lane], k1 = kk[lane + 32], k2 = kk[lane + 64], k3 = kk[lane + 96];
            float dot = core_warp_sum(s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            float bv = (vbase[h * 128 + row] - dot) * beta;
            s0 += bv * k0; s1 += bv * k1; s2 += bv * k2; s3 += bv * k3;
            S[lane] = s0; S[lane + 32] = s1; S[lane + 64] = s2; S[lane + 96] = s3;
            float q0 = qq[lane], q1 = qq[lane + 32], q2 = qq[lane + 64], q3 = qq[lane + 96];
            float od = core_warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3);
            if (lane == 0) p.core[h * 128 + row] = od;
        }
        grid.sync();

        const float* z_t = p.z + (size_t)t * 4096;
        float* gout = p.gated_out + (size_t)t * 4096;
        for (int job = warp; job < 32; job += nwarps) {
            int h = job;
            float* row = p.core + h * 128;
            float* dst = gout + h * 128;
            float r0 = row[lane], r1 = row[lane + 32], r2 = row[lane + 64], r3 = row[lane + 96];
            float ss = core_warp_sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = 1.f / sqrtf(ss / 128.f + 1e-6f);
            dst[lane] = r0 * inv * p.norm_w[lane] * (1.f / (1.f + expf(-z_t[h * 128 + lane])));
            dst[lane + 32] = r1 * inv * p.norm_w[lane + 32] * (1.f / (1.f + expf(-z_t[h * 128 + lane + 32])));
            dst[lane + 64] = r2 * inv * p.norm_w[lane + 64] * (1.f / (1.f + expf(-z_t[h * 128 + lane + 64])));
            dst[lane + 96] = r3 * inv * p.norm_w[lane + 96] * (1.f / (1.f + expf(-z_t[h * 128 + lane + 96])));
        }
        grid.sync();
    }
}

extern "C" int qwen4_gdn_core_scratch_floats(void) {
    return 8192 + 16 * 128 + 16 * 128 + 4096;
}

extern "C" void qwen4_gdn_core_bind_scratch(Qwen4GdnCoreParams* p, float* base) {
    p->conv_out = base;
    base += 8192;
    p->qn = base;
    base += 16 * 128;
    p->kn = base;
    base += 16 * 128;
    p->core = base;
}

extern "C" int qwen4_launch_gdn_core(const Qwen4GdnCoreParams* params) {
    int dev = 0;
    cudaGetDevice(&dev);
    int coop = 0;
    cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);
    if (!coop) return 1001;
    int block = 128;
    int per = 0;
    cudaError_t oe = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per, fused_gdn_core_m4_kernel, block, 0);
    if (oe != cudaSuccess) return (int)oe;
    int sms = 1;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = sms;
    if (per > 0 && grid > sms * per) grid = sms * per;
    if (grid < 1) grid = 1;
    Qwen4GdnCoreParams p = *params;
    void* args[] = {&p};
    cudaError_t e = cudaLaunchCooperativeKernel(
        (void*)fused_gdn_core_m4_kernel, dim3(grid), dim3(block), args, 0, 0);
    return (int)e;
}
