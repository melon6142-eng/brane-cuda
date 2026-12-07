#include "loop.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define ENTRY_EPS 1e-6f
#define kC 4
#define kH 2048

static constexpr int kThreads = 256;

static void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        printf("cuda error %s: %s\n", what, cudaGetErrorName(e));
    }
}

// static scratch, grown on demand
static float* g_msq_a = nullptr;
static float* g_msq_s = nullptr;
static float* g_ns_rms = nullptr;
static float* g_rms_sf = nullptr;
static float* g_rms_af = nullptr;
static int g_scratch_cap = 0;

static void ensure_scratch(int N) {
    if (N <= g_scratch_cap) return;
    if (g_scratch_cap > 0) {
        cudaFree(g_msq_a); cudaFree(g_msq_s); cudaFree(g_ns_rms);
        cudaFree(g_rms_sf); cudaFree(g_rms_af);
    }
    g_scratch_cap = N;
    cudaMalloc(&g_msq_a, N * sizeof(float));
    cudaMalloc(&g_msq_s, N * sizeof(float));
    cudaMalloc(&g_ns_rms, N * sizeof(float));
    cudaMalloc(&g_rms_sf, N * sizeof(float));
    cudaMalloc(&g_rms_af, N * sizeof(float));
}

// reduce per-stream sum of squares for anchor and s
__global__ void reduce_msq_kernel(const float* __restrict__ anchor, const float* __restrict__ s,
                                  float* __restrict__ msq_a, float* __restrict__ msq_s) {
    int i = blockIdx.x;
    const float* anch = anchor + (size_t)i * kH;
    const float* ss = s + (size_t)i * kH;
    float acc_a = 0.f, acc_s = 0.f;
    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) {
        float av = anch[idx];
        float sv = ss[idx];
        acc_a += av * av;
        acc_s += sv * sv;
    }
    __shared__ float sa[32], sc[32];
    __shared__ float bcast[2];
    for (int off = 16; off > 0; off >>= 1) {
        acc_a += __shfl_down_sync(0xffffffffu, acc_a, off);
        acc_s += __shfl_down_sync(0xffffffffu, acc_s, off);
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sa[warp] = acc_a; sc[warp] = acc_s; }
    __syncthreads();
    if (warp == 0) {
        float va = (lane < (kThreads >> 5)) ? sa[lane] : 0.f;
        float vs = (lane < (kThreads >> 5)) ? sc[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, off);
            vs += __shfl_down_sync(0xffffffffu, vs, off);
        }
        if (lane == 0) { bcast[0] = va / (float)kH; bcast[1] = vs / (float)kH; }
    }
    __syncthreads();
    if (threadIdx.x == 0) { msq_a[i] = bcast[0]; msq_s[i] = bcast[1]; }
}

__global__ void prepare_pair_kernel(const float* __restrict__ anchor, const float* __restrict__ s,
                                    const float* __restrict__ msq_a, const float* __restrict__ msq_s,
                                    float* __restrict__ pair_buf,
                                    float* __restrict__ ns_rms, float* __restrict__ rms_sf,
                                    float* __restrict__ rms_af) {
    int i = blockIdx.x;
    float ms_a = msq_a[i];
    float ms_s = msq_s[i];
    float rms_a = sqrtf(ms_a + ENTRY_EPS);
    float rms_s = sqrtf(ms_s + ENTRY_EPS);
    float req_ns_rms = sqrtf(ms_s / (ms_s + ENTRY_EPS) + ENTRY_EPS);
    rms_af[i] = rms_a;
    rms_sf[i] = rms_s;
    ns_rms[i] = req_ns_rms;
    float* pair = pair_buf + (size_t)i * 4096;
    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) {
        pair[idx] = s[(size_t)i * kH + idx] / rms_s;
        pair[kH + idx] = anchor[(size_t)i * kH + idx] / rms_a;
    }
}

__global__ void finalize_full_kernel(const float* __restrict__ anchor, const float* __restrict__ s,
                                     const float* __restrict__ gs, const float* __restrict__ gm,
                                     const float* __restrict__ ns_rms, const float* __restrict__ rms_sf,
                                     const float* __restrict__ rms_af,
                                     const float* __restrict__ delta, float* __restrict__ out,
                                     int delta_rms_match) {
    int i = blockIdx.x;
    int c = i % kC;
    const float* anch = anchor + (size_t)i * kH;
    const float* ss = s + (size_t)i * kH;
    const float* dl = delta + (size_t)i * kH;
    const float* gsc = gs + (size_t)c * kH;
    const float* gmc = gm + (size_t)c * kH;
    float ns_rms_v = ns_rms[i];
    float rms_a = rms_af[i];
    float rms_s = rms_sf[i];

    float acc_d = 0.f;
    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) acc_d += dl[idx] * dl[idx];
    __shared__ float sh[32], bcast;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) acc_d += __shfl_down_sync(0xffffffffu, acc_d, off);
    if (lane == 0) sh[warp] = acc_d;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (kThreads >> 5)) ? sh[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) bcast = sqrtf(v / (float)kH + ENTRY_EPS);
    }
    __syncthreads();
    float delta_rms = bcast;

    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) {
        float anch_v = anch[idx];
        float s_v = ss[idx];
        float ns = s_v / rms_s;
        float s_hat = ns * (rms_a / ns_rms_v);
        float delta_v = dl[idx];
        float gm_term;
        if (delta_rms_match) {
            gm_term = tanhf(gmc[idx]) * (delta_v * (rms_a / delta_rms));
        } else {
            gm_term = gmc[idx] * delta_v;
        }
        float o = anch_v + tanhf(gsc[idx]) * (s_hat - anch_v) + gm_term;
        out[(size_t)i * kH + idx] = o;
    }
}

__global__ void zeroshot_kernel(const float* __restrict__ anchor, const float* __restrict__ s,
                                float* __restrict__ out) {
    int i = blockIdx.x;
    const float* anch = anchor + (size_t)i * kH;
    const float* ss = s + (size_t)i * kH;
    float acc_a = 0.f, acc_s = 0.f;
    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) {
        float av = anch[idx];
        float sv = ss[idx];
        acc_a += av * av;
        acc_s += sv * sv;
    }
    __shared__ float sa[32], sc[32], bcast_a, bcast_s;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        acc_a += __shfl_down_sync(0xffffffffu, acc_a, off);
        acc_s += __shfl_down_sync(0xffffffffu, acc_s, off);
    }
    if (lane == 0) { sa[warp] = acc_a; sc[warp] = acc_s; }
    __syncthreads();
    if (warp == 0) {
        float va = (lane < (kThreads >> 5)) ? sa[lane] : 0.f;
        float vs = (lane < (kThreads >> 5)) ? sc[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, off);
            vs += __shfl_down_sync(0xffffffffu, vs, off);
        }
        if (lane == 0) { bcast_a = va / (float)kH; bcast_s = vs / (float)kH; }
    }
    __syncthreads();
    float rms_a = sqrtf(bcast_a + ENTRY_EPS);
    float rms_s = sqrtf(bcast_s + ENTRY_EPS);
    float factor = rms_a / rms_s;
    float* o = out + (size_t)i * kH;
    for (int idx = threadIdx.x; idx < kH; idx += blockDim.x) o[idx] = ss[idx] * factor;
}

__global__ void cd_hidden_kernel(const float* __restrict__ final_h, const float* __restrict__ ref_h,
                                 float* __restrict__ out, float omega) {
    int i = blockIdx.x;
    const float* mf = final_h + (size_t)i * kH;
    const float* rf = ref_h + (size_t)i * kH;
    float* o = out + (size_t)i * kH;

    float acc_mf = 0.f, acc_pushed = 0.f;
    float push_reg[8];
    int cnt = 0;
    for (int idx = threadIdx.x; idx < kH; idx += kThreads, ++cnt) {
        float mf_v = mf[idx];
        float pushed = mf_v + omega * (mf_v - rf[idx]);
        push_reg[cnt] = pushed;
        acc_mf += mf_v * mf_v;
        acc_pushed += pushed * pushed;
    }
    __shared__ float sh[32], bcast_mf, bcast_pushed;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        acc_mf += __shfl_down_sync(0xffffffffu, acc_mf, off);
        acc_pushed += __shfl_down_sync(0xffffffffu, acc_pushed, off);
    }
    if (lane == 0) { sh[warp] = acc_mf; }
    __syncthreads();
    float mf_sum = 0.f;
    if (warp == 0) {
        float v = (lane < (kThreads >> 5)) ? sh[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) bcast_mf = v;
    }
    // reuse sh for pushed
    __syncthreads();
    if (lane == 0) { sh[warp] = acc_pushed; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (kThreads >> 5)) ? sh[lane] : 0.f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) bcast_pushed = v;
    }
    __syncthreads();
    float rms_mf = sqrtf(bcast_mf / (float)kH + ENTRY_EPS);
    float rms_pushed = sqrtf(bcast_pushed / (float)kH + ENTRY_EPS);
    float factor = rms_mf / rms_pushed;

    cnt = 0;
    for (int idx = threadIdx.x; idx < kH; idx += kThreads, ++cnt) {
        o[idx] = push_reg[cnt] * factor;
    }
}

// ---------- host ----------
static cublasHandle_t g_cublas = nullptr;

static cublasHandle_t get_cublas() {
    if (!g_cublas) {
        cublasCreate(&g_cublas);
        cublasSetStream(g_cublas, cudaStreamPerThread);
    }
    return g_cublas;
}

void qwen4_loop_workspace_entry(
    const float* anchor, const float* s,
    const float* gs, const float* gm, const float* a, const float* b,
    float* out, float* pair_buf, float* z_buf,
    int M, int r, int delta_rms_match, int zero_mode)
{
    int N = M * kC;
    if (N <= 0) return;

    if (zero_mode != 0) {
        if (out != anchor) {
            cudaMemcpyAsync(out, anchor, (size_t)N * kH * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        }
            return;
    }

    ensure_scratch(N);

    if (gs == nullptr || gm == nullptr || r <= 0 || a == nullptr || b == nullptr) {
        zeroshot_kernel<<<N, kThreads>>>(anchor, s, out);
            return;
    }

    reduce_msq_kernel<<<N, kThreads>>>(anchor, s, g_msq_a, g_msq_s);
    prepare_pair_kernel<<<N, kThreads>>>(anchor, s, g_msq_a, g_msq_s,
                                         pair_buf, g_ns_rms, g_rms_sf, g_rms_af);

    cublasHandle_t h = get_cublas();
    const float alpha = 1.0f, beta = 0.0f;
    // GEMM 1: z[N,r] = pair[N,4096] @ a[4096,r]
    // row-major mapping (col-major cuBLAS):
    //   A' = a as col-major (r x 4096), lda = r
    //   B' = pair as col-major (4096 x N), ldb = 4096
    //   C' = z as col-major (r x N), ldc = r
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, r, N, 4096,
                &alpha, a, r, pair_buf, 4096, &beta, z_buf, r);
    // GEMM 2: delta[N,2048] = z[N,r] @ b[r,2048]
    //   A' = b as col-major (2048 x r), lda = 2048
    //   B' = z as col-major (r x N), ldb = r
    //   C' = delta as col-major (2048 x N), ldc = 2048
    // reuse pair_buf ([N,4096]) for delta ([N,2048]) — pair no longer needed here
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 2048, N, r,
                &alpha, b, 2048, z_buf, r, &beta, pair_buf, 2048);

    finalize_full_kernel<<<N, kThreads>>>(anchor, s, gs, gm,
        g_ns_rms, g_rms_sf, g_rms_af,
        pair_buf, out, delta_rms_match);
}

void qwen4_loop_cd_hidden(
    const float* final_h, const float* ref_h, float* out,
    int M, float omega)
{
    int N = M * kC;
    if (N <= 0) return;
    if (omega == 0.0f) {
        if (out != final_h) {
            cudaMemcpyAsync(out, final_h, (size_t)N * kH * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread);
        }
            return;
    }
    cd_hidden_kernel<<<N, kThreads>>>(final_h, ref_h, out, omega);
}
