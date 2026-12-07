// qwen4-rs CUDA kernels (pure CUDA C++; uses libcuda/cudart only).
//
// Optimized warp-per-row NVFP4 GEMV, 8-expert batch (grid.y=8),
// warp-per-row BF16/FP8 dense GEMV, and the M1 reference kernels.
//
// Exported C ABI (see src/main.rs):
//   qwen4_cuda_ok()
//   qwen4_device_info(name, len, free_b, total_b, major, minor)
//   qwen4_rmsnorm / qwen4_rmsnorm_time            (M1)
//   qwen4_gemv / qwen4_gemv_time                    (M1, kept for reference)
//   qwen4_gemv_v2_time(...)  NVFP4 optimized, slots-major
//   qwen4_gemv_top8_time(...)  8-expert batch, groups-major
//   qwen4_bf16_gemv_time(...)  dense BF16, slots-major
//   qwen4_fp8_gemv_time(...)   dense FP8 E4M3, slots-major(+per-row scale)
//
// All `_time` functions allocate device buffers internally, fill `y`
// (last slot's result), and return avg ms per launch across all slots/iters.

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CHECK_CUDA(expr)                                                  \
    do {                                                                  \
        cudaError_t e_ = (expr);                                          \
        if (e_ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %d: %s\n", #expr, __LINE__,   \
                    cudaGetErrorString(e_));                              \
            exit(3);                                                      \
        }                                                                 \
    } while (0)

extern "C" int qwen4_cuda_ok() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 0;
    return (cudaDeviceSynchronize() == cudaSuccess) ? 1 : 0;
}

extern "C" void qwen4_device_info(char* name, int len, unsigned long long* free_b,
                                  unsigned long long* total_b, int* major, int* minor) {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::strncpy(name, prop.name, len - 1);
    name[len - 1] = '\0';
    size_t free_b2, total_b2;
    CHECK_CUDA(cudaMemGetInfo(&free_b2, &total_b2));
    *free_b = (unsigned long long)free_b2;
    *total_b = (unsigned long long)total_b2;
    *major = prop.major;
    *minor = prop.minor;
}

// ------------------------ RMSNorm (M1, kept) ------------------------

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, int n, float eps) {
    __shared__ float sdata[1024];
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += x[j] * x[j];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < (unsigned int)s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)n;
    float r = rsqrtf(mean + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) y[j] = x[j] * r * w[j];
}

extern "C" void qwen4_rmsnorm(const float* x_host, const float* w_host, float* y_host,
                              int n, float eps) {
    float *x, *w, *y;
    CHECK_CUDA(cudaMalloc(&x, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&w, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(x, x_host, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(w, w_host, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    rmsnorm_kernel<<<1, 1024>>>(x, w, y, n, eps);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(y_host, y, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(x); cudaFree(w); cudaFree(y);
}

extern "C" float qwen4_rmsnorm_time(const float* x_host, const float* w_host, float* y_host,
                                    int n, float eps, int warmup, int iters) {
    float *x, *w, *y;
    CHECK_CUDA(cudaMalloc(&x, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&w, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y, (size_t)n * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(x, x_host, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(w, w_host, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    for (int i = 0; i < warmup; i++) rmsnorm_kernel<<<1, 1024>>>(x, w, y, n, eps);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) rmsnorm_kernel<<<1, 1024>>>(x, w, y, n, eps);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaMemcpy(y_host, y, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(x); cudaFree(w); cudaFree(y);
    return ms / (float)iters;
}

// ------------------------ NVFP4 (M1, kept for reference) ------------------------

__device__ __forceinline__ float nib_lookup(int nib) {
    float tab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return tab[nib & 7];
}

__device__ __forceinline__ float fp8_scale(unsigned char b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    __half h = __half(hr);
    return __half2float(h);
}

__global__ void gemv_kernel(const unsigned char* __restrict__ packed,
                           const unsigned char* __restrict__ scales,
                           float ts, const float* __restrict__ x,
                           float* __restrict__ y, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const unsigned char* row = packed + (size_t)n * (K / 2);
    const unsigned char* srow = scales + (size_t)n * (K / 16);
    float acc = 0.0f;
    for (int k = 0; k < K; k += 2) {
        unsigned char b = row[k / 2];
        int nib0 = b & 0x0F;
        int nib1 = (b >> 4) & 0x0F;
        float v0 = nib_lookup(nib0);
        float v1 = nib_lookup(nib1);
        if (nib0 & 8) v0 = -v0;
        if (nib1 & 8) v1 = -v1;
        float s0 = fp8_scale(srow[k / 16]);
        float s1 = fp8_scale(srow[(k + 1) / 16]);
        acc += x[k] * v0 * s0 + x[k + 1] * v1 * s1;
    }
    y[n] = ts * acc;
}

extern "C" void qwen4_gemv(const unsigned char* packed_host, const unsigned char* scales_host,
                           float ts, const float* x_host, float* y_host, int N, int K) {
    unsigned char *packed, *scales;
    float *x, *y;
    size_t p_bytes = (size_t)N * (K / 2);
    size_t s_bytes = (size_t)N * (K / 16);
    CHECK_CUDA(cudaMalloc(&packed, p_bytes));
    CHECK_CUDA(cudaMalloc(&scales, s_bytes));
    CHECK_CUDA(cudaMalloc(&x, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(packed, packed_host, p_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scales, scales_host, s_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(x, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    gemv_kernel<<<blocks, threads>>>(packed, scales, ts, x, y, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(y_host, y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(packed); cudaFree(scales); cudaFree(x); cudaFree(y);
}

extern "C" float qwen4_gemv_time(const unsigned char* packed_host,
                                 const unsigned char* scales_host,
                                 float ts, const float* x_host, float* y_host,
                                 int N, int K, int warmup, int iters) {
    unsigned char *packed, *scales;
    float *x, *y;
    size_t p_bytes = (size_t)N * (K / 2);
    size_t s_bytes = (size_t)N * (K / 16);
    CHECK_CUDA(cudaMalloc(&packed, p_bytes));
    CHECK_CUDA(cudaMalloc(&scales, s_bytes));
    CHECK_CUDA(cudaMalloc(&x, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(packed, packed_host, p_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scales, scales_host, s_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(x, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    for (int i = 0; i < warmup; i++) gemv_kernel<<<blocks, threads>>>(packed, scales, ts, x, y, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) gemv_kernel<<<blocks, threads>>>(packed, scales, ts, x, y, N, K);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaMemcpy(y_host, y, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(packed); cudaFree(scales); cudaFree(x); cudaFree(y);
    return ms / (float)iters;
}

// ------------------------ NVFP4 optimized (warp-per-row, uint64-block) ------------------------

__device__ __forceinline__ float e2m1_lut(int nib) {
    float tab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = tab[nib & 7];
    if (nib & 8) v = -v;
    return v;
}

// block = 128 threads (4 warps = 4 rows); dynamic shared = K floats (x cache)
__global__ void gemv_v2_kernel(const unsigned char* __restrict__ packed,
                              const unsigned char* __restrict__ scales,
                              float ts, const float* __restrict__ x,
                              float* __restrict__ y, int N, int K) {
    extern __shared__ float x_shared[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = x[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const unsigned char* row = packed + (size_t)n * (K / 2);
    const unsigned char* srow = scales + (size_t)n * (K / 16);
    int num_blocks = K >> 4;  // 16 elements per block
    float acc = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        uint64_t p = *reinterpret_cast<const uint64_t*>(row + (size_t)b * 8);
        float s = fp8_scale(srow[b]);
        float part = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            int nib = (p >> (e * 4)) & 0xF;
            part += x_shared[b * 16 + e] * e2m1_lut(nib);
        }
        acc += part * s;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = ts * acc;
}

extern "C" float qwen4_gemv_v2_time(const unsigned char* packed_host,
                                     const unsigned char* scales_host,
                                     float ts, const float* x_host, float* y_host,
                                     int N, int K, int slots, int iters,
                                     unsigned long long scratch_bytes, int do_evict) {
    size_t slot_p = (size_t)N * (K / 2);
    size_t slot_s = (size_t)N * (K / 16);
    unsigned char *dpacked, *dscales;
    float *dx, *dy, *dscratch;
    CHECK_CUDA(cudaMalloc(&dpacked, slot_p * slots));
    CHECK_CUDA(cudaMalloc(&dscales, slot_s * slots));
    CHECK_CUDA(cudaMalloc(&dx, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dpacked, packed_host, slot_p * slots, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dscales, scales_host, slot_s * slots, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

    if (do_evict && scratch_bytes > 0) {
        CHECK_CUDA(cudaMalloc(&dscratch, scratch_bytes));
        CHECK_CUDA(cudaMemset(dscratch, 0xAB, scratch_bytes));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    int threads = 128;
    int blocks = (N + 3) / 4;
    int shmem = K * sizeof(float);

    int total = slots * iters;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        for (int s = 0; s < slots; s++) {
            gemv_v2_kernel<<<blocks, threads, shmem>>>(
                dpacked + (size_t)s * slot_p, dscales + (size_t)s * slot_s,
                ts, dx, dy, N, K);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(y_host, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dpacked); cudaFree(dscales); cudaFree(dx); cudaFree(dy);
    if (do_evict && scratch_bytes > 0) cudaFree(dscratch);
    if (getenv("QWEN4_DEBUG")) fprintf(stderr, "DEBUG gemv_v2: ms=%.4f total=%d avg=%.2f us\n", ms, total, ms / (float)total * 1000.0f);
    return ms;
}

// ------------------------ NVFP4 top-8 batch (grid.y=8) ------------------------

__global__ void gemv_top8_kernel(const unsigned char* __restrict__ packed,
                                const unsigned char* __restrict__ scales,
                                const float* __restrict__ ts_arr,
                                const float* __restrict__ x,
                                float* __restrict__ y, int N, int K) {
    extern __shared__ float x_shared[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = x[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    int e = blockIdx.y;
    float ts = ts_arr[e];

    size_t slot_p = (size_t)N * (K / 2);
    size_t slot_s = (size_t)N * (K / 16);
    const unsigned char* row = packed + (size_t)e * slot_p + (size_t)n * (K / 2);
    const unsigned char* srow = scales + (size_t)e * slot_s + (size_t)n * (K / 16);

    int num_blocks = K >> 4;
    float acc = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        uint64_t p = *reinterpret_cast<const uint64_t*>(row + (size_t)b * 8);
        float s = fp8_scale(srow[b]);
        float part = 0.0f;
        #pragma unroll
        for (int x = 0; x < 16; x++) {
            int nib = (p >> (x * 4)) & 0xF;
            part += x_shared[b * 16 + x] * e2m1_lut(nib);
        }
        acc += part * s;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[e * N + n] = ts * acc;
}

extern "C" float qwen4_gemv_top8_time(const unsigned char* packed_host,
                                       const unsigned char* scales_host,
                                       float ts, const float* x_host, float* y_host,
                                       int N, int K, int groups, int iters,
                                       unsigned long long scratch_bytes, int do_evict) {
    size_t slot_p = (size_t)N * (K / 2);
    size_t slot_s = (size_t)N * (K / 16);
    unsigned char *dpacked, *dscales;
    float *dx, *dy, *dscratch, *d_ts;
    CHECK_CUDA(cudaMalloc(&dpacked, slot_p * 8 * groups));
    CHECK_CUDA(cudaMalloc(&dscales, slot_s * 8 * groups));
    CHECK_CUDA(cudaMalloc(&dx, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, (size_t)N * 8 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ts, (size_t)8 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dpacked, packed_host, slot_p * 8 * groups, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dscales, scales_host, slot_s * 8 * groups, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    // ts is a single host value; replicate across all 8 experts
    {   float ts8[8];
        for (int i = 0; i < 8; i++) ts8[i] = ts;
        CHECK_CUDA(cudaMemcpy(d_ts, ts8, sizeof(ts8), cudaMemcpyHostToDevice));
    }

    if (do_evict && scratch_bytes > 0) {
        CHECK_CUDA(cudaMalloc(&dscratch, scratch_bytes));
        CHECK_CUDA(cudaMemset(dscratch, 0xAB, scratch_bytes));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    int threads = 128;
    int blocks = (N + 3) / 4;
    int shmem = K * sizeof(float);

    int total = groups * iters;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        for (int g = 0; g < groups; g++) {
            dim3 grid(blocks, 8);
            gemv_top8_kernel<<<grid, threads, shmem>>>(
                dpacked + (size_t)g * 8 * slot_p,
                dscales + (size_t)g * 8 * slot_s,
                d_ts, dx, dy, N, K);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(y_host, dy, (size_t)N * 8 * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dpacked); cudaFree(dscales); cudaFree(dx); cudaFree(dy); cudaFree(d_ts);
    if (do_evict && scratch_bytes > 0) cudaFree(dscratch);
    if (getenv("QWEN4_DEBUG")) fprintf(stderr, "DEBUG gemv_top8: ms=%.4f total=%d avg=%.2f us\n", ms, total, ms / (float)total * 1000.0f);
    return ms;
}

// ------------------------ Dense BF16 (warp-per-row, uint4 vector loads) ------------------------

__global__ void bf16_gemv_kernel_v2(const unsigned char* __restrict__ w,
                                   const float* __restrict__ x,
                                   float* __restrict__ y, int N, int K) {
    extern __shared__ float x_shared[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = x[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    // Each row: K bf16 = 2K bytes = K/8 uint4s
    const uint4* row = reinterpret_cast<const uint4*>(w + (size_t)n * 2 * K);
    int num_uint4 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < num_uint4; i += 32) {
        uint4 u = row[i];
        const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&u);
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            part += x_shared[i * 8 + j] * __bfloat162float(vals[j]);
        }
        acc += part;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = acc;
}

extern "C" float qwen4_bf16_gemv_time(const unsigned char* w_host,
                                       const float* x_host,
                                       float* y_host,
                                       int N, int K, int slots, int iters,
                                       unsigned long long scratch_bytes, int do_evict) {
    size_t slot_w = (size_t)N * 2 * K;
    unsigned char *dw;
    float *dx, *dy, *dscratch;
    CHECK_CUDA(cudaMalloc(&dw, slot_w * slots));
    CHECK_CUDA(cudaMalloc(&dx, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dw, w_host, slot_w * slots, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

    if (do_evict && scratch_bytes > 0) {
        CHECK_CUDA(cudaMalloc(&dscratch, scratch_bytes));
        CHECK_CUDA(cudaMemset(dscratch, 0xA0, scratch_bytes));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    int threads = 128;
    int blocks = (N + 3) / 4;
    int shmem = K * sizeof(float);

    int total = slots * iters;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        for (int s = 0; s < slots; s++) {
            bf16_gemv_kernel_v2<<<blocks, threads, shmem>>>(
                dw + (size_t)s * slot_w, dx, dy, N, K);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(y_host, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    if (do_evict && scratch_bytes > 0) cudaFree(dscratch);
    if (getenv("QWEN4_DEBUG")) fprintf(stderr, "DEBUG bf16_gemv: ms=%.4f total=%d avg=%.2f us\n", ms, total, ms / (float)total * 1000.0f);
    return ms;
}

// ------------------------ Dense FP8 E4M3 (per-row scale, uint4 vector loads) ------------------------

__global__ void fp8_gemv_kernel_v2(const unsigned char* __restrict__ w,
                                  const float* __restrict__ x,
                                  const float* __restrict__ scales,
                                  float* __restrict__ y, int N, int K) {
    extern __shared__ float x_shared[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = x[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const uint4* row = reinterpret_cast<const uint4*>(w + (size_t)n * K);
    int num_uint4 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < num_uint4; i += 32) {
        uint4 u = row[i];
        const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&u);
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            part += x_shared[i * 16 + j] * fp8_scale(bytes[j]);
        }
        acc += part;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[n] = acc * scales[n];
}

extern "C" float qwen4_fp8_gemv_time(const unsigned char* w_host,
                                       const float* x_host,
                                       const float* scales_host,
                                       float* y_host,
                                       int N, int K, int slots, int iters,
                                       unsigned long long scratch_bytes, int do_evict) {
    size_t slot_w = (size_t)N * (size_t)K;
    size_t slot_scales = (size_t)N * sizeof(float);
    unsigned char *dw;
    float *dx, *dy, *dscales, *dscratch;
    CHECK_CUDA(cudaMalloc(&dw, slot_w * slots));
    CHECK_CUDA(cudaMalloc(&dscales, slot_scales * slots));
    CHECK_CUDA(cudaMalloc(&dx, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(dw, w_host, slot_w * slots, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dscales, scales_host, slot_scales * slots, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

    if (do_evict && scratch_bytes > 0) {
        CHECK_CUDA(cudaMalloc(&dscratch, scratch_bytes));
        CHECK_CUDA(cudaMemset(dscratch, 0xA0, scratch_bytes));
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    int threads = 128;
    int blocks = (N + 3) / 4;
    int shmem = K * sizeof(float);

    int total = slots * iters;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        for (int s = 0; s < slots; s++) {
            fp8_gemv_kernel_v2<<<blocks, threads, shmem>>>(
                dw + (size_t)s * slot_w, dx, dscales + (size_t)s * slot_scales, dy, N, K);
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(y_host, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dscales);
    if (do_evict && scratch_bytes > 0) cudaFree(dscratch);
    if (getenv("QWEN4_DEBUG")) fprintf(stderr, "DEBUG fp8_gemv: ms=%.4f total=%d avg=%.2f us\n", ms, total, ms / (float)total * 1000.0f);
    return ms;
}

// =====================================================================
// M2-B1: Hyper-Connection + MoE parity kernels
// =====================================================================

// 1 warp = 1 row fp32 GEMV (shared x)
__global__ void gemv_fp32_kernel(const float* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int N, int K) {
    extern __shared__ float x_shared[];
    int tok = (int)blockIdx.y;
    const float* xs = x + (size_t)tok * (size_t)K;
    float* ys = y + (size_t)tok * (size_t)N;
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = xs[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const float* row = w + (size_t)n * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc += x_shared[i] * row[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) ys[n] = acc;
}

// Per-stream grouped Gemma RMSNorm (affine (1+w), eps)
__global__ void rms_norm_stream_kernel(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ y,
                                       int H, int HC, float eps) {
    int s = blockIdx.x;
    int off = s * H;
    __shared__ float sdata[256];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = x[off + i];
        sum += v * v;
    }
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < (unsigned int)k) sdata[threadIdx.x] += sdata[threadIdx.x + k];
        __syncthreads();
    }
    float mean = sdata[0] / (float)H;
    float rrms = rsqrtf(mean + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        y[off + i] = x[off + i] * rrms * (1.0f + w[off + i]);
    }
}

// SiLU of x * scale_inv
__global__ void silu_scale_kernel(float* __restrict__ x, float scale_inv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale_inv;
    float sv = 1.0f / (1.0f + expf(-v));
    x[i] = v * sv;
}

// gate_mix: out[h] = mean_s sigmoid(gate[s*H+h]) * xn[s*H+h]
__global__ void gate_mix_kernel(const float* __restrict__ xn,
                                 const float* __restrict__ gate,
                                 float* __restrict__ out,
                                 int H, int HC) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float acc = 0.0f;
    for (int s = 0; s < HC; s++) {
        float g = gate[s * H + h];
        float sv = 1.0f / (1.0f + expf(-g));
        acc += sv * xn[s * H + h];
    }
    out[h] = acc / (float)HC;
}

// combine_and_mix: out[s*H+h] = res[s*H+h] + block[h] * 2*sigmoid(inj[s]/HC)
__global__ void combine_4stream_kernel(const float* __restrict__ res,
                                       const float* __restrict__ block,
                                       const float* __restrict__ inj,
                                       float* __restrict__ out,
                                       int H, int HC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HC * H) return;
    int s = idx / H;
    int h = idx % H;
    float inj_gate = 2.0f / (1.0f + expf(-inj[s] / (float)HC));
    out[idx] = res[idx] + block[h] * inj_gate;
}

// silu(gate) * up (per element)
__global__ void silu_mul_kernel(const float* __restrict__ g,
                                 const float* __restrict__ u,
                                 float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = g[i];
    float sv = 1.0f / (1.0f + expf(-v));
    out[i] = (v * sv) * u[i];
}

// per-expert top-K weighted sum: out[h] = sum_e w[e] * expert_out[e*H + h]
__global__ void wsum_kernel(const float* __restrict__ expert_out,
                            const float* __restrict__ weights,
                            float* __restrict__ out,
                            int H, int E) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H) return;
    float acc = 0.0f;
    for (int e = 0; e < E; e++) acc += weights[e] * expert_out[e * H + h];
    out[h] = acc;
}

// scalar kernel: shared_expert gate sigmoid multiply
__global__ void sigmoid_mul_kernel(const float* __restrict__ sig,
                                   const float* __restrict__ x,
                                   float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = sig[0];
    float sv = 1.0f / (1.0f + expf(-v));
    out[i] = x[i] * sv;
}

// RMSNorm over per-stream; block = 256 threads, one block per stream
static void launch_rms_norm(const float* x, const float* w, float* y, int H, int HC, float eps) {
    rms_norm_stream_kernel<<<HC, 256>>>(x, w, y, H, HC, eps);
}

// full pipeline in the timed loop (defined below to avoid forward-decl pain)
extern "C" float qwen4_hc_forward_time(
    const float* h_host, const float* norm_host,
    const float* w_down_host, const float* w_inject_host, const float* w_up_host,
    float* block_in_host, float* xn_host, float* lowrank_host, float* injection_host,
    int H, int HC, int rank, float eps, int warmup, int iters)
{
    int H2 = HC * H;
    float *hd, *normd, *downd, *injectd, *upd;
    float *xn_d, *lowrank_d, *injection_d, *gate_d, *combined_d, *block_in_d;
    CHECK_CUDA(cudaMalloc(&hd, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&normd, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&downd, (size_t)rank * H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&injectd, (size_t)HC * H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&upd, (size_t)H2 * rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&xn_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&lowrank_d, (size_t)rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&injection_d, (size_t)HC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&block_in_d, (size_t)H * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(hd, h_host, (size_t)H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(normd, norm_host, (size_t)H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(downd, w_down_host, (size_t)rank * H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(injectd, w_inject_host, (size_t)HC * H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(upd, w_up_host, (size_t)H2 * rank * sizeof(float), cudaMemcpyHostToDevice));

    int threads_down = 128;
    int blocks_down = (rank + 3) / 4;
    int blocks_inj = (HC + 3) / 4;
    int blocks_up = (H2 + 3) / 4;
    int blocks_gate = (H + 255) / 256;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (int i = 0; i < warmup + iters; i++) {
        if (i == warmup) CHECK_CUDA(cudaEventRecord(start));
        launch_rms_norm(hd, normd, xn_d, H, HC, eps);
        gemv_fp32_kernel<<<blocks_down, threads_down, H2 * sizeof(float)>>>(
            downd, xn_d, lowrank_d, rank, H2);
        silu_scale_kernel<<<(rank + 255) / 256, 256>>>(lowrank_d, 0.25f, rank);
        gemv_fp32_kernel<<<blocks_inj, threads_down, H2 * sizeof(float)>>>(
            injectd, xn_d, injection_d, HC, H2);
        gemv_fp32_kernel<<<blocks_up, threads_down, rank * sizeof(float)>>>(
            upd, lowrank_d, gate_d, H2, rank);
        gate_mix_kernel<<<blocks_gate, 256>>>(xn_d, gate_d, block_in_d, H, HC);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(block_in_host, block_in_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(xn_host, xn_d, (size_t)H2 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(lowrank_host, lowrank_d, (size_t)rank * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(injection_host, injection_d, (size_t)HC * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(hd); cudaFree(normd); cudaFree(downd); cudaFree(injectd); cudaFree(upd);
    cudaFree(xn_d); cudaFree(lowrank_d); cudaFree(injection_d); cudaFree(gate_d); cudaFree(block_in_d);

    return ms / (float)iters;
}

// Final combine: out = wsum + shared_out
__global__ void final_combine_kernel(const float* __restrict__ a,
                                      const float* __restrict__ b,
                                      float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

// combine + mix (combine_and_mix) in one shot with optional timing
extern "C" float qwen4_hc_combine_forward_time(
    const float* res_host, const float* block_out_host, const float* inj_logits_host,
    const float* norm_host,
    const float* w_down_host, const float* w_inject_host, const float* w_up_host,
    float* combined_out_host, float* xn_host, float* block_in_host,
    float* injection_out_host, int H, int HC, int rank, float eps, int warmup, int iters)
{
    int H2 = HC * H;
    float *res_d, *block_d, *inj_d, *normd, *downd, *injectd, *upd;
    float *combined_d, *xn_d, *lowrank_d, *injection_d, *gate_d, *out_d;
    CHECK_CUDA(cudaMalloc(&res_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&block_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&inj_d, (size_t)HC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&normd, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&downd, (size_t)rank * H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&injectd, (size_t)HC * H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&upd, (size_t)H2 * rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&combined_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&xn_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&lowrank_d, (size_t)rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&injection_d, (size_t)HC * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_d, (size_t)H2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_d, (size_t)H * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(res_d, res_host, (size_t)H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(block_d, block_out_host, (size_t)H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(inj_d, inj_logits_host, (size_t)HC * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(normd, norm_host, (size_t)H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(downd, w_down_host, (size_t)rank * H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(injectd, w_inject_host, (size_t)HC * H2 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(upd, w_up_host, (size_t)H2 * rank * sizeof(float), cudaMemcpyHostToDevice));

    int threads_down = 128;
    int blocks_down = (rank + 3) / 4;
    int blocks_inj = (HC + 3) / 4;
    int blocks_up = (H2 + 3) / 4;
    int blocks_gate = (H + 255) / 256;
    int shmem_H = H * sizeof(float);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (int i = 0; i < warmup + iters; i++) {
        if (i == warmup) CHECK_CUDA(cudaEventRecord(start));
        combine_4stream_kernel<<<(H2 + 255) / 256, 256>>>(res_d, block_d, inj_d, combined_d, H, HC);
        launch_rms_norm(combined_d, normd, xn_d, H, HC, eps);
        gemv_fp32_kernel<<<blocks_down, threads_down, H2 * sizeof(float)>>>(downd, xn_d, lowrank_d, rank, H2);
        silu_scale_kernel<<<(rank + 255) / 256, 256>>>(lowrank_d, 0.25f, rank);
        gemv_fp32_kernel<<<blocks_inj, threads_down, H2 * sizeof(float)>>>(injectd, xn_d, injection_d, HC, H2);
        gemv_fp32_kernel<<<blocks_up, threads_down, rank * sizeof(float)>>>(upd, lowrank_d, gate_d, H2, rank);
        gate_mix_kernel<<<blocks_gate, 256>>>(xn_d, gate_d, out_d, H, HC);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(combined_out_host, combined_d, (size_t)H2 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(xn_host, xn_d, (size_t)H2 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(block_in_host, out_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(injection_out_host, injection_d, (size_t)HC * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(res_d); cudaFree(block_d); cudaFree(inj_d); cudaFree(normd);
    cudaFree(downd); cudaFree(injectd); cudaFree(upd);
    cudaFree(combined_d); cudaFree(xn_d); cudaFree(lowrank_d); cudaFree(injection_d);
    cudaFree(gate_d); cudaFree(out_d);

    return ms / (float)iters;
}

// One-shot fp32 GEMV (used for router logits in Rust)
extern "C" void qwen4_gemv_fp32(const float* w_host, const float* x_host, float* y_host, int N, int K) {
    float *d, *dx, *dy;
    int threads = 128;
    int blocks = (N + 3) / 4;
    CHECK_CUDA(cudaMalloc(&d, (size_t)N * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dx, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dy, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d, w_host, (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dx, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    gemv_fp32_kernel<<<blocks, threads, K * sizeof(float)>>>(d, dx, dy, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(y_host, dy, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d); cudaFree(dx); cudaFree(dy);
}

// Full MoE pipeline: router + 8 experts + silu-mul + down + wsum + shared + final
extern "C" float qwen4_moe_forward_time(
    const float* x_host,
    const float* gate_w_host,
    const float* shared_gatew_host,
    const float* shared_gate_proj_host,
    const float* shared_up_proj_host,
    const float* shared_down_proj_host,
    const unsigned char* packed_gate_host,
    const unsigned char* scales_gate_host,
    const float* ts_gate_host,
    const unsigned char* packed_up_host,
    const unsigned char* scales_up_host,
    const float* ts_up_host,
    const unsigned char* packed_down_host,
    const unsigned char* scales_down_host,
    const float* ts_down_host,
    const float* top8_weights_host,
    float* out_host, float* experts_out_host, float* shared_out_host,
    int H, int I, int warmup, int iters)
{
    // H = hidden (2048), I = intermediate (512), 8 experts
    size_t gate_p = (size_t)I * (H / 2);
    size_t gate_s = (size_t)I * (H / 16);
    size_t down_p = (size_t)H * (I / 2);
    size_t down_s = (size_t)H * (I / 16);

    float *x_d, *gatew_d, *sharedg_d, *shared_gate_d, *shared_up_d, *shared_down_d;
    float *router_d, *gate_out_d, *up_out_d, *mid_d, *out_d, *expert_out_d, *shared_out_d, *shared_mlp_out_d;
    float *wsum_d, *siggate_d;
    unsigned char *packed_gate_d, *scales_gate_d, *packed_up_d, *scales_up_d, *packed_down_d, *scales_down_d;
    float *ts_gate_d, *ts_up_d, *weights_d;

    CHECK_CUDA(cudaMalloc(&x_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gatew_d, (size_t)256 * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sharedg_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&shared_gate_d, (size_t)I * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&shared_up_d, (size_t)I * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&shared_down_d, (size_t)H * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&router_d, (size_t)256 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_out_d, (size_t)8 * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&up_out_d, (size_t)8 * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&mid_d, (size_t)8 * I * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_out_d, (size_t)8 * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&shared_out_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&shared_mlp_out_d, (size_t)(2 * I + H) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&wsum_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&siggate_d, (size_t)sizeof(float)));
    CHECK_CUDA(cudaMalloc(&packed_gate_d, gate_p * 8));
    CHECK_CUDA(cudaMalloc(&scales_gate_d, gate_s * 8));
    CHECK_CUDA(cudaMalloc(&packed_up_d, gate_p * 8));
    CHECK_CUDA(cudaMalloc(&scales_up_d, gate_s * 8));
    CHECK_CUDA(cudaMalloc(&packed_down_d, down_p * 8));
    CHECK_CUDA(cudaMalloc(&scales_down_d, down_s * 8));
    CHECK_CUDA(cudaMalloc(&ts_gate_d, (size_t)8 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&ts_up_d, (size_t)8 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&weights_d, (size_t)8 * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(x_d, x_host, (size_t)H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(gatew_d, gate_w_host, (size_t)256 * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sharedg_d, shared_gatew_host, (size_t)H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(shared_gate_d, shared_gate_proj_host, (size_t)I * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(shared_up_d, shared_up_proj_host, (size_t)I * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(shared_down_d, shared_down_proj_host, (size_t)H * I * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(packed_gate_d, packed_gate_host, gate_p * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scales_gate_d, scales_gate_host, gate_s * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(packed_up_d, packed_up_host, gate_p * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scales_up_d, scales_up_host, gate_s * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(packed_down_d, packed_down_host, down_p * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(scales_down_d, scales_down_host, down_s * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ts_gate_d, ts_gate_host, (size_t)8 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ts_up_d, ts_up_host, (size_t)8 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(weights_d, top8_weights_host, (size_t)8 * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 128;
    dim3 grid_expert((I + 3) / 4, 8);   // 4 warps per block; grid.y = 8 experts
    int blocks_shared_256 = (I + 3) / 4;
    int blocks_shared_2048 = (H + 3) / 4;
    int shmem_H = H * sizeof(float);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (int i = 0; i < warmup + iters; i++) {
        if (i == warmup) CHECK_CUDA(cudaEventRecord(start));
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase router\n", i);
        // router
        gemv_fp32_kernel<<<(256 + 3) / 4, threads, shmem_H>>>(gatew_d, x_d, router_d, 256, H);
        // experts gate/up (shared x across 8 experts)
        gemv_top8_kernel<<<grid_expert, threads, shmem_H>>>(
            packed_gate_d, scales_gate_d, ts_gate_d, x_d, gate_out_d, I, H);
        gemv_top8_kernel<<<grid_expert, threads, shmem_H>>>(
            packed_up_d, scales_up_d, ts_up_d, x_d, up_out_d, I, H);
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase experts\n", i);
        // silu*mul per element (for all 8 experts)
        silu_mul_kernel<<<(8 * I + 255) / 256, 256>>>(gate_out_d, up_out_d, mid_d, 8 * I);
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase silu_mul\n", i);
        // experts down: per-expert gemv_v2 launches
        for (int e = 0; e < 8; e++) {
            gemv_v2_kernel<<<(H + 3) / 4, threads, I * sizeof(float)>>>(
                packed_down_d + (size_t)e * down_p,
                scales_down_d + (size_t)e * down_s,
                ts_down_host[e],
                mid_d + (size_t)e * I,
                expert_out_d + (size_t)e * H, H, I);
        }
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase down\n", i);
        // wsum
        wsum_kernel<<<(H + 255) / 256, 256>>>(expert_out_d, weights_d, wsum_d, H, 8);
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase wsum\n", i);
        // shared MLP: use layout [0..I) gate, [I..2I) up, [2I..2I+H) final
        gemv_fp32_kernel<<<blocks_shared_256, threads, shmem_H>>>(shared_gate_d, x_d, shared_mlp_out_d, I, H);
        gemv_fp32_kernel<<<blocks_shared_256, threads, shmem_H>>>(shared_up_d, x_d, shared_mlp_out_d + I, I, H);
        silu_mul_kernel<<<(I + 255) / 256, 256>>>(shared_mlp_out_d, shared_mlp_out_d + I, shared_mlp_out_d, I);
        gemv_fp32_kernel<<<blocks_shared_2048, threads, I * sizeof(float)>>>(shared_down_d, shared_mlp_out_d, shared_mlp_out_d + 2 * I, H, I);
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase shared\n", i);
        // shared expert gate sigmoid
        gemv_fp32_kernel<<<1, 128, shmem_H>>>(sharedg_d, x_d, siggate_d, 1, H);
        sigmoid_mul_kernel<<<(H + 255) / 256, 256>>>(siggate_d, shared_mlp_out_d + 2 * I, shared_out_d, H);
        if (getenv("QWEN4_TRACE")) fprintf(stderr, "[i=%d] phase shared2\n", i);
        // final combine
        final_combine_kernel<<<(H + 255) / 256, 256>>>(wsum_d, shared_out_d, out_d, H);
    }

    if (getenv("QWEN4_TRACE")) fprintf(stderr, "[moe] warmup loop done, i=%d\n", warmup);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(out_host, out_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(experts_out_host, wsum_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(shared_out_host, shared_out_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(x_d); cudaFree(gatew_d); cudaFree(sharedg_d);
    cudaFree(shared_gate_d); cudaFree(shared_up_d); cudaFree(shared_down_d);
    cudaFree(router_d); cudaFree(gate_out_d); cudaFree(up_out_d); cudaFree(mid_d);
    cudaFree(out_d); cudaFree(expert_out_d); cudaFree(shared_out_d);
    cudaFree(shared_mlp_out_d); cudaFree(wsum_d); cudaFree(siggate_d);
    cudaFree(packed_gate_d); cudaFree(scales_gate_d);
    cudaFree(packed_up_d); cudaFree(scales_up_d);
    cudaFree(packed_down_d); cudaFree(scales_down_d);
    cudaFree(ts_gate_d); cudaFree(ts_up_d); cudaFree(weights_d);

    if (getenv("QWEN4_DEBUG")) fprintf(stderr, "DEBUG moe: ms=%.4f iters=%d avg=%.2f us\n", ms, iters, ms / (float)iters * 1000.0f);
    return ms / (float)iters;
}


// =====================================================================
// M2-B2: GDN (linear_attn) kernels
// =====================================================================

// causal depthwise conv1d (kernel=4) + SiLU + state update
__global__ void gdn_conv1d_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    const float* __restrict__ state_in,
                                    float* __restrict__ out,
                                    float* __restrict__ state_out,
                                    int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int off = i * 3;
    float s0 = state_in[off];
    float s1 = state_in[off + 1];
    float s2 = state_in[off + 2];
    float x_i = x[i];
    float w4 = w[i * 4];
    float w1 = w[i * 4 + 1];
    float w2 = w[i * 4 + 2];
    float w3 = w[i * 4 + 3];
    float acc = s0 * w4 + s1 * w1 + s2 * w2 + x_i * w3;
    float out_i = acc / (1.0f + expf(-acc));  // silu
    // HF causal_conv1d_update: cat([state, x]) then keep the last 3 taps.
    // s0 is the oldest sample, so the next window is [s1, s2, x].
    state_out[off] = s1;
    state_out[off + 1] = s2;
    state_out[off + 2] = x_i;
    out[i] = out_i;
}

// recurrent: per-head [128 V, 128 K] state update
// H_heads = 16 (q/k heads), HV = 32 (value heads), K = 128, V = 128
__global__ void gdn_recurrent_kernel(
        const float* __restrict__ qk_v,    // [8192]: q [16*128], k [16*128], v [32*128]
        const float* __restrict__ a,       // [32]
        const float* __restrict__ b,       // [32]
        const float* __restrict__ A_log,   // [32]
        const float* __restrict__ dt_bias, // [32]
        const float* __restrict__ state_in,// [32 * 128 * 128]
        float* __restrict__ state_out,     // [32 * 128 * 128]
        float* __restrict__ out,            // [32 * 128]
        int K, int V, float scale_qk)
{
    int h = blockIdx.x;
    int i_h = h / 2;  // HV // H_heads = 32/16 = 2
    // cooperative load of q/k into shared and norm
    __shared__ float qs[128], ks[128];
    float q_sq = 0.0f, k_sq = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        qs[i] = qk_v[i_h * K + i];
        ks[i] = qk_v[(16 * K) + i_h * K + i];
        q_sq += qs[i] * qs[i];
        k_sq += ks[i] * ks[i];
    }
    // reduce norms (use warp shuffle, block has 128 threads = 4 warps)
    __shared__ float sq_red[4], kq_red[4];
    for (int off = 16; off > 0; off >>= 1) {
        q_sq += __shfl_down_sync(0xffffffffu, q_sq, off);
        k_sq += __shfl_down_sync(0xffffffffu, k_sq, off);
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sq_red[warp] = q_sq; kq_red[warp] = k_sq; }
    __syncthreads();
    if (threadIdx.x < 4) {
        sq_red[threadIdx.x] = sq_red[0] + sq_red[1] + sq_red[2] + sq_red[3];
        kq_red[threadIdx.x] = kq_red[0] + kq_red[1] + kq_red[2] + kq_red[3];
    }
    __syncthreads();
    float q_norm = rsqrtf(sq_red[0] + 1e-6f);
    float k_norm = rsqrtf(kq_red[0] + 1e-6f);
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        qs[i] *= q_norm * scale_qk;
        ks[i] *= k_norm;
    }
    __syncthreads();

    float a_val = a[h];
    float b_val = b[h];
    float A_log_val = A_log[h];
    float dt_bias_val = dt_bias[h];
    float x_val = a_val + dt_bias_val;
    float g_val = -expf(A_log_val) * (x_val <= 20.0f ? log1pf(expf(x_val)) : x_val);
    float beta_val = 1.0f / (1.0f + expf(-b_val));
    float exp_g = expf(g_val);

    int v_dim = blockDim.x;  // one thread per V element; V == 128
    int j = threadIdx.x;
    if (j >= V) return;

    const float* state_in_row = state_in + (size_t)h * V * K + (size_t)j * K;
    float* state_out_row = state_out + (size_t)h * V * K + (size_t)j * K;

    float v_j = qk_v[(2 * 16 * K) + h * V + j];

    // apply gate
    float acc = 0.0f;
    for (int i = 0; i < K; i++) {
        float b_h_ij = state_in_row[i] * exp_g;
        state_out_row[i] = b_h_ij;
        acc += b_h_ij * ks[i];
    }
    float v_new = (v_j - acc) * beta_val;
    for (int i = 0; i < K; i++) {
        state_out_row[i] += v_new * ks[i];
    }
    float o = 0.0f;
    for (int i = 0; i < K; i++) {
        o += state_out_row[i] * qs[i];
    }
    out[h * V + j] = o;
}

// RMSNormGated (per 128-block, sigmoid gating)
__global__ void gdn_rms_norm_gated_kernel(
        const float* __restrict__ x,
        const float* __restrict__ w,
        const float* __restrict__ z,
        float* __restrict__ out,
        int heads, int hidden, float eps)
{
    int s = blockIdx.x;
    __shared__ float sdata[128];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = x[s * hidden + i];
        sum += v * v;
    }
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 64; k > 0; k >>= 1) {
        if (threadIdx.x < (unsigned int)k) sdata[threadIdx.x] += sdata[threadIdx.x + k];
        __syncthreads();
    }
    float mean = sdata[0] / (float)hidden;
    float rrms = rsqrtf(mean + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = x[s * hidden + i];
        float zv = z[s * hidden + i];
        float sigv = 1.0f / (1.0f + expf(-zv));
        out[s * hidden + i] = v * rrms * w[i] * sigv;
    }
}

// Full GDN pipeline (single-token, with timing)
extern "C" float qwen4_gdn_forward_time(
    const float* x_host,
    const float* qkv_w_host,
    const float* z_w_host,
    const float* a_w_host,
    const float* b_w_host,
    const float* A_log_host,
    const float* dt_bias_host,
    const float* conv_w_host,
    const float* norm_w_host,
    const float* out_proj_w_host,
    float* attn_out_host,
    const float* conv_state_in_host,
    float* conv_state_out_host,
    const float* temporal_state_in_host,
    float* temporal_state_out_host,
    int warmup, int iters)
{
    // x: [H=2048]; qkv_w [8192, 2048]; z_w [4096, 2048]; a_w [32, 2048]; b_w [32, 2048];
    // A_log [32]; dt_bias [32]; conv_w [8192*4]; norm_w [128]; out_proj_w [2048, 4096]
    // conv_state: [8192 * 3]; temporal_state: [32 * 128 * 128]
    int H = 2048;
    int dim = 8192;
    int rank = 4096;
    size_t ts_bytes = (size_t)32 * 128 * 128 * sizeof(float);

    float *x_d, *qkv_d, *z_d, *a_d, *b_d, *conv_out_d, *new_conv_state_d;
    float *core_attn_out_d, *norm_out_d, *attn_out_d, *conv_state_in_d, *conv_state_out_d;
    float *temporal_state_in_d, *temporal_state_out_d;
    float *qkv_w_d, *z_w_d, *a_w_d, *b_w_d, *A_log_d, *dt_bias_d, *conv_w_d, *norm_w_d, *out_proj_d;

    CHECK_CUDA(cudaMalloc(&x_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&qkv_d, (size_t)dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&z_d, (size_t)rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&a_d, (size_t)32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b_d, (size_t)32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_out_d, (size_t)dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&new_conv_state_d, (size_t)dim * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&core_attn_out_d, (size_t)32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&norm_out_d, (size_t)32 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_d, (size_t)H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_state_in_d, (size_t)dim * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_state_out_d, (size_t)dim * 3 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&temporal_state_in_d, ts_bytes));
    CHECK_CUDA(cudaMalloc(&temporal_state_out_d, ts_bytes));
    CHECK_CUDA(cudaMalloc(&qkv_w_d, (size_t)dim * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&z_w_d, (size_t)rank * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&a_w_d, (size_t)32 * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b_w_d, (size_t)32 * H * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&A_log_d, (size_t)32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dt_bias_d, (size_t)32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_w_d, (size_t)dim * 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&norm_w_d, (size_t)128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_proj_d, (size_t)H * rank * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(x_d, x_host, (size_t)H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(qkv_w_d, qkv_w_host, (size_t)dim * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(z_w_d, z_w_host, (size_t)rank * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(a_w_d, a_w_host, (size_t)32 * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b_w_d, b_w_host, (size_t)32 * H * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(A_log_d, A_log_host, (size_t)32 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dt_bias_d, dt_bias_host, (size_t)32 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(conv_w_d, conv_w_host, (size_t)dim * 4 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(norm_w_d, norm_w_host, (size_t)128 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(out_proj_d, out_proj_w_host, (size_t)H * rank * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(conv_state_in_d, conv_state_in_host, (size_t)dim * 3 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(temporal_state_in_d, temporal_state_in_host, ts_bytes, cudaMemcpyHostToDevice));

    int threads_gemm = 128;
    int blocks_8192 = (dim + 3) / 4;
    int blocks_4096 = (rank + 3) / 4;
    int blocks_32 = (32 + 3) / 4;
    int blocks_2048 = (H + 3) / 4;
    int shmem_H = H * sizeof(float);
    int shmem_rank = rank * sizeof(float);
    float scale_qk = 1.0f / sqrtf(128.0f);

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (int i = 0; i < warmup + iters; i++) {
        if (i == warmup) CHECK_CUDA(cudaEventRecord(start));
        // 1. projections
        gemv_fp32_kernel<<<blocks_8192, threads_gemm, shmem_H>>>(qkv_w_d, x_d, qkv_d, dim, H);
        gemv_fp32_kernel<<<blocks_4096, threads_gemm, shmem_H>>>(z_w_d, x_d, z_d, rank, H);
        gemv_fp32_kernel<<<blocks_32, threads_gemm, shmem_H>>>(a_w_d, x_d, a_d, 32, H);
        gemv_fp32_kernel<<<blocks_32, threads_gemm, shmem_H>>>(b_w_d, x_d, b_d, 32, H);
        // 2. conv1d causal depthwise + SiLU + state update
        gdn_conv1d_kernel<<<(dim + 255) / 256, 256>>>(qkv_d, conv_w_d, conv_state_in_d, conv_out_d, new_conv_state_d, dim);
        // 3. recurrent per-head
        gdn_recurrent_kernel<<<32, 128>>>(conv_out_d, a_d, b_d, A_log_d, dt_bias_d, temporal_state_in_d, temporal_state_out_d, core_attn_out_d, 128, 128, scale_qk);
        // 4. RMSNormGated (sigmoid gate)
        gdn_rms_norm_gated_kernel<<<32, 128>>>(core_attn_out_d, norm_w_d, z_d, norm_out_d, 32, 128, 1e-6f);
        // 5. out_proj
        gemv_fp32_kernel<<<blocks_2048, threads_gemm, shmem_rank>>>(out_proj_d, norm_out_d, attn_out_d, H, rank);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    CHECK_CUDA(cudaMemcpy(attn_out_host, attn_out_d, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(conv_state_out_host, new_conv_state_d, (size_t)dim * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(temporal_state_out_host, temporal_state_out_d, ts_bytes, cudaMemcpyDeviceToHost));

    cudaFree(x_d); cudaFree(qkv_d); cudaFree(z_d); cudaFree(a_d); cudaFree(b_d);
    cudaFree(conv_out_d); cudaFree(new_conv_state_d); cudaFree(core_attn_out_d);
    cudaFree(norm_out_d); cudaFree(attn_out_d); cudaFree(conv_state_in_d);
    cudaFree(conv_state_out_d); cudaFree(temporal_state_in_d); cudaFree(temporal_state_out_d);
    cudaFree(qkv_w_d); cudaFree(z_w_d); cudaFree(a_w_d); cudaFree(b_w_d);
    cudaFree(A_log_d); cudaFree(dt_bias_d); cudaFree(conv_w_d); cudaFree(norm_w_d);
    cudaFree(out_proj_d);

    return ms / (float)iters;
}

#include "engine.cu"
