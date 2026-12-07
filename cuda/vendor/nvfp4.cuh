#pragma once
#include <cuda_fp8.h>

__device__ __forceinline__ float e2m1_decode(int nib) {
    float tab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = tab[nib & 7];
    if (nib & 8) v = -v;
    return v;
}

__device__ __forceinline__ float fp8_e4m3_dev(unsigned char b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
