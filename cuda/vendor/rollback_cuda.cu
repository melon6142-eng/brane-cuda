/* CUDA 13 libcudart has no cudaMemcpyDtoDAsync symbol (removed from the headers).
   This defines that entry point as device-to-device cudaMemcpyAsync. */
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" int cudaMemcpyDtoDAsync(void *dst, const void *src, size_t count, void *stream) {
    return (int)cudaMemcpyAsync(dst, src, count, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
}

extern "C" int q4_cuda_stream_create(void **stream) {
    return (int)cudaStreamCreate((cudaStream_t *)stream);
}

extern "C" int q4_cuda_stream_sync(void *stream) {
    return (int)cudaStreamSynchronize((cudaStream_t)stream);
}

extern "C" int q4_cuda_malloc(void **p, size_t n) {
    return (int)cudaMalloc(p, n);
}

extern "C" int q4_cuda_free(void *p) {
    return (int)cudaFree(p);
}

extern "C" int q4_cuda_memcpy(void *dst, const void *src, size_t n, int kind) {
    return (int)cudaMemcpy(dst, src, n, (cudaMemcpyKind)kind);
}

extern "C" int q4_cuda_device_sync(void) {
    return (int)cudaDeviceSynchronize();
}
