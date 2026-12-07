#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

static __device__ __forceinline__ uint4 ldcs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t word8(uint4 a, uint4 b, int w) {
    if (w == 0) return a.x;
    if (w == 1) return a.y;
    if (w == 2) return a.z;
    if (w == 3) return a.w;
    if (w == 4) return b.x;
    if (w == 5) return b.y;
    if (w == 6) return b.z;
    return b.w;
}

static __device__ __forceinline__ void mma16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
