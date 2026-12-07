#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

/* mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
   A row-major 16x16, B col-major 16x8, D 16x8 f32.
   Lane owns:
     A row (lane>>2) and (lane>>2)+8, col pairs at ((lane&3)*2) and +8
     B row pairs ((lane&3)*2) and +8, col (lane>>2)
     D rows (lane>>2) and +8, cols (lane&3) and +4
*/

static __device__ __forceinline__ uint4 ldcs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 shfl_u4(uint4 v, int src) {
    uint4 o;
    o.x = __shfl_sync(0xffffffffu, v.x, src);
    o.y = __shfl_sync(0xffffffffu, v.y, src);
    o.z = __shfl_sync(0xffffffffu, v.z, src);
    o.w = __shfl_sync(0xffffffffu, v.w, src);
    return o;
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

static __device__ __forceinline__ unsigned char byte16(uint4 v, int c) {
    unsigned w = (c < 4) ? v.x : (c < 8) ? v.y : (c < 12) ? v.z : v.w;
    return (unsigned char)((w >> ((c & 3) * 8)) & 0xff);
}

static __device__ __forceinline__ uint32_t pack_bf16(float x, float y) {
    unsigned lo = __bfloat16_as_ushort(__float2bfloat16(x));
    unsigned hi = __bfloat16_as_ushort(__float2bfloat16(y));
    return lo | (hi << 16);
}

static __device__ __forceinline__ void mma16n8k16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
