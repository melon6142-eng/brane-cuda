/* Affine-4 snippet. Quant matches TensorFold (Apache-2.0, c05d9ff3).
   Words are packed row-major here, then tf_pack_dense / tf_transpose_pad16 retile them.
   The dot is qmm_group::group_kernel (standard bf16 MMA), not a scalar nibble loop. */

static int g_span = 0;
static int g_layer_a4 = 1;
static int g_conv_bf16 = 0;
static int g_layer_fp8 = 0;
static int a4_graph_on = 0;
static long long g_a4_bytes = 0;
static long long g_a4_bytes_head = 0;
static double g_pack_ms = 0.0;

static __global__ void remap_span_ids(int *ids, int n) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n) return;
    int c = ids[i];
    ids[i] = (c < 98304) ? c : (248032 + (c - 98304));
}

static __global__ void pack_affine4(const __nv_bfloat16 *W, uint8_t *words, __nv_bfloat16 *scale,
                                    __nv_bfloat16 *bias, int K, int npad) {
    int row = (int)blockIdx.x;
    int kg = K >> 6;
    for (int g = (int)threadIdx.x; g < kg; g += (int)blockDim.x) {
        const __nv_bfloat16 *src = W + ((size_t)row * (size_t)K + (size_t)g * 64);
        float wv[64];
        float lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            wv[i] = __bfloat162float(src[i]);
            lo = fminf(lo, wv[i]);
            hi = fmaxf(hi, wv[i]);
        }
        float sc = (hi - lo) * (1.f / 15.f);
        __nv_bfloat16 sb = __float2bfloat16(sc);
        __nv_bfloat16 bb = __float2bfloat16(lo);
        (void)npad;
        scale[(size_t)row * (size_t)kg + g] = sb;
        bias[(size_t)row * (size_t)kg + g] = bb;
        float scd = __bfloat162float(sb);
        float bd = __bfloat162float(bb);
        uint8_t *dst = words + ((size_t)row * (size_t)(K >> 1) + (size_t)g * 32);
#pragma unroll
        for (int i = 0; i < 64; i += 2) {
            int c0 = 0, c1 = 0;
            if (scd > 0.f) {
                c0 = (int)rintf((wv[i] - bd) / scd);
                c1 = (int)rintf((wv[i + 1] - bd) / scd);
                c0 = c0 < 0 ? 0 : (c0 > 15 ? 15 : c0);
                c1 = c1 < 0 ? 0 : (c1 > 15 ? 15 : c1);
            }
            dst[i >> 1] = (uint8_t)(c0 | (c1 << 4));
        }
    }
}

template <int M>
__global__ void gemv_a4_k(const float *X, const uint8_t *W, const __nv_bfloat16 *scale, const __nv_bfloat16 *bias,
                          float *Y, int row0, int row_end, int K, int npad, int col_base, int out_cols) {
    int row = row0 + (int)blockIdx.x * (int)blockDim.y + (int)threadIdx.y;
    int lane = (int)threadIdx.x;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    if (row < row_end) {
        const uint8_t *wrow = W + (size_t)row * (size_t)(K >> 1);
        int niter = K >> 8;
        for (int it = 0; it < niter; ++it) {
            int kbase = it * 256 + lane * 8;
            uint32_t word;
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(wrow + (kbase >> 1));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(word) : "l"(wp));
            int g = kbase >> 6;
            float s = __bfloat162float(scale[(size_t)g * (size_t)npad + row]);
            float b = __bfloat162float(bias[(size_t)g * (size_t)npad + row]);
            float wv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wv[j] = (float)((word >> (j * 4)) & 15) * s + b;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float *x = X + ((size_t)m * (size_t)K + kbase);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(wv[j], x[j], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
    if (lane == 0 && row < row_end) {
        int col = col_base + (row - row0);
#pragma unroll
        for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)out_cols + col] = acc[m];
    }
}

template <int M>
__global__ void gemv_a4_fast(const float *X, const uint8_t *W, const __nv_bfloat16 *scale, const __nv_bfloat16 *bias,
                            float *Y, int row0, int row_end, int K, int npad, int col_base, int out_cols) {
    constexpr int NW = 4;
    constexpr int ROWS = 128;
    extern __shared__ __align__(16) float a4dyn[];
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    for (int i = tid; i < M * K; i += NW * 32) a4dyn[i] = X[i];
    __syncthreads();
    const int base = row0 + (int)blockIdx.x * ROWS;
    const int limit = base + ROWS < row_end ? base + ROWS : row_end;
    for (int row = base + warp; row < limit; row += NW) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.f;
        const uint8_t *wrow = W + (size_t)row * (size_t)(K >> 1);
        const int niter = K >> 8;
        for (int it = 0; it < niter; ++it) {
            int kbase = it * 256 + lane * 8;
            uint32_t word;
            const uint32_t *wp = reinterpret_cast<const uint32_t *>(wrow + (kbase >> 1));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(word) : "l"(wp));
            int g = kbase >> 6;
            float s = __bfloat162float(scale[(size_t)g * (size_t)npad + row]);
            float b = __bfloat162float(bias[(size_t)g * (size_t)npad + row]);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wv = (float)((word >> (j * 4)) & 15) * s + b;
                int kk = kbase + j;
#pragma unroll
                for (int m = 0; m < M; ++m) acc[m] = fmaf(wv, a4dyn[(size_t)m * K + kk], acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = warp_sum(acc[m]);
        if (lane == 0) {
            int col = col_base + (row - row0);
#pragma unroll
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)out_cols + col] = acc[m];
        }
    }
}

template <int M>
__global__ void gemv_a4_tile(const float *X, const uint8_t *W, const __nv_bfloat16 *scale, const __nv_bfloat16 *bias,
                            float *Y, int row0, int row_end, int K, int npad, int col_base, int out_cols) {
    constexpr int KT = 2048;
    constexpr int NW = 4;
    constexpr int ROWS = 32;
    extern __shared__ __align__(16) float a4dyn[];
    float *xs = a4dyn;
    float *accs = xs + M * KT;
    const int lane = (int)threadIdx.x;
    const int warp = (int)threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = NW * 32;
    const int base = row0 + (int)blockIdx.x * ROWS;
    if (base >= row_end) return;
    const int nrows = base + ROWS < row_end ? ROWS : row_end - base;
    for (int i = tid; i < nrows * M; i += nthreads) accs[i] = 0.f;
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += KT) {
        const int kt = KT;
        for (int i = tid; i < M * kt; i += nthreads) {
            int m = i / kt;
            int k = i - m * kt;
            xs[i] = X[(size_t)m * (size_t)K + k0 + k];
        }
        __syncthreads();
        for (int r = warp; r < nrows; r += NW) {
            int row = base + r;
            float a[M];
#pragma unroll
            for (int m = 0; m < M; ++m) a[m] = 0.f;
            const uint8_t *wrow = W + (size_t)row * (size_t)(K >> 1);
            const int niter = kt >> 8;
            for (int it = 0; it < niter; ++it) {
                int klocal = it * 256 + lane * 8;
                int kbase = k0 + klocal;
                uint32_t word;
                const uint32_t *wp = reinterpret_cast<const uint32_t *>(wrow + (kbase >> 1));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(word) : "l"(wp));
                int g = kbase >> 6;
                float s = __bfloat162float(scale[(size_t)g * (size_t)npad + row]);
                float b = __bfloat162float(bias[(size_t)g * (size_t)npad + row]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float wv = (float)((word >> (j * 4)) & 15) * s + b;
#pragma unroll
                    for (int m = 0; m < M; ++m) a[m] = fmaf(wv, xs[(size_t)m * kt + klocal + j], a[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) a[m] = warp_sum(a[m]);
            if (lane == 0) {
#pragma unroll
                for (int m = 0; m < M; ++m) accs[r * M + m] += a[m];
            }
        }
        __syncthreads();
    }
    for (int r = warp; r < nrows; r += NW) {
        if (lane == 0) {
            int row = base + r;
            int col = col_base + (row - row0);
#pragma unroll
            for (int m = 0; m < M; ++m) Y[(size_t)m * (size_t)out_cols + col] = accs[r * M + m];
        }
    }
}

static void a4_set_smem() {
    static int once = 0;
    if (once) return;
    once = 1;
    cudaFuncSetAttribute(gemv_a4_fast<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_fast<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    cudaFuncSetAttribute(gemv_a4_tile<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
    cudaFuncSetAttribute(gemv_a4_tile<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304);
}

static int launch_a4_range(const float *X, const DfMat &m, float *Y, int M, int row0, int count, int col_base,
                           int out_cols) {
    if (M < 1 || M > 64 || (m.cols & 255) || count < 1 || (row0 & 63)) return 2;
    return a4_qmm_slice(X, m.a4, m.a4s, m.a4b, Y, M, m.cols, m.npad, row0, count, col_base, out_cols, 0);
#if 0
    int xbytes = M * m.cols * (int)sizeof(float);
    if (xbytes <= 65536) {
        grid = (count + 127) / 128;
        switch (M) {
        case 1: gemv_a4_fast<1><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 2: gemv_a4_fast<2><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 3: gemv_a4_fast<3><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 4: gemv_a4_fast<4><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 5: gemv_a4_fast<5><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 6: gemv_a4_fast<6><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        case 7: gemv_a4_fast<7><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        default: gemv_a4_fast<8><<<grid, block, xbytes>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
        }
        return 0;
    }
    int smem = M * 2048 * (int)sizeof(float) + 32 * M * (int)sizeof(float);
    int grid = (count + 31) / 32;
    switch (M) {
    case 1: gemv_a4_tile<1><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 2: gemv_a4_tile<2><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 3: gemv_a4_tile<3><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 4: gemv_a4_tile<4><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 5: gemv_a4_tile<5><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 6: gemv_a4_tile<6><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    case 7: gemv_a4_tile<7><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    default: gemv_a4_tile<8><<<grid, block, smem>>>(X, m.a4, m.a4s, m.a4b, Y, row0, row_end, m.cols, m.npad, col_base, out_cols); break;
    }
    return 0;
#endif
}

static int is_conv_proj(int id) {
    if (id < 16) return 0;
    int local = (id - 16) % 16;
    return local == 12 || local == 14;
}

static int use_a4(int id, const DfMat &m) {
    if (!m.a4) return 0;
    if (id == 6) return 1;
    if (g_conv_bf16 && is_conv_proj(id)) return 0;
    return g_layer_a4;
}
