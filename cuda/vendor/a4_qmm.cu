/* TensorFold affine-4 (Apache-2.0, commit c05d9ff3), compiled in, not modified in the ref tree.
   qmm_group::group_kernel<64,16,64,1,4,8,false,false,false,false>
   + tf_pack_dense + tf_transpose_pad16 + tf_group_sums_rows.
   Standard mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, sub.rn.bf16x2, cp.async, ldmatrix. */
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

#include "affine4_pack.cu"
#include "qmm_group.cu"
#include "act_rows.cu"
#include "lane_gemv.cu"

static __nv_bfloat16 *g_xbf = nullptr;
static float *g_xs = nullptr;
static __nv_bfloat16 *g_ybf = nullptr;
static __nv_bfloat16 *g_ytmp = nullptr;
static float *g_bf_arg_v = nullptr;
static int *g_bf_arg_i = nullptr;
static int *g_tk_ids = nullptr;
static float *g_tk_vals = nullptr;
static int g_force_sk1 = 0;
static int g_hw_no_cluster = 0;
static int g_qmm_ready = 0;

static __global__ void __launch_bounds__(256)
f32_to_bf16_and_group_sums_k(const float *__restrict__ x, __nv_bfloat16 *__restrict__ y,
                             float *__restrict__ xs, int K) {
    const int64_t r = blockIdx.x;
    const int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x; // 8 values
    const bool live = 8 * c < K;
    float v[8];
    if (live) {
        const float4 a = *reinterpret_cast<const float4 *>(x + r * K + 8 * c);
        const float4 b = *reinterpret_cast<const float4 *>(x + r * K + 8 * c + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    const uint4 op = tf_common::pack8(v);
    if (live) *reinterpret_cast<uint4 *>(y + r * K + 8 * c) = op;
    const float s = tf_common::group_sum8(op, live);
    if (live && (c & 7) == 0) xs[r * (K / 64) + c / 8] = s;
}

static __global__ void bf16_to_f32_contig_vec(const __nv_bfloat16 *__restrict__ src, float *__restrict__ dst, int n8) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= n8) return;
    uint4 u = reinterpret_cast<const uint4 *>(src)[i];
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.w));
    reinterpret_cast<float4 *>(dst)[i * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    reinterpret_cast<float4 *>(dst)[i * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

static __global__ void bf16_cols_to_f32(const __nv_bfloat16 *src, int src_cols, float *dst, int dst_cols, int src0,
                                        int width, int dst0, int M) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int n = M * width;
    if (i >= n) return;
    int m = i / width;
    int c = i - m * width;
    dst[(size_t)m * (size_t)dst_cols + dst0 + c] = __bfloat162float(src[(size_t)m * (size_t)src_cols + src0 + c]);
}

static int split_k(int n, int k) {
    int tiles = (n + 63) / 64;
    int groups = k / 64;
    int sk = 1;
    while (sk < 8 && tiles * sk < 192 && (groups % (sk * 2)) == 0 && (groups / (sk * 2)) >= 8) sk *= 2;
    return sk;
}

static int qmm_ready(void) {
    if (g_qmm_ready) return 0;
    // One extra row: the group kernel's last cp.async can read past K, and fc.weight is K=10240 exactly.
    if (cudaMalloc(&g_xbf, (64ull * 10240 + 10240) * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_xs, (64ull * (10240 / 64) + 256) * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_ybf, 64ull * 248320 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_ytmp, 64ull * 98304 * sizeof(__nv_bfloat16)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_bf_arg_v, 64ull * 64 * sizeof(float)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_bf_arg_i, 64ull * 64 * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_tk_ids, 64ull * 8 * 128 * sizeof(int)) != cudaSuccess) return 1;
    if (cudaMalloc(&g_tk_vals, 64ull * 8 * 128 * sizeof(float)) != cudaSuccess) return 1;
    auto *fn = tf_qmm_group::group_kernel<64, 16, 64, 1, 4, 8, false, false, false, false>;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 35328) != cudaSuccess) return 1;
    g_qmm_ready = 1;
    return 0;
}

static cudaError_t launch_group(const __nv_bfloat16 *x, const float *xs, tf_qmm_group::Parts parts, int M, int K,
                                int rows_t, int sk, int clusters) {
    auto *fn = tf_qmm_group::group_kernel<64, 16, 64, 1, 4, 8, false, false, false, false>;
    int ldx = K;
    int cc = sk;
    void *args[] = {&x, &xs, &parts, &M, &K, &ldx, &rows_t, &cc};
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(clusters * sk);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 35328;
    cfg.stream = cudaStreamPerThread;
    cudaLaunchAttribute attr;
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = (unsigned)sk;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    cfg.numAttrs = sk > 1 ? 1 : 0;
    cfg.attrs = sk > 1 ? &attr : nullptr;
    return cudaLaunchKernelExC(&cfg, (const void *)fn, args);
}

static int a4_launch(const float *X, const void *w, const void *scales, const void *biases, __nv_bfloat16 *out, int M,
                       int K, int npad, int wcol, int ncols) {
    if (M < 1 || M > 64 || K < 64 || (K & 63) || ncols < 1 || (wcol & 63)) return 2;
    if (qmm_ready()) return 1;
    f32_to_bf16_and_group_sums_k<<<dim3(M, (K / 8 + 255) / 256), 256, 0, cudaStreamPerThread>>>(X, g_xbf, g_xs, K);

    int kg = K / 64;
    int tile0 = wcol / 64;
    const uint32_t *wptr = reinterpret_cast<const uint32_t *>(w) + (size_t)tile0 * (size_t)kg * 512;
    const __nv_bfloat16 *sptr = reinterpret_cast<const __nv_bfloat16 *>(scales) + wcol;
    const __nv_bfloat16 *bptr = reinterpret_cast<const __nv_bfloat16 *>(biases) + wcol;
    int sk = (g_force_sk1 || g_hw_no_cluster) ? 1 : split_k(ncols, K);
    int tiles = (ncols + 63) / 64;
    int rows_t = (M + 15) / 16;
    int clusters = rows_t * tiles;

    tf_qmm_group::Parts parts = {};
    parts.count = 1;
    parts.p[0].w = wptr;
    parts.p[0].scales = sptr;
    parts.p[0].biases = bptr;
    parts.p[0].out = out;
    parts.p[0].n = ncols;
    parts.p[0].npad = npad;
    parts.p[0].sk = sk;
    parts.p[0].tiles = tiles;
    parts.p[0].first = 0;

    cudaError_t e = launch_group(g_xbf, g_xs, parts, M, K, rows_t, sk, clusters);
    if (e != cudaSuccess && sk > 1) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(cudaStreamPerThread, &cap_st);
        std::fprintf(stderr, "QMM cluster %s sk %d n %d k %d; retry sk=1\n", cudaGetErrorString(e), sk, ncols, K);
        cudaGetLastError();
        if (cap_st == cudaStreamCaptureStatusNone) {
            g_hw_no_cluster = 1;
        }
        parts.p[0].sk = 1;
        e = launch_group(g_xbf, g_xs, parts, M, K, rows_t, 1, clusters);
    }
    if (e != cudaSuccess) {
        std::fprintf(stderr, "QMM launch %s sk %d grid %d n %d k %d\n", cudaGetErrorString(e), sk, clusters * sk, ncols, K);
        return 1;
    }
    return 0;
}

extern "C" int a4_qmm_bf(const float *X, const void *w, const void *scales, const void *biases, void *out_bf, int M,
                         int K, int npad, int wcol, int ncols) {
    return a4_launch(X, w, scales, biases, reinterpret_cast<__nv_bfloat16 *>(out_bf), M, K, npad, wcol, ncols);
}

extern "C" void *a4_ybf(void) {
    if (qmm_ready()) return nullptr;
    return g_ybf;
}
extern "C" void *a4_ytmp(void) {
    if (qmm_ready()) return nullptr;
    return g_ytmp;
}

extern "C" int a4_qmm_slice(const float *X, const void *w, const void *scales, const void *biases, float *Y, int M,
                            int K, int npad, int wcol, int ncols, int dst_col, int dst_cols, int src_skip) {
    if (src_skip < 0 || src_skip >= ncols) return 2;
    if (qmm_ready()) return 1;
    int rc = a4_launch(X, w, scales, biases, g_ybf, M, K, npad, wcol, ncols);
    if (rc) return rc;
    int width = ncols - src_skip;
    int nout = M * width;
    if (src_skip == 0 && dst_col == 0 && width == ncols && width == dst_cols && (nout & 7) == 0) {
        int n8 = nout >> 3;
        bf16_to_f32_contig_vec<<<(n8 + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_ybf, Y, n8);
    } else {
        bf16_cols_to_f32<<<(nout + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_ybf, ncols, Y, dst_cols, src_skip, width,
                                                                              dst_col, M);
    }
    return 0;
}

extern "C" int a4_retile(const void *row_words, const void *scale_nk, const void *bias_nk, void *tiled, void *scales,
                         void *biases, int n, int k, int npad) {
    int k8 = k / 8;
    int kg = k / 64;
    long long total = (long long)(npad / 64) * kg * 512;
    int threads = 256;
    tf_pack_dense<<<(unsigned)((total + threads - 1) / threads), threads, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint32_t *>(row_words), n, k8, kg, reinterpret_cast<uint32_t *>(tiled), total);
    long long cells = (long long)kg * npad;
    tf_transpose_pad16<<<(unsigned)((cells + threads - 1) / threads), threads, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint16_t *>(scale_nk), n, kg, npad, reinterpret_cast<uint16_t *>(scales));
    tf_transpose_pad16<<<(unsigned)((cells + threads - 1) / threads), threads, 0, cudaStreamPerThread>>>(
        reinterpret_cast<const uint16_t *>(bias_nk), n, kg, npad, reinterpret_cast<uint16_t *>(biases));
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "retile %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}


static int g_mtp_a4 = 0;
static int g_mtp_span = 0;
static int g_lm_ready = 0;
static uint32_t *g_lm_w = nullptr;
static __nv_bfloat16 *g_lm_s = nullptr;
static __nv_bfloat16 *g_lm_b = nullptr;
static __nv_bfloat16 *g_lm_x = nullptr;
static float *g_lm_xs = nullptr;
static __nv_bfloat16 *g_lm_y = nullptr;
static float *g_span_f = nullptr;

__global__ void p6_f32_bf(const float *x, __nv_bfloat16 *y, int n) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}
__global__ void p6_bf_f32(const __nv_bfloat16 *x, float *y, int n) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}
__global__ void p6_fill(float *y, int n, float v) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = v;
}


__global__ void p6_pack_affine4(const __nv_bfloat16 *W, uint8_t *words, __nv_bfloat16 *scale, __nv_bfloat16 *bias, int K) {
    int row = (int)blockIdx.x;
    int kg = K >> 6;
    for (int g = (int)threadIdx.x; g < kg; g += (int)blockDim.x) {
        const __nv_bfloat16 *src = W + ((size_t)row * K + (size_t)g * 64);
        float lo = 1e30f, hi = -1e30f, wv[64];
        for (int i = 0; i < 64; ++i) {
            wv[i] = __bfloat162float(src[i]);
            lo = fminf(lo, wv[i]);
            hi = fmaxf(hi, wv[i]);
        }
        float sc = (hi - lo) * (1.f / 15.f);
        __nv_bfloat16 sb = __float2bfloat16(sc);
        __nv_bfloat16 bb = __float2bfloat16(lo);
        scale[(size_t)row * kg + g] = sb;
        bias[(size_t)row * kg + g] = bb;
        float scd = __bfloat162float(sb), bd = __bfloat162float(bb);
        uint8_t *dst = words + ((size_t)row * (K >> 1) + (size_t)g * 32);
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

__global__ void p6_copy_span(const float *src, float *dst) {
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 288) dst[248032 + i] = src[32 + i];
}

static int p6_pack_lm(void) {
    static char path_buf[1024];
    const char *path = std::getenv("QWEN4_LM_SAFENTENSORS");
    if (!path || !*path) {
        const char *mdir = std::getenv("QWEN4_MODEL_DIR");
        if (mdir && *mdir) {
            std::snprintf(path_buf, sizeof(path_buf), "%s/model-00010-of-00011.safetensors", mdir);
            path = path_buf;
        } else {
            path = "/home/tt/models/Qwen4-35B-A3B-NVFP4/model-00010-of-00011.safetensors";
        }
    }
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    const int rows = 248320, cols = 2048, npad = 248320;
    size_t nbytes = (size_t)rows * cols * 2;
    if (fseek(f, 2906824L, SEEK_SET) != 0) { fclose(f); return 2; }
    std::vector<unsigned char> host(nbytes);
    if (fread(host.data(), 1, nbytes, f) != nbytes) { fclose(f); return 2; }
    fclose(f);
    fprintf(stderr, "MTP_A4 lm_head safetensors\n");
    __nv_bfloat16 *bf = nullptr;
    if (cudaMalloc(&bf, nbytes) != cudaSuccess) return 3;
    cudaMemcpy(bf, host.data(), nbytes, cudaMemcpyHostToDevice);
    uint32_t *roww = nullptr;
    uint16_t *snk = nullptr, *bnk = nullptr;
    cudaMalloc(&roww, (size_t)rows * (cols / 2));
    cudaMalloc(&snk, (size_t)rows * (cols / 64) * 2);
    cudaMalloc(&bnk, (size_t)rows * (cols / 64) * 2);
    cudaMalloc(&g_lm_w, (size_t)npad * (cols / 2));
    cudaMalloc(&g_lm_s, (size_t)(cols / 64) * npad * 2);
    cudaMalloc(&g_lm_b, (size_t)(cols / 64) * npad * 2);
    p6_pack_affine4<<<rows, 128>>>(bf, reinterpret_cast<uint8_t *>(roww), reinterpret_cast<__nv_bfloat16 *>(snk),
                                reinterpret_cast<__nv_bfloat16 *>(bnk), cols);
    int kg = cols / 64;
    long long total = (long long)(npad / 64) * kg * 512;
    tf_pack_dense<<<(unsigned)((total + 255) / 256), 256>>>(roww, rows, cols / 8, kg, g_lm_w, total);
    long long cells = (long long)kg * npad;
    tf_transpose_pad16<<<(unsigned)((cells + 255) / 256), 256>>>(snk, rows, kg, npad, reinterpret_cast<uint16_t *>(g_lm_s));
    tf_transpose_pad16<<<(unsigned)((cells + 255) / 256), 256>>>(bnk, rows, kg, npad, reinterpret_cast<uint16_t *>(g_lm_b));
    cudaDeviceSynchronize();
    cudaFree(bf); cudaFree(roww); cudaFree(snk); cudaFree(bnk);
    cudaMalloc(&g_lm_x, cols * sizeof(__nv_bfloat16));
    cudaMalloc(&g_lm_xs, (cols / 64) * sizeof(float));
    cudaMalloc(&g_lm_y, (size_t)rows * sizeof(__nv_bfloat16));
    cudaMalloc(&g_span_f, 320 * sizeof(float));
    auto *fn = tf_lane_gemv::gemv_kernel<64, 64, 8>;
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, 35328);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "MTP_A4 pack %s\n", cudaGetErrorString(e)); return 4; }
    g_lm_ready = 1;
    fprintf(stderr, "MTP_A4 packed rows %d\n", rows);
    return 0;
}

static int p6_launch(const float *x, int wcol, int ncols, float *y) {
    const int H = 2048, V = 248320;
    p6_f32_bf<<<(H + 255) / 256, 256, 0, cudaStreamPerThread>>>(x, g_lm_x, H);
    tf_group_sums_rows<<<dim3(1, (H / 8 + 255) / 256), 256, 0, cudaStreamPerThread>>>(g_lm_x, (long long)H, g_lm_xs, H);
    int kg = H / 64;
    int tiles = (ncols + 63) / 64;
    tf_lane_gemv::Part P = {};
    P.w = g_lm_w + (size_t)(wcol / 64) * kg * 512;
    P.scales = g_lm_s + wcol;
    P.biases = g_lm_b + wcol;
    P.out = g_lm_y;
    P.n = ncols;
    P.npad = V;
    P.sk = 1;
    P.tiles = tiles;
    auto *fn = tf_lane_gemv::gemv_kernel<64, 64, 8>;
    int M = 1, K = H, ldx = H;
    const __nv_bfloat16 *xp = g_lm_x;
    const float *xsp = g_lm_xs;
    void *args[] = {&xp, &xsp, &P, &M, &K, &ldx};
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(tiles);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = 35328;
    cfg.stream = cudaStreamPerThread;
    cudaError_t e = cudaLaunchKernelExC(&cfg, (const void *)fn, args);
    if (e != cudaSuccess) return 2;
    p6_bf_f32<<<(ncols + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_lm_y, y, ncols);
    return 0;
}

extern "C" void qwen4_mtp_a4_set(int on, int span) {
    g_mtp_a4 = on ? 1 : 0;
    g_mtp_span = span ? 1 : 0;
    fprintf(stderr, "MTP_A4_SET on %d span %d\n", g_mtp_a4, g_mtp_span);
}

extern "C" int qwen4_mtp_a4_active(void) { return g_mtp_a4 && g_mtp_span >= 0; }

extern "C" int qwen4_mtp_a4_gemv(const float *x, float *y) {
    if (!g_mtp_a4) return 1;
    if (!g_lm_ready) {
        int rc = p6_pack_lm();
        if (rc) { fprintf(stderr, "MTP_A4 init %d\n", rc); g_mtp_a4 = 0; return rc; }
    }
    const int V = 248320;
    if (!g_mtp_span) return p6_launch(x, 0, V, y);
    p6_fill<<<(V + 255) / 256, 256, 0, cudaStreamPerThread>>>(y, V, -1.0e30f);
    int rc = p6_launch(x, 0, 98304, y);
    rc |= p6_launch(x, 248000, 320, g_span_f);
    p6_copy_span<<<(288 + 255) / 256, 256, 0, cudaStreamPerThread>>>(g_span_f, y);
    return rc;
}

static int g_lm_a4_mode = 0;

extern "C" void a4_set_force_sk1(int on) { g_force_sk1 = on ? 1 : 0; }
extern "C" int a4_get_force_sk1(void) { return g_force_sk1; }

extern "C" void qwen4_lm_a4_set(int mode) {
    g_lm_a4_mode = (mode >= 0 && mode <= 2) ? mode : 0;
    fprintf(stderr, "LM_HEAD_MODE %s\n",
            g_lm_a4_mode == 2 ? "a4-span" : (g_lm_a4_mode == 1 ? "a4" : "fp8"));
}

extern "C" int qwen4_lm_a4_active(void) { return g_lm_a4_mode > 0 ? 1 : 0; }

extern "C" int qwen4_lm_a4_prepare(void) {
    if (!g_lm_ready) {
        int rc = p6_pack_lm();
        if (rc) return rc;
    }
    if (qmm_ready()) return 1;
    return 0;
}

extern "C" int qwen4_lm_a4_gemm(const float *x, float *y, int M) {
    if (!g_lm_a4_mode || M < 1 || M > 256) return 1;
    if (qwen4_lm_a4_prepare()) {
        g_lm_a4_mode = 0;
        return 1;
    }
    const int H = 2048, V = 248320;
    for (int off = 0; off < M; off += 64) {
        int sub = (M - off > 64) ? 64 : (M - off);
        const float *xp = x + (size_t)off * H;
        float *yp = y + (size_t)off * V;
        if (g_lm_a4_mode == 1) {
            int rc = a4_qmm_slice(xp, g_lm_w, g_lm_s, g_lm_b, yp, sub, H, V, 0, V, 0, V, 0);
            if (rc) return rc;
        } else {
            p6_fill<<<(sub * V + 255) / 256, 256, 0, cudaStreamPerThread>>>(yp, sub * V, -1.0e30f);
            int rc = a4_qmm_slice(xp, g_lm_w, g_lm_s, g_lm_b, yp, sub, H, V, 0, 98304, 0, V, 0);
            rc |= a4_qmm_slice(xp, g_lm_w, g_lm_s, g_lm_b, yp, sub, H, V, 248000, 320, 248032, V, 32);
            if (rc) return rc;
        }
    }
    return 0;
}

static __device__ __forceinline__ bool arg_better(float v, int id, float best, int best_id) {
    return (v > best) || (v == best && id < best_id);
}

__global__ void argmax_bf16_span_partial_k(
    const __nv_bfloat16 *__restrict__ y0,
    const __nv_bfloat16 *__restrict__ y1,
    float *__restrict__ bv,
    int *__restrict__ bi)
{
    int m = (int)blockIdx.y;
    int b = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    const __nv_bfloat16 *row0 = y0 + (size_t)m * 98304;
    float best = -1e38f;
    int best_id = 0x7fffffff;
    for (int idx4 = b * 256 + t; idx4 < 24576; idx4 += 32 * 256) {
        int c = idx4 * 4;
        uint2 u = *reinterpret_cast<const uint2 *>(row0 + c);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        if (arg_better(f0.x, c + 0, best, best_id)) { best = f0.x; best_id = c + 0; }
        if (arg_better(f0.y, c + 1, best, best_id)) { best = f0.y; best_id = c + 1; }
        if (arg_better(f1.x, c + 2, best, best_id)) { best = f1.x; best_id = c + 2; }
        if (arg_better(f1.y, c + 3, best, best_id)) { best = f1.y; best_id = c + 3; }
    }
    if (b == 0 && t < 72) {
        const __nv_bfloat16 *row1 = y1 + (size_t)m * 320 + 32;
        int c = 248032 + t * 4;
        uint2 u = *reinterpret_cast<const uint2 *>(row1 + t * 4);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        if (arg_better(f0.x, c + 0, best, best_id)) { best = f0.x; best_id = c + 0; }
        if (arg_better(f0.y, c + 1, best, best_id)) { best = f0.y; best_id = c + 1; }
        if (arg_better(f1.x, c + 2, best, best_id)) { best = f1.x; best_id = c + 2; }
        if (arg_better(f1.y, c + 3, best, best_id)) { best = f1.y; best_id = c + 3; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (arg_better(ov, oi, best, best_id)) { best = ov; best_id = oi; }
    }
    __shared__ float swv[8];
    __shared__ int swi[8];
    if ((t & 31) == 0) {
        swv[t >> 5] = best;
        swi[t >> 5] = best_id;
    }
    __syncthreads();
    if (t < 32) {
        float v = (t < 8) ? swv[t] : -1e38f;
        int id = (t < 8) ? swi[t] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int oi = __shfl_down_sync(0xffffffffu, id, off);
            if (arg_better(ov, oi, v, id)) { v = ov; id = oi; }
        }
        if (t == 0) {
            bv[m * 64 + b] = v;
            bi[m * 64 + b] = id;
        }
    }
}

__global__ void argmax_bf16_full_partial_k(
    const __nv_bfloat16 *__restrict__ y0,
    int V,
    float *__restrict__ bv,
    int *__restrict__ bi)
{
    int m = (int)blockIdx.y;
    int b = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    const __nv_bfloat16 *row0 = y0 + (size_t)m * (size_t)V;
    int n4 = V >> 2;
    float best = -1e38f;
    int best_id = 0x7fffffff;
    for (int idx4 = b * 256 + t; idx4 < n4; idx4 += 64 * 256) {
        int c = idx4 * 4;
        uint2 u = *reinterpret_cast<const uint2 *>(row0 + c);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
        if (arg_better(f0.x, c + 0, best, best_id)) { best = f0.x; best_id = c + 0; }
        if (arg_better(f0.y, c + 1, best, best_id)) { best = f0.y; best_id = c + 1; }
        if (arg_better(f1.x, c + 2, best, best_id)) { best = f1.x; best_id = c + 2; }
        if (arg_better(f1.y, c + 3, best, best_id)) { best = f1.y; best_id = c + 3; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (arg_better(ov, oi, best, best_id)) { best = ov; best_id = oi; }
    }
    __shared__ float swv[8];
    __shared__ int swi[8];
    if ((t & 31) == 0) {
        swv[t >> 5] = best;
        swi[t >> 5] = best_id;
    }
    __syncthreads();
    if (t < 32) {
        float v = (t < 8) ? swv[t] : -1e38f;
        int id = (t < 8) ? swi[t] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int oi = __shfl_down_sync(0xffffffffu, id, off);
            if (arg_better(ov, oi, v, id)) { v = ov; id = oi; }
        }
        if (t == 0) {
            bv[m * 64 + b] = v;
            bi[m * 64 + b] = id;
        }
    }
}

__global__ void argmax_bf16_finish_k(
    const float *__restrict__ bv,
    const int *__restrict__ bi,
    int *__restrict__ out,
    int n_parts)
{
    int m = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    float best = (t < n_parts) ? bv[m * 64 + t] : -1e38f;
    int best_id = (t < n_parts) ? bi[m * 64 + t] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (arg_better(ov, oi, best, best_id)) { best = ov; best_id = oi; }
    }
    __shared__ float sv[2];
    __shared__ int si[2];
    if ((t & 31) == 0) {
        sv[t >> 5] = best;
        si[t >> 5] = best_id;
    }
    __syncthreads();
    if (t == 0) {
        float v = sv[0];
        int id = si[0];
        if (n_parts > 32 && arg_better(sv[1], si[1], v, id)) {
            v = sv[1];
            id = si[1];
        }
        out[m] = (id == 0x7fffffff) ? 0 : id;
    }
}

extern "C" int qwen4_lm_a4_argmax(const float *x, int *tok_out, int M) {
    if (!g_lm_a4_mode || M < 1 || M > 256) return 1;
    if (qwen4_lm_a4_prepare()) {
        g_lm_a4_mode = 0;
        return 1;
    }
    const int H = 2048, V = 248320;
    for (int off = 0; off < M; off += 64) {
        int sub = (M - off > 64) ? 64 : (M - off);
        const float *xp = x + (size_t)off * H;
        int *tp = tok_out + off;
        if (g_lm_a4_mode == 1) {
            int rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ybf, sub, H, V, 0, V);
            if (rc) return rc;
            argmax_bf16_full_partial_k<<<dim3(64, sub), 256, 0, cudaStreamPerThread>>>(g_ybf, V, g_bf_arg_v, g_bf_arg_i);
            argmax_bf16_finish_k<<<sub, 64, 0, cudaStreamPerThread>>>(g_bf_arg_v, g_bf_arg_i, tp, 64);
        } else {
            int rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ybf, sub, H, V, 0, 98304);
            if (rc) return rc;
            rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ytmp, sub, H, V, 248000, 320);
            if (rc) return rc;
            argmax_bf16_span_partial_k<<<dim3(32, sub), 256, 0, cudaStreamPerThread>>>(g_ybf, g_ytmp, g_bf_arg_v, g_bf_arg_i);
            argmax_bf16_finish_k<<<sub, 32, 0, cudaStreamPerThread>>>(g_bf_arg_v, g_bf_arg_i, tp, 32);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

static __device__ __forceinline__ void topk128_bitonic_desc(float *sv, int *si, int N, int tid, int nt) {
    for (int k = 2; k <= N; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = tid; t < N; t += nt) {
                int ixj = t ^ j;
                if (ixj > t) {
                    bool swap_it = ((t & k) == 0)
                        ? !arg_better(sv[t], si[t], sv[ixj], si[ixj])
                        : !arg_better(sv[ixj], si[ixj], sv[t], si[t]);
                    if (swap_it) {
                        float tf = sv[t]; sv[t] = sv[ixj]; sv[ixj] = tf;
                        int ti = si[t]; si[t] = si[ixj]; si[ixj] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) topk128_bf16_span_part_k(
    const __nv_bfloat16 *__restrict__ y0,
    const __nv_bfloat16 *__restrict__ y1,
    int *__restrict__ p_ids,
    float *__restrict__ p_vals)
{
    const int m = (int)blockIdx.y;
    const int seg = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16 *row0 = y0 + (size_t)m * 98304;
    const int c0 = seg * 12288;
    const int c1 = c0 + 12288;

    __shared__ float sv[512];
    __shared__ int si[512];
    __shared__ float cv[384];
    __shared__ int ci[384];
    __shared__ int ncand;

    if (tid < 128) {
        int col = c0 + tid;
        sv[tid] = __bfloat162float(row0[col]);
        si[tid] = col;
    }
    if (tid == 0) ncand = 0;
    __syncthreads();
    topk128_bitonic_desc(sv, si, 128, tid, 256);

    auto merge_512 = [&]() {
        int nc = ncand;
        for (int i = tid; i < 384; i += 256) {
            if (i < nc) {
                sv[128 + i] = cv[i];
                si[128 + i] = ci[i];
            } else {
                sv[128 + i] = -1.0e38f;
                si[128 + i] = 0x7fffffff;
            }
        }
        __syncthreads();
        topk128_bitonic_desc(sv, si, 512, tid, 256);
        if (tid == 0) ncand = 0;
        __syncthreads();
    };

    for (int base = c0 + 128; base < c1; base += 256) {
        float th_v = sv[127];
        int th_i = si[127];
        int col = base + tid;
        if (col < c1) {
            float v = __bfloat162float(row0[col]);
            if (arg_better(v, col, th_v, th_i)) {
                int pos = atomicAdd(&ncand, 1);
                cv[pos] = v;
                ci[pos] = col;
            }
        }
        __syncthreads();
        if (ncand >= 128) merge_512();
    }

    if (seg == 7) {
        const __nv_bfloat16 *row1 = y1 + (size_t)m * 320 + 32;
        for (int off = 0; off < 288; off += 256) {
            float th_v = sv[127];
            int th_i = si[127];
            int idx = off + tid;
            if (idx < 288) {
                int col = 248032 + idx;
                float v = __bfloat162float(row1[idx]);
                if (arg_better(v, col, th_v, th_i)) {
                    int pos = atomicAdd(&ncand, 1);
                    cv[pos] = v;
                    ci[pos] = col;
                }
            }
            __syncthreads();
            if (ncand >= 128) merge_512();
        }
    }

    if (ncand > 0) merge_512();

    if (tid < 128) {
        int ob = (m * 8 + seg) * 128 + tid;
        p_ids[ob] = si[tid];
        p_vals[ob] = sv[tid];
    }
}

__global__ void __launch_bounds__(256) topk128_bf16_full_part_k(
    const __nv_bfloat16 *__restrict__ y0,
    int V,
    int *__restrict__ p_ids,
    float *__restrict__ p_vals)
{
    const int m = (int)blockIdx.y;
    const int seg = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const __nv_bfloat16 *row0 = y0 + (size_t)m * (size_t)V;
    const int c0 = (int)(((size_t)seg * (size_t)V) / 8);
    const int c1 = (int)(((size_t)(seg + 1) * (size_t)V) / 8);

    __shared__ float sv[512];
    __shared__ int si[512];
    __shared__ float cv[384];
    __shared__ int ci[384];
    __shared__ int ncand;

    if (tid < 128) {
        int col = c0 + tid;
        if (col < c1) {
            sv[tid] = __bfloat162float(row0[col]);
            si[tid] = col;
        } else {
            sv[tid] = -1.0e38f;
            si[tid] = 0x7fffffff;
        }
    }
    if (tid == 0) ncand = 0;
    __syncthreads();
    topk128_bitonic_desc(sv, si, 128, tid, 256);

    auto merge_512 = [&]() {
        int nc = ncand;
        for (int i = tid; i < 384; i += 256) {
            if (i < nc) {
                sv[128 + i] = cv[i];
                si[128 + i] = ci[i];
            } else {
                sv[128 + i] = -1.0e38f;
                si[128 + i] = 0x7fffffff;
            }
        }
        __syncthreads();
        topk128_bitonic_desc(sv, si, 512, tid, 256);
        if (tid == 0) ncand = 0;
        __syncthreads();
    };

    for (int base = c0 + 128; base < c1; base += 256) {
        float th_v = sv[127];
        int th_i = si[127];
        int col = base + tid;
        if (col < c1) {
            float v = __bfloat162float(row0[col]);
            if (arg_better(v, col, th_v, th_i)) {
                int pos = atomicAdd(&ncand, 1);
                cv[pos] = v;
                ci[pos] = col;
            }
        }
        __syncthreads();
        if (ncand >= 128) merge_512();
    }
    if (ncand > 0) merge_512();

    if (tid < 128) {
        int ob = (m * 8 + seg) * 128 + tid;
        p_ids[ob] = si[tid];
        p_vals[ob] = sv[tid];
    }
}

__global__ void __launch_bounds__(256) topk128_merge_k(
    const int *__restrict__ p_ids,
    const float *__restrict__ p_vals,
    int *__restrict__ tok_out,
    int *__restrict__ top_ids_out,
    float *__restrict__ top_vals_out)
{
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sv[1024];
    __shared__ int si[1024];
    for (int i = tid; i < 1024; i += 256) {
        int idx = m * 1024 + i;
        sv[i] = p_vals[idx];
        si[i] = p_ids[idx];
    }
    __syncthreads();
    topk128_bitonic_desc(sv, si, 1024, tid, 256);
    if (tid < 128) {
        top_ids_out[m * 128 + tid] = si[tid];
        top_vals_out[m * 128 + tid] = sv[tid];
    }
    if (tid == 0) tok_out[m] = (si[0] == 0x7fffffff) ? 0 : si[0];
}

extern "C" int qwen4_lm_a4_topk128(
    const float *x, int *tok_out, int *top_ids_out, float *top_vals_out, int M)
{
    if (!g_lm_a4_mode || M < 1 || M > 256) return 1;
    if (qwen4_lm_a4_prepare()) {
        g_lm_a4_mode = 0;
        return 1;
    }
    const int H = 2048, V = 248320;
    for (int off = 0; off < M; off += 64) {
        int sub = (M - off > 64) ? 64 : (M - off);
        const float *xp = x + (size_t)off * H;
        int *tp = tok_out + off;
        int *ip = top_ids_out + (size_t)off * 128;
        float *vp = top_vals_out + (size_t)off * 128;
        if (g_lm_a4_mode == 1) {
            int rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ybf, sub, H, V, 0, V);
            if (rc) return rc;
            topk128_bf16_full_part_k<<<dim3(8, sub), 256, 0, cudaStreamPerThread>>>(g_ybf, V, g_tk_ids, g_tk_vals);
            topk128_merge_k<<<sub, 256, 0, cudaStreamPerThread>>>(g_tk_ids, g_tk_vals, tp, ip, vp);
        } else {
            int rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ybf, sub, H, V, 0, 98304);
            if (rc) return rc;
            rc = a4_launch(xp, g_lm_w, g_lm_s, g_lm_b, g_ytmp, sub, H, V, 248000, 320);
            if (rc) return rc;
            topk128_bf16_span_part_k<<<dim3(8, sub), 256, 0, cudaStreamPerThread>>>(g_ybf, g_ytmp, g_tk_ids, g_tk_vals);
            topk128_merge_k<<<sub, 256, 0, cudaStreamPerThread>>>(g_tk_ids, g_tk_vals, tp, ip, vp);
        }
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}
