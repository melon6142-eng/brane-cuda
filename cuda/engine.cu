// Persistent 40-layer decode. Weights stay on device. The hot loop only
// launches kernels against preallocated scratch and swaps state pointers.
// Included from kernels.cu so the warp GEMV / GDN kernels stay shared.

#include <vector>
#include <algorithm>
#include <utility>
#include <cstdint>
#include "vendor/qwen4_kernels.h"

static constexpr int kH = 2048;
static constexpr int kHC = 4;
static constexpr int kH4 = 8192;
static constexpr int kRank = 256;
static constexpr int kExperts = 256;
static int brane_n_experts() { static int n = -1; if (n < 0) { const char* e = getenv("BRANE_COMPACT_EXPERTS"); int v = e ? atoi(e) : 256; n = (v >= 8 && v <= 256) ? v : 256; } return n; }
static int g_brane_layer_exp[64] = {0};
extern "C" void qwen4_set_layer_experts(int li, int n) { if (li >= 0 && li < 64 && n >= 8 && n <= 256) g_brane_layer_exp[li] = n; }
extern "C" int brane_layer_experts(int li) { return (li >= 0 && li < 64 && g_brane_layer_exp[li] > 0) ? g_brane_layer_exp[li] : brane_n_experts(); }
static constexpr int kTop = 8;
static constexpr int kI = 512;
static constexpr int kMaxSeq = 262208;
static constexpr int kIdxRawRing = 8192;
static constexpr int kIdxRawMask = 8191;
static constexpr int kChunk = 8192;
extern "C" int qwen4_gdn_scratch_wide(void);

static constexpr int kLayers = 40;
static constexpr int kMaxBatch = 32;
static constexpr int kMaxBatchM = 256;

extern "C" int qwen4_graph_on = 1;
static int g_profile = 0;
static int g_subprofile = -1;
int g_cur_layer = -1;
static void ensure_subprofile_env() {
    if (g_subprofile >= 0) return;
    const char* e = std::getenv("QWEN4_SUBPROFILE");
    g_subprofile = (e && std::atoi(e) != 0) ? 1 : 0;
}
static int g_ssm_bf16 = 1;
static int g_hc_fp8 = 1;
static int g_dense_a4_max_m = 64;
static int g_dense_nv4_max_m = 64;
static int* g_dpos = nullptr;
static float* g_arg_v = nullptr;
static int* g_arg_i = nullptr;

// Mat `which` ids (Rust generate.rs uses the same numbers):
// 0 attn_down 1 attn_up 2 attn_inj 3 mlp_down 4 mlp_up 5 mlp_inj
// 6 router 7 se_gate 8 se_up 9 se_down
// 10 gdn_qkv 11 gdn_z 12 gdn_a 13 gdn_b 14 gdn_out
// 15 q 16 k 17 v 18 o
// f32 which: 0 attn_norm 1 mlp_norm 2 se_gatew 3 A_log 4 dt_bias 5 conv_w 6 gdn_norm 7 q_norm 8 k_norm

extern "C" int a4_qmm_slice(const float* X, const void* w, const void* scales, const void* biases, float* Y,
                            int M, int K, int npad, int wcol, int ncols, int dst_col, int dst_cols, int src_skip);
extern "C" size_t qwen4_pack_dense_nvfp4(const unsigned char* w_fp8, const float* w_scales, int N, int K, void** out_w, float** out_rs);
extern "C" size_t qwen4_pack_lm_nvfp4(const unsigned char* w_fp8, const float* w_scales, int N, int K);
extern "C" size_t qwen4_register_hc_nvfp4(const unsigned char* w_down_fp8, const float* s_down_fp8, const unsigned char* w_up_fp8, const float* s_up_fp8);
extern "C" int qwen4_dense_nvfp4(const float* x, const void* w_packed, const float* w_rs, float* y, int M, int N, int K);
extern "C" int a4_retile(const void* row_words, const void* scale_nk, const void* bias_nk,
                         void* tiled, void* scales, void* biases, int n, int k, int npad);

struct Mat {
    unsigned char* w = nullptr;
    float* scales = nullptr;
    int N = 0, K = 0, kind = 0;
    void* a4_w = nullptr;
    void* a4_s = nullptr;
    void* a4_b = nullptr;
    int a4_npad = 0;
    void* nv4_w = nullptr;
    float* nv4_rs = nullptr;
};

struct Layer {
    int is_qsa = 0;
    int has_ple = 0;
    Mat attn_down, attn_up, attn_inj;
    Mat mlp_down, mlp_up, mlp_inj;
    Mat router, se_gate, se_up, se_down, se_gu;
    float* attn_norm = nullptr;
    float* mlp_norm = nullptr;
    float* se_gatew = nullptr;
    Mat qkv, z, a, b, out_proj, gdn_qkvz, gdn_ab;
    float *A_log = nullptr, *dt_bias = nullptr, *conv_w = nullptr, *gdn_norm = nullptr;
    float *conv_a = nullptr, *conv_b = nullptr, *conv_in = nullptr, *conv_out = nullptr;
    float *tem_a = nullptr, *tem_b = nullptr, *tem_in = nullptr, *tem_out = nullptr;
    Mat q, k, v, o, qsa_qkv;
    float *q_norm = nullptr, *k_norm = nullptr;
    Mat idx_qk;
    float *idx_qln = nullptr, *idx_kln = nullptr;
    float *idx_raw = nullptr, *idx_comp = nullptr;
    int idx_ncomp = 0;
    unsigned short *hc_attn = nullptr, *hc_mlp = nullptr;
    unsigned char *hc_attn_fp8 = nullptr, *hc_mlp_fp8 = nullptr, *attn_up_fp8 = nullptr, *mlp_up_fp8 = nullptr;
    float *hc_attn_s = nullptr, *hc_mlp_s = nullptr, *attn_up_s = nullptr, *mlp_up_s = nullptr;
    __nv_bfloat16 *k_cache = nullptr, *v_cache = nullptr;
    int cache_len = 0;
    unsigned char *ex_gate_p = nullptr, *ex_gate_s = nullptr;
    unsigned char *ex_up_p = nullptr, *ex_up_s = nullptr;
    unsigned char *ex_down_p = nullptr, *ex_down_s = nullptr;
    float *ex_gate_ts = nullptr, *ex_up_ts = nullptr, *ex_down_ts = nullptr;
};

struct SlotState {
    float* ple_sa = nullptr;
    float* ple_sb = nullptr;
    float* ple_in = nullptr;
    float* ple_out = nullptr;
    float* conv_a[30] = {};
    float* conv_b[30] = {};
    float* tem_a[30] = {};
    float* tem_b[30] = {};
    __nv_bfloat16* k_cache[10] = {};
    __nv_bfloat16* v_cache[10] = {};
    float* idx_raw[10] = {};
    float* idx_comp[10] = {};
    float* snap_conv = nullptr;
    float* snap_ple = nullptr;
    float* snap_idx = nullptr;
    float* replay_k = nullptr;
    float* replay_v = nullptr;
    float* replay_a = nullptr;
    float* replay_b = nullptr;
    float* spec_tap = nullptr;
    int cache_len[10] = {};
    int idx_ncomp[10] = {};
    int max_seq = kMaxSeq;
    int allocated = 0;
};

// Per-extra-pass (recurrent depth) state for the Loop Core L24..35.
// GDN layers: conv_a [kH4*3] + tem_a [32*128*128]. QSA layers: k_cache / v_cache
// [kMaxSeq*512] bf16, idx_raw [kMaxSeq*128], idx_comp [(kMaxSeq/4)*128].
struct LoopPassState {
    float* conv_a[9] = {};
    float* tem_a[9] = {};
    __nv_bfloat16* k_cache[3] = {};
    __nv_bfloat16* v_cache[3] = {};
    float* idx_raw[3] = {};
    float* idx_comp[3] = {};
    int cache_len[3] = {};
    int idx_ncomp[3] = {};
    // Uploaded loop entry vectors (qwen4-loop-v1): gs/gm [4,2048], a [4096,r], b [r,2048].
    float* gs = nullptr;
    float* gm = nullptr;
    float* a = nullptr;
    float* b = nullptr;
    float* pair_buf = nullptr;  // [kChunk * 4 * 4096] scratch
    float* z_buf = nullptr;     // [kChunk * 4 * r] scratch
    int entry_rank = 0;
    int delta_rms_match = 0;
};

struct Persist {
    Layer layers[kLayers];
    Mat final_down, final_up;
    float* final_norm = nullptr;
    Mat lm_head;
    Mat ple_key, ple_value;
    float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr, *ple_conv_w = nullptr;
    float *ple_sa = nullptr, *ple_sb = nullptr, *ple_in = nullptr, *ple_out = nullptr;
    float* rope = nullptr;
    float *buf0 = nullptr, *buf1 = nullptr, *bufH = nullptr;
    float *xn = nullptr, *lowrank = nullptr, *gate8 = nullptr, *inj = nullptr, *inj2 = nullptr;
    float *block = nullptr, *attn = nullptr, *moe = nullptr, *sample = nullptr;
    float *logits = nullptr, *top_w = nullptr;
    int* top_ids = nullptr;
    float *e_gate = nullptr, *e_up = nullptr, *e_mid = nullptr, *e_out = nullptr;
    float *wsum = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_m = nullptr, *sh_d = nullptr;
    float *sh_out = nullptr, *sig = nullptr;
    float *qkvb = nullptr, *zb = nullptr, *ab = nullptr, *bb = nullptr, *convb = nullptr;
    float *core = nullptr, *ncore = nullptr;
    float *qflat = nullptr, *kraw = nullptr, *vraw = nullptr;
    float *qheads = nullptr, *gheads = nullptr, *ahead = nullptr;
    float *ple_k = nullptr, *ple_v = nullptr, *ple_gated = nullptr, *ple_normed = nullptr, *ple_cb = nullptr;
    float *embed_d = nullptr, *ple_d = nullptr, *lm_y = nullptr;
    float *bh = nullptr, *bh2 = nullptr, *bH = nullptr;
    __nv_bfloat16 *bh_bf = nullptr, *bh2_bf = nullptr, *bH_bf = nullptr;
    float *bblock = nullptr, *battn = nullptr, *bmoe = nullptr, *bsample = nullptr;
    float *bxn = nullptr, *blow = nullptr, *bgate = nullptr, *binj = nullptr, *binj2 = nullptr;
    float *bqkv = nullptr, *bz = nullptr, *ba = nullptr, *bpb = nullptr, *bncore = nullptr;
    float *bq = nullptr, *bk = nullptr, *bv = nullptr, *bahead = nullptr;
    float *qsa_part_acc = nullptr, *qsa_part_ml = nullptr;
    float *blogits = nullptr, *bshg = nullptr, *bshu = nullptr, *bshm = nullptr, *bshd = nullptr;
    float *bembed = nullptr, *bple = nullptr, *blm = nullptr;
    int* btok = nullptr;
    int* echo_targets = nullptr;   // [kChunk] device targets for echo log-softmax
    float* echo_logprobs = nullptr; // [kChunk] device scratch for echo logprobs
    float *gdn_scratch = nullptr, *gdn_scratch_wide = nullptr, *moe_inter = nullptr, *moe_wt = nullptr, *bsig = nullptr;
    int* moe_ids = nullptr;
    float *bidx = nullptr, *bqrope = nullptr, *bqgate = nullptr;
    float *bgdn_qkvz = nullptr, *bgdn_ab = nullptr, *bqsa_qkv = nullptr, *bsh_gu = nullptr;
    float *idx_scores = nullptr, *idx_q = nullptr;
    int *idx_blocks = nullptr, *idx_exp = nullptr;
    float *snap_conv = nullptr, *snap_tem = nullptr, *snap_ple = nullptr, *snap_idx = nullptr;
    float *multi_keep = nullptr, *multi_batch = nullptr, *tap = nullptr;
    int snap_cache[40] = {};
    int snap_ncomp[10] = {};
    int snap_ple_swap = 0;
    int snap_ple_which[16] = {};
    int save_snaps = 0;
    int ssm_bf16 = 1;
    float *gdn_replay_k = nullptr, *gdn_replay_v = nullptr, *gdn_replay_a = nullptr, *gdn_replay_b = nullptr;
    void** gdn_tem_ptrs = nullptr;
    const float** gdn_alog_ptrs = nullptr;
    const float** gdn_dt_ptrs = nullptr;
    int tap_mode = -1;
    float *dbg_block = nullptr, *dbg_attn = nullptr, *dbg_h = nullptr, *dbg_moe = nullptr;
    int* tok_d = nullptr;
    cudaEvent_t t0[256], t1[256];
    int stage_of[256];
    int nspan = 0;
    int cur = 0;
    SlotState slots[kMaxBatch];
    int max_batch = 1;
    int active_slot = 0;
    int* dpos_slots = nullptr;
    float* gdn_scratch_multi = nullptr;
    int* d_slot_ids = nullptr;
    int* d_acc_slots = nullptr;
    int* d_cache_len_slots = nullptr;
    Qwen4SlotDevPtrs* d_slot_table = nullptr;
    unsigned long long bytes = 0;
    int ready = 0;
    // Loop (recurrent depth) state -- Loop Core L24..35 only.
    int loop_depth = 1;
    float loop_cd_omega = 0.0f;
    int loop_cd_ref = 0;  // 0 = prev pass, 1 = first pass
    int loop_zero = 0;
    float* loop_anchor = nullptr;       // [kChunk * 8192]
    float* loop_anchor_bmoe = nullptr;  // [kChunk * 2048]
    float* loop_anchor_binj2 = nullptr; // [kChunk * 4]
    float* loop_s = nullptr;            // [kChunk * 8192]
    float* loop_ref = nullptr;          // [kChunk * 8192]
    int loop_n_gdn = 0;
    int loop_n_qsa = 0;
    int loop_core_gdn[9] = {};
    int loop_core_qsa[3] = {};
    // pass-0 saved pointers / counters (restored after the pass loop)
    float* loop_saved_conv[9] = {};
    float* loop_saved_tem[9] = {};
    __nv_bfloat16* loop_saved_k[3] = {};
    __nv_bfloat16* loop_saved_v[3] = {};
    float* loop_saved_raw[3] = {};
    float* loop_saved_comp[3] = {};
    int loop_saved_len[3] = {};
    int loop_saved_ncomp[3] = {};
    LoopPassState loop_passes[3];
    const uint16_t* gpu_embed = nullptr;
    uint16_t* gpu_embed_dev = nullptr;
    const unsigned char** d_ple_shards = nullptr;
    unsigned char* d_ple_pool = nullptr;
    int64_t* d_ple_mult = nullptr;
    int64_t* d_ple_sizes = nullptr;
    int64_t* d_ple_offs = nullptr;
    float ple_weight_scale = 0.f;
    int ple_shard_size = 0;
    int ple_eos = 248044;
    int gpu_tables_ready = 0;
    int* d_anchor_ids = nullptr;
    int* d_prev2_ids = nullptr;
    int* d_k1_toks = nullptr;
    int* d_ext_slots = nullptr;
    int* d_ext_t = nullptr;
    int* d_top_ids = nullptr;
    float* d_top_vals = nullptr;
    int* d_fp32_tk_ids = nullptr;
    float* d_fp32_tk_vals = nullptr;
    int* d_prefill_toks = nullptr;
    int* h_pin_prefill_toks = nullptr;
    int* h_pin_h2d = nullptr;
    int* h_pin_draft_out = nullptr;
    int* h_pin_verify_out = nullptr;
    int* h_pin_top_ids = nullptr;
    float* h_pin_top_vals = nullptr;
};

static inline void ensure_pinned_staging(Persist* p) {
    if (!p || p->h_pin_h2d) return;
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_prefill_toks, (size_t)kChunk * sizeof(int), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_h2d, 1024 * sizeof(int), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_draft_out, 32 * 7 * sizeof(int), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_verify_out, 32 * 16 * sizeof(int), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_top_ids, (size_t)32 * 16 * 128 * sizeof(int), cudaHostAllocDefault));
    CHECK_CUDA(cudaHostAlloc((void**)&p->h_pin_top_vals, (size_t)32 * 16 * 128 * sizeof(float), cudaHostAllocDefault));
}
static int g_sub_stack[64];
static int g_sub_top = 0;
static int g_sub_next = 128;
static int g_sub_used = 0;

extern "C" void qwen4_sub_reset(Persist* p) {
    g_sub_stack[0] = 0;
    g_sub_top = 0;
    g_sub_next = 128;
    g_sub_used = 0;
    g_cur_layer = -1;
    if (p) { for (int i = 128; i < 256; i++) p->stage_of[i] = -1; }
}
extern "C" int qwen4_sub_used_count(void) { return g_sub_used; }

extern "C" void qwen4_sub_begin(Persist* p, int code) {
    if (g_subprofile < 0) ensure_subprofile_env();
    if (!g_subprofile) return;
    int li = g_cur_layer;
    if (li != 0 && li != 3) return;
    if (g_sub_top >= 64 || g_sub_next >= 256) return;
    g_sub_stack[g_sub_top++] = p->cur;
    int slot = g_sub_next++;
    g_sub_used = g_sub_next - 128;
    p->cur = slot;
    p->stage_of[slot] = code;  // 100..199, outside the 0..5 stage_ms range
    CHECK_CUDA(cudaEventRecord(p->t0[slot]));
}

extern "C" void qwen4_sub_end(Persist* p) {
    if (g_subprofile < 0) ensure_subprofile_env();
    if (!g_subprofile) return;
    CHECK_CUDA(cudaEventRecord(p->t1[p->cur]));
    if (g_sub_top > 0) {
        int outer = g_sub_stack[g_sub_top - 1];
        g_sub_top--;
        p->cur = outer;
    }
}


static void* cmalloc(Persist* p, size_t n) {
    void* x = nullptr;
    CHECK_CUDA(cudaMalloc(&x, n));
    CHECK_CUDA(cudaMemset(x, 0, n));
    p->bytes += n;
    return x;
}

// kind 2: host bytes are BF16. Quantize each row on device with the hardware
// E4M3fn converter so the codes match PyTorch float8_e4m3fn.
__global__ void bf16_rows_to_fp8_e4m3(const unsigned short* __restrict__ src,
                                      unsigned char* __restrict__ dst,
                                      float* __restrict__ scales,
                                      int K) {
    const unsigned short* in = src + (size_t)blockIdx.x * (size_t)K;
    float max_abs = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __uint_as_float((unsigned int)in[i] << 16);
        max_abs = fmaxf(max_abs, fabsf(v));
    }
    __shared__ float red[256];
    red[threadIdx.x] = max_abs;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    float scale = red[0] > 0.f ? red[0] * (1.f / 448.f) : 1.f;
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
    float inv = 1.f / scale;
    unsigned char* out = dst + (size_t)blockIdx.x * (size_t)K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = __uint_as_float((unsigned int)in[i] << 16) * inv;
        out[i] = (unsigned char)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

static void upload_mat(Persist* p, Mat& m, const void* bytes, const float* scales, int N, int K, int kind) {
    m.N = N;
    m.K = K;
    if (kind == 2) {
        m.kind = 1;
        size_t nelt = (size_t)N * (size_t)K;
        m.w = (unsigned char*)cmalloc(p, nelt);
        m.scales = (float*)cmalloc(p, (size_t)N * sizeof(float));
        unsigned char* tmp = nullptr;
        CHECK_CUDA(cudaMalloc(&tmp, nelt * 2));
        CHECK_CUDA(cudaMemcpy(tmp, bytes, nelt * 2, cudaMemcpyHostToDevice));
        bf16_rows_to_fp8_e4m3<<<N, 256>>>((const unsigned short*)tmp, m.w, m.scales, K);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaFree(tmp));
        return;
    }
    m.kind = kind;
    size_t nb = (kind == 0) ? (size_t)N * (size_t)K * 2 : (size_t)N * (size_t)K;
    m.w = (unsigned char*)cmalloc(p, nb);
    CHECK_CUDA(cudaMemcpy(m.w, bytes, nb, cudaMemcpyHostToDevice));
    if (kind == 1) {
        m.scales = (float*)cmalloc(p, (size_t)N * sizeof(float));
        CHECK_CUDA(cudaMemcpy(m.scales, scales, (size_t)N * sizeof(float), cudaMemcpyHostToDevice));
    }
}

static Mat* mat_slot(Layer& L, int which) {
    switch (which) {
        case 0: return &L.attn_down;
        case 1: return &L.attn_up;
        case 2: return &L.attn_inj;
        case 3: return &L.mlp_down;
        case 4: return &L.mlp_up;
        case 5: return &L.mlp_inj;
        case 6: return &L.router;
        case 7: return &L.se_gate;
        case 8: return &L.se_up;
        case 9: return &L.se_down;
        case 10: return &L.qkv;
        case 11: return &L.z;
        case 12: return &L.a;
        case 13: return &L.b;
        case 14: return &L.out_proj;
        case 15: return &L.q;
        case 16: return &L.k;
        case 17: return &L.v;
        case 18: return &L.o;
        case 19: return &L.idx_qk;
        default: return nullptr;
    }
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float bf16_from_u4(uint4 v, int lane) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[lane >> 1];
    uint16_t bits = (lane & 1) ? (uint16_t)(word >> 16) : (uint16_t)word;
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ float fp8_from_u4(uint4 v, int lane) {
    uint32_t parts[4] = {v.x, v.y, v.z, v.w};
    uint32_t word = parts[lane >> 2];
    unsigned char bits = (unsigned char)((word >> ((lane & 3) * 8)) & 0xff);
    return fp8_scale(bits);
}

// Streaming small-M GEMM. One warp owns one output row and reads that row once
// with ld.global.cs. The FMA grouping matches bf16_gemv_kernel_v2 / fp8_gemv_kernel_v2
// so M=1 stays bit-close to the previous GEMV. X is [M, K], Y is [M, N].
template <int M, int TILE, bool FP8>
__global__ void gemm_cs_kernel(const float* __restrict__ X,
                               const unsigned char* __restrict__ W,
                               const float* __restrict__ scales,
                               float* __restrict__ Y,
                               int N, int K) {
    constexpr int ELEMS = FP8 ? 16 : 8;
    __shared__ float xs[M * TILE];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int nthreads = 32 * 8;
    const int n = blockIdx.x * 8 + warp;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        for (int i = tid; i < M * TILE; i += nthreads) {
            int m = i / TILE;
            int t = i - m * TILE;
            xs[i] = X[(size_t)m * K + k0 + t];
        }
        __syncthreads();
        if (n < N) {
            const unsigned char* base = W + ((size_t)n * K + k0) * (FP8 ? 1 : 2);
            uint4 v = ld_cs_u4(reinterpret_cast<const uint4*>(base) + lane);
            float part[M];
#pragma unroll
            for (int m = 0; m < M; m++) part[m] = 0.f;
#pragma unroll
            for (int t = 0; t < ELEMS; t++) {
                float w = FP8 ? fp8_from_u4(v, t) : bf16_from_u4(v, t);
#pragma unroll
                for (int m = 0; m < M; m++) part[m] = fmaf(xs[m * TILE + lane * ELEMS + t], w, part[m]);
            }
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] += part[m];
        }
        __syncthreads();
    }
    if (n < N) {
        float s = FP8 ? scales[n] : 1.f;
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) Y[(size_t)m * N + n] = v * s;
        }
    }
}

template <int M>
static void gemm_launch(const Mat& m, const float* x, float* y) {
    dim3 block(32, 8);
    int blocks = (m.N + 7) / 8;
    if (m.kind == 0) {
        if (m.K % 256 != 0) { fprintf(stderr, "bf16 K=%d is not a multiple of 256\n", m.K); exit(3); }
        gemm_cs_kernel<M, 256, false><<<blocks, block>>>(x, m.w, nullptr, y, m.N, m.K);
    } else {
        if (m.K % 512 != 0) { fprintf(stderr, "fp8 K=%d is not a multiple of 512\n", m.K); exit(3); }
        gemm_cs_kernel<M, 512, true><<<blocks, block>>>(x, m.w, m.scales, y, m.N, m.K);
    }
}

extern "C" int qwen4_dense_fp8(const float* x, const unsigned char* w, const float* scale, float* y, int M, int N, int K);

static int g_fp8_m1_mma = 0;
static int g_ple_serial = 0;
extern "C" int qwen4_get_w8a8();

static void gemm_fp8_mma(const Mat& m, const float* x, float* y, int M) {
    int step = (qwen4_get_w8a8() && m.K <= 8192 && (m.K % 256) == 0) ? 64 : 32;
    int off = 0;
    while (off < M) {
        int n = M - off;
        if (n > step) n = step;
        int rc = qwen4_dense_fp8(x + (size_t)off * m.K, m.w, m.scales, y + (size_t)off * m.N, n, m.N, m.K);
        if (rc) {
            fprintf(stderr, "dense fp8 rc %d N %d K %d M %d\n", rc, m.N, m.K, n);
            exit(3);
        }
        off += n;
    }
}

extern "C" int qwen4_dense_fp8_mnk(const float* x, const unsigned char* w, const float* scale, float* y, int M, int N, int K);
extern "C" int qwen4_dense_bf16_m32(const float* x, const unsigned short* w, float* y, int M, int N, int K);
extern "C" int qwen4_dense_bf16_mnk(const float* x, const unsigned short* w, float* y, int M, int N, int K);
extern "C" int qwen4_get_w8a8();

static void gemm_launch_n(const Mat& m, const float* x, float* y, int n) {
    switch (n) {
        case 1: gemm_launch<1>(m, x, y); break;
        case 2: gemm_launch<2>(m, x, y); break;
        case 3: gemm_launch<3>(m, x, y); break;
        case 4: gemm_launch<4>(m, x, y); break;
        case 5: gemm_launch<5>(m, x, y); break;
        case 6: gemm_launch<6>(m, x, y); break;
        case 7: gemm_launch<7>(m, x, y); break;
        case 8: gemm_launch<8>(m, x, y); break;
        case 9: gemm_launch<9>(m, x, y); break;
        case 10: gemm_launch<10>(m, x, y); break;
        case 11: gemm_launch<11>(m, x, y); break;
        case 12: gemm_launch<12>(m, x, y); break;
        case 13: gemm_launch<13>(m, x, y); break;
        case 14: gemm_launch<14>(m, x, y); break;
        case 15: gemm_launch<15>(m, x, y); break;
        case 16: gemm_launch<16>(m, x, y); break;
        default: fprintf(stderr, "gemm n=%d\n", n); exit(3);
    }
}

static bool stream_is_capturing() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(cudaStreamPerThread, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}
static __global__ void pack_affine4_fp8_k(
    const unsigned char* __restrict__ W, const float* __restrict__ row_scales,
    uint8_t* __restrict__ words, __nv_bfloat16* __restrict__ scale, __nv_bfloat16* __restrict__ bias,
    int K)
{
    int row = (int)blockIdx.x;
    int kg = K >> 6;
    float rsc = row_scales[row];
    for (int g = (int)threadIdx.x; g < kg; g += (int)blockDim.x) {
        const unsigned char* src = W + ((size_t)row * (size_t)K + (size_t)g * 64);
        float wv[64];
        float lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            __nv_fp8_e4m3 fv; fv.__x = src[i]; wv[i] = float(fv) * rsc;
            lo = fminf(lo, wv[i]);
            hi = fmaxf(hi, wv[i]);
        }
        float sc = (hi - lo) * (1.f / 15.f);
        __nv_bfloat16 sb = __float2bfloat16(sc);
        __nv_bfloat16 bb = __float2bfloat16(lo);
        scale[(size_t)row * (size_t)kg + g] = sb;
        bias[(size_t)row * (size_t)kg + g] = bb;
        float scd = __bfloat162float(sb);
        float bd = __bfloat162float(bb);
        uint8_t* dst = words + ((size_t)row * (size_t)(K >> 1) + (size_t)g * 32);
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

static size_t pack_mat_a4_from_fp8(Mat& m) {
    if (m.kind != 1 || !m.w || !m.scales || m.N <= 0 || m.K <= 0 || (m.K & 63) != 0 || m.K > 10240) return 0;
    int rows = m.N;
    int cols = m.K;
    int npad = (rows + 63) & ~63;
    int kg = cols >> 6;
    size_t words = (size_t)(npad / 64) * (size_t)kg * 512 * sizeof(uint32_t);
    size_t cells = (size_t)kg * (size_t)npad;
    void* d_a4 = nullptr;
    void* d_s = nullptr;
    void* d_b = nullptr;
    uint32_t* row_words = nullptr;
    uint16_t* snk = nullptr;
    uint16_t* bnk = nullptr;
    size_t word_bytes = (size_t)rows * (size_t)(cols >> 1);
    size_t nk = (size_t)rows * (size_t)kg;
    CHECK_CUDA(cudaMalloc(&d_a4, words));
    CHECK_CUDA(cudaMalloc(&d_s, cells * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_b, cells * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&row_words, word_bytes));
    CHECK_CUDA(cudaMalloc(&snk, nk * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&bnk, nk * sizeof(uint16_t)));
    pack_affine4_fp8_k<<<rows, 128, 0, cudaStreamPerThread>>>(
        m.w, m.scales, reinterpret_cast<uint8_t*>(row_words),
        reinterpret_cast<__nv_bfloat16*>(snk), reinterpret_cast<__nv_bfloat16*>(bnk), cols);
    int rc = a4_retile(row_words, snk, bnk, d_a4, d_s, d_b, rows, cols, npad);
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    cudaFree(row_words);
    cudaFree(snk);
    cudaFree(bnk);
    if (rc != 0) {
        cudaFree(d_a4); cudaFree(d_s); cudaFree(d_b);
        return 0;
    }
    m.a4_w = d_a4;
    m.a4_s = d_s;
    m.a4_b = d_b;
    m.a4_npad = npad;
    return words + cells * sizeof(__nv_bfloat16) * 2;
}

static void gemm_cs(const Mat& m, const float* x, float* y, int M) {
    if (m.kind == 1 && M > 64 && !(M <= 256 && (m.N % 16) == 0 && (m.K % 512) == 0 && stream_is_capturing()) && m.w && m.scales && (m.K % 16) == 0 && m.N > 0) {
        int rc = qwen4_dense_fp8_mnk(x, m.w, m.scales, y, M, m.N, m.K);
        if (rc) {
            fprintf(stderr, "dense fp8 lt rc %d N %d K %d M %d\n", rc, m.N, m.K, M);
            exit(3);
        }
        return;
    }
    if (m.kind == 0 && M > 64 && !(M <= 256 && (m.N % 16) == 0 && (m.K % 256) == 0 && stream_is_capturing()) && m.w && (m.K % 16) == 0 && m.N > 0) {
        int rc = qwen4_dense_bf16_mnk(x, (const unsigned short*)m.w, y, M, m.N, m.K);
        if (rc) {
            fprintf(stderr, "dense bf16 lt rc %d N %d K %d M %d\n", rc, m.N, m.K, M);
            exit(3);
        }
        return;
    }
    if (m.nv4_w && M >= 1 && M <= g_dense_nv4_max_m && (m.N & 15) == 0 && m.N > 0) {
        if (qwen4_dense_nvfp4(x, m.nv4_w, m.nv4_rs, y, M, m.N, m.K) == 0) return;
    }
    if (m.a4_w && M >= 1 && M <= g_dense_a4_max_m && m.K <= 10240 && (m.K & 63) == 0 && m.N > 0) {
        if (a4_qmm_slice(x, m.a4_w, m.a4_s, m.a4_b, y, M, m.K, m.a4_npad, 0, m.N, 0, m.N, 0) == 0) return;
    }
    if (m.kind == 1 && (m.N % 16) == 0 && (m.K % 512) == 0 && m.N > 0 && (M > 1 || g_fp8_m1_mma)) {
        gemm_fp8_mma(m, x, y, M);
        return;
    }
    if (qwen4_get_w8a8() && m.kind == 0 && (m.N % 16) == 0 && (m.K % 256) == 0 && m.N > 0 && M >= 1 && M <= 64) {
        int rc = qwen4_dense_bf16_m32(x, (const unsigned short*)m.w, y, M, m.N, m.K);
        if (rc) {
            fprintf(stderr, "dense bf16 m32 rc %d N %d K %d M %d\n", rc, m.N, m.K, M);
            exit(3);
        }
        return;
    }
    if (M > 16) {
        int off = 0;
        while (off < M) {
            int n = M - off;
            if (n > 16) n = 16;
            gemm_launch_n(m, x + (size_t)off * m.K, y + (size_t)off * m.N, n);
            off += n;
        }
        return;
    }
    switch (M) {
        case 1: gemm_launch<1>(m, x, y); break;
        case 2: gemm_launch<2>(m, x, y); break;
        case 3: gemm_launch<3>(m, x, y); break;
        case 4: gemm_launch<4>(m, x, y); break;
        case 5: gemm_launch<5>(m, x, y); break;
        case 6: gemm_launch<6>(m, x, y); break;
        case 7: gemm_launch<7>(m, x, y); break;
        case 8: gemm_launch<8>(m, x, y); break;
        case 9: gemm_launch<9>(m, x, y); break;
        case 10: gemm_launch<10>(m, x, y); break;
        case 11: gemm_launch<11>(m, x, y); break;
        case 12: gemm_launch<12>(m, x, y); break;
        case 13: gemm_launch<13>(m, x, y); break;
        case 14: gemm_launch<14>(m, x, y); break;
        case 15: gemm_launch<15>(m, x, y); break;
        case 16: gemm_launch<16>(m, x, y); break;
        default: fprintf(stderr, "gemm M=%d\n", M); exit(3);
    }
}

static void gemv(const Mat& m, const float* x, float* y) {
    gemm_cs(m, x, y, 1);
}

extern "C" void qwen4_bench_fp8_m1(Persist* p) {
    if (!p || p->lm_head.kind != 1) {
        fprintf(stderr, "FP8_M1_US skip\n");
        return;
    }
    int N = p->lm_head.N;
    int K = p->lm_head.K;
    float* x = nullptr;
    float* y = nullptr;
    CHECK_CUDA(cudaMalloc(&x, (size_t)K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y, (size_t)N * sizeof(float)));
    CHECK_CUDA(cudaMemset(x, 0, (size_t)K * sizeof(float)));
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    for (int i = 0; i < 2; i++) gemm_launch<1>(p->lm_head, x, y);
    CHECK_CUDA(cudaEventRecord(a));
    for (int i = 0; i < 6; i++) gemm_launch<1>(p->lm_head, x, y);
    CHECK_CUDA(cudaEventRecord(b));
    CHECK_CUDA(cudaEventSynchronize(b));
    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    double us_gemv = (double)ms * 1000.0 / 6.0;
    for (int i = 0; i < 2; i++) qwen4_dense_fp8(x, p->lm_head.w, p->lm_head.scales, y, 1, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(a));
    for (int i = 0; i < 6; i++) qwen4_dense_fp8(x, p->lm_head.w, p->lm_head.scales, y, 1, N, K);
    CHECK_CUDA(cudaEventRecord(b));
    CHECK_CUDA(cudaEventSynchronize(b));
    CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    double us_mma = (double)ms * 1000.0 / 6.0;
    int faster = us_mma < us_gemv ? 1 : 0;
    g_fp8_m1_mma = 1;
    fprintf(stderr, "FP8_M1_US gemv %.1f mma %.1f faster %d use %d\n", us_gemv, us_mma, faster, g_fp8_m1_mma);
    fflush(stderr);
    cudaFree(x);
    cudaFree(y);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    if (p->ple_key.w && p->ple_key.kind == 1 && p->ple_key.K > 0 && p->ple_value.w) {
        const int Pm = 8;
        const int K = p->ple_key.K;
        const int N = p->ple_key.N;
        std::vector<float> hx((size_t)Pm * K);
        for (int i = 0; i < Pm * K; i++) hx[i] = sinf(0.017f * (float)i) * (1.f + (float)(i % 7));
        float *dx = nullptr, *y8 = nullptr, *y1 = nullptr;
        CHECK_CUDA(cudaMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&y8, (size_t)Pm * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&y1, (size_t)N * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
        gemm_cs(p->ple_key, dx, y8, Pm);
        gemm_cs(p->ple_key, dx, y1, 1);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ra(N), rb(N);
        CHECK_CUDA(cudaMemcpy(ra.data(), y8, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(rb.data(), y1, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost));
        float mx = 0.f;
        for (int i = 0; i < N; i++) mx = fmaxf(mx, fabsf(ra[i] - rb[i]));
        g_ple_serial = mx > 1e-4f ? 1 : 0;
        fprintf(stderr, "PLE_ROW_DIFF max_abs %.6g serial %d%c", mx, g_ple_serial, 10);
        fflush(stderr);
        cudaFree(dx);
        cudaFree(y8);
        cudaFree(y1);
    }
}

static void hc_mix(const float* h, const float* norm, const Mat& down, const Mat& injw, const Mat& up,
                   float* xn, float* lowrank, float* injection, float* gate, float* block, int do_inj) {
    rms_norm_stream_kernel<<<kHC, 256>>>(h, norm, xn, kH, kHC, 1e-6f);
    gemv(down, xn, lowrank);
    silu_scale_kernel<<<1, 256>>>(lowrank, 0.25f, kRank);
    if (do_inj) gemv(injw, xn, injection);
    gemv(up, lowrank, gate);
    gate_mix_kernel<<<(kH + 255) / 256, 256>>>(xn, gate, block, kH, kHC);
}

__global__ void repeat4_kernel(const float* e, float* h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kH) return;
    float v = e[i];
    h[i] = v;
    h[kH + i] = v;
    h[2 * kH + i] = v;
    h[3 * kH + i] = v;
}

__global__ void copy_f_kernel(const float* a, float* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

__global__ void top8_kernel(const float* logits, int* ids, float* w, int n) {
    int lane = (int)threadIdx.x;
    logits += (size_t)blockIdx.x * n;
    ids += (size_t)blockIdx.x * 8;
    w += (size_t)blockIdx.x * 8;
    float v[8];
    float lm = -1e30f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        float val = (idx < n) ? logits[idx] : -1e30f;
        v[k] = val;
        lm = fmaxf(lm, val);
    }
    float m = lm;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    float lsum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        float e = (idx < n) ? expf(v[k] - m) : 0.f;
        v[k] = (idx < n) ? e : -1.f;
        lsum += e;
    }
    float sum = lsum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    float inv = 1.f / sum;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = lane + k * 32;
        if (idx < n) v[k] *= inv;
    }
    __shared__ int s_id[8];
    __shared__ float s_p[8];
    for (int r = 0; r < 8; ++r) {
        float bv = -1.f;
        int bi = n;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = lane + k * 32;
            float val = v[k];
            if (val > bv || (val == bv && idx < bi)) {
                bv = val;
                bi = idx;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if ((bi & 31) == lane && (bi >> 5) < 8) v[bi >> 5] = -1.f;
        if (lane == 0) {
            s_id[r] = bi;
            s_p[r] = bv;
        }
    }
    __syncwarp();
    if (lane < 8) {
        float s = s_p[0] + s_p[1] + s_p[2] + s_p[3] + s_p[4] + s_p[5] + s_p[6] + s_p[7];
        ids[lane] = s_id[lane];
        w[lane] = s_p[lane] / s;
    }
}

__global__ void gemv_nvfp4_ids_kernel(
    const unsigned char* packed, const unsigned char* scales, const float* ts, const int* ids,
    const float* x, float* y, int N, int K, int x_per_slot)
{
    extern __shared__ float x_shared[];
    int slot = blockIdx.y;
    const float* xs = x_per_slot ? (x + (size_t)slot * K) : x;
    for (int i = threadIdx.x; i < K; i += blockDim.x) x_shared[i] = xs[i];
    __syncthreads();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    int id = ids[slot];
    size_t slot_p = (size_t)N * (K / 2);
    size_t slot_s = (size_t)N * (K / 16);
    const unsigned char* row = packed + (size_t)id * slot_p + (size_t)n * (K / 2);
    const unsigned char* srow = scales + (size_t)id * slot_s + (size_t)n * (K / 16);
    int num_blocks = K >> 4;
    float acc = 0.f;
    for (int b = lane; b < num_blocks; b += 32) {
        uint64_t pv = *reinterpret_cast<const uint64_t*>(row + (size_t)b * 8);
        float s = fp8_scale(srow[b]);
        float part = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; e++) {
            int nib = (int)((pv >> (e * 4)) & 0xF);
            part += x_shared[b * 16 + e] * e2m1_lut(nib);
        }
        acc += part * s;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[(size_t)slot * N + n] = ts[id] * acc;
}

__global__ void ple_gate_kernel(
    const float* key, const float* value, const float* h,
    const float* nk, const float* nq, const float* nc,
    float* gated, float* normed)
{
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const float* ks = key + (size_t)m * kH4 + s * kH;
    const float* hs = h + (size_t)m * kH4 + s * kH;
    value += (size_t)m * kH;
    gated += (size_t)m * kH4;
    normed += (size_t)m * kH4;
    const float* nks = nk + s * kH;
    const float* nqs = nq + s * kH;
    const float* ncs = nc + s * kH;
    __shared__ float kn[2048];
    __shared__ float red[256];
    float sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += ks[i] * ks[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float k_inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    for (int i = threadIdx.x; i < kH; i += blockDim.x) kn[i] = ks[i] * k_inv * (1.f + nks[i]);
    __syncthreads();
    sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += hs[i] * hs[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float q_inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    float dot = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) {
        float qn = hs[i] * q_inv * (1.f + nqs[i]);
        dot += kn[i] * qn;
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float d = red[0] / sqrtf((float)kH);
    float sign = d >= 0.f ? 1.f : -1.f;
    float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    float g = 1.f / (1.f + expf(-(sign * mag)));
    for (int i = threadIdx.x; i < kH; i += blockDim.x) {
        float gs = g * value[i];
        gated[s * kH + i] = gs;
        kn[i] = gs;
    }
    __syncthreads();
    sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += kn[i] * kn[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    for (int i = threadIdx.x; i < kH; i += blockDim.x)
        normed[s * kH + i] = kn[i] * inv * (1.f + ncs[i]);
}

__global__ void ple_conv_kernel(const float* normed, const float* w, const float* st_in, float* y, float* st_out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kH4) return;
    const float* s = st_in + j * 9;
    float acc = 0.f;
    for (int k = 0; k < 4; k++) {
        int h = 3 * k;
        float tap = (h <= 8) ? s[h] : normed[j];
        acc += w[j * 4 + k] * tap;
    }
    y[j] = acc / (1.f + expf(-acc));
    float* o = st_out + j * 9;
    for (int i = 0; i < 8; i++) o[i] = s[i + 1];
    o[8] = normed[j];
}

__global__ void ple_add_kernel(const float* h, const float* gated, const float* conv, float* out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < kH4) out[j] = h[j] + gated[j] + conv[j];
}

__global__ void ple_add_m_kernel(const float* h, const float* gated, const float* conv, float* out, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = h[j] + gated[j] + conv[j];
}

__global__ void ple_add_m_kernel_bf(const __nv_bfloat16* h, const float* gated, const float* conv, __nv_bfloat16* out, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) out[j] = __float2bfloat16(__bfloat162float(h[j]) + gated[j] + conv[j]);
}

__global__ void ple_gate_kernel_bf(
    const float* key, const float* value, const __nv_bfloat16* h,
    const float* nk, const float* nq, const float* nc,
    float* gated, float* normed)
{
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    const float* ks = key + (size_t)m * kH4 + s * kH;
    const __nv_bfloat16* hs_bf = h + (size_t)m * kH4 + s * kH;
    value += (size_t)m * kH;
    gated += (size_t)m * kH4;
    normed += (size_t)m * kH4;
    const float* nks = nk + s * kH;
    const float* nqs = nq + s * kH;
    const float* ncs = nc + s * kH;
    __shared__ float kn[2048];
    __shared__ float red[256];
    __shared__ float hs[2048];
    for (int i = threadIdx.x; i < kH; i += blockDim.x) hs[i] = __bfloat162float(hs_bf[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += ks[i] * ks[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float k_inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    for (int i = threadIdx.x; i < kH; i += blockDim.x) kn[i] = ks[i] * k_inv * (1.f + nks[i]);
    __syncthreads();
    sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += hs[i] * hs[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float q_inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    float dot = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) {
        float qn = hs[i] * q_inv * (1.f + nqs[i]);
        dot += kn[i] * qn;
    }
    red[threadIdx.x] = dot;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float d = red[0] / sqrtf((float)kH);
    float sign = d >= 0.f ? 1.f : -1.f;
    float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
    float g = 1.f / (1.f + expf(-(sign * mag)));
    for (int i = threadIdx.x; i < kH; i += blockDim.x) {
        float gs = g * value[i];
        gated[s * kH + i] = gs;
        kn[i] = gs;
    }
    __syncthreads();
    sum = 0.f;
    for (int i = threadIdx.x; i < kH; i += blockDim.x) sum += kn[i] * kn[i];
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)kH + 1e-6f);
    for (int i = threadIdx.x; i < kH; i += blockDim.x)
        normed[s * kH + i] = kn[i] * inv * (1.f + ncs[i]);
}


__global__ void ple_conv_seq_kernel(const float* normed, const float* w, float* state, float* y, float* snap, int M, int save) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kH4) return;
    float s0 = state[j * 9 + 0];
    float s1 = state[j * 9 + 1];
    float s2 = state[j * 9 + 2];
    float s3 = state[j * 9 + 3];
    float s4 = state[j * 9 + 4];
    float s5 = state[j * 9 + 5];
    float s6 = state[j * 9 + 6];
    float s7 = state[j * 9 + 7];
    float s8 = state[j * 9 + 8];
    float w0 = w[j * 4 + 0];
    float w1 = w[j * 4 + 1];
    float w2 = w[j * 4 + 2];
    float w3 = w[j * 4 + 3];
    for (int m = 0; m < M; m++) {
        float cur = normed[(size_t)m * kH4 + j];
        float acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * cur;
        y[(size_t)m * kH4 + j] = acc / (1.f + expf(-acc));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        if (save && snap && m < 8) {
            float* o = snap + ((size_t)m * kH4 + j) * 9;
            o[0] = s0; o[1] = s1; o[2] = s2; o[3] = s3; o[4] = s4;
            o[5] = s5; o[6] = s6; o[7] = s7; o[8] = s8;
        }
    }
    state[j * 9 + 0] = s0; state[j * 9 + 1] = s1; state[j * 9 + 2] = s2;
    state[j * 9 + 3] = s3; state[j * 9 + 4] = s4; state[j * 9 + 5] = s5;
    state[j * 9 + 6] = s6; state[j * 9 + 7] = s7; state[j * 9 + 8] = s8;
}

__global__ void qsa_split_kernel(const float* q, float* qh, float* gh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16 * 256) return;
    int h = i >> 8;
    int j = i & 255;
    qh[i] = q[h * 512 + j];
    gh[i] = q[h * 512 + 256 + j];
}

__global__ void rms_rope_kernel(float* x, const float* w, const float* cos, const float* sin) {
    int h = blockIdx.x;
    int t = threadIdx.x;
    float* row = x + h * 256;
    __shared__ float red[256];
    __shared__ float tmp[256];
    float v = row[t];
    red[t] = v * v;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (t < k) red[t] += red[t + k];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / 256.f + 1e-6f);
    tmp[t] = v * inv * (1.f + w[t]);
    __syncthreads();
    if (t < 32) {
        float r1 = tmp[t];
        float r2 = tmp[32 + t];
        float c = cos[t];
        float s = sin[t];
        tmp[t] = r1 * c - r2 * s;
        tmp[32 + t] = r2 * c + r1 * s;
    }
    __syncthreads();
    row[t] = tmp[t];
}

// Online-softmax attention. One warp per query head. No score buffer, so seq
// can grow to kMaxSeq. Eight query heads share a KV head and reread its BF16 rows.
__global__ void qsa_flash_kernel(const float* q, const __nv_bfloat16* kc, const __nv_bfloat16* vc, float* out, int seq) {
    int h = blockIdx.x;
    int kv = h >> 3;
    int lane = threadIdx.x;
    float qv[8];
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; t++) {
        qv[t] = q[h * 256 + t * 32 + lane];
        acc[t] = 0.f;
    }
    float m_i = -1e30f;
    float l_i = 0.f;
    for (int j = 0; j < seq; j++) {
        const __nv_bfloat16* krow = kc + ((size_t)j * 512 + kv * 256);
        const __nv_bfloat16* vrow = vc + ((size_t)j * 512 + kv * 256);
        float part = 0.f;
#pragma unroll
        for (int t = 0; t < 8; t++) part = fmaf(__bfloat162float(krow[t * 32 + lane]), qv[t], part);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) part += __shfl_xor_sync(0xffffffffu, part, off);
        float score = part * 0.0625f;
        float m_new = fmaxf(m_i, score);
        float alpha = __expf(m_i - m_new);
        float prob = __expf(score - m_new);
#pragma unroll
        for (int t = 0; t < 8; t++) acc[t] = acc[t] * alpha + prob * __bfloat162float(vrow[t * 32 + lane]);
        l_i = l_i * alpha + prob;
        m_i = m_new;
    }
    float inv = 1.f / l_i;
#pragma unroll
    for (int t = 0; t < 8; t++) out[h * 256 + t * 32 + lane] = acc[t] * inv;
}

__global__ void cache_write_bf16_kernel(const float* k, const float* v, __nv_bfloat16* dk, __nv_bfloat16* dv, int n, int seq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dk[(size_t)seq * n + i] = __float2bfloat16(k[i]);
    dv[(size_t)seq * n + i] = __float2bfloat16(v[i]);
}

__global__ void sigmoid_mul_vec_kernel(const float* gate, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 1.f / (1.f + expf(-gate[i]));
    y[i] = x[i] * s;
}

__global__ void copy2_kernel(const float* a, const float* b, float* da, float* db, int n, int seq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    da[(size_t)seq * n + i] = a[i];
    db[(size_t)seq * n + i] = b[i];
}

__global__ void argmax_kernel(const float* y, int n, int* out) {
    __shared__ float mv[256];
    __shared__ int mi[256];
    float best = -1e30f;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = y[i];
        if (v > best) { best = v; idx = i; }
    }
    mv[threadIdx.x] = best;
    mi[threadIdx.x] = idx;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k && mv[threadIdx.x + k] > mv[threadIdx.x]) {
            mv[threadIdx.x] = mv[threadIdx.x + k];
            mi[threadIdx.x] = mi[threadIdx.x + k];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = mi[0];
}

__global__ void argmax_partial_k(const float* __restrict__ y, int n, float* __restrict__ bv, int* __restrict__ bi) {
    int m = (int)blockIdx.y;
    int b = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    const float* row = y + (size_t)m * (size_t)n;
    float best = -1e30f;
    int idx = 0;
    int n4 = n >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = b * 256 + t; i4 < n4; i4 += 64 * 256) {
        float4 f = row4[i4];
        int base = i4 << 2;
        if (f.x > best) { best = f.x; idx = base; }
        if (f.y > best) { best = f.y; idx = base + 1; }
        if (f.z > best) { best = f.z; idx = base + 2; }
        if (f.w > best) { best = f.w; idx = base + 3; }
    }
    if (b == 0 && t < (n & 3)) {
        int i = (n4 << 2) + t;
        float v = row[i];
        if (v > best) { best = v; idx = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best, off);
        int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    __shared__ float swv[8];
    __shared__ int swi[8];
    if ((t & 31) == 0) { swv[t >> 5] = best; swi[t >> 5] = idx; }
    __syncthreads();
    if (t < 32) {
        float v = (t < 8) ? swv[t] : -1e30f;
        int i = (t < 8) ? swi[t] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int oi = __shfl_down_sync(0xffffffffu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (t == 0) {
            bv[(size_t)m * 64 + b] = v;
            bi[(size_t)m * 64 + b] = i;
        }
    }
}

__global__ void argmax_finish_k(const float* __restrict__ bv, const int* __restrict__ bi, int* __restrict__ out) {
    int m = (int)blockIdx.x;
    int t = (int)threadIdx.x;
    float v = bv[(size_t)m * 64 + t];
    int i = bi[(size_t)m * 64 + t];
    float v2 = bv[(size_t)m * 64 + t + 32];
    int i2 = bi[(size_t)m * 64 + t + 32];
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, off);
        int oi = __shfl_down_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (t == 0) out[m] = i;
}

static void argmax_m(const float* y, int n, int* out, int M) {
    argmax_partial_k<<<dim3(64, M), 256, 0, cudaStreamPerThread>>>(y, n, g_arg_v, g_arg_i);
    argmax_finish_k<<<M, 32, 0, cudaStreamPerThread>>>(g_arg_v, g_arg_i, out);
}

static void begin_span(Persist* p, int stage) {
    if (!g_profile) return;
    p->cur = p->nspan;
    p->stage_of[p->cur] = stage;
    CHECK_CUDA(cudaEventRecord(p->t0[p->cur]));
}
static void end_span(Persist* p) {
    if (!g_profile) return;
    CHECK_CUDA(cudaEventRecord(p->t1[p->cur]));
    p->nspan++;
}

static void gdn_step(Persist* p, Layer& L, const float* x, float* attn_out) {
    gemv(L.qkv, x, p->qkvb);
    gemv(L.z, x, p->zb);
    gemv(L.a, x, p->ab);
    gemv(L.b, x, p->bb);
    gdn_conv1d_kernel<<<(kH4 + 255) / 256, 256>>>(p->qkvb, L.conv_w, L.conv_in, p->convb, L.conv_out, kH4);
    std::swap(L.conv_in, L.conv_out);
    gdn_recurrent_kernel<<<32, 128>>>(p->convb, p->ab, p->bb, L.A_log, L.dt_bias, L.tem_in, L.tem_out, p->core, 128, 128, 1.f / sqrtf(128.f));
    std::swap(L.tem_in, L.tem_out);
    gdn_rms_norm_gated_kernel<<<32, 128>>>(p->core, L.gdn_norm, p->zb, p->ncore, 32, 128, 1e-6f);
    gemv(L.out_proj, p->ncore, attn_out);
}

static void qsa_step(Persist* p, Layer& L, const float* x, float* attn_out, int position) {
    gemv(L.q, x, p->qflat);
    gemv(L.k, x, p->kraw);
    gemv(L.v, x, p->vraw);
    qsa_split_kernel<<<(16 * 256 + 255) / 256, 256>>>(p->qflat, p->qheads, p->gheads);
    const float* cos = p->rope + (size_t)position * 64;
    const float* sin = cos + 32;
    rms_rope_kernel<<<16, 256>>>(p->qheads, L.q_norm, cos, sin);
    rms_rope_kernel<<<2, 256>>>(p->kraw, L.k_norm, cos, sin);
    cache_write_bf16_kernel<<<(512 + 255) / 256, 256>>>(p->kraw, p->vraw, L.k_cache, L.v_cache, 512, L.cache_len);
    int seq = L.cache_len + 1;
    qsa_flash_kernel<<<16, 32>>>(p->qheads, L.k_cache, L.v_cache, p->ahead, seq);
    sigmoid_mul_vec_kernel<<<(4096 + 255) / 256, 256>>>(p->gheads, p->ahead, p->ahead, 4096);
    gemv(L.o, p->ahead, attn_out);
    L.cache_len = seq;
}

static void moe_step(Persist* p, Layer& L, const float* x, float* out) {
    gemv(L.router, x, p->logits);
    top8_kernel<<<1, 32>>>(p->logits, p->top_ids, p->top_w, L.router.N);
    dim3 g1((kI + 3) / 4, kTop);
    gemv_nvfp4_ids_kernel<<<g1, 128, kH * sizeof(float)>>>(
        L.ex_gate_p, L.ex_gate_s, L.ex_gate_ts, p->top_ids, x, p->e_gate, kI, kH, 0);
    gemv_nvfp4_ids_kernel<<<g1, 128, kH * sizeof(float)>>>(
        L.ex_up_p, L.ex_up_s, L.ex_up_ts, p->top_ids, x, p->e_up, kI, kH, 0);
    silu_mul_kernel<<<(kTop * kI + 255) / 256, 256>>>(p->e_gate, p->e_up, p->e_mid, kTop * kI);
    dim3 g2((kH + 3) / 4, kTop);
    gemv_nvfp4_ids_kernel<<<g2, 128, kI * sizeof(float)>>>(
        L.ex_down_p, L.ex_down_s, L.ex_down_ts, p->top_ids, p->e_mid, p->e_out, kH, kI, 1);
    wsum_kernel<<<(kH + 255) / 256, 256>>>(p->e_out, p->top_w, p->wsum, kH, kTop);
    if (L.se_gu.w) {
        gemv(L.se_gu, x, p->bsh_gu);
        silu_mul_kernel<<<(kI + 255) / 256, 256>>>(p->bsh_gu, p->bsh_gu + kI, p->sh_m, kI);
    } else {
        gemv(L.se_gate, x, p->sh_g);
        gemv(L.se_up, x, p->sh_u);
        silu_mul_kernel<<<(kI + 255) / 256, 256>>>(p->sh_g, p->sh_u, p->sh_m, kI);
    }
    gemv(L.se_down, p->sh_m, p->sh_d);
    gemv_fp32_kernel<<<1, 128, kH * sizeof(float)>>>(L.se_gatew, x, p->sig, 1, kH);
    sigmoid_mul_kernel<<<(kH + 255) / 256, 256>>>(p->sig, p->sh_d, p->sh_out, kH);
    final_combine_kernel<<<(kH + 255) / 256, 256>>>(p->wsum, p->sh_out, out, kH);
}

static void ple_forward_bf(Persist* p, const __nv_bfloat16* h_in, __nv_bfloat16* h_out, const float* ple, int M) {
    if (g_ple_serial && M > 1) {
        for (int m = 0; m < M; m++) {
            gemm_cs(p->ple_key, ple + (size_t)m * kH, p->ple_k + (size_t)m * kH4, 1);
            gemm_cs(p->ple_value, ple + (size_t)m * kH, p->ple_v + (size_t)m * kH, 1);
        }
    } else {
        gemm_cs(p->ple_key, ple, p->ple_k, M);
        gemm_cs(p->ple_value, ple, p->ple_v, M);
    }
    ple_gate_kernel_bf<<<dim3(4, M), 256>>>(p->ple_k, p->ple_v, h_in, p->ple_nk, p->ple_nq, p->ple_nc, p->ple_gated, p->ple_normed);
    ple_conv_seq_kernel<<<(kH4 + 255) / 256, 256>>>(
        p->ple_normed, p->ple_conv_w, p->ple_sa, p->ple_cb, p->save_snaps ? p->snap_ple : nullptr, M, p->save_snaps);
    p->ple_in = p->ple_sa;
    p->ple_out = p->ple_sb;
    ple_add_m_kernel_bf<<<(M * kH4 + 255) / 256, 256>>>(h_in, p->ple_gated, p->ple_cb, h_out, M * kH4);
}

static void ple_forward(Persist* p, const float* h_in, float* h_out, const float* ple, int M) {
    if (g_ple_serial && M > 1) {
        for (int m = 0; m < M; m++) {
            gemm_cs(p->ple_key, ple + (size_t)m * kH, p->ple_k + (size_t)m * kH4, 1);
            gemm_cs(p->ple_value, ple + (size_t)m * kH, p->ple_v + (size_t)m * kH, 1);
        }
    } else {
        gemm_cs(p->ple_key, ple, p->ple_k, M);
        gemm_cs(p->ple_value, ple, p->ple_v, M);
    }
    ple_gate_kernel<<<dim3(4, M), 256>>>(p->ple_k, p->ple_v, h_in, p->ple_nk, p->ple_nq, p->ple_nc, p->ple_gated, p->ple_normed);
    ple_conv_seq_kernel<<<(kH4 + 255) / 256, 256>>>(
        p->ple_normed, p->ple_conv_w, p->ple_sa, p->ple_cb, p->save_snaps ? p->snap_ple : nullptr, M, p->save_snaps);
    p->ple_in = p->ple_sa;
    p->ple_out = p->ple_sb;
    ple_add_m_kernel<<<(M * kH4 + 255) / 256, 256>>>(h_in, p->ple_gated, p->ple_cb, h_out, M * kH4);
}

static void ple_step(Persist* p, const float* h_in, float* h_out, const float* ple) {
    ple_forward(p, h_in, h_out, ple, 1);
}

extern "C" Persist* qwen4_persist_new() {
    auto* p = new Persist();
    for (int i = 0; i < 256; i++) {
        CHECK_CUDA(cudaEventCreate(&p->t0[i]));
        CHECK_CUDA(cudaEventCreate(&p->t1[i]));
    }
    return p;
}

extern "C" void qwen4_persist_set_kind(Persist* p, int layer, int is_qsa, int has_ple) {
    p->layers[layer].is_qsa = is_qsa;
    p->layers[layer].has_ple = has_ple;
}

extern "C" void qwen4_persist_upload_f32(Persist* p, int layer, int which, const float* h, int n) {
    Layer& L = p->layers[layer];
    float* d = (float*)cmalloc(p, (size_t)n * sizeof(float));
    CHECK_CUDA(cudaMemcpy(d, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    switch (which) {
        case 0: L.attn_norm = d; break;
        case 1: L.mlp_norm = d; break;
        case 2: L.se_gatew = d; break;
        case 3: L.A_log = d; break;
        case 4: L.dt_bias = d; break;
        case 5: L.conv_w = d; break;
        case 6: L.gdn_norm = d; break;
        case 7: L.q_norm = d; break;
        case 8: L.k_norm = d; break;
        case 9: L.idx_qln = d; break;
        case 10: L.idx_kln = d; break;
        default: break;
    }
}

extern "C" void qwen4_persist_upload_mat(Persist* p, int layer, int which, const void* bytes, const float* scales, int N, int K, int kind) {
    Mat* m = mat_slot(p->layers[layer], which);
    if (!m) { fprintf(stderr, "bad mat which %d\n", which); exit(3); }
    upload_mat(p, *m, bytes, scales, N, K, kind);
}

extern "C" void qwen4_persist_upload_expert(
    Persist* p, int layer, int expert,
    const unsigned char* gp, const unsigned char* gs, float gts,
    const unsigned char* up, const unsigned char* us, float uts,
    const unsigned char* dp, const unsigned char* ds, float dts)
{
    Layer& L = p->layers[layer];
    const size_t gate_p = (size_t)kI * (kH / 2);
    const size_t gate_s = (size_t)kI * (kH / 16);
    const size_t down_p = (size_t)kH * (kI / 2);
    const size_t down_s = (size_t)kH * (kI / 16);
    if (!L.ex_gate_p) {
        int n_exp = brane_layer_experts(layer);
        L.ex_gate_p = (unsigned char*)cmalloc(p, gate_p * n_exp);
        L.ex_gate_s = (unsigned char*)cmalloc(p, gate_s * n_exp);
        L.ex_up_p = (unsigned char*)cmalloc(p, gate_p * n_exp);
        L.ex_up_s = (unsigned char*)cmalloc(p, gate_s * n_exp);
        L.ex_down_p = (unsigned char*)cmalloc(p, down_p * n_exp);
        L.ex_down_s = (unsigned char*)cmalloc(p, down_s * n_exp);
        L.ex_gate_ts = (float*)cmalloc(p, n_exp * sizeof(float));
        L.ex_up_ts = (float*)cmalloc(p, n_exp * sizeof(float));
        L.ex_down_ts = (float*)cmalloc(p, n_exp * sizeof(float));
    }
    CHECK_CUDA(cudaMemcpy(L.ex_gate_p + (size_t)expert * gate_p, gp, gate_p, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_gate_s + (size_t)expert * gate_s, gs, gate_s, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_up_p + (size_t)expert * gate_p, up, gate_p, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_up_s + (size_t)expert * gate_s, us, gate_s, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_down_p + (size_t)expert * down_p, dp, down_p, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_down_s + (size_t)expert * down_s, ds, down_s, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_gate_ts + expert, &gts, sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_up_ts + expert, &uts, sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(L.ex_down_ts + expert, &dts, sizeof(float), cudaMemcpyHostToDevice));
}

extern "C" void qwen4_persist_upload_final_f32(Persist* p, const float* h, int n) {
    p->final_norm = (float*)cmalloc(p, (size_t)n * sizeof(float));
    CHECK_CUDA(cudaMemcpy(p->final_norm, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
}

extern "C" void qwen4_persist_upload_final_mat(Persist* p, int which, const void* bytes, const float* scales, int N, int K, int kind) {
    upload_mat(p, which == 0 ? p->final_down : p->final_up, bytes, scales, N, K, kind);
}

extern "C" void qwen4_persist_upload_lm(Persist* p, const void* bytes, const float* scales, int N, int K, int kind) {
    upload_mat(p, p->lm_head, bytes, scales, N, K, kind);
}

extern "C" void qwen4_persist_upload_ple_f32(Persist* p, int which, const float* h, int n) {
    float* d = (float*)cmalloc(p, (size_t)n * sizeof(float));
    CHECK_CUDA(cudaMemcpy(d, h, (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    if (which == 0) p->ple_nk = d;
    else if (which == 1) p->ple_nq = d;
    else if (which == 2) p->ple_nc = d;
    else p->ple_conv_w = d;
}

extern "C" void qwen4_persist_upload_ple_mat(Persist* p, int which, const void* bytes, const float* scales, int N, int K, int kind) {
    upload_mat(p, which == 0 ? p->ple_key : p->ple_value, bytes, scales, N, K, kind);
}

static void sync_gdn_tem_ptrs(Persist* p) {
    if (!p->gdn_tem_ptrs) return;
    void* tem_h[30];
    int g = 0;
    for (int i = 0; i < kLayers; i++) {
        if (!p->layers[i].is_qsa && g < 30) tem_h[g++] = p->layers[i].tem_a;
    }
    CHECK_CUDA(cudaMemcpyAsync(p->gdn_tem_ptrs, tem_h, (size_t)g * sizeof(void*), cudaMemcpyHostToDevice, cudaStreamPerThread));
}

extern "C" void qwen4_set_ssm_bf16(int on) { g_ssm_bf16 = on ? 1 : 0; }
extern "C" void qwen4_set_hc_fp8(int on) { g_hc_fp8 = on ? 1 : 0; }

extern "C" void qwen4_persist_finish(Persist* p) {
    p->ssm_bf16 = g_ssm_bf16;
    auto f = [&](size_t n) { return (float*)cmalloc(p, n * sizeof(float)); };
    p->buf0 = f(kH4);
    p->buf1 = f(kH4);
    p->bufH = f(kH4);
    p->xn = f(kH4);
    p->lowrank = f(kRank);
    p->gate8 = f(kH4);
    p->inj = f(kHC);
    p->inj2 = f(kHC);
    p->block = f(kH);
    p->attn = f(kH);
    p->moe = f(kH);
    p->sample = f(kH);
    p->logits = f(kExperts);
    p->top_w = f(kTop);
    p->top_ids = (int*)cmalloc(p, kTop * sizeof(int));
    p->e_gate = f(kTop * kI);
    p->e_up = f(kTop * kI);
    p->e_mid = f(kTop * kI);
    p->e_out = f(kTop * kH);
    p->wsum = f(kH);
    p->sh_g = f(kI);
    p->sh_u = f(kI);
    p->sh_m = f(kI);
    p->sh_d = f(kH);
    p->sh_out = f(kH);
    p->sig = f(1);
    p->qkvb = f(kH4);
    p->zb = f(4096);
    p->ab = f(32);
    p->bb = f(32);
    p->convb = f(kH4);
    p->core = f(32 * 128);
    p->ncore = f(32 * 128);
    p->qflat = f(kH4);
    p->kraw = f(512);
    p->vraw = f(512);
    p->qheads = f(4096);
    p->gheads = f(4096);
    p->ahead = f(4096);
    p->ple_k = f((size_t)kChunk * kH4);
    p->ple_v = f((size_t)kChunk * kH);
    p->ple_gated = f((size_t)kChunk * kH4);
    p->ple_normed = f((size_t)kChunk * kH4);
    p->ple_cb = f((size_t)kChunk * kH4);
    p->embed_d = f(kH);
    p->ple_d = f(kH);
    p->lm_y = f((size_t)p->lm_head.N);
    p->tok_d = (int*)cmalloc(p, sizeof(int));
    p->bh = f((size_t)kChunk * kH4);
    p->bh2 = f((size_t)kChunk * kH4);
    p->bH = f((size_t)kChunk * kH4);
    p->bh_bf = (__nv_bfloat16*)cmalloc(p, (size_t)kChunk * kH4 * sizeof(__nv_bfloat16));
    p->bh2_bf = (__nv_bfloat16*)cmalloc(p, (size_t)kChunk * kH4 * sizeof(__nv_bfloat16));
    p->bH_bf = (__nv_bfloat16*)cmalloc(p, (size_t)kChunk * kH4 * sizeof(__nv_bfloat16));
    p->bblock = f((size_t)kChunk * kH);
    p->battn = f((size_t)kChunk * kH);
    p->bmoe = f((size_t)kChunk * kH);
    p->bsample = f((size_t)kChunk * kH);
    p->bxn = f((size_t)kChunk * kH4);
    p->blow = f((size_t)kChunk * 272);
    p->bgate = f((size_t)kChunk * kH4);
    p->binj = f((size_t)kChunk * kHC);
    p->binj2 = f((size_t)kChunk * kHC);
    p->bqkv = f((size_t)kChunk * kH4);
    p->bz = f((size_t)kChunk * 4096);
    p->ba = f((size_t)kChunk * 32);
    p->bpb = f((size_t)kChunk * 32);
    p->bncore = f((size_t)kChunk * 4096);
    p->bq = f((size_t)kChunk * kH4);
    p->bk = f((size_t)kChunk * 512);
    p->bv = f((size_t)kChunk * 512);
    p->bahead = f((size_t)kChunk * 4096);
    p->qsa_part_acc = f((size_t)kMaxBatchM * 16 * 4 * 256);
    p->qsa_part_ml = f((size_t)kMaxBatchM * 16 * 4 * 2);
    p->blogits = f((size_t)kChunk * kExperts);
    p->bshg = f((size_t)kChunk * kI);
    p->bshu = f((size_t)kChunk * kI);
    p->bshm = f((size_t)kChunk * kI);
    p->bshd = f((size_t)kChunk * kH);
    p->bgdn_qkvz = f((size_t)kChunk * 12288);
    p->bgdn_ab = f((size_t)kChunk * 64);
    p->bqsa_qkv = f((size_t)kChunk * 9216);
    p->bsh_gu = f((size_t)kChunk * 1024);
    p->bembed = f((size_t)kChunk * kH);
    p->bple = f((size_t)kChunk * kH);
    p->blm = f((size_t)kMaxBatchM * (size_t)p->lm_head.N);
    p->btok = (int*)cmalloc(p, (size_t)kChunk * sizeof(int));
    p->echo_targets = (int*)cmalloc(p, (size_t)kChunk * sizeof(int));
    p->echo_logprobs = f((size_t)kChunk);
    p->gdn_scratch = f((size_t)qwen4_gdn_core_scratch_floats());
    p->gdn_scratch_wide = f((size_t)qwen4_gdn_scratch_wide());
    p->moe_inter = f((size_t)kChunk * 8 * kI);
    p->moe_wt = f((size_t)kChunk * 8);
    p->moe_ids = (int*)cmalloc(p, (size_t)kChunk * 8 * sizeof(int));
    p->bsig = f((size_t)kChunk);
    p->bidx = f((size_t)kChunk * 640);
    p->bqrope = f((size_t)kChunk * 4096);
    p->bqgate = f((size_t)kChunk * 4096);
    p->idx_scores = f((size_t)1024 * 65536);
    p->idx_q = f((size_t)kChunk * 512);
    p->idx_blocks = (int*)cmalloc(p, (size_t)kChunk * 512 * sizeof(int));
    p->idx_exp = (int*)cmalloc(p, (size_t)kChunk * 2052 * sizeof(int));
    const size_t ts_bytes = (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
    p->snap_conv = f((size_t)16 * 30 * kH4 * 3);
    p->snap_tem = (float*)cmalloc(p, (size_t)30 * ts_bytes);
    p->snap_ple = f((size_t)16 * kH4 * 9);
    p->snap_idx = f((size_t)16 * 10 * 4 * 128);
    p->gdn_replay_k = f((size_t)30 * 16 * 16 * 128);
    p->gdn_replay_v = f((size_t)30 * 16 * 32 * 128);
    p->gdn_replay_a = f((size_t)30 * 16 * 32);
    p->gdn_replay_b = f((size_t)30 * 16 * 32);
    p->gdn_tem_ptrs = (void**)cmalloc(p, 30 * sizeof(void*));
    p->gdn_alog_ptrs = (const float**)cmalloc(p, 30 * sizeof(const float*));
    p->gdn_dt_ptrs = (const float**)cmalloc(p, 30 * sizeof(const float*));
    p->save_snaps = 0;
    p->multi_keep = f(kH4);
    p->multi_batch = f((size_t)kChunk * kH4);
    p->tap = f((size_t)5 * kMaxSeq * 2048);
    p->tap_mode = -1;
    p->dbg_block = f(kH);
    p->dbg_attn = f(kH);
    p->dbg_h = f(kH4);
    p->dbg_moe = f(kH);
    p->ple_sa = f(kH4 * 9);
    p->ple_sb = f(kH4 * 9);
    p->ple_in = p->ple_sa;
    p->ple_out = p->ple_sb;
    std::vector<float> rope((size_t)kMaxSeq * 64);
    const float theta = 10000000.f;
    for (int pos = 0; pos < kMaxSeq; pos++) {
        for (int i = 0; i < 32; i++) {
            double freq = 1.0 / pow((double)theta, (double)i / 32.0);
            double ang = (double)pos * freq;
            rope[(size_t)pos * 64 + i] = cosf(ang);
            rope[(size_t)pos * 64 + 32 + i] = sinf(ang);
        }
    }
    p->rope = f((size_t)kMaxSeq * 64);
    CHECK_CUDA(cudaMemcpy(p->rope, rope.data(), rope.size() * sizeof(float), cudaMemcpyHostToDevice));
    void* tem_h[30];
    const float* alog_h[30];
    const float* dt_h[30];
    int g_idx = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            L.conv_a = f(kH4 * 3);
            L.conv_b = f(kH4 * 3);
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            L.tem_a = (float*)cmalloc(p, ts_bytes);
            L.tem_b = L.tem_a;
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_a;
            tem_h[g_idx] = L.tem_a;
            alog_h[g_idx] = L.A_log;
            dt_h[g_idx] = L.dt_bias;
            g_idx++;
        } else {
            L.k_cache = (__nv_bfloat16*)cmalloc(p, (size_t)kMaxSeq * 512 * sizeof(__nv_bfloat16));
            L.v_cache = (__nv_bfloat16*)cmalloc(p, (size_t)kMaxSeq * 512 * sizeof(__nv_bfloat16));
            L.cache_len = 0;
            L.idx_raw = f((size_t)kIdxRawRing * 128);
            L.idx_comp = f((size_t)(kMaxSeq / 4) * 128);
            L.idx_ncomp = 0;
        }
        auto cat_hc = [&](const Mat& down, const Mat& inj) -> unsigned short* {
            if (down.kind != 0 || inj.kind != 0 || down.N != 256 || inj.N != 4 || down.K != 8192 || inj.K != 8192) {
                fprintf(stderr, "hc cat kind %d/%d shape %d,%d %d,%d\n", down.kind, inj.kind, down.N, down.K, inj.N, inj.K);
                exit(3);
            }
            size_t row = 8192 * sizeof(unsigned short);
            auto* d = (unsigned short*)cmalloc(p, 260 * row);
            CHECK_CUDA(cudaMemcpy(d, down.w, 256 * row, cudaMemcpyDeviceToDevice));
            CHECK_CUDA(cudaMemcpy(d + 256ull * 8192, inj.w, 4 * row, cudaMemcpyDeviceToDevice));
            return d;
        };
        L.hc_attn = cat_hc(L.attn_down, L.attn_inj);
        L.hc_mlp = cat_hc(L.mlp_down, L.mlp_inj);
        if (g_hc_fp8 && L.attn_up.kind == 0 && L.mlp_up.kind == 0) {
            const float ones12[12] = {1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f};
            L.hc_attn_fp8 = (unsigned char*)cmalloc(p, (size_t)272 * 8192);
            L.hc_attn_s = (float*)cmalloc(p, 272 * sizeof(float));
            CHECK_CUDA(cudaMemcpy(L.hc_attn_s + 260, ones12, 12 * sizeof(float), cudaMemcpyHostToDevice));
            bf16_rows_to_fp8_e4m3<<<260, 256>>>(L.hc_attn, L.hc_attn_fp8, L.hc_attn_s, 8192);

            L.hc_mlp_fp8 = (unsigned char*)cmalloc(p, (size_t)272 * 8192);
            L.hc_mlp_s = (float*)cmalloc(p, 272 * sizeof(float));
            CHECK_CUDA(cudaMemcpy(L.hc_mlp_s + 260, ones12, 12 * sizeof(float), cudaMemcpyHostToDevice));
            bf16_rows_to_fp8_e4m3<<<260, 256>>>(L.hc_mlp, L.hc_mlp_fp8, L.hc_mlp_s, 8192);

            L.attn_up_fp8 = (unsigned char*)cmalloc(p, (size_t)8192 * 256);
            L.attn_up_s = (float*)cmalloc(p, 8192 * sizeof(float));
            bf16_rows_to_fp8_e4m3<<<8192, 256>>>((const unsigned short*)L.attn_up.w, L.attn_up_fp8, L.attn_up_s, 256);

            L.mlp_up_fp8 = (unsigned char*)cmalloc(p, (size_t)8192 * 256);
            L.mlp_up_s = (float*)cmalloc(p, 8192 * sizeof(float));
            bf16_rows_to_fp8_e4m3<<<8192, 256>>>((const unsigned short*)L.mlp_up.w, L.mlp_up_fp8, L.mlp_up_s, 256);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());

            size_t freed = 0;
            auto free_buf = [&](auto*& ptr, size_t nbytes) {
                if (ptr) { cudaFree(ptr); ptr = nullptr; freed += nbytes; }
            };
            free_buf(L.hc_attn, (size_t)260 * 8192 * sizeof(unsigned short));
            free_buf(L.hc_mlp, (size_t)260 * 8192 * sizeof(unsigned short));
            free_buf(L.attn_down.w, (size_t)256 * 8192 * sizeof(unsigned short));
            free_buf(L.attn_inj.w, (size_t)4 * 8192 * sizeof(unsigned short));
            free_buf(L.mlp_down.w, (size_t)256 * 8192 * sizeof(unsigned short));
            free_buf(L.mlp_inj.w, (size_t)4 * 8192 * sizeof(unsigned short));
            free_buf(L.attn_up.w, (size_t)8192 * 256 * sizeof(unsigned short));
            free_buf(L.mlp_up.w, (size_t)8192 * 256 * sizeof(unsigned short));
            if (p->bytes >= freed) p->bytes -= freed;
        }
        auto fuse_mats = [&](Mat& out, Mat** ms, int nmat) {
            if (nmat <= 0 || !ms[0]->w) return;
            int K = ms[0]->K, kind = ms[0]->kind;
            int totN = 0;
            for (int k = 0; k < nmat; k++) {
                if (!ms[k]->w || ms[k]->K != K || ms[k]->kind != kind) return;
                totN += ms[k]->N;
            }
            size_t eb = (kind == 0) ? sizeof(unsigned short) : 1;
            out.N = totN; out.K = K; out.kind = kind;
            out.w = (unsigned char*)cmalloc(p, (size_t)totN * (size_t)K * eb);
            if (kind == 1) out.scales = (float*)cmalloc(p, (size_t)totN * sizeof(float));
            size_t offN = 0;
            size_t freed = 0;
            for (int k = 0; k < nmat; k++) {
                Mat* m = ms[k];
                size_t nb = (size_t)m->N * (size_t)K * eb;
                CHECK_CUDA(cudaMemcpy(out.w + offN * (size_t)K * eb, m->w, nb, cudaMemcpyDeviceToDevice));
                if (kind == 1) {
                    CHECK_CUDA(cudaMemcpy(out.scales + offN, m->scales, (size_t)m->N * sizeof(float), cudaMemcpyDeviceToDevice));
                }
                offN += (size_t)m->N;
                cudaFree(m->w); m->w = nullptr; freed += nb;
                if (m->scales) { cudaFree(m->scales); m->scales = nullptr; freed += (size_t)m->N * sizeof(float); }
            }
            if (p->bytes >= freed) p->bytes -= freed;
        };
        if (!L.is_qsa) {
            Mat* qkvz_m[2] = {&L.qkv, &L.z};
            fuse_mats(L.gdn_qkvz, qkvz_m, 2);
            Mat* ab_m[2] = {&L.a, &L.b};
            fuse_mats(L.gdn_ab, ab_m, 2);
        } else {
            Mat* qkv_m[3] = {&L.q, &L.k, &L.v};
            fuse_mats(L.qsa_qkv, qkv_m, 3);
        }
        Mat* segu_m[2] = {&L.se_gate, &L.se_up};
        fuse_mats(L.se_gu, segu_m, 2);
    }
    if (const char* dm_env = std::getenv("QWEN4_DENSE_A4_MAX_M")) {
        int dm = std::atoi(dm_env);
        if (dm >= 1 && dm <= 64) g_dense_a4_max_m = dm;
    }
    if (const char* da4_env = std::getenv("QWEN4_DENSE_A4")) {
        int da4 = std::atoi(da4_env);
        if (da4 >= 1) {
            size_t a4_tot = 0;
            int a4_cnt = 0;
            for (int i = 0; i < kLayers; i++) {
                Layer& L = p->layers[i];
                if (!L.is_qsa) {
                    if (da4 == 1 || da4 == 2) {
                        size_t b1 = pack_mat_a4_from_fp8(L.gdn_qkvz);
                        if (b1) { a4_tot += b1; a4_cnt++; }
                    }
                    if (da4 == 1 || da4 == 2 || da4 == 4) {
                        size_t b2 = pack_mat_a4_from_fp8(L.out_proj);
                        if (b2) { a4_tot += b2; a4_cnt++; }
                    }
                } else {
                    size_t b1 = pack_mat_a4_from_fp8(L.qsa_qkv);
                    size_t b2 = pack_mat_a4_from_fp8(L.o);
                    if (b1) { a4_tot += b1; a4_cnt++; }
                    if (b2) { a4_tot += b2; a4_cnt++; }
                }
                if (da4 >= 2) {
                    size_t b3 = pack_mat_a4_from_fp8(L.se_gu);
                    size_t b4 = pack_mat_a4_from_fp8(L.se_down);
                    if (b3) { a4_tot += b3; a4_cnt++; }
                    if (b4) { a4_tot += b4; a4_cnt++; }
                }
            }
            p->bytes += a4_tot;
            fprintf(stderr, "DENSE_A4_READY mode %d mats %d bytes %.2f MiB\n", da4, a4_cnt, (double)a4_tot / (1024.0 * 1024.0));
        }
    }
    if (const char* dnm_env = std::getenv("QWEN4_DENSE_NVFP4_MAX_M")) {
        int dm = std::atoi(dnm_env);
        if (dm >= 1 && dm <= 64) g_dense_nv4_max_m = dm;
    }
    if (const char* dnv_env = std::getenv("QWEN4_DENSE_NVFP4")) {
        int dnv = std::atoi(dnv_env);
        if (dnv >= 1) {
            size_t nv_tot = 0;
            int nv_cnt = 0;
            auto pack_nv = [&](Mat& m) {
                if (m.kind != 1 || !m.w || !m.scales || m.nv4_w) return;
                size_t b = qwen4_pack_dense_nvfp4(m.w, m.scales, m.N, m.K, &m.nv4_w, &m.nv4_rs);
                if (b) { nv_tot += b; nv_cnt++; }
            };
            for (int i = 0; i < kLayers; i++) {
                Layer& L = p->layers[i];
                if (!L.is_qsa) {
                    if (dnv == 1 || dnv == 2) pack_nv(L.gdn_qkvz);
                    if (dnv == 2) pack_nv(L.out_proj);
                } else {
                    if (dnv == 2) { pack_nv(L.qsa_qkv); pack_nv(L.o); }
                }
                if (dnv == 2) { pack_nv(L.se_gu); pack_nv(L.se_down); }
            }
            p->bytes += nv_tot;
            fprintf(stderr, "DENSE_NVFP4_READY mode %d mats %d bytes %.2f MiB\n", dnv, nv_cnt, (double)nv_tot / (1024.0 * 1024.0));
        }
    }
    if (const char* hnv_env = std::getenv("QWEN4_HC_NVFP4")) {
        if (std::atoi(hnv_env) >= 1) {
            size_t h_tot = 0;
            int h_cnt = 0;
            for (int i = 0; i < kLayers; i++) {
                Layer& L = p->layers[i];
                if (L.hc_attn_fp8 && L.attn_up_fp8) {
                    size_t b = qwen4_register_hc_nvfp4(L.hc_attn_fp8, L.hc_attn_s, L.attn_up_fp8, L.attn_up_s);
                    if (b) { h_tot += b; h_cnt++; }
                }
                if (L.hc_mlp_fp8 && L.mlp_up_fp8) {
                    size_t b = qwen4_register_hc_nvfp4(L.hc_mlp_fp8, L.hc_mlp_s, L.mlp_up_fp8, L.mlp_up_s);
                    if (b) { h_tot += b; h_cnt++; }
                }
            }
            p->bytes += h_tot;
            fprintf(stderr, "HC_NVFP4_READY blocks %d bytes %.2f MiB\n", h_cnt, (double)h_tot / (1024.0 * 1024.0));
        }
    }
    if (const char* lnv_env = std::getenv("QWEN4_LM_NVFP4")) {
        if (std::atoi(lnv_env) >= 1 && p->lm_head.kind == 1 && p->lm_head.w && p->lm_head.scales) {
            size_t lb = qwen4_pack_lm_nvfp4(p->lm_head.w, p->lm_head.scales, p->lm_head.N, p->lm_head.K);
            if (lb) {
                p->bytes += lb;
                fprintf(stderr, "LM_NVFP4_READY rows %d bytes %.2f MiB\n", p->lm_head.N, (double)lb / (1024.0 * 1024.0));
            }
        }
    }
    CHECK_CUDA(cudaMemcpy(p->gdn_tem_ptrs, tem_h, (size_t)g_idx * sizeof(void*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(p->gdn_alog_ptrs, alog_h, (size_t)g_idx * sizeof(const float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(p->gdn_dt_ptrs, dt_h, (size_t)g_idx * sizeof(const float*), cudaMemcpyHostToDevice));
    p->dpos_slots = (int*)cmalloc(p, kMaxBatch * sizeof(int));
    p->max_batch = 1;
    p->active_slot = 0;
    {
        SlotState& s0 = p->slots[0];
        s0.ple_sa = p->ple_sa;
        s0.ple_sb = p->ple_sb;
        s0.ple_in = p->ple_in;
        s0.ple_out = p->ple_out;
        int g = 0, q = 0;
        for (int i = 0; i < kLayers; i++) {
            Layer& L = p->layers[i];
            if (!L.is_qsa) {
                s0.conv_a[g] = L.conv_a;
                s0.conv_b[g] = L.conv_b;
                s0.tem_a[g] = L.tem_a;
                s0.tem_b[g] = L.tem_b;
                g++;
            } else {
                s0.k_cache[q] = L.k_cache;
                s0.v_cache[q] = L.v_cache;
                s0.idx_raw[q] = L.idx_raw;
                s0.idx_comp[q] = L.idx_comp;
                s0.cache_len[q] = 0;
                s0.idx_ncomp[q] = 0;
                q++;
            }
        }
        s0.snap_conv = p->snap_conv;
        s0.snap_ple = p->snap_ple;
        s0.snap_idx = p->snap_idx;
        s0.replay_k = p->gdn_replay_k;
        s0.replay_v = p->gdn_replay_v;
        s0.replay_a = p->gdn_replay_a;
        s0.replay_b = p->gdn_replay_b;
        s0.spec_tap = f((size_t)5 * 16 * kH);
        s0.max_seq = kMaxSeq;
        s0.allocated = 1;
    }
    p->gdn_scratch_multi = f((size_t)kMaxBatch * qwen4_gdn_core_scratch_floats());
    p->d_slot_ids = (int*)cmalloc(p, kMaxBatch * sizeof(int));
    p->d_acc_slots = (int*)cmalloc(p, kMaxBatch * sizeof(int));
    p->d_cache_len_slots = (int*)cmalloc(p, kMaxBatch * sizeof(int));
    p->d_ext_slots = (int*)cmalloc(p, kMaxBatchM * sizeof(int));
    p->d_ext_t = (int*)cmalloc(p, kMaxBatchM * sizeof(int));
    p->d_top_ids = (int*)cmalloc(p, kMaxBatchM * 128 * sizeof(int));
    p->d_top_vals = (float*)cmalloc(p, kMaxBatchM * 128 * sizeof(float));
    p->d_fp32_tk_ids = (int*)cmalloc(p, kMaxBatchM * 8 * 128 * sizeof(int));
    p->d_fp32_tk_vals = (float*)cmalloc(p, kMaxBatchM * 8 * 128 * sizeof(float));
    p->d_slot_table = (Qwen4SlotDevPtrs*)cmalloc(p, kMaxBatch * sizeof(Qwen4SlotDevPtrs));
    {
        Qwen4SlotDevPtrs tbl[kMaxBatch]{};
        for (int s = 0; s < kMaxBatch; s++) {
            SlotState& S = p->slots[s];
            tbl[s].ple_sa = S.ple_sa;
            for (int g = 0; g < 30; g++) {
                tbl[s].conv_a[g] = S.conv_a[g];
                tbl[s].tem_a[g] = (void*)S.tem_a[g];
            }
            for (int q = 0; q < 10; q++) {
                tbl[s].k_cache[q] = (unsigned short*)S.k_cache[q];
                tbl[s].v_cache[q] = (unsigned short*)S.v_cache[q];
                tbl[s].idx_raw[q] = S.idx_raw[q];
                tbl[s].idx_comp[q] = S.idx_comp[q];
            }
            tbl[s].snap_conv = S.snap_conv;
            tbl[s].snap_ple = S.snap_ple;
            tbl[s].snap_idx = S.snap_idx;
            tbl[s].replay_k = S.replay_k;
            tbl[s].replay_v = S.replay_v;
            tbl[s].replay_a = S.replay_a;
            tbl[s].replay_b = S.replay_b;
            tbl[s].spec_tap = S.spec_tap;
            tbl[s].max_seq = S.max_seq;
        }
        CHECK_CUDA(cudaMemcpy(p->d_slot_table, tbl, kMaxBatch * sizeof(Qwen4SlotDevPtrs), cudaMemcpyHostToDevice));
    }
    if (!g_dpos) {
        CHECK_CUDA(cudaMalloc(&g_dpos, sizeof(int)));
        CHECK_CUDA(cudaMalloc(&g_arg_v, (size_t)64 * 64 * 256 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&g_arg_i, (size_t)64 * 64 * 256 * sizeof(int)));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    p->ready = 1;
    fprintf(stderr, "persist ready bytes %.2f GiB\n", (double)p->bytes / (1024.0 * 1024.0 * 1024.0));
}

extern "C" void qwen4_persist_init_slots(Persist* p, int max_batch, int slot_max_seq) {
    if (!p) return;
    if (max_batch < 1) max_batch = 1;
    if (max_batch > kMaxBatch) max_batch = kMaxBatch;
    if (slot_max_seq < 1024) slot_max_seq = 1024;
    if (slot_max_seq > kMaxSeq) slot_max_seq = kMaxSeq;
    slot_max_seq = (slot_max_seq + 3) & ~3;
    p->max_batch = max_batch;
    const size_t ts_bytes = (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
    for (int s = 1; s < max_batch; s++) {
        SlotState& S = p->slots[s];
        if (S.allocated) continue;
        S.ple_sa = (float*)cmalloc(p, (size_t)kH4 * 9 * sizeof(float));
        S.ple_sb = (float*)cmalloc(p, (size_t)kH4 * 9 * sizeof(float));
        S.ple_in = S.ple_sa;
        S.ple_out = S.ple_sb;
        for (int g = 0; g < 30; g++) {
            S.conv_a[g] = (float*)cmalloc(p, (size_t)kH4 * 3 * sizeof(float));
            S.conv_b[g] = S.conv_a[g];
            S.tem_a[g] = (float*)cmalloc(p, ts_bytes);
            S.tem_b[g] = S.tem_a[g];
        }
        for (int q = 0; q < 10; q++) {
            S.k_cache[q] = (__nv_bfloat16*)cmalloc(p, (size_t)slot_max_seq * 512 * sizeof(__nv_bfloat16));
            S.v_cache[q] = (__nv_bfloat16*)cmalloc(p, (size_t)slot_max_seq * 512 * sizeof(__nv_bfloat16));
            S.idx_raw[q] = (float*)cmalloc(p, (size_t)kIdxRawRing * 128 * sizeof(float));
            S.idx_comp[q] = (float*)cmalloc(p, (size_t)(slot_max_seq / 4) * 128 * sizeof(float));
            S.cache_len[q] = 0;
            S.idx_ncomp[q] = 0;
        }
        S.snap_conv = (float*)cmalloc(p, (size_t)16 * 30 * kH4 * 3 * sizeof(float));
        S.snap_ple = (float*)cmalloc(p, (size_t)16 * kH4 * 9 * sizeof(float));
        S.snap_idx = (float*)cmalloc(p, (size_t)16 * 10 * 4 * 128 * sizeof(float));
        S.replay_k = (float*)cmalloc(p, (size_t)30 * 16 * 16 * 128 * sizeof(float));
        S.replay_v = (float*)cmalloc(p, (size_t)30 * 16 * 32 * 128 * sizeof(float));
        S.replay_a = (float*)cmalloc(p, (size_t)30 * 16 * 32 * sizeof(float));
        S.replay_b = (float*)cmalloc(p, (size_t)30 * 16 * 32 * sizeof(float));
        S.spec_tap = (float*)cmalloc(p, (size_t)5 * 16 * kH * sizeof(float));
        S.max_seq = slot_max_seq;
        S.allocated = 1;
    }
    {
        Qwen4SlotDevPtrs tbl[kMaxBatch]{};
        for (int s = 0; s < kMaxBatch; s++) {
            SlotState& S = p->slots[s];
            tbl[s].ple_sa = S.ple_sa;
            for (int g = 0; g < 30; g++) {
                tbl[s].conv_a[g] = S.conv_a[g];
                tbl[s].tem_a[g] = (void*)S.tem_a[g];
            }
            for (int q = 0; q < 10; q++) {
                tbl[s].k_cache[q] = (unsigned short*)S.k_cache[q];
                tbl[s].v_cache[q] = (unsigned short*)S.v_cache[q];
                tbl[s].idx_raw[q] = S.idx_raw[q];
                tbl[s].idx_comp[q] = S.idx_comp[q];
            }
            tbl[s].snap_conv = S.snap_conv;
            tbl[s].snap_ple = S.snap_ple;
            tbl[s].snap_idx = S.snap_idx;
            tbl[s].replay_k = S.replay_k;
            tbl[s].replay_v = S.replay_v;
            tbl[s].replay_a = S.replay_a;
            tbl[s].replay_b = S.replay_b;
            tbl[s].spec_tap = S.spec_tap;
            tbl[s].max_seq = S.max_seq;
        }
        CHECK_CUDA(cudaMemcpy(p->d_slot_table, tbl, kMaxBatch * sizeof(Qwen4SlotDevPtrs), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    fprintf(stderr, "SLOTS_INIT max_batch %d slot_max_seq %d persist_gib %.2f\n",
            max_batch, slot_max_seq, (double)p->bytes / (1024.0 * 1024.0 * 1024.0));
}

extern "C" int qwen4_install_gpu_tables(
    Persist* p,
    const void* embed_ptr,
    const void* const* shard_ptrs,
    int n_shards,
    int shard_size,
    const int64_t* mult3,
    const int64_t* sizes16,
    const int64_t* offs16,
    float weight_scale,
    int eos_id)
{
    if (!p || !embed_ptr || !shard_ptrs || n_shards <= 0 || shard_size <= 0 || !mult3 || !sizes16 || !offs16) {
        return 1;
    }
    int pageable = 0;
    cudaError_t ce = cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, 0);
    if (ce != cudaSuccess || !pageable) {
        fprintf(stderr, "GPU_TABLES_SKIP pageable=%d err=%s\n", pageable, cudaGetErrorString(ce));
        return 2;
    }
    const size_t emb_bytes = (size_t)248320 * (size_t)kH * sizeof(uint16_t);
    if (!p->gpu_embed_dev) {
        p->gpu_embed_dev = (uint16_t*)cmalloc(p, emb_bytes);
    }
    CHECK_CUDA(cudaMemcpy(p->gpu_embed_dev, embed_ptr, emb_bytes, cudaMemcpyHostToDevice));
    p->gpu_embed = p->gpu_embed_dev;
    p->ple_weight_scale = weight_scale;
    p->ple_shard_size = shard_size;
    p->ple_eos = eos_id;
    if (!p->d_ple_shards) {
        p->d_ple_shards = (const unsigned char**)cmalloc(p, (size_t)n_shards * sizeof(const unsigned char*));
        p->d_ple_mult = (int64_t*)cmalloc(p, 3 * sizeof(int64_t));
        p->d_ple_sizes = (int64_t*)cmalloc(p, 16 * sizeof(int64_t));
        p->d_ple_offs = (int64_t*)cmalloc(p, 16 * sizeof(int64_t));
    }
    int max_b = p->max_batch > kMaxBatch ? p->max_batch : kMaxBatch;
    if (!p->d_anchor_ids) {
        p->d_anchor_ids = (int*)cmalloc(p, (size_t)max_b * sizeof(int));
        p->d_prev2_ids = (int*)cmalloc(p, (size_t)max_b * 2 * sizeof(int));
        p->d_k1_toks = (int*)cmalloc(p, (size_t)max_b * sizeof(int));
    }
    if (!p->d_prefill_toks) {
        p->d_prefill_toks = (int*)cmalloc(p, (size_t)kChunk * sizeof(int));
    }
    ensure_pinned_staging(p);
    const char* ple_gpu_env = std::getenv("QWEN4_PLE_GPU");
    int want_ple_gpu = (ple_gpu_env && ple_gpu_env[0] == '1') ? 1 : 0;
    if (want_ple_gpu) {
        size_t shard_bytes = (size_t)shard_size * 128ull;
        size_t total_ple = (size_t)n_shards * shard_bytes;
        if (!p->d_ple_pool) {
            cudaError_t pe = cudaMalloc(&p->d_ple_pool, total_ple);
            if (pe != cudaSuccess) {
                fprintf(stderr, "GPU_PLE_POOL_FALLBACK err=%s bytes=%.2fGiB\n",
                        cudaGetErrorString(pe), (double)total_ple / (1024.0 * 1024.0 * 1024.0));
                cudaGetLastError();
                p->d_ple_pool = nullptr;
            }
        }
        if (p->d_ple_pool) {
            std::vector<const unsigned char*> dev_ptrs((size_t)n_shards);
            for (int i = 0; i < n_shards; i++) {
                unsigned char* dst = p->d_ple_pool + (size_t)i * shard_bytes;
                CHECK_CUDA(cudaMemcpy(dst, shard_ptrs[i], shard_bytes, cudaMemcpyHostToDevice));
                dev_ptrs[i] = dst;
            }
            CHECK_CUDA(cudaMemcpy(p->d_ple_shards, dev_ptrs.data(), (size_t)n_shards * sizeof(const unsigned char*), cudaMemcpyHostToDevice));
            fprintf(stderr, "GPU_PLE_POOL_OK shards=%d bytes=%.2fGiB\n", n_shards, (double)total_ple / (1024.0 * 1024.0 * 1024.0));
        } else {
            CHECK_CUDA(cudaMemcpy(p->d_ple_shards, shard_ptrs, (size_t)n_shards * sizeof(const unsigned char*), cudaMemcpyHostToDevice));
        }
    } else {
        CHECK_CUDA(cudaMemcpy(p->d_ple_shards, shard_ptrs, (size_t)n_shards * sizeof(const unsigned char*), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaMemcpy(p->d_ple_mult, mult3, 3 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(p->d_ple_sizes, sizes16, 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(p->d_ple_offs, offs16, 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    p->gpu_tables_ready = 1;
    fprintf(stderr, "GPU_TABLES_READY shards %d\n", n_shards);
    return 0;
}

extern "C" void qwen4_persist_init_loop(Persist* p, int depth, float cd_omega, int cd_ref, int loop_zero) {
    if (!p) return;
    if (depth < 1) depth = 1;
    if (depth > 4) depth = 4;
    p->loop_depth = depth;
    p->loop_cd_omega = cd_omega;
    p->loop_cd_ref = cd_ref ? 1 : 0;
    p->loop_zero = loop_zero ? 1 : 0;
    if (depth <= 1) return;
    // Locate core layers (L24..35) by trait.
    int gi = 0, qi = 0;
    for (int li = 24; li < 36; li++) {
        Layer& L = p->layers[li];
        if (!L.is_qsa) { gi++; if (gi <= 9) p->loop_core_gdn[gi - 1] = li; }
        else            { qi++; if (qi <= 3) p->loop_core_qsa[qi - 1] = li; }
    }
    p->loop_n_gdn = gi;
    p->loop_n_qsa = qi;
    if (gi < 1 || gi > 9 || qi < 1 || qi > 3) {
        fprintf(stderr, "loop layer scan bad: gdn=%d qsa=%d\n", gi, qi);
        exit(3);
    }
    const size_t anchor_n = (size_t)kChunk * kH4;
    p->loop_anchor = (float*)cmalloc(p, anchor_n * sizeof(float));
    p->loop_anchor_bmoe = (float*)cmalloc(p, (size_t)kChunk * kH * sizeof(float));
    p->loop_anchor_binj2 = (float*)cmalloc(p, (size_t)kChunk * kHC * sizeof(float));
    p->loop_s = (float*)cmalloc(p, anchor_n * sizeof(float));
    p->loop_ref = (float*)cmalloc(p, anchor_n * sizeof(float));
    const size_t tem_bytes = (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
    for (int pass = 1; pass < depth; pass++) {
        LoopPassState& S = p->loop_passes[pass - 1];
        for (int g = 0; g < p->loop_n_gdn; g++) {
            S.conv_a[g] = (float*)cmalloc(p, (size_t)kH4 * 3 * sizeof(float));
            S.tem_a[g] = (float*)cmalloc(p, tem_bytes);
        }
        for (int q = 0; q < p->loop_n_qsa; q++) {
            S.k_cache[q] = (__nv_bfloat16*)cmalloc(p, (size_t)kMaxSeq * 512 * sizeof(__nv_bfloat16));
            S.v_cache[q] = (__nv_bfloat16*)cmalloc(p, (size_t)kMaxSeq * 512 * sizeof(__nv_bfloat16));
            S.idx_raw[q] = (float*)cmalloc(p, (size_t)kIdxRawRing * 128 * sizeof(float));
            S.idx_comp[q] = (float*)cmalloc(p, (size_t)(kMaxSeq / 4) * 128 * sizeof(float));
            S.cache_len[q] = 0;
            S.idx_ncomp[q] = 0;
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    fprintf(stderr, "LOOP_INIT depth %d cd_omega %.3f ref %d zero %d extra_passes %d persist_gib %.2f\n",
            depth, cd_omega, p->loop_cd_ref, p->loop_zero, depth - 1,
            (double)p->bytes / (1024.0 * 1024.0 * 1024.0));
}

// Upload the entry vectors for one extra pass (qwen4-loop-v1). Stores device
// pointers on LoopPassState plus the workspace entry scratch buffers.
extern "C" void qwen4_persist_upload_loop_entry(Persist* p, int pass_idx,
                                                const float* gs, const float* gm,
                                                const float* a, const float* b,
                                                int entry_rank, int delta_rms_match) {
    if (!p) return;
    if (pass_idx < 1 || pass_idx >= p->loop_depth) {
        fprintf(stderr, "upload_loop_entry: bad pass_idx %d (depth %d)\n", pass_idx, p->loop_depth);
        exit(3);
    }
    if (entry_rank < 1) {
        fprintf(stderr, "upload_loop_entry: entry_rank must be >= 1\n");
        exit(3);
    }
    if (!gs || !gm || !a || !b) {
        fprintf(stderr, "upload_loop_entry: gs/gm/a/b required\n");
        exit(3);
    }
    LoopPassState& S = p->loop_passes[pass_idx - 1];
    const int g_sz = 4 * 2048;
    S.gs = (float*)cmalloc(p, (size_t)g_sz * sizeof(float));
    S.gm = (float*)cmalloc(p, (size_t)g_sz * sizeof(float));
    CHECK_CUDA(cudaMemcpy(S.gs, gs, (size_t)g_sz * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(S.gm, gm, (size_t)g_sz * sizeof(float), cudaMemcpyHostToDevice));
    S.a = (float*)cmalloc(p, (size_t)4096 * entry_rank * sizeof(float));
    S.b = (float*)cmalloc(p, (size_t)entry_rank * 2048 * sizeof(float));
    CHECK_CUDA(cudaMemcpy(S.a, a, (size_t)4096 * entry_rank * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(S.b, b, (size_t)entry_rank * 2048 * sizeof(float), cudaMemcpyHostToDevice));
    S.entry_rank = entry_rank;
    S.delta_rms_match = delta_rms_match ? 1 : 0;
    S.pair_buf = (float*)cmalloc(p, (size_t)kChunk * 4 * 4096 * sizeof(float));
    S.z_buf = (float*)cmalloc(p, (size_t)kChunk * 4 * entry_rank * sizeof(float));
    CHECK_CUDA(cudaDeviceSynchronize());
    fprintf(stderr, "LOOP_ENTRY_UPLOAD pass %d rank %d delta_rms_match %d\n",
            pass_idx, entry_rank, S.delta_rms_match);
}

extern "C" void qwen4_persist_bind_slot(Persist* p, int slot) {
    if (!p || slot < 0 || slot >= p->max_batch || !p->slots[slot].allocated) {
        fprintf(stderr, "invalid bind_slot %d (max_batch %d)\n", slot, p ? p->max_batch : -1);
        exit(3);
    }
    int cur = p->active_slot;
    if (cur != slot && cur >= 0 && cur < kMaxBatch && p->slots[cur].allocated) {
        SlotState& C = p->slots[cur];
        C.ple_in = p->ple_in;
        C.ple_out = p->ple_out;
        int q = 0;
        for (int i = 0; i < kLayers; i++) {
            if (p->layers[i].is_qsa) {
                C.cache_len[q] = p->layers[i].cache_len;
                C.idx_ncomp[q] = p->layers[i].idx_ncomp;
                q++;
            }
        }
    }
    SlotState& S = p->slots[slot];
    p->ple_sa = S.ple_sa;
    p->ple_sb = S.ple_sb;
    p->ple_in = S.ple_in;
    p->ple_out = S.ple_out;
    int g = 0, q = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            L.conv_a = S.conv_a[g];
            L.conv_b = S.conv_b[g];
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            L.tem_a = S.tem_a[g];
            L.tem_b = S.tem_b[g];
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_b;
            g++;
        } else {
            L.k_cache = S.k_cache[q];
            L.v_cache = S.v_cache[q];
            L.idx_raw = S.idx_raw[q];
            L.idx_comp = S.idx_comp[q];
            L.cache_len = S.cache_len[q];
            L.idx_ncomp = S.idx_ncomp[q];
            q++;
        }
    }
    p->active_slot = slot;
    sync_gdn_tem_ptrs(p);
}

extern "C" void qwen4_persist_reset(Persist* p) {
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            CHECK_CUDA(cudaMemset(L.conv_a, 0, (size_t)kH4 * 3 * sizeof(float)));
            CHECK_CUDA(cudaMemset(L.conv_b, 0, (size_t)kH4 * 3 * sizeof(float)));
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            size_t ts = (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
            CHECK_CUDA(cudaMemset(L.tem_a, 0, ts));
            if (L.tem_b != L.tem_a) CHECK_CUDA(cudaMemset(L.tem_b, 0, ts));
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_b;
        } else {
            L.cache_len = 0;
            L.idx_ncomp = 0;
        }
    }
    CHECK_CUDA(cudaMemset(p->ple_sa, 0, (size_t)kH4 * 9 * sizeof(float)));
    CHECK_CUDA(cudaMemset(p->ple_sb, 0, (size_t)kH4 * 9 * sizeof(float)));
    p->ple_in = p->ple_sa;
    p->ple_out = p->ple_sb;
    for (int m = 0; m < 8; m++) p->snap_ple_which[m] = 0;
    if (p->active_slot >= 0 && p->active_slot < kMaxBatch && p->slots[p->active_slot].allocated) {
        SlotState& C = p->slots[p->active_slot];
        C.ple_in = p->ple_in;
        C.ple_out = p->ple_out;
        for (int q = 0; q < 10; q++) { C.cache_len[q] = 0; C.idx_ncomp[q] = 0; }
    }
    // Extra recurrent-pass buffers (L24..35) per pass.
    if (p->loop_depth > 1) {
        for (int pass = 1; pass < p->loop_depth; pass++) {
            LoopPassState& S = p->loop_passes[pass - 1];
            size_t ts_loop = (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
            for (int g = 0; g < p->loop_n_gdn; g++) {
                CHECK_CUDA(cudaMemset(S.conv_a[g], 0, (size_t)kH4 * 3 * sizeof(float)));
                CHECK_CUDA(cudaMemset(S.tem_a[g], 0, ts_loop));
            }
            for (int q = 0; q < p->loop_n_qsa; q++) {
                S.cache_len[q] = 0;
                S.idx_ncomp[q] = 0;
            }
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
}

static void d2d(void* dst, const void* src, size_t nbytes) {
    CHECK_CUDA(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
}

static size_t tem_byte_size(const Persist* p) {
    return (size_t)32 * 128 * 128 * (p->ssm_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
}

extern "C" void qwen4_state_save(Persist* p) {
    int g = 0;
    int q = 0;
    size_t tem_n = tem_byte_size(p);
    char* snap_t = (char*)p->snap_tem;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        p->snap_cache[i] = L.cache_len;
        if (!L.is_qsa) {
            d2d(p->snap_conv + (size_t)g * kH4 * 3, L.conv_a, (size_t)kH4 * 3 * sizeof(float));
            d2d(snap_t + (size_t)g * tem_n, L.tem_a, tem_n);
            g++;
        } else {
            p->snap_ncomp[q++] = L.idx_ncomp;
        }
    }
    d2d(p->snap_ple, p->ple_in, (size_t)kH4 * 9 * sizeof(float));
    p->snap_ple_swap = (p->ple_in == p->ple_sb) ? 1 : 0;
    CHECK_CUDA(cudaDeviceSynchronize());
}

extern "C" void qwen4_state_load(Persist* p) {
    int g = 0;
    int q = 0;
    size_t tem_n = tem_byte_size(p);
    const char* snap_t = (const char*)p->snap_tem;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        L.cache_len = p->snap_cache[i];
        if (!L.is_qsa) {
            d2d(L.conv_a, p->snap_conv + (size_t)g * kH4 * 3, (size_t)kH4 * 3 * sizeof(float));
            d2d(L.tem_a, snap_t + (size_t)g * tem_n, tem_n);
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            L.tem_in = L.tem_a;
            L.tem_out = L.tem_b;
            g++;
        } else {
            L.idx_ncomp = p->snap_ncomp[q++];
        }
    }
    if (p->snap_ple_swap) {
        p->ple_in = p->ple_sb;
        p->ple_out = p->ple_sa;
    } else {
        p->ple_in = p->ple_sa;
        p->ple_out = p->ple_sb;
    }
    d2d(p->ple_in, p->snap_ple, (size_t)kH4 * 9 * sizeof(float));
    CHECK_CUDA(cudaDeviceSynchronize());
}

extern "C" void qwen4_set_save_snaps(Persist* p, int on) {
    p->save_snaps = on ? 1 : 0;
}

static void restore_conv_ple_idx(Persist* p, int slot, int cache_len) {
    if (slot < 0 || slot >= 16) return;
    int g = 0;
    int q = 0;
    int base = cache_len > 0 ? (cache_len - 1) & ~3 : 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            d2d(L.conv_a, p->snap_conv + ((size_t)slot * 30 + g) * kH4 * 3, (size_t)kH4 * 3 * sizeof(float));
            L.conv_in = L.conv_a;
            L.conv_out = L.conv_b;
            g++;
        } else {
            L.cache_len = cache_len;
            L.idx_ncomp = cache_len / 4;
            if (L.idx_raw && p->snap_idx) {
                d2d(L.idx_raw + (size_t)(base & kIdxRawMask) * 128, p->snap_idx + ((size_t)slot * 10 + q) * 4 * 128,
                    (size_t)4 * 128 * sizeof(float));
            }
            q++;
        }
    }
    if (p->snap_ple_which[slot]) {
        p->ple_in = p->ple_sb;
        p->ple_out = p->ple_sa;
    } else {
        p->ple_in = p->ple_sa;
        p->ple_out = p->ple_sb;
    }
    d2d(p->ple_in, p->snap_ple + (size_t)slot * kH4 * 9, (size_t)kH4 * 9 * sizeof(float));
}

extern "C" void qwen4_commit_spec(Persist* p, int acc, int cache_len, int m) {
    if (!p || acc < 1 || acc > 16) return;
    int rc = qwen4_launch_gdn_replay_all(
        p->gdn_tem_ptrs, p->gdn_replay_k, p->gdn_replay_v,
        p->gdn_replay_a, p->gdn_replay_b,
        p->gdn_alog_ptrs, p->gdn_dt_ptrs,
        acc, 30, p->ssm_bf16);
    if (rc != 0) {
        fprintf(stderr, "gdn_replay_all %d\n", rc);
        exit(3);
    }
    if (acc < m) {
        restore_conv_ple_idx(p, acc - 1, cache_len);
    }
}

extern "C" void qwen4_restore_slot(Persist* p, int slot, int cache_len) {
    qwen4_commit_spec(p, slot + 1, cache_len, 8);
}

extern "C" void qwen4_set_tap(Persist* p, int mode) { p->tap_mode = mode; }


struct PfxHead {
    int magic;
    int pos;
    int ple_swap;
    int n_gdn;
    int n_qsa;
    int cache_len[16];
    int idx_ncomp[16];
};

static void pfx_counts(Persist* p, int* n_gdn, int* n_qsa, int* cache_len, int* ncomp) {
    *n_gdn = 0;
    *n_qsa = 0;
    for (int i = 0; i < 16; i++) {
        cache_len[i] = 0;
        ncomp[i] = 0;
    }
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            (*n_gdn)++;
        } else if (*n_qsa < 16) {
            cache_len[*n_qsa] = L.cache_len;
            ncomp[*n_qsa] = L.idx_ncomp;
            (*n_qsa)++;
        }
    }
}

static size_t pfx_bytes(const Persist* p, int n_gdn, int n_qsa, int pos, const int* ncomp) {
    size_t n = sizeof(PfxHead);
    n += (size_t)n_gdn * ((size_t)kH4 * 3 * sizeof(float) + tem_byte_size(p));
    n += (size_t)kH4 * 9 * sizeof(float);
    for (int q = 0; q < n_qsa; q++) {
        n += (size_t)pos * 512 * sizeof(__nv_bfloat16) * 2;
        n += (size_t)4 * 128 * sizeof(float);
        n += (size_t)ncomp[q] * 128 * sizeof(float);
    }
    return n;
}

extern "C" size_t qwen4_prefix_bytes(Persist* p, int pos) {
    if (!p || pos < 0) return 0;
    int n_gdn = 0, n_qsa = 0, cache_len[16], ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, ncomp);
    return pfx_bytes(p, n_gdn, n_qsa, pos, ncomp);
}

static int g_staged_pfx_pos = -1;

extern "C" void qwen4_pfx_stage_recurrent(Persist* p, int pos) {
    if (!p || pos <= 0) { g_staged_pfx_pos = -1; return; }
    int g = 0, q = 0;
    size_t tem_n = tem_byte_size(p);
    char* snap_t = (char*)p->snap_tem;
    int raw_base = ((pos > 0 ? (pos - 1) : 0) & ~3) & kIdxRawMask;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) {
            CHECK_CUDA(cudaMemcpyAsync(p->snap_conv + (size_t)g * kH4 * 3, L.conv_a, (size_t)kH4 * 3 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            CHECK_CUDA(cudaMemcpyAsync(snap_t + (size_t)g * tem_n, L.tem_a, tem_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            g++;
        } else {
            p->snap_ncomp[q] = L.idx_ncomp;
            if (L.idx_raw && p->snap_idx) {
                CHECK_CUDA(cudaMemcpyAsync(p->snap_idx + (size_t)q * 4 * 128, L.idx_raw + (size_t)raw_base * 128, (size_t)4 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            }
            q++;
        }
    }
    CHECK_CUDA(cudaMemcpyAsync(p->snap_ple, p->ple_in, (size_t)kH4 * 9 * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    p->snap_ple_swap = (p->ple_in == p->ple_sb) ? 1 : 0;
    g_staged_pfx_pos = pos;
}

extern "C" size_t qwen4_prefix_bytes_staged(Persist* p, int pos) {
    if (!p || pos <= 0 || g_staged_pfx_pos != pos) return 0;
    int n_gdn = 0, n_qsa = 0, cache_len[16], cur_ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, cur_ncomp);
    return pfx_bytes(p, n_gdn, n_qsa, pos, p->snap_ncomp);
}

extern "C" int qwen4_prefix_save_staged_dev(Persist* p, int pos, void* dev, size_t cap) {
    if (!p || !dev || pos <= 0 || g_staged_pfx_pos != pos) return 2;
    int n_gdn = 0, n_qsa = 0, cache_len[16], cur_ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, cur_ncomp);
    size_t need = pfx_bytes(p, n_gdn, n_qsa, pos, p->snap_ncomp);
    if (cap < need) return 3;
    PfxHead h{};
    h.magic = p->ssm_bf16 ? 0x50325832 : 0x50325831;
    h.pos = pos;
    h.ple_swap = p->snap_ple_swap;
    h.n_gdn = n_gdn;
    h.n_qsa = n_qsa;
    for (int q = 0; q < n_qsa; q++) {
        h.cache_len[q] = pos;
        h.idx_ncomp[q] = p->snap_ncomp[q];
    }
    char* dst = (char*)dev;
    CHECK_CUDA(cudaMemcpyAsync(dst, &h, sizeof(h), cudaMemcpyHostToDevice, cudaStreamPerThread));
    dst += sizeof(h);
    size_t conv_n = (size_t)kH4 * 3 * sizeof(float);
    size_t tem_n = tem_byte_size(p);
    const char* snap_t = (const char*)p->snap_tem;
    for (int g = 0; g < n_gdn; g++) {
        CHECK_CUDA(cudaMemcpyAsync(dst, p->snap_conv + (size_t)g * kH4 * 3, conv_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += conv_n;
        CHECK_CUDA(cudaMemcpyAsync(dst, snap_t + (size_t)g * tem_n, tem_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += tem_n;
    }
    size_t ple_n = (size_t)kH4 * 9 * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(dst, p->snap_ple, ple_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    dst += ple_n;
    int q = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        size_t kv = (size_t)pos * 512 * sizeof(__nv_bfloat16);
        size_t raw = (size_t)4 * 128 * sizeof(float);
        size_t comp = (size_t)p->snap_ncomp[q] * 128 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(dst, L.k_cache, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.v_cache, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, p->snap_idx + (size_t)q * 4 * 128, raw, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += raw;
        if (comp) CHECK_CUDA(cudaMemcpyAsync(dst, L.idx_comp, comp, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += comp;
        q++;
    }
    g_staged_pfx_pos = -1;
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int qwen4_prefix_save(Persist* p, int pos, void* host, size_t cap) {
    if (!p || !host || pos < 0) return 2;
    int n_gdn = 0, n_qsa = 0, cache_len[16], ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, ncomp);
    size_t need = pfx_bytes(p, n_gdn, n_qsa, pos, ncomp);
    if (cap < need) return 3;
    PfxHead h{};
    h.magic = p->ssm_bf16 ? 0x50325832 : 0x50325831;
    h.pos = pos;
    h.ple_swap = (p->ple_in == p->ple_sb) ? 1 : 0;
    h.n_gdn = n_gdn;
    h.n_qsa = n_qsa;
    for (int q = 0; q < n_qsa; q++) {
        h.cache_len[q] = pos;
        h.idx_ncomp[q] = ncomp[q];
    }
    char* dst = (char*)host;
    memcpy(dst, &h, sizeof(h));
    dst += sizeof(h);
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (L.is_qsa) continue;
        size_t conv_n = (size_t)kH4 * 3 * sizeof(float);
        size_t tem_n = tem_byte_size(p);
        CHECK_CUDA(cudaMemcpyAsync(dst, L.conv_a, conv_n, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += conv_n;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.tem_a, tem_n, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += tem_n;
    }
    size_t ple_n = (size_t)kH4 * 9 * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(dst, p->ple_in, ple_n, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    dst += ple_n;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        size_t kv = (size_t)pos * 512 * sizeof(__nv_bfloat16);
        size_t raw = (size_t)4 * 128 * sizeof(float);
        int raw_base = ((pos > 0 ? (pos - 1) : 0) & ~3) & kIdxRawMask;
        size_t comp = (size_t)L.idx_ncomp * 128 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(dst, L.k_cache, kv, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.v_cache, kv, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.idx_raw + (size_t)raw_base * 128, raw, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += raw;
        if (comp) CHECK_CUDA(cudaMemcpyAsync(dst, L.idx_comp, comp, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        dst += comp;
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int qwen4_prefix_load(Persist* p, int pos, const void* host, size_t n) {
    if (!p || !host || pos < 0 || n < sizeof(PfxHead)) return 2;
    PfxHead h{};
    memcpy(&h, host, sizeof(h));
    int exp_magic = p->ssm_bf16 ? 0x50325832 : 0x50325831;
    if (h.magic != exp_magic || h.pos != pos) return 3;
    int n_gdn = 0, n_qsa = 0, cache_len[16], ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, ncomp);
    if (h.n_gdn != n_gdn || h.n_qsa != n_qsa) return 4;
    if (n < pfx_bytes(p, n_gdn, n_qsa, pos, h.idx_ncomp)) return 5;
    const char* src = (const char*)host + sizeof(h);
    int g = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (L.is_qsa) continue;
        size_t conv_n = (size_t)kH4 * 3 * sizeof(float);
        size_t tem_n = tem_byte_size(p);
        CHECK_CUDA(cudaMemcpyAsync(L.conv_a, src, conv_n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += conv_n;
        CHECK_CUDA(cudaMemcpyAsync(L.tem_a, src, tem_n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += tem_n;
        L.conv_in = L.conv_a;
        L.conv_out = L.conv_b;
        L.tem_in = L.tem_a;
        L.tem_out = L.tem_b;
        g++;
    }
    if (g != n_gdn) return 6;
    if (h.ple_swap && p->max_batch <= 1) {
        p->ple_in = p->ple_sb;
        p->ple_out = p->ple_sa;
    } else {
        p->ple_in = p->ple_sa;
        p->ple_out = p->ple_sb;
    }
    size_t ple_n = (size_t)kH4 * 9 * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(p->ple_in, src, ple_n, cudaMemcpyHostToDevice, cudaStreamPerThread));
    src += ple_n;
    int q = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        L.cache_len = pos;
        L.idx_ncomp = h.idx_ncomp[q];
        size_t kv = (size_t)pos * 512 * sizeof(__nv_bfloat16);
        size_t raw = (size_t)4 * 128 * sizeof(float);
        int raw_base = ((pos > 0 ? (pos - 1) : 0) & ~3) & kIdxRawMask;
        size_t comp = (size_t)h.idx_ncomp[q] * 128 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(L.k_cache, src, kv, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += kv;
        CHECK_CUDA(cudaMemcpyAsync(L.v_cache, src, kv, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += kv;
        CHECK_CUDA(cudaMemcpyAsync(L.idx_raw + (size_t)raw_base * 128, src, raw, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += raw;
        if (comp) CHECK_CUDA(cudaMemcpyAsync(L.idx_comp, src, comp, cudaMemcpyHostToDevice, cudaStreamPerThread));
        src += comp;
        q++;
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    if (p->active_slot >= 0 && p->active_slot < kMaxBatch && p->slots[p->active_slot].allocated) {
        SlotState& C = p->slots[p->active_slot];
        C.ple_in = p->ple_in;
        C.ple_out = p->ple_out;
        for (int qi = 0; qi < n_qsa; qi++) {
            C.cache_len[qi] = pos;
            C.idx_ncomp[qi] = h.idx_ncomp[qi];
        }
    }
    return 0;
}

static int g_pfx_pool_init = 0;

extern "C" void* qwen4_pfx_dev_alloc(size_t n) {
    if (n == 0) return nullptr;
    if (!g_pfx_pool_init) {
        int dev = 0;
        cudaMemPool_t pool = nullptr;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
            unsigned long long thresh = 3ULL << 30;
            (void)cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
        }
        g_pfx_pool_init = 1;
    }
    void* ptr = nullptr;
    cudaError_t err = cudaMallocAsync(&ptr, n, cudaStreamPerThread);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        int dev = 0;
        cudaMemPool_t pool = nullptr;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
            (void)cudaMemPoolTrimTo(pool, 0);
        }
        err = cudaMallocAsync(&ptr, n, cudaStreamPerThread);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
    }
    return ptr;
}

extern "C" void qwen4_pfx_dev_free(void* ptr) {
    if (!ptr) return;
    cudaError_t err = cudaFreeAsync(ptr, cudaStreamPerThread);
    if (err != cudaSuccess) (void)cudaGetLastError();
}

extern "C" void qwen4_pfx_dev_trim(void) {
    int dev = 0;
    cudaMemPool_t pool = nullptr;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
        (void)cudaStreamSynchronize(cudaStreamPerThread);
        (void)cudaMemPoolTrimTo(pool, 0);
    }
}

extern "C" int qwen4_prefix_save_dev(Persist* p, int pos, void* dev, size_t cap) {
    if (!p || !dev || pos < 0) return 2;
    int n_gdn = 0, n_qsa = 0, cache_len[16], ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, ncomp);
    size_t need = pfx_bytes(p, n_gdn, n_qsa, pos, ncomp);
    if (cap < need) return 3;
    PfxHead h{};
    h.magic = p->ssm_bf16 ? 0x50325832 : 0x50325831;
    h.pos = pos;
    h.ple_swap = (p->ple_in == p->ple_sb) ? 1 : 0;
    h.n_gdn = n_gdn;
    h.n_qsa = n_qsa;
    for (int q = 0; q < n_qsa; q++) {
        h.cache_len[q] = pos;
        h.idx_ncomp[q] = ncomp[q];
    }
    char* dst = (char*)dev;
    CHECK_CUDA(cudaMemcpyAsync(dst, &h, sizeof(h), cudaMemcpyHostToDevice, cudaStreamPerThread));
    dst += sizeof(h);
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (L.is_qsa) continue;
        size_t conv_n = (size_t)kH4 * 3 * sizeof(float);
        size_t tem_n = tem_byte_size(p);
        CHECK_CUDA(cudaMemcpyAsync(dst, L.conv_a, conv_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += conv_n;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.tem_a, tem_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += tem_n;
    }
    size_t ple_n = (size_t)kH4 * 9 * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(dst, p->ple_in, ple_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    dst += ple_n;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        size_t kv = (size_t)pos * 512 * sizeof(__nv_bfloat16);
        size_t raw = (size_t)4 * 128 * sizeof(float);
        int raw_base = ((pos > 0 ? (pos - 1) : 0) & ~3) & kIdxRawMask;
        size_t comp = (size_t)L.idx_ncomp * 128 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(dst, L.k_cache, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.v_cache, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += kv;
        CHECK_CUDA(cudaMemcpyAsync(dst, L.idx_raw + (size_t)raw_base * 128, raw, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += raw;
        if (comp) CHECK_CUDA(cudaMemcpyAsync(dst, L.idx_comp, comp, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        dst += comp;
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    return 0;
}

extern "C" int qwen4_prefix_load_dev(Persist* p, int pos, const void* dev, size_t n) {
    if (!p || !dev || pos < 0 || n < sizeof(PfxHead)) return 2;
    PfxHead h{};
    CHECK_CUDA(cudaMemcpyAsync(&h, dev, sizeof(h), cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    int exp_magic = p->ssm_bf16 ? 0x50325832 : 0x50325831;
    if (h.magic != exp_magic || h.pos != pos) return 3;
    int n_gdn = 0, n_qsa = 0, cache_len[16], ncomp[16];
    pfx_counts(p, &n_gdn, &n_qsa, cache_len, ncomp);
    if (h.n_gdn != n_gdn || h.n_qsa != n_qsa) return 4;
    if (n < pfx_bytes(p, n_gdn, n_qsa, pos, h.idx_ncomp)) return 5;
    const char* src = (const char*)dev + sizeof(h);
    int g = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (L.is_qsa) continue;
        size_t conv_n = (size_t)kH4 * 3 * sizeof(float);
        size_t tem_n = tem_byte_size(p);
        CHECK_CUDA(cudaMemcpyAsync(L.conv_a, src, conv_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += conv_n;
        CHECK_CUDA(cudaMemcpyAsync(L.tem_a, src, tem_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += tem_n;
        L.conv_in = L.conv_a;
        L.conv_out = L.conv_b;
        L.tem_in = L.tem_a;
        L.tem_out = L.tem_b;
        g++;
    }
    if (g != n_gdn) return 6;
    if (h.ple_swap && p->max_batch <= 1) {
        p->ple_in = p->ple_sb;
        p->ple_out = p->ple_sa;
    } else {
        p->ple_in = p->ple_sa;
        p->ple_out = p->ple_sb;
    }
    size_t ple_n = (size_t)kH4 * 9 * sizeof(float);
    CHECK_CUDA(cudaMemcpyAsync(p->ple_in, src, ple_n, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    src += ple_n;
    int q = 0;
    for (int i = 0; i < kLayers; i++) {
        Layer& L = p->layers[i];
        if (!L.is_qsa) continue;
        L.cache_len = pos;
        L.idx_ncomp = h.idx_ncomp[q];
        size_t kv = (size_t)pos * 512 * sizeof(__nv_bfloat16);
        size_t raw = (size_t)4 * 128 * sizeof(float);
        int raw_base = ((pos > 0 ? (pos - 1) : 0) & ~3) & kIdxRawMask;
        size_t comp = (size_t)h.idx_ncomp[q] * 128 * sizeof(float);
        CHECK_CUDA(cudaMemcpyAsync(L.k_cache, src, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += kv;
        CHECK_CUDA(cudaMemcpyAsync(L.v_cache, src, kv, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += kv;
        CHECK_CUDA(cudaMemcpyAsync(L.idx_raw + (size_t)raw_base * 128, src, raw, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += raw;
        if (comp) CHECK_CUDA(cudaMemcpyAsync(L.idx_comp, src, comp, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        src += comp;
        q++;
    }
    CHECK_CUDA(cudaStreamSynchronize(cudaStreamPerThread));
    if (p->active_slot >= 0 && p->active_slot < kMaxBatch && p->slots[p->active_slot].allocated) {
        SlotState& C = p->slots[p->active_slot];
        C.ple_in = p->ple_in;
        C.ple_out = p->ple_out;
        for (int qi = 0; qi < n_qsa; qi++) {
            C.cache_len[qi] = pos;
            C.idx_ncomp[qi] = h.idx_ncomp[qi];
        }
    }
    return 0;
}

#include "m4_extra.cu"
#include "step_batch.cu"

extern "C" unsigned long long qwen4_persist_bytes(Persist* p) { return p->bytes; }
