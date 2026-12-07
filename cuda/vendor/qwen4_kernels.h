#include <cuda_bf16.h>
#pragma once
/* C FFI for qwen4-rs-kernels. Pointers are device pointers unless noted.
   NVFP4: packed row-major [N, K/2] uint8, low nibble first; scales row-major
   [N, K/16] FP8 E4M3; y = (e2m1 * fp8_block) * weight_scale_2. No input_scale.
*/
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Qwen4GdnParams {
    const float* w_qkv;     /* [8192, 2048] */
    const float* w_z;       /* [4096, 2048] */
    const float* w_a;       /* [32, 2048] */
    const float* w_b;       /* [32, 2048] */
    const float* w_conv;    /* [8192, 4] */
    const float* A_log;     /* [32] */
    const float* dt_bias;   /* [32] */
    const float* norm_w;    /* [128] */
    const float* w_out;     /* [2048, 4096] */
    const float* x;         /* [M, 2048] */
    float* conv_state;      /* [8192, 3] inout */
    float* temporal;        /* [32, 128, 128] inout */
    float* y;               /* [M, 2048] */
    float* qkv;             /* scratch [M, 8192] */
    float* z;               /* scratch [M, 4096] */
    float* a;               /* scratch [M, 32] */
    float* b;               /* scratch [M, 32] */
    float* conv_out;        /* scratch [8192] */
    float* qn;              /* scratch [16, 128] */
    float* kn;              /* scratch [16, 128] */
    float* core;            /* scratch [4096] */
    int M;                  /* 1..4 */
} Qwen4GdnParams;

typedef struct QsaDecodeParams {
    const float* x;         /* [2048] */
    const float* W;         /* [640, 2048] index_qk_proj */
    const float* q_ln;      /* [128] gemma weight */
    const float* k_cache;   /* [ncomp, 128] compressed, already normed+rope */
    float* proj;            /* [640] */
    float* q_post;          /* [4, 128] */
    float* scores;          /* [ncomp] */
    int* block_idx;         /* [block_topk] */
    int* expanded;          /* [token_topk + compress_ratio] = 2052 */
    int ncomp;
    int position;
    float theta;
    int block_topk;         /* 512 */
} QsaDecodeParams;

int qwen4_fp8_table(float* d_out256);

int qwen4_launch_moe_gate_up_silu(
    const float* x,
    const unsigned char* gate_w, const unsigned char* gate_s, const float* gate_ts,
    const unsigned char* up_w, const unsigned char* up_s, const float* up_ts,
    const int* expert_ids, float* y,
    int M, int E, int N, int K);

int qwen4_launch_moe_down_wsum(
    const float* inter,
    const unsigned char* down_w, const unsigned char* down_s, const float* down_ts,
    const int* expert_ids, const float* top8_w, float* y,
    int M, int E, int N, int K);

void qwen4_gdn_bind_scratch(Qwen4GdnParams* p, float* base, int M);
int qwen4_gdn_scratch_floats(int M);
int qwen4_launch_gdn(const Qwen4GdnParams* params);

int qwen4_launch_qsa_compress(
    const float* raw, const float* k_ln, float* k_out,
    int ncomp, float theta);

int qwen4_launch_qsa_score_topk(
    const float* q, const float* k, float* scores,
    int* block_idx, int* expanded,
    int ncomp, int block_topk, int position);

int qwen4_launch_qsa_decode(const QsaDecodeParams* params);

/* Projection-free GDN core. qkv/z/a/b are already projected. */
typedef struct Qwen4GdnCoreParams {
    const float* qkv;       /* [M, 8192] */
    const float* z;         /* [M, 4096] */
    const float* a;         /* [M, 32] */
    const float* b;         /* [M, 32] */
    const float* w_conv;    /* [8192, 4] */
    const float* A_log;     /* [32] */
    const float* dt_bias;   /* [32] */
    const float* norm_w;    /* [128] */
    float* conv_state;      /* [8192, 3] inout */
    float* temporal;        /* [32, 128, 128] inout */
    float* gated_out;       /* [M, 4096] RMSNormGated, pre out_proj */
    float* conv_out;        /* scratch [8192] */
    float* qn;              /* scratch [16, 128] */
    float* kn;              /* scratch [16, 128] */
    float* core;            /* scratch [4096] */
    int M;
    /* Per-token snapshots. Null skips the write. Stride is in floats. */
    float* snap_conv;
    size_t snap_conv_stride;
    float* snap_tem;
    size_t snap_tem_stride;
    /* Phase 7A: BF16 SSM state & ReplaySSM */
    int ssm_bf16;
    int skip_tem_write;
    float* replay_k;
    float* replay_v;
    float* replay_a;
    float* replay_b;
} Qwen4GdnCoreParams;

int qwen4_gdn_core_scratch_floats(void);
void qwen4_gdn_core_bind_scratch(Qwen4GdnCoreParams* p, float* base);
int qwen4_launch_gdn_core(const Qwen4GdnCoreParams* params);
int qwen4_launch_gdn_replay_all(
    void* const* tem_ptrs,
    const float* replay_k,
    const float* replay_v,
    const float* replay_a,
    const float* replay_b,
    const float* const* alog_ptrs,
    const float* const* dt_ptrs,
    int acc,
    int n_layers,
    int ssm_bf16);

typedef struct Qwen4SlotDevPtrs {
    float* ple_sa;
    float* conv_a[30];
    void* tem_a[30];
    unsigned short* k_cache[10];
    unsigned short* v_cache[10];
    float* idx_raw[10];
    float* idx_comp[10];
    float* snap_conv;   /* [8, 30, 8192*3] */
    float* snap_ple;    /* [8, 8192*9] */
    float* snap_idx;    /* [8, 10, 4*128] */
    float* replay_k;    /* [30, 8, 16*128] */
    float* replay_v;    /* [30, 8, 32*128] */
    float* replay_a;    /* [30, 8, 32] */
    float* replay_b;    /* [30, 8, 32] */
    float* spec_tap;    /* [5, 8, 2048] */
    int max_seq;
} Qwen4SlotDevPtrs;

int qwen4_launch_gdn_core_multi(
    const Qwen4SlotDevPtrs* slot_table,
    const int* d_slot_ids,
    int g_idx,
    const float* qkv,
    const float* z,
    const float* a,
    const float* b,
    const float* w_conv,
    const float* A_log,
    const float* dt_bias,
    const float* norm_w,
    float* gated_out,
    float* scratch_multi,
    int B,
    int K,
    int ssm_bf16);

int qwen4_launch_gdn_replay_multi(
    const Qwen4SlotDevPtrs* slot_table,
    const int* d_slot_ids,
    const int* d_acc_slots,
    const float* const* alog_ptrs,
    const float* const* dt_ptrs,
    int B,
    int n_layers,
    int ssm_bf16);

int qwen4_launch_qsa_score_topk_multi(
    const float* q, const Qwen4SlotDevPtrs* tbl, const int* d_slot_ids, int q_layer,
    float* scores, int* block_idx, int* expanded, const int* dpos_slots, int B, int K);

/* GQA sparse decode. k/v are bf16 [seq, 2, 256]. expanded[2051] is n_sel. */
int qwen4_launch_qsa_sparse_attn(
    const float* q_post,
    const float* gate,
    const unsigned short* k_cache,
    const unsigned short* v_cache,
    const int* expanded,
    float* attn_gated,
    int seq);

int qwen4_kernels_run(const char* golden_path, const char* result_path);
int qwen4_kernels_run_part2(const char* idx_path, const char* golden_path, const char* result_path);

/* Fused HyperConnection. One call launches combine+norm, down+silu+inj, up+gate.
   w_down is bf16 [256, 8192], or [260, 8192] when use_combine (rows 256..259 = inject).
   w_up is bf16 [8192, 256]. norm_w is fp32 [8192]. */
typedef struct Qwen4HcParams {
    const float* h_prev;            /* [M, 8192] */
    const float* block_out;         /* [M, 2048], read if has_prev */
    const float* prev_inj;          /* [M, 4], null = add block with weight 1 */
    const float* norm_w;            /* [8192] */
    const unsigned short* w_down;   /* [down_rows, 8192] bf16 */
    const unsigned short* w_up;     /* [8192, 256] bf16 */
    float* h_out;                   /* [M, 8192] combined multi-stream */
    float* xn;                      /* scratch [M, 8192] */
    float* lowrank;                 /* scratch [M, 256] */
    float* inj;                     /* [M, 4], null if !use_combine */
    float* y;                       /* [M, 2048] hc_gate_mix output */
    int M;                          /* 1..4 */
    int has_prev;
    int use_combine;
    const unsigned char* w_down_fp8; /* [272, 8192] e4m3, optional */
    const float* s_down_fp8;         /* [272] scales, optional */
    const unsigned char* w_up_fp8;   /* [8192, 256] e4m3, optional */
    const float* s_up_fp8;           /* [8192] scales, optional */
} Qwen4HcParams;

int qwen4_launch_hc(const Qwen4HcParams* params);
int qwen4_kernels_run_hc(const char* golden_path, const char* result_path);

#ifdef __cplusplus
}
#endif

/* Sprint 3B: BF16 residual-stream variant of the fused HC. Same fields as
   Qwen4HcParams but h_prev/h_out are bf16. Only used for M > 64. */
typedef struct Qwen4HcParamsBf {
    const __nv_bfloat16* h_prev;   /* [M, 8192] */
    const float* block_out;        /* [M, 2048], read if has_prev */
    const float* prev_inj;         /* [M, 4], null = add block with weight 1 */
    const float* norm_w;           /* [8192] */
    const unsigned short* w_down;  /* [down_rows, 8192] bf16 */
    const unsigned short* w_up;    /* [8192, 256] bf16 */
    __nv_bfloat16* h_out;          /* [M, 8192] combined multi-stream (bf16) */
    float* xn;                     /* scratch [M, 8192] fp32 */
    float* lowrank;                /* scratch [M, 256] */
    float* inj;                    /* [M, 4], null if !use_combine */
    float* y;                      /* [M, 2048] */
    int M;
    int has_prev;
    int use_combine;
    const unsigned char* w_down_fp8;
    const float* s_down_fp8;
    const unsigned char* w_up_fp8;
    const float* s_up_fp8;
} Qwen4HcParamsBf;

extern "C" int qwen4_launch_hc_wide_bf(const Qwen4HcParamsBf* params);
