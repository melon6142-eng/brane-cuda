#pragma once
/* Drop-in DFlash2 draft API. Weights are host BF16, row-major [rows, cols].
   Projections (fc, q/k/v/o, gate/up/down, conv kernels, selector proj, lm_head)
   are packed to affine-4 on upload. Norms, conv bases, and codebooks stay BF16.
   dfa4_draft / dfa4_extend match df_draft / df_extend in dflash2.cu.
   dfa4_set_span(1) selects lm_head rows [0, 98304) + [248032, 248320).
   dfa4_set_layer_a4(0) keeps the 5 layers on the BF16 GEMM and quantizes only lm_head. */
#ifdef __cplusplus
extern "C" {
#endif
int dfa4_upload(int id, const void *host_bf16, int rows, int cols);
int dfa4_reset(void);
int dfa4_set_span(int span);
int dfa4_set_layer_a4(int on);
int dfa4_set_conv_bf16(int on);
int dfa4_set_layer_fp8(int on);
int dfa4_extend(const float *ctx, int n, int pos0);
int dfa4_draft(int pos0, int anchor, const float *emb_a, const float *emb_m, int *tok_out);
int dfa4_capture(int nctx, const float *emb_a, const float *emb_m, float *layers, float *logits);
int dfa4_bench(int nctx, const float *emb_a, const float *emb_m, int span, double *body_ms, double *head_ms,
               double *graph_ms);
int dfa4_logit_cols(void);
long long dfa4_a4_bytes(void);
long long dfa4_a4_bytes_head(void);
double dfa4_pack_ms(void);
#ifdef __cplusplus
}
#endif
