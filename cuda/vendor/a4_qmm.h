#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Tiled affine-4 GEMM. w/scales/biases are the packed full matrix.
   wcol is a multiple of 64. Columns [src_skip, ncols) land at Y[row, dst_col + c]. */
int a4_qmm_slice(const float *X, const void *w, const void *scales, const void *biases, float *Y, int M, int K,
                 int npad, int wcol, int ncols, int dst_col, int dst_cols, int src_skip);
/* Row-major (n, k/8) words and (n, kg) scales/biases -> tiled words and (kg, npad) scales. */
int a4_retile(const void *row_words, const void *scale_nk, const void *bias_nk, void *tiled, void *scales,
              void *biases, int n, int k, int npad);
/* GEMM into a packed bf16 [M, ncols] buffer. No f32 copy. */
int a4_qmm_bf(const float *X, const void *w, const void *scales, const void *biases, void *out_bf, int M, int K,
              int npad, int wcol, int ncols);
void *a4_ybf(void);
void *a4_ytmp(void);
void a4_set_force_sk1(int on);
int a4_get_force_sk1(void);
#ifdef __cplusplus
}
#endif
