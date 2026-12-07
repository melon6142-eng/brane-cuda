#pragma once

extern "C" {

void qwen4_loop_workspace_entry(
    const float* anchor, const float* s,
    const float* gs, const float* gm, const float* a, const float* b,
    float* out, float* pair_buf, float* z_buf,
    int M, int r, int delta_rms_match, int zero_mode);

void qwen4_loop_cd_hidden(
    const float* final_h, const float* ref_h, float* out,
    int M, float omega);

}
