# Third-party notices

# Third-party notices

Affine-4 packing and the lane matmul compiled into this tree come from TensorFold, `/home/tt/src/ref/TensorFold`, commit `c05d9ff3`, Apache-2.0. The ref tree was not modified. These files are included at compile time:

- `zig/kernels/cuda/qmm_group.cu` — `tf_qmm_group::group_kernel<64, 16, 64, 1, 4, 8, false, false, false, false>` (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `sub.rn.bf16x2`, `cp.async`, `ldmatrix`). Dynamic shared memory 35328 bytes.
- `zig/kernels/cuda/affine4_pack.cu` — `tf_pack_dense`, `tf_transpose_pad16`.
- `zig/kernels/cuda/act_rows.cu` — `tf_group_sums_rows`.
- `zig/kernels/cuda/common/qmm_frag.cuh`
- `zig/kernels/cuda/common/cp_async.cuh`
- `zig/kernels/cuda/common/fp_pairs.cuh`
- `zig/kernels/cuda/common/reduce.cuh` and `common/act.cuh`, `common/vec.cuh` (pulled in by `act_rows.cu`).

Quantization matches `Affine4` in `zig/src/cuda/qlinear.zig`: group 64, `npad = align(n, 128)`, `scale = bf16((hi - lo) / 15)`, `bias = bf16(lo)`, unsigned code 0..15. Launch shape (`splitK`, grid, cluster, smem) follows `affine4_kernels.zig`.

keys-TF-Qwen4, `/home/tt/src/ref/keys-TF-Qwen4`, Apache-2.0, patch `0004`, was consulted for the DFlash2 draft over the same weights.

The draft graph (RoPE, causal window, conv, selector) follows `/home/tt/src/qwen4-rs/cuda/vendor/dflash2.cu`, which was copied into this tree and not modified in place.

Phase 6C-1 reads these TensorFold sources at compile time (Apache-2.0, commit `c05d9ff3`). The ref tree was not modified.

- `zig/kernels/cuda/lane_gemv.cu` — `tf_lane_gemv::gemv_kernel<64, 64, 8>`, used only for the MTP draft lm_head (`--mtp-a4-head`). The target verify step stays on the FP8 lm_head.
- `lm_head.bf16` is read from `/home/tt/src/qwen4-rs-tf-kernels/` and packed in-process. That tree is not modified.

Phase 6C-1b/6C-2 also compile these TensorFold sources into the live 40-layer forward (Apache-2.0, commit `c05d9ff3`; ref tree unmodified):

- `zig/kernels/cuda/nvfp4_experts.cu` and `modelopt_pack.cu` (`tf_pack_fp4_experts`) — routed experts for every M (`nvfp4_expert_waves` for `M<=8`, `nvfp4_expert_kernel` for `9..63`, `tf_nvfp4_prompt_swiglu` + `tf_nvfp4_fact_down_f32` for `M>=64`), replacing the offline `lm_head.bf16` file read with direct safetensors loading of `lm_head.weight`.
- `zig/kernels/cuda/gdn_prefill.cu` — `tf_gdn_prefill::chain_kernel<float, float, 64, 32>` for GDN prefill `M>=64` (`M<=8` decode stays on `fused_gdn_v4`).
- `zig/kernels/cuda/prefill_attention.cu` — `hpattn_kernel<256, 8, 2, 2>` for dense QSA prefill (`M>=64`, `pos<2048`).
- `zig/kernels/cuda/flashnext_attn.cu` — `fn_attn_fused` (`__nv_bfloat16` output converted via `tf_bf_f32`) for sparse QSA prefill (`M>=64`, `pos>=2048`).
## Phase 7A

Phase 7A incorporates conceptual design patterns from SGLang and FlashInfer (Apache-2.0) adapted and written from scratch for Qwen4 Gated Delta Net (GDN):

- **Zero-write verify & single-kernel ReplaySSM** (`--enable-linear-replayssm-spec` pattern): skipping per-token temporal state snapshot writes during speculative verification (`skip_tem_write`) and advancing the accepted prefix across all 30 GDN layers in one async CUDA kernel (`qwen4_launch_gdn_replay_all` / `gdn_replay_all_t` in `cuda/vendor/fused_gdn_core_m8.cu` and `qwen4_commit_spec` in `cuda/engine.cu`).
- **BF16 SSM temporal state storage** (`--mamba-ssm-dtype bfloat16` pattern): optional BF16 global state storage (`--ssm-dtype bf16|fp32`, default `bf16`) with FP32 register recurrence and step-equivalent per-token BF16 rounding in `cuda/vendor/fused_gdn_core_m8.cu`, `cuda/vendor/fused_gdn_v4.cu`, and `cuda/engine.cu`.
