# brane-cuda

Pure Rust `std` + CUDA `sm_121a` inference engine for **Qwen4-35B-A3B** (`RadixArk/Qwen4-35B-A3B-NVFP4`) on NVIDIA DGX Spark (`GB10`, SM-121a Blackwell, 128 GB unified LPDDR5X).

- **Zero-crate Rust runtime**: hand-written Rust `std` HTTP/SSE OpenAI-compatible server (`src/serve.rs`), segment-isolated official `Qwen4ChatEncoder` prompt encoder (`allow_special` data anti-injection, Python-spaced `<tools>` JSON, `tool_call_id` result reordering), continuous batching + FIFO-fair SRPT chunked prefill scheduler (`src/generate.rs`), device prefix cache (up to 131K tokens), and single `build.rs` invoking `nvcc` (`sm_121a`).
- **Native Blackwell NVFP4 (`mma.sync.aligned.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`)**:
  - **Routed MoE experts**: W4A4 (`--moe-mode w4a4 --fp8-act`) across all 40 layers (256 experts, top-8).
  - **All 160 Dense projections (`QWEN4_DENSE_NVFP4=2`)**: 16-element `UE4M3` block scales + nonlinear `E2M1` + per-row weight scales (`756.29 MiB`) for `M <= 64`, seamlessly falling back to selective FP8/BF16 Tensor Core GEMMs on large prefill tiles.
  - **All 80 Hyper-Connection blocks (`QWEN4_HC_NVFP4=1`, `M <= 64`)**: 4-kernel fused NVFP4 pipeline (`hc_combine_norm_nvfp4_k` -> `hc_down_nvfp4_w4a4_k` -> `hc_down_reduce_nvfp4_k` -> `hc_up_mix_nvfp4_w4a4_k`, `188.21 MiB`) + L2-resident 512-row prefill tiling.
- **Attention, GDN & LM Head**:
  - **QSA FlashDecoding Split-K (`QWEN4_QSA_SPLITS=8`)**: sequence-split GQA-8 FlashDecoding + exact online-softmax merge saturating all 48 GB10 SMs at low decode `M`, paired with vectorized sparse QSA over 256K context (`slot 0` `262,208` tokens, `slots 1..11` `135,168` tokens).
  - **BF16 Gated DeltaNet (GDN)**: fused multi-slot conv/gate/temporal/replay CUDA kernels (`--ssm-dtype bf16`).
  - **Full 248,320-vocab Affine-4 LM Head (`--lm-head a4`)**: 100% lossless multilingual token coverage (including Korean/CJK) with fused `f32_to_bf16_and_group_sums_k` quantization and GPU-resident Embedding/PLE gather (`QWEN4_PLE_GPU=1`).
- **DFlash2 Speculative Decoding (`--spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn --adaptive-depth`)**:
  - CUDA-graph-captured batched draft rounds, `k_draft`-trimmed draft LM-head projection & 8-warp `uint4` chain walk (`dfa4_draft_batch_kernels_k`), register-only unrolled Top-16 selection (`topk_bf_span_part_k`), and multi-stream batch depth ladder (`B=1..2: k<=7`, `B=3..8: k<=3`).

## Build & Test

Requirements: `nvcc` (CUDA 13.x with `sm_121a`), `ar`, Rust 1.78+ (no external Cargo crates). Third-party Apache-2.0 kernel/header attributions are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo build --release
cargo test --release   # 36/36 unit tests
```

## Production Launch (DGX Spark / GB10, port 8000)

```bash
QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 ./scripts/serve_spark1.sh
```

Equivalent explicit command:

```bash
QWEN4_DENSE_A4=0 QWEN4_DENSE_NVFP4=2 QWEN4_DENSE_NVFP4_MAX_M=64 \
QWEN4_HC_NVFP4=1 QWEN4_LM_NVFP4=0 QWEN4_PLE_GPU=1 \
QWEN4_QSA_RADIX=0 QWEN4_QSA_SPLITS=8 QWEN4_DF_SPAN_SEGS=8 \
BRANE_PREFIX_MAX_SAVE_TOKENS=135168 \
./target/release/qwen4-rs serve \
  --model "$HOME/models/Qwen4-35B-A3B-NVFP4" \
  --dense fp8-selective --host 0.0.0.0 --port 8000 \
  --max-batch 12 --slot-max-seq 135168 --cuda-graph \
  --moe-mode w4a4 --fp8-act --ssm-dtype bf16 \
  --spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn \
  --ple-ram --prefix-cache-gb 4 --prefill-chunk 8192 \
  --adaptive-depth --lm-head a4
```

## Verified SparkModelBench v7 Receipt (`1x NVIDIA DGX Spark GB10`, TP=1)

Full 7-lane receipt stored in [`results/sparkmodelbench-v7/CARD.md`](results/sparkmodelbench-v7/CARD.md) and [`results/sparkmodelbench-v7/rigmark.card.txt`](results/sparkmodelbench-v7/rigmark.card.txt):

- **Single-Stream Decode (15/15 RigMark gates)**:
  - **Prose**: **102.32 tok/s** (`101.1-103.4 tok/s`, 5/5)
  - **Code**: **167.12 tok/s** (`154.7-171.0 tok/s`, 5/5)
  - **Structured JSON**: **230.59 tok/s** (`195.7-248.4 tok/s`, 5/5)
- **Concurrent Code Generation**: **C1 147.62** · **C2 208.74** · **C4 277.86** · **C8 347.86 tok/s** (peak `361.1 tok/s`)
- **Staggered C4**: **22.48 s** median wall (`22.27 s` best, `1.34 s` longest visible gap, 4/4 full streams)
- **Prefill (5/5 depths: 8K / 32K / 64K / 128K / 256K)**:
  - Cold: **5,148 / 4,948 / 4,757 / 4,410 / 3,684 tok/s** (`0` cached tokens)
  - Warm prefix-cache replay (8K / 32K / 64K / 128K): **129.9k (`0.06s`) / 437.7k (`0.07s`) / 762.1k (`0.09s`) / 1.24M tok/s (`0.11s`)**
- **Distribution Fidelity (55,671 tokens)**: Short **1.32908** · Long 32K **0.61526** · Overall **0.92562 nats** (`non_finite = 0`)
- **Long-Context 2-Hop Needles (16K / 32K / 64K / 128K)**: **24/24 (100.0%)**
- **RigMark Quality**: **10/12** tasks passed (4/4 coding, 3/3 tool-use, 3/3 evidence/retrieval)

## Layout

```
src/            Rust std server, batch scheduler, tokenizer, prefix cache, adaptive depth, cascade CLI
cuda/           CUDA engine, step_batch (QSA Split-K + sparse QSA), multi-slot batch kernels
cuda/vendor/    Blackwell NVFP4 Dense/HC/MoE (tfk_live.cu), DFlash2 A4, A4 QMM, fused GDN/HC
scripts/        Production launch script (serve_spark1.sh)
results/        Benchmark receipts
tools/          Offline verification & golden utilities
```
