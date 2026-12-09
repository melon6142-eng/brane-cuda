# qwen4-rs

Pure Rust `std` + CUDA `sm_121a` inference engine for **Qwen4-35B-A3B** (`RadixArk/Qwen4-35B-A3B-NVFP4`) on NVIDIA DGX Spark (`GB10`, SM-121a Blackwell, 128 GB unified LPDDR5X).

- **Zero-crate Rust runtime**: hand-written Rust `std` HTTP/SSE OpenAI-compatible server (`src/serve.rs`), continuous batching + SRPT chunked prefill scheduler (`src/generate.rs`), device prefix cache, and single `build.rs` invoking `nvcc` (`sm_121a`).
- **Native Blackwell NVFP4 (`mma.sync.aligned.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`)**:
  - **Routed MoE experts**: W4A4 (`--moe-mode w4a4 --fp8-act`) across all 40 layers.
  - **All 160 Dense projections (`QWEN4_DENSE_NVFP4=2`)**: 16-element `UE4M3` block scales + nonlinear `E2M1` + per-row weight scales (`756.29 MiB`) for `M <= 64`, seamlessly falling back to selective FP8/BF16 Tensor Core GEMMs on large prefill tiles.
  - **All 80 Hyper-Connection blocks (`QWEN4_HC_NVFP4=1`, `M <= 64`)**: 4-kernel fused NVFP4 pipeline (`hc_combine_norm_nvfp4_k` ? `hc_down_nvfp4_w4a4_k` ? `hc_down_reduce_nvfp4_k` ? `hc_up_mix_nvfp4_w4a4_k`, `188.21 MiB`).
- **Attention, GDN & LM Head**:
  - **QSA FlashDecoding Split-K (`QWEN4_QSA_SPLITS=8`)**: sequence-split GQA-8 FlashDecoding + exact online-softmax merge saturating all 48 GB10 SMs at low decode `M`, paired with vectorized sparse QSA over 131K context.
  - **BF16 Gated DeltaNet (GDN)**: fused multi-slot conv/gate/temporal/replay CUDA kernels (`--ssm-dtype bf16`).
  - **Full 248,320-vocab Affine-4 LM Head (`--lm-head a4`)**: full multilingual token coverage (including Korean/CJK) with fused `f32_to_bf16_and_group_sums_k` quantization and GPU-resident Embedding/PLE gather (`QWEN4_PLE_GPU=1`).
- **DFlash2 Speculative Decoding (`--spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn`)**:
  - CUDA-graph-captured batched draft rounds, register-only unrolled Top-16 selection (`topk_bf_span_part_k`), 8-warp vectorized `uint4` tree/chain walk (`walk_k_batch_dev`), and adaptive speculative depth (`--adaptive-depth`).

## Build & Test

Requirements: `nvcc` (CUDA 13.x with `sm_121a`), `ar`, Rust 1.78+ (no external Cargo crates). Third-party Apache-2.0 kernel/header attributions are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```bash
cd /home/tt/src/qwen4-rs
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo build --release
cargo test --release   # 36/36 unit tests
```

## Production Launch (DGX Spark / GB10, port 8000)

```bash
./scripts/serve_spark1.sh
```

Equivalent explicit command:

```bash
QWEN4_DENSE_A4=0 QWEN4_DENSE_NVFP4=2 QWEN4_DENSE_NVFP4_MAX_M=64 \
QWEN4_HC_NVFP4=1 QWEN4_LM_NVFP4=0 QWEN4_PLE_GPU=1 \
QWEN4_QSA_RADIX=0 QWEN4_QSA_SPLITS=8 QWEN4_DF_SPAN_SEGS=8 \
./target/release/qwen4-rs serve \
  --model /home/tt/models/Qwen4-35B-A3B-NVFP4 \
  --dense fp8-selective --host 0.0.0.0 --port 8000 \
  --max-batch 12 --slot-max-seq 135168 --cuda-graph \
  --moe-mode w4a4 --fp8-act --ssm-dtype bf16 \
  --spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn \
  --ple-ram --prefix-cache-gb 4 --prefill-chunk 8192 \
  --adaptive-depth --lm-head a4
```

## Verified SparkModelBench v5 Receipt (`1x NVIDIA DGX Spark GB10`)

Full 7-lane receipt stored in [`results/sparkmodelbench-v5/CARD.md`](results/sparkmodelbench-v5/CARD.md) and [`results/sparkmodelbench-v5/rigmark.card.txt`](results/sparkmodelbench-v5/rigmark.card.txt):

- **Single-Stream Decode (15/15 RigMark gates)**:
  - **Prose**: **101.04 tok/s** (`99.8?102.1 tok/s`, 5/5)
  - **Code**: **165.75 tok/s** (`153.0?169.2 tok/s`, 5/5)
  - **Structured JSON**: **228.84 tok/s** (`196.1?247.1 tok/s`, 5/5)
- **Concurrent Code Generation**: **C1 146.60** ? **C2 206.00** ? **C4 259.94** ? **C8 317.82 tok/s** (peak `342.1 tok/s`)
- **Staggered C4**: **24.70 s** median wall (`0.50 s` longest visible gap, 4/4 full streams)
- **Prefill (8K / 32K / 64K / 128K)**:
  - Cold: **5,090 / 4,940 / 4,754 / 4,417 tok/s**
  - Warm prefix-cache replay (8K / 32K / 64K): **109.1k (`0.07s`) / 374.0k (`0.09s`) / 673.0k tok/s (`0.10s`)**
- **Distribution Fidelity (55,671 tokens)**: Short **1.32908** ? Long 32K **0.61468** ? Overall **0.92529 nats** (`non_finite = 0`)
- **Long-Context 2-Hop Needles (16K / 32K / 64K / 128K)**: **24/24 (100.0%)**
- **RigMark Quality**: **9/12** tasks passed

## Layout

```
src/            Rust std server, batch scheduler, tokenizer, prefix cache, adaptive depth, cascade CLI
cuda/           CUDA engine, step_batch (QSA Split-K + sparse QSA), multi-slot batch kernels
cuda/vendor/    Blackwell NVFP4 Dense/HC/MoE (tfk_live.cu), DFlash2 A4, A4 QMM, fused GDN/HC
scripts/        Production launch script (serve_spark1.sh)
results/        Benchmark receipts (sparkmodelbench-v5/)
tools/          Offline verification & golden utilities
```
