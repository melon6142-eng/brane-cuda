# qwen4-rs

Pure Rust `std` + CUDA `sm_121a` inference engine for **Qwen4-35B-A3B** (NVFP4 / selective-FP8 quantisation) on NVIDIA DGX Spark (SM-121a / Blackwell).

- **Runtime**: hand-written Rust `std` (no external crates). The build is a single `build.rs` that invokes `nvcc` (default target `sm_121a`, override with `QWEN4_ARCH`) and archives `cuda/kernels.cu` + selected `cuda/vendor/*.cu` into a static lib that Rust links at build time.
- **Model**: 40 layers (Qwen4 Gated DeltaNet / GDN + QSA + PLE), 248,320-token vocab, BF16 KV cache. BF16 residual stream (Sprint 3B), selective FP8 dense matmuls, W4A4 (`--moe-mode w4a4`) routed MoE experts, BF16 SSM temporal state.
- **Speculative decoding**: DFlash2 (`--spec dflash2`, default `a4-all`, span 1, tap `next_attn`), with MTP (`--spec mtp`) and N-gram (`--spec ngram`) fallbacks; **adaptive depth** (`--adaptive-depth`) and EMA-based depth control (`QWEN4_EMA_BETA`), plus recurrent-depth looping (`--loop-depth`).
- **Prefix cache**: device-side prefix reuse keyed on SRPT prefill chunks (`--prefix-cache-gb`).
- **Adaptive depth**: chained EMA draft/write-out (`QWEN4_ADAPT_V1`, `QWEN4_ADAPT_VROW`, `QWEN4_ADAPT_DRAFT`).
- **Sprint 3B additions**: BF16 residual-stream tile path for prefill (`M > 64`) guarded by `QWEN4_HC_BF16` (default 1) and `QWEN4_HC_TILE` (default 512); 8-bit radix Select Top-K in QSA (`QWEN4_QSA_RADIX`, default 1) with per-span profile split (`QWEN4_SUBPROFILE=1` → `qsa-idx-score` / `qsa-topk` / `qsa-attention`); QSA attention 3-mode dispatch (`QWEN4_QSA_ATTN_PIPE`, default 0 = existing fused kernel). Idle/loop/decode paths (`M <= 64`) and CUDA-graph capture remain 100% FP32.

## Build

Requirements: `nvcc` (CUDA 13.x) with `sm_121a` support, `ar`, Rust 1.78+ (no cargo dependencies). TensorFold Apache-2.0 headers (commit `c05d9ff3`, ref tree read at compile time, unmodified) are noted in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

```bash
cd /home/tt/src/qwen4-rs
env PATH=/home/tt/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  cargo build --release
```

Runtime tests: `cargo test` (23/23).

## Sprint 3B launch command (winning config, port 8000)

```bash
QWEN4_DECODE_PREFILL_CHUNK=3072 QWEN4_DECODE_ROUNDS=4 \
QWEN4_ADAPT_V1=21.9 QWEN4_ADAPT_VROW=1.0 QWEN4_ADAPT_DRAFT=2.7 QWEN4_EMA_BETA=0.65 \
nohup target/release/qwen4-rs serve \
  --model /home/tt/models/Qwen4-35B-A3B-NVFP4 --dense fp8-selective \
  --host 0.0.0.0 --port 8000 --max-batch 16 --slot-max-seq 135168 \
  --cuda-graph --moe-mode w4a4 --fp8-act --ssm-dtype bf16 \
  --spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn \
  --ple-ram --prefix-cache-gb 6 --prefill-chunk 4096 --adaptive-depth --lm-head fp8 \
  > /tmp/p27_final.log 2>&1 &
```

`--lm-head fp8` is the winning decode head (no A4 head on the box); enable prefix cache with `--prefix-cache-gb` (>0) to reuse SRPT chunks. Optional env: `QWEN4_QSA_CUBLAS=1` (not adopted; slower at 32K/131K), `QWEN4_SUBPROFILE=1` (per-span timing), `QWEN4_HC_BF16=0` (disable bf16 prefill stream), `QWEN4_HC_TILE=<64..1024>`.

## Layout

```
src/            Rust std sources (serve, generate, scheduler, tokenizer, prefix_cache, adaptive_depth)
cuda/           CUDA kernels (engine, step_batch, gdn/qsa/gemm/lm_head, loop)
cuda/vendor/    vendored TensorFold + hand-tuned kernels (see THIRD_PARTY_NOTICES.md)
tools/          offline golden-generator / harness utilities
results/        kept *.md reports (logs/jsonl excluded from git)
```

## Measured (Sprint 3B, Spark1)

- Fidelity: short 1.3269 / long_32k 0.6183 nats, `non_finite = 0` (deadband 0.015 vs 3A anchors)
- Needles: 24/24 (16K / 32K / 65K / 131K)
- Prefill cold: 8K ≈ 4,382 · 32K ≈ 4,252 · 65K ≈ 4,110 · 131K ≈ 3,845 tok/s
- C4 (Low): median wall 29.91 s (3A baseline 32.03 s)
