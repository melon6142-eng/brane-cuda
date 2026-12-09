# Qwen4-35B-A3B on AMD Strix Halo (`gfx1151`) — HIP Serving Guide

Pure Rust + custom RDNA 3.5 (`gfx1151`) HIP kernels for serving **Qwen4-35B-A3B** with 1-layer official MTP speculative decoding (G3/G4 mixed precision, lossless target verification), OpenAI-compatible `/v1/chat/completions` + MCP tool calling, real-time SSE streaming, and **4-slot × 131K concurrent context** (~16.6 GiB total resident memory).

## 1. Prerequisites

- **GPU**: AMD Radeon 8060S / Ryzen AI Max+ (Strix Halo, `gfx1151`, 40 CUs, unified memory >= 32 GiB recommended; 64-128 GiB for full 4 x 131K serving)
- **ROCm**: ROCm 6.x / 7.x with `clang++` (AMDGPU target) and `libhipblaslt.so`
- **Rust**: `cargo` / `rustc` 1.78+
- **GPU Clock (recommended for peak throughput)**: set `/sys/class/drm/card1/device/power_dpm_force_performance_level` to `high` (adjust `card1` to match your Radeon 8060S DRM card index).

## 2. Model Files

Prepare the packed `.q4h` weights and tokenizer (or place the base model on `/dev/shm` for fast startup):

| File | Default Path | Description |
|---|---|---|
| Base model | `/dev/shm/qwen4-g34mix.q4h` | Qwen4-35B-A3B G3/G4 mixed pack (`15.56 GiB`) |
| MTP draft model | `/models/qwen4-mtp-1207-g4.q4h` | Official 1-layer MTP speculative draft head (`462 MiB`, repacked to G3 LM head at load by default) |
| Tokenizer & PLE | `/models/Qwen4-35B-A3B-NVFP4/tiktoken.model` | Qwen4 tiktoken vocabulary (its parent directory is also auto-checked for Layer 1 PLE tables, or override via `--ple-dir` / `QWEN4_PLE_DIR`) |

### Packing `.q4h` from Safetensors

If you have the original Qwen4-35B-A3B safetensors directory instead of pre-packed `.q4h` files, pack it with the included Rust CLI:

```bash
cargo run --release --bin qwen4_pack -- \
  --in /path/to/Qwen4-35B-A3B-NVFP4 \
  --out /path/to/qwen4.q4h
```

All paths can be overridden via environment variables or CLI flags.

## 3. Quickstart (Build & Serve)

```bash
git clone -b rocm-gfx1151 https://github.com/melon6142-eng/qwen4-rs.git
cd qwen4-rs

# 1. Compile gfx1151 HIP kernels (.hsaco) and release binary
./scripts/build_hip_gfx1151.sh

# 2. Launch 4-slot x 131K concurrent OpenAI + MCP server on port 8732
./scripts/serve_strix_halo.sh
```

Override defaults with environment variables:

```bash
QWEN4_Q4H=/path/to/qwen4-g34mix.q4h \
QWEN4_MTP=/path/to/qwen4-mtp-1207-g4.q4h \
QWEN4_TOK=/path/to/tiktoken.model \
QWEN4_PLE_DIR=/path/to/Qwen4-35B-A3B-NVFP4 \
PORT=8732 SLOTS=4 MAX_SEQ=131072 DRAFT_VOCAB=49152 \
./scripts/serve_strix_halo.sh
```

### Run as a Persistent Background Service (`systemd --user`)

```bash
systemd-run --user --unit=qwen4-hip-8732 --same-dir \
  -E DRAFT_VOCAB=49152 \
  ./target/release/qwen4_hip \
  --q4h /dev/shm/qwen4-g34mix.q4h \
  --mtp /models/qwen4-mtp-1207-g4.q4h \
  --tokenizer /models/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --max-seq 131072 --slots 4 --serve 8732

# Check status and logs
systemctl --user status qwen4-hip-8732.service
journalctl --user -u qwen4-hip-8732.service -f
```

## 4. OpenAI-Compatible API & Concurrency

The server binds `0.0.0.0:<PORT>` with a multi-threaded HTTP acceptor and a GPU round-robin MTP scheduler across `--slots` independent `HipGraphExec` + KV/MTP/PLE states:

- `GET /health` — returns `{"status":"ok","engine":"qwen4_hip","slots":4,"max_seq":131072,"mtp":true}`
- `GET /v1/models` — exposes model ID `qwen4-35b-a3b`
- `POST /v1/chat/completions` — supports `stream: true` (UTF-8 safe real-time SSE token streaming), `stream: false`, `tools` / `tool_choice` (OpenAI & MCP tool call format), `max_tokens`, and `temperature`

Point any OpenAI-compatible client or harness at:

- **Base URL**: `http://<host>:8732/v1`
- **Model**: `qwen4-35b-a3b`

Example JSON payload for `POST /v1/chat/completions`:

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "Write a thread-safe LRU cache in Rust."}],
  "max_tokens": 512,
  "stream": true
}
```

## 5. CLI Flags & Environment Variables

### `qwen4_hip` CLI Flags

```text
qwen4_hip --q4h <model.q4h>
          [--mtp <mtp.q4h>]
          [--tokenizer <tiktoken.model>]
          [--ple-dir <model_dir>]
          [--max-seq 131072]
          [--slots 4]
          [--serve 8732]
          [--prompt "..."]
          [--tokens 64]
          [--no-spec]
```

### Key Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `DRAFT_VOCAB` | `248320` (full) | Truncates MTP draft LM head vocabulary for faster drafting (`49152` recommended for English/code; unset or `248320` for multilingual/Korean). Target verification always uses the full 248K vocabulary (lossless). |
| `QWEN4_PLE_DIR` | tokenizer parent dir | Directory containing Layer 1 PLE n-gram tables (optional; auto-detected from `--tokenizer` parent directory). |
| `NO_G3_DRAFT_LM` | unset (`0`) | Set to `1` to keep the MTP draft LM head in G4 instead of repacking to G3 at load time. |
| `HIP_ARCH` | `gfx1151` | Target AMDGPU architecture passed to `clang++` in `build_hip_gfx1151.sh`. |
| `HIP_CLANG` | auto-detected | Explicit path to ROCm `clang++` binary. |

## 6. Verified Benchmarks (Strix Halo `gfx1151`, 40 CUs, Clock `high`)

Measured with `/dev/shm/qwen4-g34mix.q4h` (`15.56 GiB`) + official 1-layer MTP speculative decoding (`verify` ~19.7 ms/round, `lm_head` fused persistent argmax 1.23 ms / 206.5 GB/s effective). Every run was verified for coherent, lossless output:

| Workload | Tokens | Draft Vocab | Avg Accept | Throughput |
|---|---:|---:|---:|---:|
| C Doubly Linked List | 512 | 49,152 | 3.61 | **164.3 tok/s** |
| Rust Quicksort | 320 | 65,536 | 3.31 | **148.0 tok/s** |
| Rust Binary Search Tree | 512 | 65,536 | 3.23-3.30 | **144.9-147.1 tok/s** |
| Python Thread-Safe TTL LRU Cache | 512 | 49,152 | 3.00 | **135.5 tok/s** |
| English Technical Prose | 320 | 65,536 | 2.40 | **106.8 tok/s** |
| Korean Technical Explanation | 320 | 248,320 (full) | 2.11 | **88.3 tok/s** |

### CLI Benchmark Command

```bash
DRAFT_VOCAB=49152 ./target/release/qwen4_hip \
  --q4h /dev/shm/qwen4-g34mix.q4h \
  --mtp /models/qwen4-mtp-1207-g4.q4h \
  --tokenizer /models/Qwen4-35B-A3B-NVFP4/tiktoken.model \
  --prompt "Implement a complete doubly linked list in C with insert, delete, and reverse." \
  --tokens 512
```
