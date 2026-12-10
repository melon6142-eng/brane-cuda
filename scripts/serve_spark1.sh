#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
export QWEN4_MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-NVFP4}"
MODEL_DIR="$QWEN4_MODEL_DIR"
if [ -z "${BRANE_DFLASH_MANIFEST:-}" ] && [ -f "$HOME/models/dflash2_manifest.tsv" ]; then
  export BRANE_DFLASH_MANIFEST="$HOME/models/dflash2_manifest.tsv"
fi
PORT="${QWEN4_PORT:-8000}"
MAX_BATCH="${QWEN4_MAX_BATCH:-12}"
PREFIX_CACHE_GB="${QWEN4_PREFIX_CACHE_GB:-4}"

export QWEN4_DENSE_A4=0
export QWEN4_DENSE_NVFP4=2
export QWEN4_DENSE_NVFP4_MAX_M=64
export QWEN4_HC_NVFP4=1
export QWEN4_LM_NVFP4=0
export QWEN4_PLE_GPU=1
export QWEN4_QSA_RADIX=0
export QWEN4_QSA_SPLITS="${QWEN4_QSA_SPLITS:-8}"
export QWEN4_DF_SPAN_SEGS="${QWEN4_DF_SPAN_SEGS:-8}"
export QWEN4_HC_TILE="${QWEN4_HC_TILE:-512}"
export QWEN4_QSA_ATTN_PIPE="${QWEN4_QSA_ATTN_PIPE:-0}"
export BRANE_PREFIX_MAX_SAVE_TOKENS="${BRANE_PREFIX_MAX_SAVE_TOKENS:-135168}"

exec "$REPO_DIR/target/release/qwen4-rs" serve \
  --model "$MODEL_DIR" \
  --dense fp8-selective --host 0.0.0.0 --port "$PORT" \
  --max-batch "$MAX_BATCH" --slot-max-seq 135168 --cuda-graph \
  --moe-mode w4a4 --fp8-act --ssm-dtype bf16 \
  --spec dflash2 --dflash-mode a4-all --dflash-span 1 --dflash-tap next_attn \
  --ple-ram --prefix-cache-gb "$PREFIX_CACHE_GB" --prefill-chunk 8192 \
  --adaptive-depth --lm-head a4
