#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${QWEN4_HIP_BIN:-$ROOT_DIR/target/release/qwen4_hip}"

MODEL="${QWEN4_Q4H:-/dev/shm/qwen4-g34mix.q4h}"
MTP="${QWEN4_MTP:-/models/qwen4-mtp-1207-g4.q4h}"
TOKENIZER="${QWEN4_TOK:-/models/Qwen4-35B-A3B-NVFP4/tiktoken.model}"
PORT="${PORT:-8732}"
SLOTS="${SLOTS:-4}"
MAX_SEQ="${MAX_SEQ:-131072}"
export DRAFT_VOCAB="${DRAFT_VOCAB:-49152}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: $BIN not found. Run ./scripts/build_hip_gfx1151.sh first." >&2
  exit 1
fi

echo "[serve] Starting qwen4_hip on 0.0.0.0:$PORT (slots=$SLOTS, max_seq=$MAX_SEQ, DRAFT_VOCAB=$DRAFT_VOCAB)"
exec "$BIN" \
  --q4h "$MODEL" \
  --mtp "$MTP" \
  --tokenizer "$TOKENIZER" \
  --slots "$SLOTS" \
  --max-seq "$MAX_SEQ" \
  --serve "$PORT"
