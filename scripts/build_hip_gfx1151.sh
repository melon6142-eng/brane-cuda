#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ARCH="${HIP_ARCH:-gfx1151}"

# Auto-detect ROCm LLVM clang++ (supports system ROCm or Python rocm_sdk_core venvs)
if [[ -n "${HIP_CLANG:-}" ]]; then
  CLANG="$HIP_CLANG"
elif [[ -x /opt/rocm/llvm/bin/clang++ ]]; then
  CLANG="/opt/rocm/llvm/bin/clang++"
elif command -v amdclang++ >/dev/null 2>&1; then
  CLANG="$(command -v amdclang++)"
else
  CLANG="$(find /opt/rocm* "$HOME/.venvs" -maxdepth 6 -path "*/llvm/bin/clang++" 2>/dev/null | head -n 1 || true)"
fi

if [[ -z "${CLANG:-}" || ! -x "$CLANG" ]]; then
  echo "ERROR: ROCm clang++ not found. Set HIP_CLANG=/path/to/llvm/bin/clang++" >&2
  exit 1
fi

echo "[build] Compiling hip/qwen4_core_gfx1151.hip -> hip/qwen4_core_gfx1151.hsaco (arch=$ARCH)"
"$CLANG" -x hip --offload-arch="$ARCH" --cuda-device-only -nogpuinc -O3 -ffast-math \
  -c hip/qwen4_core_gfx1151.hip -o hip/qwen4_core_gfx1151.hsaco

echo "[build] Building release binary: target/release/qwen4_hip"
cargo build --release --bin qwen4_hip
echo "[build] Done: $ROOT_DIR/target/release/qwen4_hip"
