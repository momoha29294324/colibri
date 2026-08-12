#!/bin/sh
# Rebuild the frozen Qwen3 MoE ACCEL8 checkpoint on Apple Silicon.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
C_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OMP_PREFIX=$(brew --prefix libomp)
OUTPUT=${1:-qwen3moe-accel8}

test "$(uname -s)" = "Darwin" || {
  echo "error: ACCEL8 is specialized for macOS/Apple Silicon" >&2
  exit 1
}
test "$(uname -m)" = "arm64" || {
  echo "error: ACCEL8 expects Apple Silicon (arm64)" >&2
  exit 1
}
test -f "$OMP_PREFIX/include/omp.h" || {
  echo "error: libomp headers not found; install Homebrew libomp" >&2
  exit 1
}

cd "$C_DIR"
clang -O3 \
  -Xclang -fopenmp \
  -I"$OMP_PREFIX/include" \
  -Wall -Wextra \
  -Wno-unused-parameter \
  -Wno-misleading-indentation \
  -Wno-unused-function \
  qwen3moe-accel8.FROZEN.c \
  -o "$OUTPUT" \
  -lm \
  -L"$OMP_PREFIX/lib" \
  -lomp \
  -framework Accelerate

echo "built: $OUTPUT"
