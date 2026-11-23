#!/usr/bin/env bash
# M1 Phase 4: build the denoiser arguments test kernel, run it on the simulator and natively, and check
# that both saw the same configuration, tokens and weights. Extra arguments go to both runs.
#
#   scripts/m1/phase4-args.sh [OUT_DIR] [RES] [--den-channels=64 ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-args}"
RES="${2:-320}"
shift $(( $# < 2 ? $# : 2 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
ARGS=(--scene-name=cornell-box --framebuffer-width="$RES" --framebuffer-height="$RES" --dataset-dir="$DATASETS" "$@")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/den-args-test
mkdir -p "$OUT"
( cd "$OUT" && "$BIN" "${ARGS[@]}" --kernel-path="$KERNEL_DIR/den-args-test" > run.log 2>&1 )
grep -E "^Cycles:" "$OUT/run.log" || true

g++ -std=c++20 -O2 -march=native -w -DTRAX_KERNEL_TEST_DEN_ARGS=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-den-args-test" -lpthread
( cd "$OUT" && ./native-den-args-test "${ARGS[@]}" > native.log 2>&1 )
if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
"${PYTHON[@]}" "$ROOT/scripts/m1/check-den-args.py" "$OUT/arches-out.png" "$OUT/trax_out.png"
