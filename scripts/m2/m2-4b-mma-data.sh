#!/usr/bin/env bash
# M2.4b: build the mma data test kernel, run it on the simulator and natively, and check that every D the
# matrix unit wrote equals contract v1 bit for bit (computed independently in Python) and equals the native
# run (host reference). Extra arguments go to the simulator runs only (e.g. --config-dir).
#
#   scripts/m2/m2-4b-mma-data.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-4b-mma-data}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# 256x256 framebuffer: statuses in the first 64 pixels, then 31 work items of 8 KB each.
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS")
SIM_ARGS=("${ARGS[@]}" "$@")   # simulator-only options such as --config-dir

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-data-test
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_MMA_DATA=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-mma-data-test" -lpthread

( cd "$OUT" && "$BIN" "${SIM_ARGS[@]}" --kernel-path="$KERNEL_DIR/mma-data-test" > run.log 2>&1 )
grep -E "^Cycles:|^MMA " "$OUT/run.log" || true
( cd "$OUT" && ./native-mma-data-test "${ARGS[@]}" > native.log 2>&1 )

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
"${PYTHON[@]}" "$ROOT/scripts/m2/check-mma-data.py" "$OUT/arches-out.png" "$OUT/trax_out.png" --log "$OUT/run.log"
