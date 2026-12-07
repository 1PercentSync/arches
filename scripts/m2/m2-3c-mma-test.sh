#!/usr/bin/env bash
# M2.3c: build the mma test kernel, run it on the simulator with two matrix-unit latencies, and check every
# returned status, the unit's counters, that mma_wait really waits for the latency, and the encoding of
# every mma in the kernel binary. Extra arguments go to both simulator runs.
#
#   scripts/m2/m2-3c-mma-test.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-3c-mma-test}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# 32x32 framebuffer: 64 pixels of matrices, then 11 statuses for each of 87 work items.
ARGS=(--scene-name=cornell-box --framebuffer-width=32 --framebuffer-height=32 --dataset-dir="$DATASETS" \
    --mma-max-m=64 --mma-max-n=64 --mma-max-k=64 "$@")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-test
"${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}" -d "$KERNEL_DIR/mma-test" > "$OUT/mma-test.dump"

for LATENCY in 1 1001; do
    mkdir -p "$OUT/latency-$LATENCY"
    ( cd "$OUT/latency-$LATENCY" && "$BIN" "${ARGS[@]}" --mma-latency="$LATENCY" --kernel-path="$KERNEL_DIR/mma-test" > run.log 2>&1 )
    grep -E "^Cycles:|^MMA " "$OUT/latency-$LATENCY/run.log" || true
done

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
"${PYTHON[@]}" "$ROOT/scripts/m2/check-mma-test.py" "$OUT/latency-1" "$OUT/latency-1001" 1 1001 "$OUT/mma-test.dump"
