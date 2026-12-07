#!/usr/bin/env bash
# M2.4c: build the mma ordering test kernel and run it three times:
#   simulator, --mma-write-ack=1 (default)  -> check-mma-order.py must PASS
#   native (host reference)                 -> must PASS
#   simulator, --mma-write-ack=0            -> must FAIL: proves the test sees stale copies without acknowledgements
# Extra arguments go to the simulator runs only (e.g. --config-dir).
#
#   scripts/m2/m2-4c-mma-order.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-4c-mma-order}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT/ack" "$OUT/no-ack" "$OUT/native"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# 128x128 framebuffer: statuses in the first 64 pixels, then 7 work items of 8 KB each.
ARGS=(--scene-name=cornell-box --framebuffer-width=128 --framebuffer-height=128 --dataset-dir="$DATASETS")
SIM_ARGS=("${ARGS[@]}" "$@")   # simulator-only options such as --config-dir

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-order-test
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_MMA_ORDER=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native/native-mma-order-test" -lpthread

( cd "$OUT/ack" && "$BIN" "${SIM_ARGS[@]}" --mma-write-ack=1 --kernel-path="$KERNEL_DIR/mma-order-test" > run.log 2>&1 )
( cd "$OUT/no-ack" && "$BIN" "${SIM_ARGS[@]}" --mma-write-ack=0 --kernel-path="$KERNEL_DIR/mma-order-test" > run.log 2>&1 )
( cd "$OUT/native" && ./native-mma-order-test "${ARGS[@]}" > native.log 2>&1 )
grep -E "^Cycles:|^MMA engine" "$OUT/ack/run.log" "$OUT/no-ack/run.log" || true

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
CHECK="$ROOT/scripts/m2/check-mma-order.py"
ok=1
"${PYTHON[@]}" "$CHECK" "$OUT/ack/arches-out.png" || ok=0
"${PYTHON[@]}" "$CHECK" "$OUT/native/trax_out.png" || ok=0
if "${PYTHON[@]}" "$CHECK" "$OUT/no-ack/arches-out.png"; then
    echo "negative control: write-ack 0 unexpectedly passed, so the test cannot see stale copies"; ok=0
else
    echo "negative control: write-ack 0 fails as expected"
fi
if [ "$ok" = 1 ]; then echo "M2.4c ORDER TEST PASS"; else echo "M2.4c ORDER TEST FAIL"; exit 1; fi
