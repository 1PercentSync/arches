#!/usr/bin/env bash
# M2.4d: run the mma data test kernel on the simulator with 1, 2 and 4 matrix engines per TM. Every run must
# leave bit-exact D (check-mma-data.py); the cycle count must not grow with more engines, and the run with
# more engines must actually use them. Extra arguments go to the simulator runs (e.g. --config-dir).
#
#   scripts/m2/m2-4d-mma-engines.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-4d-mma-engines}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
SIM_ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS" "$@")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-data-test
if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi

ok=1; previous=""
for ENGINES in 1 2 4; do
    RUN="$OUT/engines-$ENGINES"; mkdir -p "$RUN"
    ( cd "$RUN" && "$BIN" "${SIM_ARGS[@]}" --mma-engines="$ENGINES" --kernel-path="$KERNEL_DIR/mma-data-test" > run.log 2>&1 )
    "${PYTHON[@]}" "$ROOT/scripts/m2/check-mma-data.py" "$RUN/arches-out.png" --log "$RUN/run.log" > "$RUN/check.log" 2>&1 || ok=0
    cycles=$(grep -m1 "^Cycles:" "$RUN/run.log" | awk '{print $2}')
    busy=$(grep -m1 "^MMA engines:" "$RUN/run.log" | sed 's/.*at most \([0-9]*\) busy.*/\1/')
    echo "engines $ENGINES: cycles $cycles, at most $busy busy in one TM, data check $(tail -n 1 "$RUN/check.log")"
    if [ -n "$previous" ] && [ "$cycles" -gt "$previous" ]; then echo "  cycles grew with more engines"; ok=0; fi
    if [ "$busy" -gt "$ENGINES" ]; then echo "  more engines busy than exist"; ok=0; fi
    previous=$cycles
done
[ "$busy" -gt 1 ] || { echo "the 4-engine run never had two engines busy at once"; ok=0; }
if [ "$ok" = 1 ]; then echo "M2.4d ENGINE TEST PASS"; else echo "M2.4d ENGINE TEST FAIL"; exit 1; fi
