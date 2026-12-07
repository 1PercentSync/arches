#!/usr/bin/env bash
# M2.7c: scratchpad data passed between threads of one TM through tm_barrier (and once through the global
# barrier). Builds the tm-barrier test kernel and runs it on the simulator (--max-threads=4: 64 TPs x 4 threads
# per TM, every thread with a partner) and natively; check-tm-barrier.py recomputes what every partner wrote and,
# for the simulator, the tm_barrier and barrier counts and that barriers waited for scratchpad store acks.
# Extra arguments go to the simulator run only (e.g. --config-dir).
#
#   scripts/m2/m2-7c-tm-barrier.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-7c-tm-barrier}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT/sim" "$OUT/native"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/tm-barrier-test
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_TM_BARRIER=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native/native-tm-barrier-test" -lpthread
( cd "$OUT/sim" && "$BIN" "${ARGS[@]}" --max-threads=4 "$@" --kernel-path="$KERNEL_DIR/tm-barrier-test" > run.log 2>&1 )
( cd "$OUT/native" && ./native-tm-barrier-test "${ARGS[@]}" > native.log 2>&1 )
grep -E "^Cycles:|^TM barriers|^Barriers|^Barrier store" "$OUT/sim/run.log" || true

if command -v uv >/dev/null 2>&1; then PYTHON=(uv run -q --with pillow python3 -I); else PYTHON=(python3 -I); fi
ok=1
"${PYTHON[@]}" "$ROOT/scripts/m2/check-tm-barrier.py" "$OUT/sim/arches-out.png" --log "$OUT/sim/run.log" || ok=0
"${PYTHON[@]}" "$ROOT/scripts/m2/check-tm-barrier.py" "$OUT/native/trax_out.png" || ok=0
if [ "$ok" = 1 ]; then echo "M2.7c TM BARRIER TEST PASS"; else echo "M2.7c TM BARRIER TEST FAIL"; exit 1; fi
