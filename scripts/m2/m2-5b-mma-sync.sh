#!/usr/bin/env bash
# M2.5b: build the mma synchronisation test kernel and run it on the simulator and natively. Producers issue mma
# without waiting and go straight into a barrier; consumers (often on other TMs) read D after it. D must be
# bit-exact for every item; on the simulator some items must cross TMs and some unsynchronised reads must still
# see the old D. Extra arguments go to the simulator run only (e.g. --config-dir).
#
#   scripts/m2/m2-5b-mma-sync.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-5b-mma-sync}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT/sim" "$OUT/native"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# 256x256 framebuffer: 64 items of 4 KB.
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS")
SIM_ARGS=("${ARGS[@]}" "$@")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-sync-test
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_MMA_SYNC=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native/native-mma-sync-test" -lpthread
( cd "$OUT/sim" && "$BIN" "${SIM_ARGS[@]}" --kernel-path="$KERNEL_DIR/mma-sync-test" > run.log 2>&1 )
( cd "$OUT/native" && ./native-mma-sync-test "${ARGS[@]}" > native.log 2>&1 )
grep -E "^Cycles:|^Barriers:|^MMA requests" "$OUT/sim/run.log" || true

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
ok=1
"${PYTHON[@]}" "$ROOT/scripts/m2/check-mma-sync.py" "$OUT/sim/arches-out.png" --simulator || ok=0
"${PYTHON[@]}" "$ROOT/scripts/m2/check-mma-sync.py" "$OUT/native/trax_out.png" || ok=0
if [ "$ok" = 1 ]; then echo "M2.5b SYNC TEST PASS"; else echo "M2.5b SYNC TEST FAIL"; exit 1; fi
