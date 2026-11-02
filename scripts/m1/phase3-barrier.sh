#!/usr/bin/env bash
# M1 Phase 3: build the barrier test kernel, run it on the simulator and check the result.
#
#   scripts/m1/phase3-barrier.sh [OUT_DIR] [RES]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase3}"
RES="${2:-256}"
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c "import PIL" || { echo "Install Pillow for $PYTHON before running this test." >&2; exit 1; }

make -C "$ROOT/src/trax-kernel" riscv/barrier-test
mkdir -p "$OUT"
( cd "$OUT" && "$BIN" --scene-name=cornell-box --framebuffer-width="$RES" --framebuffer-height="$RES" \
    --dataset-dir="$DATASETS" --kernel-path="$ROOT/src/trax-kernel/riscv/barrier-test" > run.log 2>&1 )
grep -E "^Cycles:|^Barriers|^Barrier wait" "$OUT/run.log" || true
echo "simulator:"; "$PYTHON" -I "$ROOT/scripts/m1/check-barrier.py" "$OUT/arches-out.png"

# Same test on the native build of the kernel (std::thread + mutex barrier).
g++ -std=c++20 -O2 -march=native -w -DTRAX_KERNEL_TEST_BARRIER=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-barrier-test" -lpthread
( cd "$OUT" && ./native-barrier-test --scene-name=cornell-box --framebuffer-width="$RES" --framebuffer-height="$RES" --dataset-dir="$DATASETS" > native.log 2>&1 )
echo "native:"; "$PYTHON" -I "$ROOT/scripts/m1/check-barrier.py" "$OUT/trax_out.png"
