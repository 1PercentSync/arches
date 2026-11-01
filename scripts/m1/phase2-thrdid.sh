#!/usr/bin/env bash
# M1 Phase 2: build the thrdid test kernel, run it on the simulator and check every hardware
# thread reports a valid, unique identity. Machine shape defaults to the RTX 2080 preset.
#
#   scripts/m1/phase2-thrdid.sh [OUT_DIR] [NUM_TMS NUM_TPS NUM_THREADS]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase2}"
TMS="${2:-46}"; TPS="${3:-64}"; THREADS="${4:-8}"
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"

make -C "$ROOT/src/trax-kernel" riscv/thrdid-test
mkdir -p "$OUT"
( cd "$OUT" && "$BIN" --scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 \
    --dataset-dir="$DATASETS" --kernel-path="$ROOT/src/trax-kernel/riscv/thrdid-test" > run.log 2>&1 )
grep -E "^Cycles:" "$OUT/run.log"
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-thrdid.py" "$OUT/arches-out.png" "$TMS" "$TPS" "$THREADS"
