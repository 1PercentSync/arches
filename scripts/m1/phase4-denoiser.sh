#!/usr/bin/env bash
# M1 Phase 4: build the synthetic denoiser kernel, run it on the simulator and check the result.
# Extra arguments go to the simulator, after the defaults they may override.
#
#   scripts/m1/phase4-denoiser.sh [OUT_DIR] [--den-width=128 --den-height=128 ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-denoiser}"
shift $(( $# < 1 ? $# : 1 ))
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"

make -C "$ROOT/src/trax-kernel" riscv/denoiser riscv/denoiser.dump
mkdir -p "$OUT"
# The framebuffer receives the output tokens, one float per pixel: 256x256 holds the default 32x32 grid of 32 channels.
( cd "$OUT" && "$BIN" --scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS" \
    --max-threads=1 --stack-size=65536 "$@" --kernel-path="$ROOT/src/trax-kernel/riscv/denoiser" > run.log 2>&1 )
grep -E "^Cycles:|^Occupancy:" "$OUT/run.log" || true
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-den-windows.py" "$OUT/arches-out.png" "$OUT/run.log"
