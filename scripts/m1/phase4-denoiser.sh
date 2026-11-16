#!/usr/bin/env bash
# M1 Phase 4: build the synthetic denoiser kernel, run it natively and on the simulator, and check the result.
# Extra arguments go to both runs, after the defaults they may override.
#
#   scripts/m1/phase4-denoiser.sh [OUT_DIR] [--den-width=128 --den-height=128 ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-denoiser}"
shift $(( $# < 1 ? $# : 1 ))
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# The framebuffer receives the output tokens, one float per pixel: 256x256 holds the default 32x32 grid of 32 channels.
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS" \
    --max-threads=1 --stack-size=65536 "$@")

# Both builds first, so the long simulation and the native run come from the same source.
make -C "$ROOT/src/trax-kernel" riscv/denoiser riscv/denoiser.dump
mkdir -p "$OUT"
g++ -std=c++20 -O2 -march=native -w -DTRAX_KERNEL_DENOISER=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-denoiser" -lpthread
( cd "$OUT" && ./native-denoiser "${ARGS[@]}" > native.log 2>&1 )

( cd "$OUT" && "$BIN" "${ARGS[@]}" --kernel-path="$ROOT/src/trax-kernel/riscv/denoiser" > run.log 2>&1 )
grep -E "^Cycles:|^Occupancy:" "$OUT/run.log" || true
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-den-windows.py" "$OUT/arches-out.png" "$OUT/run.log"
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-den-output.py" "$OUT/arches-out.png" "$OUT/trax_out.png" "$OUT/run.log"
