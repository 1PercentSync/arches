#!/usr/bin/env bash
# M1 Phase 4: build the denoiser arguments test kernel, run it on the simulator and natively, and check
# that both saw the same configuration, tokens and weights. Extra arguments go to both runs.
#
#   scripts/m1/phase4-args.sh [OUT_DIR] [RES] [--den-channels=64 ...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-args}"
RES="${2:-320}"
shift $(( $# < 2 ? $# : 2 ))
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
ARGS=(--scene-name=cornell-box --framebuffer-width="$RES" --framebuffer-height="$RES" --dataset-dir="$DATASETS" "$@")

make -C "$ROOT/src/trax-kernel" riscv/den-args-test
mkdir -p "$OUT"
( cd "$OUT" && "$BIN" "${ARGS[@]}" --kernel-path="$ROOT/src/trax-kernel/riscv/den-args-test" > run.log 2>&1 )
grep -E "^Cycles:" "$OUT/run.log" || true

g++ -std=c++20 -O2 -march=native -w -DTRAX_KERNEL_TEST_DEN_ARGS=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-den-args-test" -lpthread
( cd "$OUT" && ./native-den-args-test "${ARGS[@]}" > native.log 2>&1 )
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-den-args.py" "$OUT/arches-out.png" "$OUT/trax_out.png"
