#!/usr/bin/env bash
# M1 Phase 1: path-tracing bounce sweep on the simulator.
# Runs every scene x bounce count sequentially (so simulation rates stay comparable),
# keeps the full log and output image per run, then prints a summary table.
#
#   scripts/m1/phase1-bounces.sh [OUT_DIR] [RES] [SCENES] [BOUNCES]
#   e.g. scripts/m1/phase1-bounces.sh /root/work/m1/phase1 1024 "cornell-box sponza" "0 1 2 3"
#
# ARCHES_BIN and ARCHES_DATASET_DIR override the simulator binary and dataset folder.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase1}"
RES="${2:-1024}"
SCENES="${3:-cornell-box sponza}"
BOUNCES="${4:-0 1 2 3}"
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"

mkdir -p "$OUT"
echo "binary:   $BIN"
echo "datasets: $DATASETS"
echo "out:      $OUT"
echo "git:      $(git -C "$ROOT" rev-parse --short HEAD)$(git -C "$ROOT" diff --quiet || echo '+dirty')"
echo

for scene in $SCENES; do
  for b in $BOUNCES; do
    tag="$scene-b$b"
    run="$OUT/$tag"
    mkdir -p "$run"
    echo "== $tag"
    start=$(date +%s)
    ( cd "$run" && "$BIN" --scene-name="$scene" --framebuffer-width="$RES" --framebuffer-height="$RES" \
        --dataset-dir="$DATASETS" --bounces="$b" > run.log 2>&1 ) || echo "   FAILED (see $run/run.log)"
    echo "   $(( $(date +%s) - start )) s"
  done
done

echo
python3 -I "$ROOT/scripts/m1/summarize.py" "$OUT"
