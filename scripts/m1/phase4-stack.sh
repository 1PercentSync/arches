#!/usr/bin/env bash
# M1 Phase 4: build the stack test kernel, run it on the simulator with an enlarged thread stack and
# check every thread read back what it wrote.
#
#   scripts/m1/phase4-stack.sh [OUT_DIR] [STACK_SIZE] [BYTES_USED] [MAX_THREADS]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-stack}"
STACK="${2:-65536}"; BYTES="${3:-49152}"; THREADS="${4:-4}"
BIN="${ARCHES_BIN:-$ROOT/build/release/arches}"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"

make -B -C "$ROOT/src/trax-kernel" riscv/stack-test STACK_TEST_BYTES="$BYTES"
mkdir -p "$OUT"
# Run through Python to read the simulator's peak resident memory, which the stacks dominate.
( cd "$OUT" && python3 -I -c 'import resource, subprocess, sys
code = subprocess.run(sys.argv[1:], stdout=open("run.log", "w"), stderr=subprocess.STDOUT).returncode
print(f"Peak host memory: {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.2f} GiB")
sys.exit(code)' "$BIN" --scene-name=cornell-box --framebuffer-width=32 --framebuffer-height=32 --dataset-dir="$DATASETS" \
    --stack-size="$STACK" --max-threads="$THREADS" --kernel-path="$ROOT/src/trax-kernel/riscv/stack-test" )
grep -E "^Cycles:|^Occupancy:" "$OUT/run.log" || true
uv run -q --with pillow python3 -I "$ROOT/scripts/m1/check-stack.py" "$OUT/arches-out.png" "$(( BYTES / 4 ))"
