#!/usr/bin/env bash
# M1 Phase 4: build the stack test kernel, run it on the simulator with an enlarged thread stack and
# check every thread read back what it wrote.
#
#   scripts/m1/phase4-stack.sh [OUT_DIR] [STACK_SIZE] [BYTES_USED] [MAX_THREADS]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m1-phase4-stack}"
STACK="${2:-65536}"; BYTES="${3:-49152}"; THREADS="${4:-4}"
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"

make -B -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/stack-test STACK_TEST_BYTES="$BYTES"
mkdir -p "$OUT"
# Run through Python to read the simulator's peak resident memory, which the stacks dominate.
( cd "$OUT" && python3 -I -c 'import resource, subprocess, sys
code = subprocess.run(sys.argv[1:], stdout=open("run.log", "w"), stderr=subprocess.STDOUT).returncode
print(f"Peak host memory: {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20:.2f} GiB")
sys.exit(code)' "$BIN" --scene-name=cornell-box --framebuffer-width=32 --framebuffer-height=32 --dataset-dir="$DATASETS" \
    --stack-size="$STACK" --max-threads="$THREADS" --kernel-path="$KERNEL_DIR/stack-test" )
grep -E "^Cycles:|^Occupancy:" "$OUT/run.log" || true
if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
"${PYTHON[@]}" "$ROOT/scripts/m1/check-stack.py" "$OUT/arches-out.png" "$(( BYTES / 4 ))"
