#!/usr/bin/env bash
# M2.6d: accuracy and correctness of the -mma denoiser (both projections on the matrix unit) against a float64
# reference with a per-element error bound (check-den-mma.py). One pass of the standalone denoiser, per config:
#   native scalar kernel   --path fp32   validates the reference on the FP32 kernel
#   native -mma kernel     --path mma    the FP16 numerics alone (the matrix unit computed by MMARef)
#   simulator denoiser-mma --path mma    the simulated matrix unit, plus mma statuses and request/store counts
# Configs: 16x16 C=8 (M1 Phase 5/6 default), 32x32 C=32 (Phase 4 default), 16x16 C=128 (two K chunks).
# For information only: the first config again with --mma-store-fence=0 (the M2.6b fence turned off).
# Extra arguments go to the simulator runs only (e.g. --config-dir).
#
#   scripts/m2/m2-6d-den-mma.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-6d-den-mma}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
EXTRA=("$@")

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/denoiser-mma
for v in scalar mma; do
    flags=(-DTRAX_KERNEL_DENOISER=1); [ "$v" = mma ] && flags+=(-DTRAX_DEN_MMA=1)
    g++ -std=c++20 -O2 -march=native -w -ffp-contract=off "${flags[@]}" -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
        "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native-denoiser-$v" -lpthread
done
if command -v uv >/dev/null 2>&1; then PYTHON=(uv run -q --with pillow python3 -I); else PYTHON=(python3 -I); fi
CHECK="$ROOT/scripts/m2/check-den-mma.py"

ok=1
run_config() {  # name width height channels stack
    local name=$1 w=$2 h=$3 c=$4 stack=$5 d="$OUT/$1"
    local args=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS"
                --den-width="$w" --den-height="$h" --den-channels="$c" --den-passes=1)
    local dims=(--width "$w" --height "$h" --channels "$c")
    mkdir -p "$d/native-scalar" "$d/native-mma" "$d/sim"
    ( cd "$d/native-scalar" && ../../native-denoiser-scalar "${args[@]}" --den-mma=0 > native.log 2>&1 )
    ( cd "$d/native-mma" && ../../native-denoiser-mma "${args[@]}" --den-mma=1 > native.log 2>&1 )
    ( cd "$d/sim" && "$BIN" "${args[@]}" --den-mma=1 --max-threads=1 --stack-size="$stack" "${EXTRA[@]}" \
        --kernel-path="$KERNEL_DIR/denoiser-mma" > run.log 2>&1 )
    echo "== $name: $(grep -E '^Cycles:' "$d/sim/run.log" | tail -1)"
    grep -E "^MMA (ordered stores|status wait|engine cycles)" "$d/sim/run.log" || true
    "${PYTHON[@]}" "$CHECK" "$d/native-scalar/trax_out.png" "${dims[@]}" --path fp32 || ok=0
    "${PYTHON[@]}" "$CHECK" "$d/native-mma/trax_out.png" "${dims[@]}" --path mma || ok=0
    "${PYTHON[@]}" "$CHECK" "$d/sim/arches-out.png" "${dims[@]}" --path mma --log "$d/sim/run.log" || ok=0
}
run_config c8 16 16 8 65536
run_config c32 32 32 32 65536
run_config c128 16 16 128 131072

d="$OUT/c8-no-fence"; mkdir -p "$d"
( cd "$d" && "$BIN" --scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS" \
    --den-width=16 --den-height=16 --den-channels=8 --den-passes=1 --den-mma=1 --max-threads=1 --stack-size=65536 \
    --mma-store-fence=0 "${EXTRA[@]}" --kernel-path="$KERNEL_DIR/denoiser-mma" > run.log 2>&1 ) || true
echo "== information only, store fence off:"
"${PYTHON[@]}" "$CHECK" "$d/arches-out.png" --width 16 --height 16 --channels 8 --path mma || true

if [ "$ok" = 1 ]; then echo "M2.6d DENOISER MMA TEST PASS"; else echo "M2.6d DENOISER MMA TEST FAIL"; exit 1; fi
