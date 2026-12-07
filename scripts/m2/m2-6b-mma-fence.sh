#!/usr/bin/env bash
# M2.6b: build the mma store-fence test kernel and run it three times:
#   simulator, framebuffer as mma-ordered memory, --mma-store-fence=1 (default) -> check-mma-fence.py must PASS,
#                                                                                  with ordered stores and fence stalls > 0
#   native (host reference)                                                     -> must PASS
#   simulator, same, --mma-store-fence=0                                        -> must FAIL: without the fence the unit
#                                                                                  reads old or not yet written inputs
# Extra arguments go to the simulator runs only (e.g. --config-dir).
#
#   scripts/m2/m2-6b-mma-fence.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-6b-mma-fence}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT/fence" "$OUT/no-fence" "$OUT/native"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
# 256x256 framebuffer: statuses in the first 256 pixels, then 31 work items of 8 KB each.
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS")
SIM_ARGS=("${ARGS[@]}" --mma-ordered-framebuffer=1 "$@")   # simulator-only options

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-fence-test
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_MMA_FENCE=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native/native-mma-fence-test" -lpthread

( cd "$OUT/fence" && "$BIN" "${SIM_ARGS[@]}" --mma-store-fence=1 --kernel-path="$KERNEL_DIR/mma-fence-test" > run.log 2>&1 )
( cd "$OUT/no-fence" && "$BIN" "${SIM_ARGS[@]}" --mma-store-fence=0 --kernel-path="$KERNEL_DIR/mma-fence-test" > run.log 2>&1 )
( cd "$OUT/native" && ./native-mma-fence-test "${ARGS[@]}" > native.log 2>&1 )
grep -E "^Cycles:|^MMA ordered stores" "$OUT/fence/run.log" "$OUT/no-fence/run.log" || true

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
CHECK="$ROOT/scripts/m2/check-mma-fence.py"
ok=1
"${PYTHON[@]}" "$CHECK" "$OUT/fence/arches-out.png" || ok=0
"${PYTHON[@]}" "$CHECK" "$OUT/native/trax_out.png" || ok=0
line="$(grep -E "^MMA ordered stores" "$OUT/fence/run.log" || true)"
ordered="$(sed -nE 's/^MMA ordered stores: ([0-9]+),.*/\1/p' <<<"$line")"
stalls="$(sed -nE 's/.*store-fence stall cycles: ([0-9]+).*/\1/p' <<<"$line")"
if [ -n "$ordered" ] && [ "$ordered" -gt 0 ] && [ -n "$stalls" ] && [ "$stalls" -gt 0 ]; then
    echo "fence exercised: $ordered ordered stores, $stalls fence stall cycles"
else
    echo "fence not exercised (ordered stores '${ordered:-?}', fence stalls '${stalls:-?}')"; ok=0
fi
if "${PYTHON[@]}" "$CHECK" "$OUT/no-fence/arches-out.png"; then
    echo "negative control: store fence 0 unexpectedly passed, so the test cannot see the hazard"; ok=0
else
    echo "negative control: store fence 0 fails as expected"
fi
if [ "$ok" = 1 ]; then echo "M2.6b FENCE TEST PASS"; else echo "M2.6b FENCE TEST FAIL"; exit 1; fi
