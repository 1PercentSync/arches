#!/usr/bin/env bash
# Build everything M2 needs and run every M2 check plus the M1 regression, from any directory in WSL:
#
#   bash "/mnt/c/Users/44793/Desktop/作业/2026 fall/CS 5959/arches/scripts/m2/run-all.sh" [OUT_DIR]
#
# Each step's output goes to OUT_DIR/<step>.log; the summary at the end lists what passed and failed.
# Defaults (override with environment variables): RISC-V tools in /opt/riscv/bin, datasets in
# /mnt/e/Arches/datasets/datasets/datasets, M1 baseline from the 2026-11-30 merge verification.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/mnt/e/Arches/output/m2-$(date +%Y%m%d-%H%M)}"
DS="${ARCHES_DATASET_DIR:-/mnt/e/Arches/datasets/datasets/datasets}"
BASELINE="${M1_BASELINE:-/mnt/e/Arches/output/merge-resolution-20261130/validation-runs/aea03050b8}"
export PATH="${RISCV_BIN:-/opt/riscv/bin}:$PATH"
mkdir -p "$OUT"
echo "repository: $ROOT ($(git -C "$ROOT" rev-parse --short HEAD), $(git -C "$ROOT" status --short | wc -l) changed files)"
echo "output:     $OUT"

passed=(); failed=()
step()
{
	local name=$1; shift
	echo "== $name"
	if "$@" > "$OUT/$name.log" 2>&1; then passed+=("$name"); echo "   PASS"
	else failed+=("$name"); echo "   FAIL, see $OUT/$name.log"; fi
	tail -n 3 "$OUT/$name.log" | sed 's/^/   | /'
}

step configure cmake -S "$ROOT" -B "$OUT/build" -DCMAKE_BUILD_TYPE=Release -DARCHES_RUNTIME_ROOT="$OUT/runtime"
step build cmake --build "$OUT/build" --parallel 8 --target arches m2-mma-ref-test m2-mma-unit-test m1-phase7-plan
if [ ${#failed[@]} -ne 0 ]; then echo "build failed, stopping"; exit 1; fi
step ref-test "$OUT/runtime/release/m2-mma-ref-test" "$OUT/ref-test.json"
step unit-test "$OUT/runtime/release/m2-mma-unit-test"
step m1-kernels make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$OUT/runtime/kernels/trax" riscv/serial riscv/parallel \
    riscv/denoiser-mma riscv/serial-mma riscv/parallel-mma

export ARCHES_BIN="$OUT/runtime/release/arches" RISCV_OUTPUT_DIR="$OUT/runtime/kernels/trax" ARCHES_DATASET_DIR="$DS"
CFG="--config-dir=$OUT/runtime/release/config-files"
step mma-test bash "$ROOT/scripts/m2/m2-3c-mma-test.sh" "$OUT/mma-test" "$CFG"
step mma-data bash "$ROOT/scripts/m2/m2-4b-mma-data.sh" "$OUT/mma-data" "$CFG"
step mma-order bash "$ROOT/scripts/m2/m2-4c-mma-order.sh" "$OUT/mma-order" "$CFG"
step mma-engines bash "$ROOT/scripts/m2/m2-4d-mma-engines.sh" "$OUT/mma-engines" "$CFG"
step mma-dep bash "$ROOT/scripts/m2/m2-5a-mma-dep.sh" "$OUT/mma-dep" "$CFG"
step mma-sync bash "$ROOT/scripts/m2/m2-5b-mma-sync.sh" "$OUT/mma-sync" "$CFG"
step mma-fence bash "$ROOT/scripts/m2/m2-6b-mma-fence.sh" "$OUT/mma-fence" "$CFG"
step den-mma bash "$ROOT/scripts/m2/m2-6d-den-mma.sh" "$OUT/den-mma" "$CFG"
step scratch bash "$ROOT/scripts/m2/m2-7b-scratch.sh" "$OUT/scratch" "$CFG"
step tm-barrier bash "$ROOT/scripts/m2/m2-7c-tm-barrier.sh" "$OUT/tm-barrier" "$CFG"
step mma-scratch bash "$ROOT/scripts/m2/m2-7d-mma-scratch.sh" "$OUT/mma-scratch" "$CFG"
step named-barrier bash "$ROOT/scripts/m2/m2-7e-named-barrier.sh" "$OUT/named-barrier" "$CFG"
step m1-regression python3 "$ROOT/scripts/m2/m1-regression.py" --arches-bin "$ARCHES_BIN" --kernel-dir "$RISCV_OUTPUT_DIR" \
	--config-dir "$OUT/runtime/release/config-files" --dataset-dir "$DS" --baseline-dir "$BASELINE" --out "$OUT/m1-regression"

echo
echo "passed: ${passed[*]:-none}"
echo "failed: ${failed[*]:-none}"
[ ${#failed[@]} -eq 0 ] && echo "ALL M2 CHECKS PASS" || exit 1
