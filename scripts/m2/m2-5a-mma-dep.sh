#!/usr/bin/env bash
# M2.5a: build the mma dependency test kernel (mma-data-test's data, but every mma's six descriptor registers
# are loaded straight from memory just before it issues) and run it three times:
#   simulator, --mma-descriptor-check=1 (default) -> D bit-exact, descriptor-register stalls > 0, status waits > 0
#   native (host reference)                       -> D bit-exact and equal to the simulator
#   simulator, --mma-descriptor-check=0           -> must FAIL: the mma reads a1..a5 before their loads return
# Extra arguments go to the simulator runs only (e.g. --config-dir).
#
#   scripts/m2/m2-5a-mma-dep.sh [OUT_DIR] [--extra-simulator-arg=...]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/results/m2-5a-mma-dep}"
shift $(( $# < 1 ? $# : 1 ))
RUNTIME="${ARCHES_RUNTIME_ROOT:-$ROOT/../arches-runtime}"
BIN="${ARCHES_BIN:-$RUNTIME/release/arches}"
KERNEL_DIR="${RISCV_OUTPUT_DIR:-$RUNTIME/kernels/trax}"
mkdir -p "$KERNEL_DIR" "$OUT/check" "$OUT/no-check" "$OUT/native"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"
MAKE_KERNEL_DIR="$(realpath --relative-to="$ROOT/src/trax-kernel" "$KERNEL_DIR")"
DATASETS="${ARCHES_DATASET_DIR:-$ROOT/datasets}"
ARGS=(--scene-name=cornell-box --framebuffer-width=256 --framebuffer-height=256 --dataset-dir="$DATASETS")
SIM_ARGS=("${ARGS[@]}" "$@")   # simulator-only options such as --config-dir

make -C "$ROOT/src/trax-kernel" RISCV_OUTPUT_DIR="$MAKE_KERNEL_DIR" riscv/mma-dep-test
"${RISCV_OBJDUMP:-riscv64-unknown-elf-objdump}" -d "$KERNEL_DIR/mma-dep-test" > "$OUT/mma-dep-test.dump"
g++ -std=c++20 -O2 -march=native -w -ffp-contract=off -DTRAX_KERNEL_TEST_MMA_DEP=1 -I "$ROOT/include" -I "$ROOT/src/trax-kernel" \
    "$ROOT/src/trax-kernel/main.cpp" "$ROOT/src/trax-kernel/stbi.cpp" -o "$OUT/native/native-mma-dep-test" -lpthread

( cd "$OUT/check" && "$BIN" "${SIM_ARGS[@]}" --mma-descriptor-check=1 --kernel-path="$KERNEL_DIR/mma-dep-test" > run.log 2>&1 )
( cd "$OUT/no-check" && "$BIN" "${SIM_ARGS[@]}" --mma-descriptor-check=0 --kernel-path="$KERNEL_DIR/mma-dep-test" > run.log 2>&1 )
( cd "$OUT/native" && ./native-mma-dep-test "${ARGS[@]}" > native.log 2>&1 )

if command -v uv >/dev/null 2>&1; then
    PYTHON=(uv run -q --with pillow python3 -I)
else
    PYTHON=(python3 -I)
fi
CHECK="$ROOT/scripts/m2/check-mma-data.py"
ok=1
"${PYTHON[@]}" "$CHECK" "$OUT/check/arches-out.png" "$OUT/native/trax_out.png" --log "$OUT/check/run.log" || ok=0
desc=$(grep -m1 "^MMA descriptor-register stall cycles:" "$OUT/check/run.log" | awk '{print $NF}')
wait=$(grep -m1 "^MMA status wait stall cycles:" "$OUT/check/run.log" | awk '{print $NF}')
echo "with the check: descriptor-register stall cycles ${desc:-?}, status wait stall cycles ${wait:-?}"
[ "${desc:-0}" -gt 0 ] || { echo "  no mma ever waited for a descriptor register"; ok=0; }
[ "${wait:-0}" -gt 0 ] || { echo "  no instruction ever waited for an mma status"; ok=0; }
# every mma in the binary must take rs1 = a0, and the six loads into a0..a5 must come right before it
"${PYTHON[@]}" - "$OUT/mma-dep-test.dump" <<'PY' || ok=0
import re, sys
lines = [l for l in open(sys.argv[1], encoding="utf-8", errors="replace") if re.match(r"\s*[0-9a-f]+:\t[0-9a-f]{8}", l)]
words = [int(l.split("\t")[1], 16) for l in lines]
sites = [n for n, w in enumerate(words) if (w & 0x707f) == 0x100b]
good = 0
for n in sites:
    before = words[max(0, n - 6):n]
    loads = {(w >> 7) & 31 for w in before if (w & 0x707f) == 0x3003}   # ld: opcode 0x03, funct3 3
    good += loads == set(range(10, 16)) and ((words[n] >> 15) & 31) == 10
print(f"dump: {len(sites)} mma, {good} directly after ld a0..a5")
sys.exit(0 if sites and good == len(sites) else 1)
PY
desc0=$(grep -m1 "^MMA descriptor-register stall cycles:" "$OUT/no-check/run.log" | awk '{print $NF}')
if "${PYTHON[@]}" "$CHECK" "$OUT/no-check/arches-out.png" > "$OUT/no-check/check.log" 2>&1; then
    echo "negative control: descriptor check off unexpectedly passed"; ok=0
else
    echo "negative control: descriptor check off fails as expected (descriptor stalls ${desc0:-?}; first problem: $(grep -m1 'item' "$OUT/no-check/check.log" | sed 's/^ *//'))"
fi
if [ "$ok" = 1 ]; then echo "M2.5a DEPENDENCY TEST PASS"; else echo "M2.5a DEPENDENCY TEST FAIL"; exit 1; fi
