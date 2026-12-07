#!/usr/bin/env python3
"""Check two runs of the M2.3c mma test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA).

    check-mma-test.py RUN_DIR_A RUN_DIR_B LATENCY_A LATENCY_B KERNEL_DUMP

Each run directory holds run.log and arches-out.png. Checks, for both runs: every work item's 11 statuses,
the MMA unit's request and status counters, and for the pair: the cycle difference is at least
10 x (LATENCY_B - LATENCY_A), because each work item waits for 10 issued mma one after another.
The kernel dump must contain only mma words (opcode 0x0b, funct3 1) whose rs1 is a0 (x10).
"""
import re
import sys
from PIL import Image

CASES = 11
# status per case, see mma_test(): 6 is returned by the kernel wrapper without issuing the instruction
EXPECTED = [0, 1, 2, 3, 4, 5, 5, 0, 6, 0, 3]
ISSUED = sum(1 for s in EXPECTED if s != 6)

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    return [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]

def check_run(run_dir):
    ok = True
    pixels = load(f"{run_dir}/arches-out.png")
    items = (len(pixels) - 64) // CASES
    bad = [(i, c, pixels[64 + i * CASES + c]) for i in range(items) for c in range(CASES)
           if pixels[64 + i * CASES + c] != EXPECTED[c]]
    print(f"{run_dir}: {items} work items, {len(bad)} wrong statuses")
    if bad:
        print("  first wrong (item, case, value):", bad[:5])
        ok = False
    log = open(f"{run_dir}/run.log", encoding="utf-8", errors="replace").read()
    cycles = int(re.search(r"^Cycles: (\d+)", log, re.M).group(1))
    m = re.search(r"^MMA requests: (\d+)", log, re.M)
    s = re.search(r"^MMA statuses: ok (\d+), bad-shape (\d+), bad-stride (\d+), bad-alias (\d+), too-large (\d+), bad-address (\d+)", log, re.M)
    want_counts = [sum(1 for e in EXPECTED if e == code) * items for code in range(6)]
    got_requests = int(m.group(1)) if m else None
    got_counts = [int(x) for x in s.groups()] if s else None
    print(f"  cycles {cycles}; MMA requests {got_requests} (want {ISSUED * items}); statuses {got_counts} (want {want_counts})")
    if got_requests != ISSUED * items or got_counts != want_counts:
        ok = False
    return ok, cycles

def check_dump(path):
    words = []
    for line in open(path, encoding="utf-8", errors="replace"):
        f = line.split("\t")
        if len(f) >= 2 and re.fullmatch(r"\s*[0-9a-f]+:", f[0]) and re.fullmatch(r"[0-9a-f]{8}\s*", f[1]):
            words.append(int(f[1], 16))
    mma = [w for w in words if (w & 0x707f) == 0x100b]
    rs1 = sorted({(w >> 15) & 31 for w in mma})
    imm = sorted({w >> 20 for w in mma})
    print(f"{path}: {len(mma)} mma instructions, rs1 registers {rs1}, imm {imm}")
    return len(mma) >= ISSUED and rs1 == [10] and imm == [0]

def main():
    run_a, run_b, lat_a, lat_b, dump = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    ok_a, cycles_a = check_run(run_a)
    ok_b, cycles_b = check_run(run_b)
    need = ISSUED * (lat_b - lat_a)
    delta = cycles_b - cycles_a
    print(f"cycle difference {delta}, at least {need} needed ({delta / need:.3f} x)")
    ok_wait = delta >= need
    if delta > 1.2 * need:
        print("  note: above 1.2 x the minimum. Expected since M2.4b: each TM has one matrix engine, so the mma of all\n"
              "  work items on the same TM run one after another and the difference scales with the busiest TM's items")
    ok_dump = check_dump(dump)
    ok = ok_a and ok_b and ok_wait and ok_dump
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
