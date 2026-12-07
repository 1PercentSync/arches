#!/usr/bin/env python3
"""Check the memory left by the M2.6b mma store-fence test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA_FENCE).

    check-mma-fence.py OUT.png

Per work item and round: the status is 0 and out[round], which the TP copied from D right after the answer, equals
that round's A x B + C by contract v1 bit for bit; D in memory equals the last round's product. Exit 0 on PASS.
Run on output made with --mma-store-fence=0 it is expected to FAIL: the unit then reads old or unwritten inputs.
"""
import struct
import sys
from PIL import Image

FIRST, REGION, ROUNDS = 1024, 8192, 4
OFF_D, OFF_OUT = 2048, 3072
M32 = 0xFFFFFFFF

def hash32(x):
    x &= M32
    x ^= x >> 16; x = (x * 0x7feb352d) & M32
    x ^= x >> 15; x = (x * 0x846ca68b) & M32
    x ^= x >> 16
    return x

def half_bits(h): return ((h & 1) << 15) | ((13 + ((h >> 1) & 3)) << 10) | ((h >> 3) & 1023)
def c_value(h): return (h % 2001 - 1000) / 64.0
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def h2f(b): return struct.unpack("<e", struct.pack("<H", b))[0]
def u32(x): return struct.unpack("<I", struct.pack("<f", x))[0]

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    return bytes(b for px in im.getdata() for b in px)

def product(i, rnd):
    key = (i << 20) | (rnd << 18)
    A = [h2f(half_bits(hash32(key | e))) for e in range(256)]
    B = [h2f(half_bits(hash32(key | (1 << 16) | e))) for e in range(256)]
    C = [c_value(hash32(key | (2 << 16) | e)) for e in range(256)]
    out = []
    for r in range(16):
        for j in range(16):
            acc = C[r * 16 + j]
            for q in range(16):
                acc = f32(acc + A[r * 16 + q] * B[j * 16 + q])
            out.append(u32(acc))
    return out

def main():
    mem = load(sys.argv[1])
    words = lambda addr, n: list(struct.unpack_from(f"<{n}I", mem, addr))
    items = min(32, (len(mem) - FIRST) // REGION)
    problems = []
    for i in range(items):
        base = FIRST + i * REGION
        status = words(4 * ROUNDS * i, ROUNDS)
        if status != [0] * ROUNDS:
            problems.append(f"item {i}: statuses {status}")
        for rnd in range(ROUNDS):
            want = product(i, rnd)
            checks = [(f"out[{rnd}]", words(base + OFF_OUT + rnd * 1024, 256))]
            if rnd == ROUNDS - 1:
                checks.append(("D in memory", words(base + OFF_D, 256)))
            for name, got in checks:
                bad = [e for e in range(256) if got[e] != want[e]]
                if bad:
                    e = bad[0]
                    problems.append(f"item {i}: {name}: {len(bad)}/256 wrong, first [{e}] 0x{got[e]:08x} want 0x{want[e]:08x}")
    print(f"{sys.argv[1]}: {items} work items x {ROUNDS} rounds, {len(problems)} problems")
    for p in problems[:12]:
        print("  " + p)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1

if __name__ == "__main__":
    sys.exit(main())
