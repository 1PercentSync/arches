#!/usr/bin/env python3
"""Check the memory left by the M2.4c mma ordering test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA_ORDER).

    check-mma-order.py OUT.png

Per work item: the three statuses are 0; C, after four in-place K = 16 chunks, equals one K = 64 product by
contract v1 bit for bit (the chunks perform exactly the same sequence of FP32 adds); out1 and out2, which the
TP copied from W right after each answer, and W itself equal their contract-v1 products. Exit 0 on PASS.
Run on output made with --mma-write-ack=0 it is expected to FAIL: that shows the test sees stale copies.
"""
import struct
import sys
from PIL import Image

FIRST, REGION = 256, 8192
OFF_BT, OFF_C, OFF_W, OFF_C1, OFF_C2, OFF_OUT1, OFF_OUT2 = 2048, 4096, 5120, 5376, 5632, 5888, 6144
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

def product(A, B, C, rows, cols, k0, k):
    out = []
    for r in range(rows):
        for j in range(cols):
            acc = C[r * cols + j]
            for q in range(k0, k0 + k):
                acc = f32(acc + h2f(A[r][q]) * h2f(B[j][q]))
            out.append(u32(acc))
    return out

def main():
    mem = load(sys.argv[1])
    words = lambda addr, n: list(struct.unpack_from(f"<{n}I", mem, addr))
    items = min(16, (len(mem) - FIRST) // REGION)
    problems = []
    for i in range(items):
        base = FIRST + i * REGION
        A = [[half_bits(hash32((i << 20) | (3 << 17) | (r << 8) | q)) for q in range(64)] for r in range(16)]
        B = [[half_bits(hash32((i << 20) | (4 << 17) | (r << 8) | q)) for q in range(64)] for r in range(16)]
        C = [c_value(hash32((i << 20) | (5 << 17) | e)) for e in range(256)]
        C1 = [c_value(hash32((i << 20) | (6 << 17) | e)) for e in range(64)]
        C2 = [c_value(hash32((i << 20) | (7 << 17) | e)) for e in range(64)]
        status = words(4 * 4 * i, 3)
        if status != [0, 0, 0]:
            problems.append(f"item {i}: statuses {status}")
        checks = [("C after four K=16 chunks", words(base + OFF_C, 256), product(A, B, C, 16, 16, 0, 64)),
                  ("out1 (TP read of W after the first answer)", words(base + OFF_OUT1, 64), product(A[0:8], B[0:8], C1, 8, 8, 0, 8)),
                  ("out2 (TP read of W after the second answer)", words(base + OFF_OUT2, 64), product(A[8:16], B[8:16], C2, 8, 8, 0, 8)),
                  ("W in memory", words(base + OFF_W, 64), product(A[8:16], B[8:16], C2, 8, 8, 0, 8))]
        for name, got, want in checks:
            bad = [e for e in range(len(want)) if got[e] != want[e]]
            if bad:
                e = bad[0]
                problems.append(f"item {i}: {name}: {len(bad)}/{len(want)} wrong, first [{e}] 0x{got[e]:08x} want 0x{want[e]:08x}")
    print(f"{sys.argv[1]}: {items} work items, {len(problems)} problems")
    for p in problems[:12]:
        print("  " + p)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1

if __name__ == "__main__":
    sys.exit(main())
