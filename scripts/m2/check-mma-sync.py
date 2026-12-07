#!/usr/bin/env python3
"""Check the memory left by the M2.5b mma synchronisation test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA_SYNC).

    check-mma-sync.py OUT.png [--simulator]

Per item: D and the consumer's copy `out` equal contract v1 (8x8x8) bit for bit; the status slot holds 0 (the
producer's last mma, read after the barrier) or the untouched sentinel. At least one status was recorded.
With --simulator also: some items had producer and consumer on different TMs, and some unsynchronised reads
right after the mma still saw the sentinel (so the test can tell synchronised from unsynchronised reads).
"""
import struct
import sys
from PIL import Image

REGION, OFF_BT, OFF_C, OFF_D, OFF_OUT, OFF_META = 4096, 256, 512, 1024, 1536, 2048
SENTINEL = 0x7fc0dead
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

def main():
    mem = load(sys.argv[1])
    simulator = "--simulator" in sys.argv[2:]
    words = lambda addr, n: list(struct.unpack_from(f"<{n}I", mem, addr))
    items = min(256, len(mem) // REGION)
    problems, cross, stale, recorded = [], 0, 0, 0
    for i in range(items):
        base = i * REGION
        A = [half_bits(hash32((i << 20) | (8 << 16) | e)) for e in range(64)]
        B = [half_bits(hash32((i << 20) | (9 << 16) | e)) for e in range(64)]
        C = [c_value(hash32((i << 20) | (10 << 16) | e)) for e in range(64)]
        want = []
        for r in range(8):
            for j in range(8):
                acc = C[r * 8 + j]
                for q in range(8):
                    acc = f32(acc + h2f(A[r * 8 + q]) * h2f(B[j * 8 + q]))
                want.append(u32(acc))
        for name, at in (("D", OFF_D), ("out (consumer copy)", OFF_OUT)):
            got = words(base + at, 64)
            bad = [e for e in range(64) if got[e] != want[e]]
            if bad:
                problems.append(f"item {i}: {name}: {len(bad)}/64 wrong, first [{bad[0]}] 0x{got[bad[0]]:08x} want 0x{want[bad[0]]:08x}")
        producer, consumer, early, status = words(base + OFF_META, 4)
        cross += producer != consumer
        stale += early == SENTINEL
        if status == 0:
            recorded += 1
        elif status != 0xFFFFFFFF:
            problems.append(f"item {i}: status slot {status}")
    if recorded == 0:
        problems.append("no status was recorded")
    if simulator and cross == 0:
        problems.append("no item had producer and consumer on different TMs")
    if simulator and stale == 0:
        problems.append("no unsynchronised read saw the old D: the test cannot tell synchronised from unsynchronised reads")
    print(f"{sys.argv[1]}: {items} items, {cross} cross-TM, {stale} unsynchronised reads saw the old D, {recorded} statuses recorded, {len(problems)} problems")
    for p in problems[:10]:
        print("  " + p)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1

if __name__ == "__main__":
    sys.exit(main())
