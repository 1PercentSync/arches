#!/usr/bin/env python3
"""Check the M2.7b scratchpad test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_SCRATCH).

    check-scratch.py OUT.png [--log run.log]

Recomputes every pixel's checksum from the slot the kernel writes (bytes, halves, floats, words, doublewords,
read back as words and doublewords). With --log (a simulator run) it also requires the exact scratchpad traffic:
per item 120 TP stores (64 sb, 32 sh, 4 fsw, 12 sw, 8 sd) and 96 loads (64 lw, 32 ld), every one served by the
scratchpad, and no scratchpad byte in DRAM: DRAM stores = one per pixel. Exit 0 on PASS.
"""
import argparse, re, struct, sys
from PIL import Image

M32 = 0xFFFFFFFF

def hash32(x):
    x &= M32
    x ^= x >> 16; x = (x * 0x7feb352d) & M32
    x ^= x >> 15; x = (x * 0x846ca68b) & M32
    x ^= x >> 16
    return x

def checksum(i):
    key = (i * 1024) & M32
    slot = bytearray(256)
    for e in range(64): slot[e] = hash32(key + e) & 0xFF
    for e in range(32, 64): struct.pack_into("<H", slot, 2 * e, hash32(key + 128 + e) & 0xFFFF)
    for e in range(32, 36): struct.pack_into("<f", slot, 4 * e, float(i) + float(e))
    for e in range(36, 48): struct.pack_into("<I", slot, 4 * e, hash32(key + 256 + e))
    for e in range(24, 32): struct.pack_into("<Q", slot, 8 * e, (hash32(key + 384 + e) << 32) | hash32(key + 512 + e))
    s = 0
    for (w,) in struct.iter_unpack("<I", slot): s = (s * 31 + w) & M32
    for (v,) in struct.iter_unpack("<Q", slot): s = (s * 37 + ((v ^ (v >> 32)) & M32)) & M32
    return s

def main():
    p = argparse.ArgumentParser()
    p.add_argument("png"); p.add_argument("--log")
    a = p.parse_args()
    im = Image.open(a.png).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    raw = im.tobytes()
    n = len(raw) // 4
    got = struct.unpack(f"<{n}I", raw)
    bad = [i for i in range(n) if got[i] != checksum(i)]
    print(f"{a.png}: {n} items, {len(bad)} wrong" + (f", first [{bad[0]}] 0x{got[bad[0]]:08x} want 0x{checksum(bad[0]):08x}" if bad else ""))
    problems = bool(bad)
    if a.log:
        log = open(a.log, errors="replace").read()
        def last(pattern):
            found = re.findall(pattern, log, re.M)
            return tuple(int(x) for x in found[-1]) if found and isinstance(found[-1], tuple) else (int(found[-1]),) if found else None
        tp = last(r"^Scratchpad TP accesses: loads (\d+), stores (\d+)")
        served = last(r"^Scratchpad requests: loads (\d+) \(\d+ bytes\), stores (\d+)")
        stores = last(r"^Stores: (\d+)")
        want = (96 * n, 120 * n)
        print(f"TP scratchpad accesses {tp} (want {want}), served {served}, DRAM stores {stores} (want ({n},))")
        problems = problems or tp != want or served != want or stores != (n,)
    print("PASS" if not problems else "FAIL")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
