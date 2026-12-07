#!/usr/bin/env python3
"""Check the M2.7d mma-scratch test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA_SCRATCH).

    check-mma-scratch.py OUT.png [--log run.log]

Every thread wrote 64 words at 64g: [0] thrdid, [1] status of mma 1, [2] status of mma 2, [3] 0xA5000000 | its last
tm_barrier count, [4..19] D1, [32..47] D2. Its slot of the TM scratchpad held A (4x8) and Bt (4x8) made from a
hash of (tm, slot); D1 = A x B with a null C, D2 = A(partner) x B + C with C a constant table. Both are recomputed
here by contract v1 and compared bit for bit. Threads whose partner did not run (a native run with an odd thread
count) have only D1 checked. With --log (a simulator run, --max-threads=4) every TM must be complete (64 TPs x 4
threads) and the log must show the unit's traffic per space: per thread 8 scratchpad sector loads (A and Bt of
both mmas), 4 scratchpad stores (D1), 2 L1 sector loads (C) and 4 DRAM stores (D2); and 2 tm_barriers per TM.
Exit 0 on PASS.
"""
import argparse, re, struct, sys
from PIL import Image

M32 = 0xFFFFFFFF
M, N, K = 4, 4, 8

def hash32(x):
    x &= M32
    x ^= x >> 16; x = (x * 0x7feb352d) & M32
    x ^= x >> 15; x = (x * 0x846ca68b) & M32
    x ^= x >> 16
    return x

def half_bits(h): return ((h & 1) << 15) | ((13 + ((h >> 1) & 3)) << 10) | ((h >> 3) & 1023)
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def h2f(b): return struct.unpack("<e", struct.pack("<H", b))[0]
def u32(x): return struct.unpack("<I", struct.pack("<f", x))[0]

C_TABLE = [((e * 7) % 16 - 8) * 0.375 for e in range(M * N)]

def operands(tm, slot):
    key = (tm << 20) | (slot << 8)
    a = [h2f(half_bits(hash32(key | e))) for e in range(M * K)]
    bt = [h2f(half_bits(hash32(key | 0x80 | e))) for e in range(M * K)]
    return a, bt

def product(a, bt, c):
    out = []
    for i in range(M):
        for j in range(N):
            acc = c[i * N + j] if c else 0.0
            for q in range(K):
                acc = f32(acc + a[i * K + q] * bt[j * K + q])
            out.append(u32(acc))
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument("png"); p.add_argument("--log")
    args = p.parse_args()
    im = Image.open(args.png).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    px = struct.unpack(f"<{len(im.tobytes()) // 4}I", im.tobytes())
    entries = {}
    for g in range(len(px) // 64):
        w = px[64 * g:64 * g + 64]
        if w[3] >> 24 == 0xA5:
            entries[(w[0] >> 16, (w[0] >> 8) & 0xFF, w[0] & 0xFF)] = w
    checked1 = checked2 = 0
    problems = []
    for (tm, tp, th), w in sorted(entries.items()):
        where = f"TM {tm} TP {tp} thread {th}"
        slot, partner = (tp * 4 + th) % 256, ((tp ^ 1) * 4 + th) % 256
        if w[1] != 0 or w[2] != 0: problems.append(f"{where}: statuses {w[1]}, {w[2]}")
        if w[3] & 0xFFFFFF != 2: problems.append(f"{where}: tm_barrier count {w[3] & 0xFFFFFF}, want 2")
        a, bt = operands(tm, slot)
        want1 = product(a, bt, None)
        checked1 += 1
        if list(w[4:20]) != want1:
            e = next(e for e in range(16) if w[4 + e] != want1[e])
            problems.append(f"{where}: D1[{e}] 0x{w[4 + e]:08x}, want 0x{want1[e]:08x}")
        if (tm, tp ^ 1, th) not in entries: continue
        checked2 += 1
        want2 = product(operands(tm, partner)[0], bt, C_TABLE)
        if list(w[32:48]) != want2:
            e = next(e for e in range(16) if w[32 + e] != want2[e])
            problems.append(f"{where}: D2[{e}] 0x{w[32 + e]:08x}, want 0x{want2[e]:08x}")
    tms = sorted({k[0] for k in entries})
    print(f"{args.png}: {len(entries)} threads in {len(tms)} TMs, D1 checked {checked1}, D2 checked {checked2}, {len(problems)} problems")
    if checked1 == 0 or checked2 == 0: problems.append("nothing checked")
    if args.log:
        log = open(args.log, errors="replace").read()
        t = len(entries)
        per_tm = {tm: sum(1 for k in entries if k[0] == tm) for tm in tms}
        if checked2 != t or any(n != 256 for n in per_tm.values()): problems.append(f"incomplete TMs or threads without a partner: {per_tm}")
        last = lambda pattern: (re.findall(pattern, log, re.M) or [None])[-1]
        requests = last(r"^MMA requests: (\d+)")
        l1 = last(r"^MMA traffic: sector loads (\d+), stores (\d+)")
        sp = last(r"^MMA scratchpad traffic: sector loads (\d+), stores (\d+)")
        tmb = last(r"^TM barriers: (\d+)")
        got = (requests and int(requests), l1 and tuple(map(int, l1)), sp and tuple(map(int, sp)), tmb and int(tmb))
        want = (2 * t, (2 * t, 4 * t), (8 * t, 4 * t), 2 * len(tms))
        print(f"log: mma requests, L1 (loads, stores), scratchpad (loads, stores), tm_barriers = {got}, want {want}")
        if got != want: problems.append("unit traffic or tm_barrier count in the log")
    for q in problems[:12]: print("  " + q)
    print("PASS" if not problems else "FAIL")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
