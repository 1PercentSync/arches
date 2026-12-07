#!/usr/bin/env python3
"""Check the memory left by the M2.4b mma data test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_MMA_DATA).

    check-mma-data.py OUT.png [OUT2.png ...] [--log run.log]

For every work item: the status is 0; A, Bt and the C/D padding hold what the kernel wrote; every D element
equals contract v1 (FP16 inputs, FP32 accumulator starting at C, k ascending, round to nearest even after
every add) computed here in Python, bit for bit. With --log, the MMA unit's counters in run.log must match.
With two images (simulator and native run), they must also be identical, apart from the descriptor
registers that mma-dep-test stores (they hold addresses).
"""
import math
import re
import struct
import sys
from PIL import Image

SHAPES = [(1, 1, 1, 0), (2, 3, 5, 1), (4, 4, 4, 0), (8, 8, 8, 3), (5, 7, 13, 2), (16, 16, 16, 0), (3, 16, 33, 1), (16, 2, 64, 4)]
FIRST, REGION, OFF_BT, OFF_C, OFF_D = 256, 8192, 2560, 5120, 6656
OFF_DESC, DESC_BYTES = 8128, 48   # mma-dep-test keeps each item's descriptor registers here: addresses, run dependent
SENTINEL = 0x7fc0dead
M32 = 0xFFFFFFFF

def hash32(x):
    x &= M32
    x ^= x >> 16; x = (x * 0x7feb352d) & M32
    x ^= x >> 15; x = (x * 0x846ca68b) & M32
    x ^= x >> 16
    return x

def half_bits(h):
    return ((h & 1) << 15) | ((13 + ((h >> 1) & 3)) << 10) | ((h >> 3) & 1023)

def c_value(h):
    return (h % 2001 - 1000) / 64.0           # exact in binary32

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

def h2f(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def u32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    return bytes(b for px in im.getdata() for b in px)

def word(mem, addr):
    return struct.unpack_from("<I", mem, addr)[0]

def half(mem, addr):
    return struct.unpack_from("<H", mem, addr)[0]

def check(mem):
    items = min(64, (len(mem) - FIRST) // REGION)
    problems = []
    macs = sectors = 0
    for i in range(items):
        m, n, k, pad = SHAPES[i % 8]
        lda, ldc = k + pad, n + pad
        base = FIRST + i * REGION
        a_at, bt_at, c_at = base, base + OFF_BT, base + OFF_C
        d_at = c_at if i % 3 == 0 else base + OFF_D
        status = word(mem, 4 * i)
        if status != 0:
            problems.append(f"item {i}: status {status}")
        A = [[half_bits(hash32((i << 20) | (r << 9) | q)) for q in range(k)] for r in range(m)]
        B = [[half_bits(hash32((i << 20) | (1 << 18) | (r << 9) | q)) for q in range(k)] for r in range(n)]
        C = [[c_value(hash32((i << 20) | (2 << 18) | (r << 9) | q)) for q in range(n)] for r in range(m)]
        for r in range(m):
            for q in range(k):
                if half(mem, a_at + 2 * (r * lda + q)) != A[r][q]:
                    problems.append(f"item {i}: A[{r}][{q}] not as written"); break
        for r in range(n):
            for q in range(k):
                if half(mem, bt_at + 2 * (r * lda + q)) != B[r][q]:
                    problems.append(f"item {i}: Bt[{r}][{q}] not as written"); break
        bad = 0
        for r in range(m):
            for j in range(n):
                acc = C[r][j]
                for q in range(k):
                    acc = f32(acc + h2f(A[r][q]) * h2f(B[j][q]))  # product exact in binary64; one rounding per add
                got = word(mem, d_at + 4 * (r * ldc + j))
                if got != u32(acc):
                    bad += 1
                    if bad == 1:
                        problems.append(f"item {i}: D[{r}][{j}] = 0x{got:08x}, want 0x{u32(acc):08x}")
            for j in range(n, ldc):
                if word(mem, d_at + 4 * (r * ldc + j)) != SENTINEL:
                    problems.append(f"item {i}: padding D[{r}][{j}] overwritten")
        if bad > 1:
            problems.append(f"item {i}: {bad} D elements wrong")
        macs += m * n * k
    return items, macs, problems

def main():
    args = sys.argv[1:]
    log = None
    if "--log" in args:
        log = args[args.index("--log") + 1]
        del args[args.index("--log"):args.index("--log") + 2]
    ok = True
    images = [load(p) for p in args]
    for path, mem in zip(args, images):
        items, macs, problems = check(mem)
        print(f"{path}: {items} work items, {macs} multiply-adds, {len(problems)} problems")
        for p in problems[:10]:
            print("  " + p)
        ok = ok and not problems
    if len(images) == 2:
        a, b = bytearray(images[0]), bytearray(images[1])
        for i in range(min(64, (len(a) - FIRST) // REGION)):          # descriptors hold addresses: skip them
            at = FIRST + i * REGION + OFF_DESC
            a[at:at + DESC_BYTES] = b[at:at + DESC_BYTES] = bytes(DESC_BYTES)
        same = a == b
        print(f"simulator and native memory identical (descriptor bytes excluded): {same}")
        ok = ok and same
    if log:
        text = open(log, encoding="utf-8", errors="replace").read()
        req = re.search(r"^MMA requests: (\d+)", text, re.M)
        st = re.search(r"^MMA statuses: ok (\d+)", text, re.M)
        tr = re.search(r"^MMA traffic: sector loads (\d+), stores (\d+) \((\d+) bytes\), multiply-adds (\d+)", text, re.M)
        items, macs, _ = check(images[0])
        d_bytes = sum(SHAPES[i % 8][0] * SHAPES[i % 8][1] * 4 for i in range(items))
        got = (int(req.group(1)) if req else None, int(st.group(1)) if st else None,
               int(tr.group(3)) if tr else None, int(tr.group(4)) if tr else None)
        want = (items, items, d_bytes, macs)
        print(f"{log}: requests/ok/D bytes/multiply-adds {got}, want {want}")
        ok = ok and got == want
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
