#!/usr/bin/env python3
"""Check the M2.7c tm_barrier test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_TM_BARRIER).

    check-tm-barrier.py OUT.png [--log run.log]

Every thread wrote pixels 4g..4g+3: thrdid, what it read from its partner's scratchpad slot after a tm_barrier
(round 1) and after a global barrier (round 2), and 0xA5000000 | its last tm_barrier count. The partner is the
same thread index on TP tp ^ 1 of the same TM; its values are recomputed here. Threads whose partner did not
run (a native run with an odd thread count) are skipped. With --log (a simulator run, --max-threads=4) every
TM must be complete (64 TPs x 4 threads), none skipped, the log must show 3 tm_barriers per TM, 1 barrier and
some barrier stalls waiting for scratchpad store acknowledgements. Exit 0 on PASS.
"""
import argparse, re, struct, sys
from PIL import Image

M32 = 0xFFFFFFFF

def value(tm, slot, rnd):
    x = ((tm << 16) ^ (slot << 4) ^ rnd ^ 0x9e3779b9) & M32
    x ^= x >> 16; x = (x * 0x7feb352d) & M32
    x ^= x >> 15; x = (x * 0x846ca68b) & M32
    x ^= x >> 16
    return x

def main():
    p = argparse.ArgumentParser()
    p.add_argument("png"); p.add_argument("--log")
    a = p.parse_args()
    im = Image.open(a.png).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    px = struct.unpack(f"<{len(im.tobytes()) // 4}I", im.tobytes())
    entries = {}
    for g in range(len(px) // 4):
        tid, r1, r2, mark = px[4 * g:4 * g + 4]
        if mark >> 24 == 0xA5:
            entries[(tid >> 16, (tid >> 8) & 0xFF, tid & 0xFF)] = (r1, r2, mark & 0xFFFFFF)
    checked = skipped = 0
    problems = []
    for (tm, tp, th), (r1, r2, count) in sorted(entries.items()):
        if count != 3: problems.append(f"TM {tm} TP {tp} thread {th}: tm_barrier count {count}, want 3")
        if (tm, tp ^ 1, th) not in entries:
            skipped += 1
            continue
        checked += 1
        slot = (tp ^ 1) * 4 + th
        if r1 != value(tm, slot, 1): problems.append(f"TM {tm} TP {tp} thread {th}: round 1 read 0x{r1:08x}, want 0x{value(tm, slot, 1):08x}")
        if r2 != value(tm, slot, 2): problems.append(f"TM {tm} TP {tp} thread {th}: round 2 read 0x{r2:08x}, want 0x{value(tm, slot, 2):08x}")
    tms = sorted({k[0] for k in entries})
    print(f"{a.png}: {len(entries)} threads in {len(tms)} TMs, {checked} checked, {skipped} without a partner, {len(problems)} problems")
    if checked == 0: problems.append("no thread checked")
    if a.log:
        log = open(a.log, errors="replace").read()
        per_tm = {tm: sum(1 for k in entries if k[0] == tm) for tm in tms}
        if skipped or any(n != 256 for n in per_tm.values()): problems.append(f"incomplete TMs or skipped threads: {per_tm}")
        tmb = re.findall(r"^TM barriers: (\d+)", log, re.M)
        bar = re.findall(r"^Barriers: (\d+)", log, re.M)
        stall = re.findall(r"^Barrier store-acknowledgement wait stall cycles: (\d+)", log, re.M)
        print(f"TM barriers {tmb[-1] if tmb else None} (want {3 * len(tms)}), barriers {bar[-1] if bar else None} (want 1), "
              f"store-ack stall cycles {stall[-1] if stall else None} (want > 0)")
        if not tmb or int(tmb[-1]) != 3 * len(tms): problems.append("tm_barrier count in the log")
        if not bar or int(bar[-1]) != 1: problems.append("barrier count in the log")
        if not stall or int(stall[-1]) == 0: problems.append("no barrier waited for a store acknowledgement")
    for q in problems[:12]: print("  " + q)
    print("PASS" if not problems else "FAIL")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
