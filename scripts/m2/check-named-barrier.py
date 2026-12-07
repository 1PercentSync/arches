#!/usr/bin/env python3
"""Check the M2.7e named TM barrier test kernel (src/trax-kernel/main.cpp, TRAX_KERNEL_TEST_NAMED_BARRIER).

    check-named-barrier.py OUT.png [--log run.log]

Every thread wrote words 8g .. 8g+4: thrdid, what it read from its partner (tp ^ 2, same thread) after round 1 and
after its team's last round (team 0: round 2 with barrier id 1; team 1: round 5 with id 2, run while team 0 was parked
at the global barrier), what it read from (tp ^ 1, same thread) of the other team after round 9 (id 0, the whole TM),
and 0xA5000000 | team << 20 | completed rounds of the team's id << 8 | completed rounds of id 0. Team = (tp + thread)
& 1. Reads whose writer did not run (a native run with few threads) are skipped. With --log (a simulator run,
--max-threads=4) every TM must be complete (256 threads), every read checked, and the log must show per TM
2 x 2 + 2 x 5 + 2 = 16 named barrier rounds, 1 barrier and some barrier stalls waiting for scratchpad store
acknowledgements. Exit 0 on PASS.
"""
import argparse, re, struct, sys
from PIL import Image

M32 = 0xFFFFFFFF

def value(tm, slot, rnd):
    x = ((tm << 16) ^ (slot << 4) ^ rnd ^ 0x85ebca6b) & M32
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
    for g in range(len(px) // 8):
        tid, r1, rlast, rival, mark = px[8 * g:8 * g + 5]
        if mark >> 24 == 0xA5:
            entries[(tid >> 16, (tid >> 8) & 0xFF, tid & 0xFF)] = (r1, rlast, rival, mark)
    checked = skipped = 0
    problems = []
    for (tm, tp, th), (r1, rlast, rival, mark) in sorted(entries.items()):
        where = f"TM {tm} TP {tp} thread {th}"
        team = (tp + th) & 1
        rounds = 5 if team else 2
        want_mark = 0xA5000000 | (team << 20) | ((2 * rounds) << 8) | 2
        if mark != want_mark: problems.append(f"{where}: mark 0x{mark:08x}, want 0x{want_mark:08x}")
        mate, other = (tm, tp ^ 2, th), (tm, tp ^ 1, th)
        if mate in entries:
            checked += 1
            s = (tp ^ 2) * 4 + th
            if r1 != value(tm, s, 1): problems.append(f"{where}: round 1 read 0x{r1:08x}, want 0x{value(tm, s, 1):08x}")
            if rlast != value(tm, s, rounds): problems.append(f"{where}: round {rounds} read 0x{rlast:08x}, want 0x{value(tm, s, rounds):08x}")
        else: skipped += 1
        if other in entries:
            checked += 1
            s = (tp ^ 1) * 4 + th
            if rival != value(tm, s, 9): problems.append(f"{where}: round 9 read 0x{rival:08x}, want 0x{value(tm, s, 9):08x}")
        else: skipped += 1
    tms = sorted({k[0] for k in entries})
    print(f"{a.png}: {len(entries)} threads in {len(tms)} TMs, {checked} reads checked, {skipped} skipped, {len(problems)} problems")
    if checked == 0: problems.append("no read checked")
    if a.log:
        log = open(a.log, errors="replace").read()
        per_tm = {tm: sum(1 for k in entries if k[0] == tm) for tm in tms}
        if skipped or any(n != 256 for n in per_tm.values()): problems.append(f"incomplete TMs or skipped reads: {per_tm}")
        last = lambda pattern: (re.findall(pattern, log, re.M) or [None])[-1]
        named, bar, stall = last(r"^Named TM barriers: (\d+)"), last(r"^Barriers: (\d+)"), last(r"^Barrier store-acknowledgement wait stall cycles: (\d+)")
        print(f"named barrier rounds {named} (want {16 * len(tms)}), barriers {bar} (want 1), store-ack stall cycles {stall} (want > 0)")
        if not named or int(named) != 16 * len(tms): problems.append("named barrier count in the log")
        if not bar or int(bar) != 1: problems.append("barrier count in the log")
        if not stall or int(stall) == 0: problems.append("no barrier waited for a store acknowledgement")
    for q in problems[:12]: print("  " + q)
    print("PASS" if not problems else "FAIL")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
