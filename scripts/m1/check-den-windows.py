#!/usr/bin/env python3
"""Check which hardware threads took the denoiser's windows.

While the block is a placeholder, pixel w holds the id of the thread that took window w with bit 31 set:
[30:16] TM index, [15:8] TP index within the TM, [7:0] thread index within the TP.

    check-den-windows.py arches-out.png run.log
"""
import re, sys
from collections import Counter
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
v = [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]
log = open(sys.argv[2], errors="replace").read()
windows = int(re.search(r"^den-width: (\d+)", log, re.M).group(1)) // 8 * (int(re.search(r"^den-height: (\d+)", log, re.M).group(1)) // 8)

taken, rest = v[:windows], v[windows:]
per_tm = Counter((t >> 16) & 0x7fff for t in taken)
per_tp = Counter((t >> 8) & 0x7fffff for t in taken)
print(f"windows {windows}, taken {sum(t >> 31 for t in taken)}, pixels written past them {sum(p != 0 for p in rest)}")
print(f"TMs used {len(per_tm)}, most windows on one TM {max(per_tm.values())}; TPs used {len(per_tp)}, most windows on one TP {max(per_tp.values())}")
ok = len(v) >= windows and all(t >> 31 for t in taken) and not any(rest)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
