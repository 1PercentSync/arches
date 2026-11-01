#!/usr/bin/env python3
"""Check the output of the thrdid test kernel.

Each framebuffer pixel holds the packed id of the hardware thread that processed it:
[31:16] TM index, [15:8] TP index within the TM, [7:0] thread index within the TP.
Verifies every id is in range and that every (TM, TP, thread) triple of the configured
machine appears at least once. Exit status is non-zero on failure.

    check-thrdid.py arches-out.png NUM_TMS NUM_TPS NUM_THREADS
"""
import sys
from PIL import Image

png, tms, tps, threads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
im = Image.open(png).convert("RGBA")
ids = [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]

seen = set(ids)
bad = [i for i in seen if (i >> 16) >= tms or ((i >> 8) & 0xff) >= tps or (i & 0xff) >= threads]
expected = tms * tps * threads
missing = expected - len(seen - set(bad))

print(f"pixels {len(ids)}, distinct ids {len(seen)}, expected triples {expected}")
print(f"out-of-range ids: {len(bad)}" + (f" e.g. {[hex(b) for b in bad[:5]]}" if bad else ""))
print(f"missing triples: {missing}")
per_tm = {}
for i in seen: per_tm[i >> 16] = per_tm.get(i >> 16, 0) + 1
print(f"TMs seen: {len(per_tm)}, ids per TM: min {min(per_tm.values())} max {max(per_tm.values())}")
sys.exit(0 if not bad and missing == 0 else 1)
