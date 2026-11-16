#!/usr/bin/env python3
"""Check the key tokens the denoiser picked for every window.

While the block is a placeholder, pixel w holds the sum over window w's 96 keys of (k + 1) * token index, where
the keys are the window's 64 tokens row by row, then the 8 above, below, left and right, mirrored at the grid edge.

    check-den-windows.py arches-out.png run.log
"""
import re, sys
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
v = [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]
log = open(sys.argv[2], errors="replace").read()
width, height = (int(re.search(rf"^den-{d}: (\d+)", log, re.M).group(1)) for d in ("width", "height"))

def mirror(c, n):
    return min(abs(c), 2 * n - 2 - abs(c))

def checksum(x0, y0):
    keys = [(x, y) for y in range(y0, y0 + 8) for x in range(x0, x0 + 8)]
    keys += [(x, y0 - 1) for x in range(x0, x0 + 8)] + [(x, y0 + 8) for x in range(x0, x0 + 8)]
    keys += [(x0 - 1, y) for y in range(y0, y0 + 8)] + [(x0 + 8, y) for y in range(y0, y0 + 8)]
    return sum((k + 1) * (mirror(y, height) * width + mirror(x, width)) for k, (x, y) in enumerate(keys)) & 0xffffffff

expected = [checksum(x0, y0) for y0 in range(0, height, 8) for x0 in range(0, width, 8)]
wrong = sum(a != b for a, b in zip(v, expected))
print(f"windows {len(expected)}, wrong key checksums {wrong}, pixels written past them {sum(p != 0 for p in v[len(expected):])}")
ok = len(v) >= len(expected) and wrong == 0 and not any(v[len(expected):])
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
