#!/usr/bin/env python3
"""Check the output of the barrier test kernel: lower half of the framebuffer must be 2, upper half 4.

    check-barrier.py arches-out.png
"""
import sys
from collections import Counter
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGBA")
im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM) #the PNG is written bottom row first; restore framebuffer order
v = [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]
half = len(v) // 2
lo, hi = Counter(v[:half]), Counter(v[half:])
print(f"pixels {len(v)}; lower half values: {dict(lo)}; upper half values: {dict(hi)}")
ok = lo == Counter({2: half}) and hi == Counter({4: len(v) - half})
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
