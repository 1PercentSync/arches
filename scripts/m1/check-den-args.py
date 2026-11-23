#!/usr/bin/env python3
"""Check the output of the denoiser arguments test kernel against a native run of it.

The framebuffer holds, one value per pixel: den_width, den_height, den_channels, den_heads, den_passes,
den_regions, then every token float, then every weight float, then zeros.

    check-den-args.py arches-out.png trax_out.png
"""
import sys
from PIL import Image

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
    return [r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata()]

sim, native = load(sys.argv[1]), load(sys.argv[2])
width, height, channels, heads, passes, regions = sim[:6]
tokens = regions * height * width * channels
weights = passes * (4 * channels + heads * (3 * channels * 32 + 64 * 96) + (channels // 8) * (2 * channels * 32 + 32))
used = 6 + tokens + weights
print(f"grid {width}x{height}, channels {channels}, heads {heads}, passes {passes}, regions {regions}")
print(f"pixels {len(sim)}, tokens {tokens}, weights {weights}")

differing = sum(a != b for a, b in zip(sim, native))
print(f"pixels differing from the native run: {differing}")
ok = len(sim) == len(native) and differing == 0
if used > len(sim):
    print(f"framebuffer too small: {used} pixels needed"); ok = False
else:
    data, rest = sim[6:used], sim[used:]
    print(f"distinct data values: {len(set(data))}, non-zero pixels after the data: {sum(v != 0 for v in rest)}")
    ok = ok and len(set(data)) > len(data) // 2 and not any(rest)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
