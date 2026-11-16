#!/usr/bin/env python3
"""Check the key tokens the denoiser read for every window.

While the rest of the block is a placeholder, pixel w holds as a float the sum over window w's 96 x C key floats
of value * (position + 1). The keys are the window's 64 tokens row by row, then the 8 above, below, left and
right, mirrored at the grid edge. The expected sums come from regenerating the simulator's initial tokens.

    check-den-windows.py arches-out.png run.log
"""
import re, struct, sys
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
pixels = [bytes(p) for p in im.getdata()]
log = open(sys.argv[2], errors="replace").read()
width, height, channels = (int(re.search(rf"^den-{d}: (\d+)", log, re.M).group(1)) for d in ("width", "height", "channels"))

def initial_tokens(n):
    """The first n floats of generate_denoiser_buffers: rtm::RNG(0), each mapped to [-1, 1)"""
    state = 0x80000000
    for shift_left, shift_right in ((10, 6), (3, 11), (15, None)): #rtm::RNG::hash
        state = (state + (state << shift_left)) & 0xffffffff
        if shift_right: state ^= state >> shift_right
    out = []
    for _ in range(n):
        out.append((state & 0x7fffff) / 2**22 - 1.0)
        state = (1664525 * state + 1013904223) & 0xffffffff
    return out

def mirror(c, n):
    return min(abs(c), 2 * n - 2 - abs(c))

tokens = initial_tokens(width * height * channels) #region 0, the first pass's input
windows, wrong = 0, 0
for y0 in range(0, height, 8):
    for x0 in range(0, width, 8):
        keys = [(x, y) for y in range(y0, y0 + 8) for x in range(x0, x0 + 8)]
        keys += [(x, y0 - 1) for x in range(x0, x0 + 8)] + [(x, y0 + 8) for x in range(x0, x0 + 8)]
        keys += [(x0 - 1, y) for y in range(y0, y0 + 8)] + [(x0 + 8, y) for y in range(y0, y0 + 8)]
        expected, scale = 0.0, 0.0
        for k, (x, y) in enumerate(keys):
            base = (mirror(y, height) * width + mirror(x, width)) * channels
            for c in range(channels):
                term = tokens[base + c] * (k * channels + c + 1)
                expected += term; scale += abs(term)
        got = struct.unpack("<f", pixels[windows])[0]
        wrong += not abs(got - expected) <= 1e-5 * scale #float32 sums in another order
        windows += 1

written_past = sum(p != b"\0\0\0\0" for p in pixels[windows:])
print(f"windows {windows}, wrong key sums {wrong}, pixels written past them {written_past}")
ok = len(pixels) >= windows and wrong == 0 and written_past == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
