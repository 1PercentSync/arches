#!/usr/bin/env python3
"""Check the denoiser's normalised key tokens for every window.

While the rest of the block is a placeholder, pixel w holds as a float the sum over window w's 96 x C normalised
key floats of value * (position + 1). The keys are the window's 64 tokens row by row, then the 8 above, below,
left and right, mirrored at the grid edge; each is scaled by 1 / sqrt(sum of squares + 2^-13) and a gain per
channel. The expected sums come from regenerating the simulator's initial tokens and weights.

    check-den-windows.py arches-out.png run.log
"""
import math, re, struct, sys
from PIL import Image

REGIONS = 2 #token regions the simulator allocates

im = Image.open(sys.argv[1]).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
pixels = [bytes(p) for p in im.getdata()]
log = open(sys.argv[2], errors="replace").read()
width, height, channels = (int(re.search(rf"^den-{d}: (\d+)", log, re.M).group(1)) for d in ("width", "height", "channels"))

def initial_floats(n):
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

grid = width * height * channels
floats = initial_floats(REGIONS * grid + channels)
tokens, gain = floats[:grid], floats[REGIONS * grid:] #region 0 is the first pass's input, the weights follow the tokens
windows, wrong = 0, 0
for y0 in range(0, height, 8):
    for x0 in range(0, width, 8):
        keys = [(x, y) for y in range(y0, y0 + 8) for x in range(x0, x0 + 8)]
        keys += [(x, y0 - 1) for x in range(x0, x0 + 8)] + [(x, y0 + 8) for x in range(x0, x0 + 8)]
        keys += [(x0 - 1, y) for y in range(y0, y0 + 8)] + [(x0 + 8, y) for y in range(y0, y0 + 8)]
        expected, scale = 0.0, 0.0
        for k, (x, y) in enumerate(keys):
            base = (mirror(y, height) * width + mirror(x, width)) * channels
            key = tokens[base:base + channels]
            norm = 1.0 / math.sqrt(2.0**-13 + sum(v * v for v in key))
            for c in range(channels):
                term = key[c] * norm * gain[c] * (k * channels + c + 1)
                expected += term; scale += abs(term)
        got = struct.unpack("<f", pixels[windows])[0]
        wrong += not abs(got - expected) <= 1e-5 * scale #float32 arithmetic in another order
        windows += 1

written_past = sum(p != b"\0\0\0\0" for p in pixels[windows:])
print(f"windows {windows}, wrong sums {wrong}, pixels written past them {written_past}")
ok = len(pixels) >= windows and wrong == 0 and written_past == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
