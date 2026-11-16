#!/usr/bin/env python3
"""Check the denoiser's output tokens.

The framebuffer holds the output region, one float per pixel, as far as it fits. While the block stops after
the key norm, every output token is its input token scaled by 1 / sqrt(sum of squares + 2^-13) and a gain per
channel. The expected values come from regenerating the simulator's initial tokens and weights.

    check-den-windows.py arches-out.png run.log
"""
import math, re, struct, sys
from PIL import Image

REGIONS = 2 #token regions the simulator allocates

im = Image.open(sys.argv[1]).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
pixels = im.tobytes()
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

grid = width * height * channels
floats = initial_floats(REGIONS * grid + channels)
tokens, gain = floats[:grid], floats[REGIONS * grid:] #region 0 is the first pass's input, the weights follow the tokens
checked = min(grid, len(pixels) // 4)
got = struct.unpack(f"<{checked}f", pixels[:4 * checked])
wrong = 0
for t in range(0, checked, channels):
    token = tokens[t:t + channels]
    norm = 1.0 / math.sqrt(2.0**-13 + sum(v * v for v in token))
    for c in range(min(channels, checked - t)):
        expected = token[c] * norm * gain[c]
        wrong += not abs(got[t + c] - expected) <= 1e-5 + 1e-4 * abs(expected) #float32 arithmetic in another order

written_past = sum(b != 0 for b in pixels[4 * checked:])
print(f"output floats {grid}, checked {checked}, wrong {wrong}, bytes written past them {written_past}")
ok = checked > 0 and wrong == 0 and written_past == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
