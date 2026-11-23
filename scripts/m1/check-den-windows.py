#!/usr/bin/env python3
"""Check the denoiser's output tokens.

The framebuffer holds the output region, one float per pixel, as far as it fits. While the block stops after
the projections, an output token is its input token scaled by 1 / sqrt(sum of squares + 2^-13) and a gain per
channel, plus its 32 dot products with the query/key projection's rows, minus those with the value projection's,
both repeated over the channels. The expected values come from regenerating the simulator's initial tokens and
weights.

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
floats = initial_floats(REGIONS * grid + channels + 2 * 32 * channels)
tokens, weights = floats[:grid], floats[REGIONS * grid:] #region 0 is the first pass's input, the weights follow the tokens
gain = weights[:channels]
qk_rows, v_rows = ([weights[base + j * channels:base + (j + 1) * channels] for j in range(32)] for base in (channels, 33 * channels))
checked = min(grid, len(pixels) // 4)
got = struct.unpack(f"<{checked}f", pixels[:4 * checked])
wrong = 0
for t in range(0, checked, channels):
    token = tokens[t:t + channels]
    norm = 1.0 / math.sqrt(2.0**-13 + sum(v * v for v in token))
    key = [token[c] * norm * gain[c] for c in range(channels)]
    qk, v = ([sum(a * b for a, b in zip(key, row)) for row in rows] for rows in (qk_rows, v_rows))
    for c in range(min(channels, checked - t)):
        expected = key[c] + qk[c % 32] - v[c % 32]
        wrong += not abs(got[t + c] - expected) <= 1e-5 + 1e-4 * abs(expected) #float32 arithmetic in another order

written_past = sum(b != 0 for b in pixels[4 * checked:])
print(f"output floats {grid}, checked {checked}, wrong {wrong}, bytes written past them {written_past}")
ok = checked > 0 and wrong == 0 and written_past == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
