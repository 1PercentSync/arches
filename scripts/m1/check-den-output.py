#!/usr/bin/env python3
"""Compare the denoiser's output on the simulator with a native run, and check the simulator's store count.

Both framebuffers hold the output region, one float per pixel, as far as it fits. The floats may differ in their
last bits: the two builds order the arithmetic differently. The simulator must have stored 64 x C floats per
window and pass, plus the pixels copied to the framebuffer.

    check-den-output.py arches-out.png trax_out.png run.log
"""
import re, struct, sys
from PIL import Image

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM) #written bottom row first
    return im.tobytes()

sim, native = load(sys.argv[1]), load(sys.argv[2])
log = open(sys.argv[3], errors="replace").read()
width, height, channels, passes = (int(re.search(rf"^den-{d}: (\d+)", log, re.M).group(1)) for d in ("width", "height", "channels", "passes"))

grid = width * height * channels
checked = min(grid, len(sim) // 4)
a, b = struct.unpack(f"<{checked}f", sim[:4 * checked]), struct.unpack(f"<{checked}f", native[:4 * checked])
wrong = sum(not abs(x - y) <= 1e-5 + 1e-4 * abs(y) for x, y in zip(a, b))
identical = sum(sim[4 * i:4 * i + 4] == native[4 * i:4 * i + 4] for i in range(checked))
print(f"output floats {grid}, compared {checked}: {identical} bit-identical, {wrong} outside the tolerance")

stores = int(re.findall(r"^Stores: (\d+)", log, re.M)[-1])
expected = (width // 8) * (height // 8) * 64 * channels * passes + checked
print(f"simulator stores {stores}, expected {expected}")

ok = len(sim) == len(native) and checked > 0 and wrong == 0 and stores == expected
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
