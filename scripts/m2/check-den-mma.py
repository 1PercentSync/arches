#!/usr/bin/env python3
"""Check a synthetic denoiser output (one pass) against a float64 reference with a per-element error bound (M2.6d).

    check-den-mma.py OUT.png --width W --height H --channels C --path fp32|mma [--log run.log]

The reference regenerates the host's tokens and weights (rtm::RNG, seed 0, the order of generate_denoiser_buffers),
computes the kernel's arithmetic (src/trax-kernel/denoiser.hpp) in float64 and gives every output element
    out = key[c] + qk[c % 32] - v[c % 32]   (key: RMS-normalised times gain; qk, v: dot products over C)
two bounds. With S the sum of |key_c * w_c| over both projections:
    E32 = 4 (C + 8) 2^-24 (|key| + S)          FP32 rounding of the scalar kernel, built with -Ofast
    B16 = (2u + u^2) S + C 2^-24 + E32,  u = 2^-11   FP16 inputs (keys and weights each rounded once, products
                                                      and sums exact or FP32 by contract v1) on top of that
--path fp32 requires |out - ref| <= E32 everywhere (this validates the reference itself on the scalar kernel).
--path mma requires |out - ref| <= B16 everywhere, and that at least half of the elements show an error above
2^-18 (|key| + S): 64 times above FP32 rounding, 64 times below FP16 rounding, so it shows the FP16 path really ran
(--path fp32 must have none there). With --log (a simulator run of the -mma kernel) it also requires every mma
status to be ok and checks the counts the kernel must produce (M2.7f, operands in the TM scratchpad): mma requests;
no matrix-unit traffic through the L1 and no fenced stores; the matrix unit's scratchpad sector loads and stores;
DRAM stores only for the output tokens and the framebuffer; two named TM barrier rounds per window.
"""
import argparse, math, re, struct, sys
from PIL import Image

M32 = 0xFFFFFFFF

class RNG:  # include/rtm/rng.hpp
    def __init__(self, seed=0):
        u = (seed | (1 << 31)) & M32
        u = (u + (u << 10)) & M32; u ^= u >> 6
        u = (u + (u << 3)) & M32; u ^= u >> 11
        u = (u + (u << 15)) & M32
        self.state = u
    def randf(self):
        r = self.state
        self.state = (1664525 * self.state + 1013904223) & M32
        return struct.unpack("<f", struct.pack("<I", (r & 0x007FFFFF) | 0x3F800000))[0] - 1.0

def weight_count(c):  # den_weight_count, heads as in sim-config
    heads = 2 if c <= 64 else 4 if c <= 128 else 8
    return 4 * c + heads * (3 * c * 32 + 64 * 96) + (c // 8) * (2 * c * 32 + 32)

def key_token(k, x0, y0, w, h):  # den_key_token
    if k < 64: x, y = x0 + k % 8, y0 + k // 8
    elif k < 72: x, y = x0 + k - 64, y0 - 1
    elif k < 80: x, y = x0 + k - 72, y0 + 8
    elif k < 88: x, y = x0 - 1, y0 + k - 80
    else: x, y = x0 + 8, y0 + k - 88
    x = 1 if x < 0 else w - 2 if x >= w else x
    y = 1 if y < 0 else h - 2 if y >= h else y
    return y * w + x

def reference(w, h, c, limit):
    rng = RNG(0)
    tokens = [2.0 * rng.randf() - 1.0 for _ in range(2 * h * w * c)]   # den_regions = 2
    weights = [2.0 * rng.randf() - 1.0 for _ in range(c + 64 * c)]      # gain, qk and v projections of pass 0
    gain, wqk, wv = weights[:c], weights[c:c + 32 * c], weights[c + 32 * c:c + 64 * c]
    ref, e32, b16, mag = [0.0] * limit, [0.0] * limit, [0.0] * limit, [0.0] * limit
    u, eps32 = 2.0 ** -11, 2.0 ** -24
    for window in range((w // 8) * (h // 8)):
        x0, y0 = 8 * (window % (w // 8)), 8 * (window // (w // 8))
        for t in range(64):  # only the window's own 64 tokens reach the output
            base = key_token(t, x0, y0, w, h) * c
            key = tokens[base:base + c]
            scale = 1.0 / math.sqrt(2.0 ** -13 + sum(x * x for x in key))
            key = [key[i] * scale * gain[i] for i in range(c)]
            akey = [abs(x) for x in key]
            qk, v, s = [0.0] * 32, [0.0] * 32, [0.0] * 32
            for n in range(32):
                rq, rv = wqk[n * c:(n + 1) * c], wv[n * c:(n + 1) * c]
                qk[n] = sum(key[i] * rq[i] for i in range(c))
                v[n] = sum(key[i] * rv[i] for i in range(c))
                s[n] = sum(akey[i] * (abs(rq[i]) + abs(rv[i])) for i in range(c))
            out = ((y0 + t // 8) * w + x0 + t % 8) * c
            for i in range(c):
                if out + i >= limit: continue
                n = i % 32
                ref[out + i] = key[i] + qk[n] - v[n]
                mag[out + i] = akey[i] + s[n]
                e32[out + i] = 4 * (c + 8) * eps32 * (akey[i] + s[n])
                b16[out + i] = (2 * u + u * u) * s[n] + c * eps32 + e32[out + i]
    return ref, e32, b16, mag

def load(path):
    im = Image.open(path).convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM)  # written bottom row first
    return im.tobytes()

def scratch_traffic(windows, c):
    """Matrix-unit scratchpad sector loads and stores of the -mma denoiser (src/trax-kernel/denoiser.hpp, den_team_pass):
    per window and K chunk four products; each instruction loads every distinct 32-byte sector of A, Bt and (after the
    first chunk) C = D, and stores D row by row in sector pieces. Offsets follow den_scratch_* (128-byte aligned parts)."""
    a_bytes = (96 * c * 2 + 127) & ~127
    bt_bytes = (2 * 32 * c * 2 + 127) & ~127
    qk = a_bytes + bt_bytes
    def sectors(base, rows, ld, row_bytes, eb):
        out = set()
        for r in range(rows):
            begin = base + r * ld * eb
            out.update(range(begin & ~31, begin + row_bytes, 32))
        return out
    loads = stores = 0
    for k0 in range(0, c, 64):
        k = min(64, c - k0)
        for p in range(4):
            row0, rows = (64, 32) if p & 1 else (0, 64)
            d = qk + (0 if p < 2 else 96 * 32 * 4) + row0 * 32 * 4
            s = sectors(row0 * c * 2 + k0 * 2, rows, c, k * 2, 2) | sectors(a_bytes + (0 if p < 2 else 32 * c * 2) + k0 * 2, 32, c, k * 2, 2)
            if k0: s |= sectors(d, rows, 32, 128, 4)
            loads += len(s)
            stores += rows * 4  # 128-byte rows on 128-byte boundaries: four sector pieces each
    return windows * loads, windows * stores

def check_log(log, w, h, c, checked):
    windows, chunks = (w // 8) * (h // 8), (c + 63) // 64
    def last(pattern):
        found = re.findall(pattern, log, re.M)
        return [int(x) for x in found[-1]] if found and isinstance(found[-1], tuple) else int(found[-1]) if found else None
    problems = []
    requests = last(r"^MMA requests: (\d+)")
    ok = last(r"^MMA statuses: ok (\d+)")
    l1 = last(r"^MMA traffic: sector loads (\d+), stores (\d+)")
    sp = last(r"^MMA scratchpad traffic: sector loads (\d+), stores (\d+)")
    ordered = last(r"^MMA ordered stores: (\d+)")
    stores = last(r"^Stores: (\d+)")
    named = last(r"^Named TM barriers: (\d+)")
    want_requests = windows * 4 * chunks
    want_sp = list(scratch_traffic(windows, c))
    want_stores = windows * 64 * c + checked                            # output tokens and the framebuffer copy only
    print(f"mma requests {requests} (want {want_requests}), ok {ok}, L1 traffic {l1} (want [0, 0]), scratchpad traffic {sp} "
          f"(want {want_sp}), ordered stores {ordered} (want 0), DRAM stores {stores} (want {want_stores}), "
          f"named barrier rounds {named} (want {2 * windows})")
    if requests != want_requests: problems.append("mma request count")
    if ok != requests: problems.append("not every mma status is ok")
    if l1 != [0, 0]: problems.append("matrix-unit traffic through the L1")
    if sp != want_sp: problems.append("matrix-unit scratchpad traffic")
    if ordered != 0: problems.append("fenced stores")
    if stores != want_stores: problems.append("DRAM store count")
    if named != 2 * windows: problems.append("named TM barrier rounds")
    return problems

def main():
    p = argparse.ArgumentParser()
    p.add_argument("png"); p.add_argument("--width", type=int, required=True); p.add_argument("--height", type=int, required=True)
    p.add_argument("--channels", type=int, required=True); p.add_argument("--path", choices=["fp32", "mma"], required=True)
    p.add_argument("--log")
    a = p.parse_args()
    raw = load(a.png)
    checked = min(a.width * a.height * a.channels, len(raw) // 4)
    got = struct.unpack(f"<{checked}f", raw[:4 * checked])
    ref, e32, b16, mag = reference(a.width, a.height, a.channels, checked)
    err = [abs(got[i] - ref[i]) for i in range(checked)]
    bound = e32 if a.path == "fp32" else b16
    over = [i for i in range(checked) if not err[i] <= bound[i]]
    fp16_like = sum(1 for i in range(checked) if err[i] > 2.0 ** -18 * mag[i])
    worst = max(range(checked), key=lambda i: err[i] / bound[i])
    print(f"{a.png}: {checked} floats, path {a.path}: max |err| {max(err):.3e}, mean {sum(err) / checked:.3e}, "
          f"worst err/bound {err[worst] / bound[worst]:.3f} at [{worst}], {len(over)} over the bound, "
          f"{fp16_like} ({100.0 * fp16_like / checked:.1f}%) above 2^-18 (|key| + S)")
    problems = []
    if over: problems.append(f"{len(over)} elements over the bound, first [{over[0]}] got {got[over[0]]!r} ref {ref[over[0]]!r}")
    if a.path == "mma" and fp16_like * 2 < checked: problems.append("fewer than half of the elements show FP16-sized error: did the mma path run?")
    if a.path == "fp32" and fp16_like: problems.append("FP16-sized errors in the scalar path")
    if a.log: problems += check_log(open(a.log, errors="replace").read(), a.width, a.height, a.channels, checked)
    for q in problems: print("  " + q)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1

if __name__ == "__main__":
    sys.exit(main())
