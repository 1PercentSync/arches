#!/usr/bin/env python3
"""Check the output of the stack test kernel: every pixel holds the number of stack words that read back intact.

    check-stack.py arches-out.png WORDS
"""
import sys
from collections import Counter
from PIL import Image

im = Image.open(sys.argv[1]).convert("RGBA")
counts = Counter(r | (g << 8) | (b << 16) | (a << 24) for r, g, b, a in im.getdata())
print(f"pixels {sum(counts.values())}; intact words per pixel: {dict(counts)}")
ok = set(counts) == {int(sys.argv[2])}
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
