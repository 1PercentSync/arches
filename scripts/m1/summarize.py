#!/usr/bin/env python3
"""Summarize arches run logs (one run per sub-directory containing run.log) as a markdown table.

Only the final per-unit summary at the end of each log is parsed, not the periodic interval dumps.
"""
import os, re, sys

def section(text, name):
    """Text of the final dashed section with this title, up to the next dashed header."""
    heads = [m for m in re.finditer(r"^-{5,}([^-\n][^\n]*?)-{5,}$", text, re.M)]
    s = ""
    for i, m in enumerate(heads):
        if m.group(1).strip() == name:
            end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
            s = text[m.end():end]
    return s

def grab(sec, pattern, group=1, default=""):
    m = re.search(pattern, sec, re.M)
    return m.group(group) if m else default

def parse(path):
    text = open(path, errors="replace").read()
    dram, l2, l1, tp, rt, perf, sim = (section(text, n) for n in ("DRAM", "L2$", "L1d$", "TP", "RT Core", "Performance Summary", "Simulation Summary"))
    return {
        "cycles":     grab(perf, r"^Cycles: (\d+)"),
        "mrays":      grab(perf, r"^MRays/s: (\d+)"),
        "tp_issue":   grab(tp,   r"^Issue Cycles: \d+ \(([\d.]+)%\)"),
        "tp_dstall":  grab(tp,   r"^Data Stall Cycles: \d+ \(([\d.]+)%\)"),
        "rt_issue":   grab(rt,   r"^Issue Cycles: \d+ \(([\d.]+)%\)"),
        "rt_rays":    grab(rt,   r"^Rays: (\d+)"),
        "l1_hit":     grab(l1,   r"^Hits: \d+ \(([\d.]+)%\)"),
        "l1_miss":    grab(l1,   r"^Misses: \d+ \(([\d.]+)%\)"),
        "l1_total":   grab(l1,   r"^Total: (\d+)"),
        "l2_hit":     grab(l2,   r"^Hits: \d+ \(([\d.]+)%\)"),
        "l2_miss":    grab(l2,   r"^Misses: \d+ \(([\d.]+)%\)"),
        "l2_total":   grab(l2,   r"^Total: (\d+)"),
        "dram_gbs":   grab(dram, r"^DRAM Read: +([\d.]+) GB/s"),
        "dram_pct":   grab(dram, r"^DRAM Read: +[\d.]+ GB/s +\(([\d.]+)%\)"),
        "dram_loads": grab(dram, r"^Loads: (\d+)"),
        "sim_s":      grab(sim,  r"^Simulation time: (\d+) s"),
    }

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    runs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "run.log")))
    cols = [("run", "run"), ("cycles", "cycles"), ("mrays", "MRays/s"), ("rt_rays", "RT rays"), ("tp_issue", "TP issue%"), ("tp_dstall", "TP data stall%"),
            ("rt_issue", "RTC issue%"), ("l1_total", "L1 req"), ("l1_hit", "L1 hit%"), ("l1_miss", "L1 miss%"), ("l2_total", "L2 req"), ("l2_hit", "L2 hit%"), ("l2_miss", "L2 miss%"),
            ("dram_loads", "DRAM loads"), ("dram_gbs", "DRAM GB/s"), ("dram_pct", "DRAM util%"), ("sim_s", "wall s")]
    print("| " + " | ".join(h for _, h in cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for r in runs:
        d = parse(os.path.join(root, r, "run.log")); d["run"] = r
        print("| " + " | ".join(str(d.get(k, "")) for k, _ in cols) + " |")

if __name__ == "__main__":
    main()
