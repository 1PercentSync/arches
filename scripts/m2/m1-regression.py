#!/usr/bin/env python3
"""Re-run the three small M1 regressions (serial, TM split, thread split) with the exact arguments of the
2026-11-30 merge verification and compare against its saved results: cycles must be equal and every snapshot
file (input, weights, layout, per-frame PT and denoiser outputs, metrics) byte-identical.

Changes for M2 must keep kernels that never issue mma unchanged, so this should pass after every M2 step.

    m1-regression.py --arches-bin BIN --kernel-dir DIR --config-dir DIR --dataset-dir DIR \
                     --baseline-dir .../merge-resolution-20261130/validation-runs/aea03050b8 [--out DIR]

The kernel directory must hold the `serial` and `parallel` kernels built from the current tree.
"""
import argparse
import filecmp
import json
import subprocess
import sys
from pathlib import Path

COMMON = ["--scene-name=cornell-box", "--framebuffer-width=16", "--framebuffer-height=16", "--bounces=2",
          "--den-width=8", "--den-height=8", "--den-channels=8", "--den-passes=1",
          "--stack-size=65536", "--max-threads=4", "--heap-base=1048576", "--m1-metrics=1",
          "--pregen-rays=0", "--bvh-preset=0", "--bvh-merging=0", "--logging-interval=1000000"]

def flags(name, kernels):
    if name == "serial":
        return ["--workload=pt", "--serial-stats=1", "--serial-buffers=2", "--serial-frames=2",
                f"--kernel-path={kernels / 'serial'}"]
    return ["--workload=parallel", "--parallel-frames=2", f"--parallel-split={name}", "--pt-share=50",
            f"--kernel-path={kernels / 'parallel'}"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arches-bin", type=Path, required=True)
    p.add_argument("--kernel-dir", type=Path, required=True)
    p.add_argument("--config-dir", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/m1-regression"))
    a = p.parse_args()

    ok = True
    for name in ("serial", "tm", "thread"):
        run_dir = a.out / name
        snapshots = run_dir / "snapshots"
        snapshots.mkdir(parents=True, exist_ok=True)
        argv = [str(a.arches_bin), f"--config-dir={a.config_dir}", f"--dataset-dir={a.dataset_dir}", *COMMON,
                *flags(name, a.kernel_dir), f"--m1-snapshot-dir={snapshots}"]
        with open(run_dir / "stdout.log", "w") as log:
            code = subprocess.run(argv, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT).returncode
        base = a.baseline_dir / name / "snapshots"
        cycles = json.loads((snapshots / "metrics.json").read_text())["totals"]["cycles"] if code == 0 else None
        base_cycles = json.loads((base / "metrics.json").read_text())["totals"]["cycles"]
        files = sorted(f.name for f in base.iterdir() if f.is_file())
        differing = [f for f in files if not (snapshots / f).is_file() or not filecmp.cmp(base / f, snapshots / f, shallow=False)]
        extra = sorted(f.name for f in snapshots.iterdir() if f.is_file() and f.name not in files)
        same = code == 0 and cycles == base_cycles and not differing and not extra
        ok = ok and same
        print(f"{name}: exit {code}, cycles {cycles} (baseline {base_cycles}), "
              f"{len(files) - len(differing)}/{len(files)} snapshot files identical"
              + (f", differing {differing}" if differing else "") + (f", extra {extra}" if extra else ""))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
