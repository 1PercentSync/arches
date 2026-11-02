#!/usr/bin/env python3
"""Build/run the Phase 4 standalone workload and verify native/simulator results.

No scene dataset or third-party Python packages required. Build arches and trax first.
Set RISCV_CXX or put riscv64-unknown-elf-g++ on PATH. Example:
  python3 scripts/m1/phase4-denoiser.py --suite full
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def run(command, cwd, log, timeout):
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([str(x) for x in command], cwd=cwd, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {command}\n{log.read_text(errors='replace')[-4000:]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/release/arches")
    parser.add_argument("--native", type=Path, default=ROOT / "build/release/trax")
    parser.add_argument("--output", type=Path, default=ROOT / "results/m1-phase4")
    parser.add_argument("--suite", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    for binary in [args.binary, args.native]:
        if not binary.is_file():
            raise FileNotFoundError(f"build executable first: {binary}")
    run(["make", "-C", ROOT / "src/trax-kernel", "riscv/denoiser"], ROOT,
        args.output / "kernel-build.log", args.timeout)
    cases = [("identity", 16, 16, 4, 4), ("random", 6, 9, 3, 3), ("random", 16, 16, 4, 4)]
    if args.suite == "full":
        cases += [("random", 32, 32, 8, 4), ("random", 64, 64, 16, 4)]
    manifest = {"suite": args.suite, "seed": 1, "runs": []}
    rows = []
    for pattern, h, w, channels, window in cases:
        tag = f"{pattern}-{h}x{w}-c{channels}-w{window}"
        common = ["--workload=denoiser", f"--denoiser-height={h}", f"--denoiser-width={w}",
                  f"--denoiser-channels={channels}", f"--denoiser-window={window}",
                  f"--denoiser-pattern={pattern}", "--denoiser-seed=1"]
        reports = []
        for backend, binary in [("native", args.native), ("simulator", args.binary)]:
            directory = args.output / tag / backend
            directory.mkdir(parents=True, exist_ok=True)
            report = directory / "denoiser-result.json"
            report.unlink(missing_ok=True)  #never accept a stale result after a failed run
            command = [binary.resolve(), *common]
            if backend == "simulator":
                command += [f"--kernel-path={ROOT}/src/trax-kernel/riscv/denoiser"]
            run(command, directory, directory / "run.log", args.timeout)
            data = json.loads(report.read_text())
            if not data["passed"] or data["backend"] != backend:
                raise RuntimeError(f"validation failed: {report}")
            expected = h * w * channels
            if data["completed_mix"] != expected or data["completed_project"] != expected:
                raise RuntimeError(f"incomplete workload: {report}")
            total1 = data["l1_hits"] + data["l1_misses"] + data["l1_half_misses"]
            total2 = data["l2_hits"] + data["l2_misses"] + data["l2_half_misses"]
            rows.append({"case": tag, "backend": backend, "elements": expected,
                         "macs": data["expected_macs"], "cycles": data["cycles"],
                         "l1_hit_percent": 100 * data["l1_hits"] / total1 if total1 else "",
                         "l2_hit_percent": 100 * data["l2_hits"] / total2 if total2 else "",
                         "dram_read_bytes": data["dram_read_bytes"], "dram_write_bytes": data["dram_write_bytes"],
                         "max_abs_error": data["max_abs_error"]})
            manifest["runs"].append({"case": tag, "backend": backend, "command": [str(x) for x in command]})
            reports.append(data)
            print(f"PASS {tag} {backend}: elements={expected} cycles={data['cycles']} max_error={data['max_abs_error']:.3g}", flush=True)
        if not math.isclose(reports[0]["checksum"], reports[1]["checksum"], rel_tol=1e-4, abs_tol=1e-5):
            raise RuntimeError(f"native/simulator checksum mismatch: {tag}")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"All {len(cases)} cases passed; summary: {args.output / 'summary.csv'}")


if __name__ == "__main__":
    main()
