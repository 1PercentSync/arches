#!/usr/bin/env python3
"""Run and compare the M1 Phase 5 serial workloads."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
KERNEL_SOURCE = ROOT / "src" / "trax-kernel"
RUNTIME = ROOT.parent / "arches-runtime"
MODES = {"pt-only": "idle", "mixed": "denoiser"}
COMPARE = ("cycles", "l1_misses", "l2_misses", "dram_read_bytes")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = Path(os.environ.get("ARCHES_RUNTIME_ROOT", RUNTIME))
    parser.add_argument("--arches-bin", type=Path,
                        default=Path(os.environ.get("ARCHES_BIN", runtime / "release" / "arches")))
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path(os.environ.get("ARCHES_DATASET_DIR", ROOT / "datasets")))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "m1-phase5-serial",
                        help="parent directory for unique run folders")
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--bounces", type=int, default=2)
    parser.add_argument("--pt-width", type=int, default=16)
    parser.add_argument("--pt-height", type=int, default=16)
    parser.add_argument("--den-width", type=int, default=16)
    parser.add_argument("--den-height", type=int, default=16)
    parser.add_argument("--den-channels", type=int, default=8)
    parser.add_argument("--max-threads", type=int, default=1)
    parser.add_argument("--stack-size", type=int, default=65536)
    args = parser.parse_args()
    if args.frames < 2 or args.bounces < 0:
        parser.error("the comparison requires at least two frames and nonnegative bounces")
    for name, multiple in (("pt_width", 4), ("pt_height", 8), ("den_width", 8),
                           ("den_height", 8), ("den_channels", 8)):
        value = getattr(args, name)
        if value < multiple or value % multiple:
            parser.error(f"--{name.replace('_', '-')} must be a positive multiple of {multiple}")
    args.arches_bin = args.arches_bin.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    if not args.arches_bin.is_file() or not os.access(args.arches_bin, os.X_OK):
        parser.error(f"build Arches first or point --arches-bin to an executable: {args.arches_bin}")
    if not (args.dataset_dir / f"{args.scene}.obj").is_file():
        parser.error(f"scene OBJ not found under --dataset-dir: {args.dataset_dir}")
    return args


def run_logged(argv, cwd, log_path):
    with log_path.open("wb") as log:
        result = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} exited with {result.returncode}; see {log_path}")


def read_stages(log_path, mode, frames):
    prefix = "Serial phase: "
    with log_path.open(encoding="utf-8", errors="replace") as log:
        rows = [dict(field.split("=", 1) for field in line[len(prefix):].split())
                for line in log if line.startswith(prefix)]
    expected = [(str(frame), phase) for frame in range(frames) for phase in ("pt", MODES[mode])]
    if ([(row["frame"], row["phase"]) for row in rows] != expected
            or any(row["mode"] != mode for row in rows)):
        raise ValueError(f"{log_path}: expected {2 * frames} ordered phases for {mode}")
    end = 0
    for row in rows:
        start = int(row["start_cycle"])
        cycles = int(row["cycles"])
        if start != end or cycles <= 0 or start + cycles != int(row["end_cycle"]):
            raise ValueError(f"{log_path}: invalid cycle interval for frame {row['frame']}")
        end = int(row["end_cycle"])
    return rows


def compare_pt(control, mixed, expected_pixels):
    result = []
    for baseline, workload in zip(control[::2], mixed[::2]):
        if (int(baseline["pixels"]) != expected_pixels or int(workload["pixels"]) != expected_pixels
                or baseline["rt_rays"] != workload["rt_rays"]):
            raise ValueError(f"PT work differs in frame {baseline['frame']}")
        row = {"frame": baseline["frame"], "cold_start": int(baseline["frame"] == "0"),
               "pixels": expected_pixels, "rt_rays": baseline["rt_rays"]}
        for metric in COMPARE:
            pt_value, mixed_value = int(baseline[metric]), int(workload[metric])
            row[f"pt_only_{metric}"] = pt_value
            row[f"mixed_{metric}"] = mixed_value
            row[f"delta_{metric}"] = mixed_value - pt_value
        result.append(row)
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    args = parse_args()
    parent = args.out.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Phase 5 results: {run_dir}", flush=True)
    elf = run_dir / "serial.elf"
    common = [
        str(args.arches_bin), f"--kernel-path={elf}", f"--dataset-dir={args.dataset_dir}",
        f"--scene-name={args.scene}", f"--serial-frames={args.frames}", "--serial-stats=1",
        f"--framebuffer-width={args.pt_width}", f"--framebuffer-height={args.pt_height}",
        f"--bounces={args.bounces}", f"--max-threads={args.max_threads}", f"--stack-size={args.stack_size}",
        f"--den-width={args.den_width}", f"--den-height={args.den_height}",
        f"--den-channels={args.den_channels}", "--den-passes=1",
    ]
    runs = {mode: {"cwd": str(run_dir / mode),
                   "argv": [*common, f"--serial-pt-only={int(mode == 'pt-only')}"]}
            for mode in MODES}
    manifest = {
        "status": "incomplete",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "arches_sha256": sha256(args.arches_bin),
        "runs": runs,
    }

    def save_manifest():
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Build in a unique directory with a space-free path relative to the Makefile.
    kernel_root = RUNTIME / "kernels" / "trax"
    kernel_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase5-", dir=kernel_root) as build_dir:
        relative_dir = os.path.relpath(build_dir, KERNEL_SOURCE)
        build = ["make", f"RISCV_OUTPUT_DIR={relative_dir}", "riscv/serial"]
        manifest["build"] = {"cwd": str(KERNEL_SOURCE), "argv": build,
                             "environment": {name: os.environ[name] for name in
                                             ("RISCV_CXX", "RISCV_FLAGS") if name in os.environ}}
        save_manifest()
        run_logged(build, KERNEL_SOURCE, run_dir / "build.log")
        shutil.copyfile(Path(build_dir) / "serial", elf)

    manifest["serial_elf_sha256"] = sha256(elf)
    save_manifest()
    stages = {}
    framebuffers = {}
    for mode, run in runs.items():
        print(f"Running {mode} ({args.frames} frames)...", flush=True)
        cwd = Path(run["cwd"])
        cwd.mkdir()
        log_path = cwd / "run.log"
        run_logged(run["argv"], cwd, log_path)
        stages[mode] = read_stages(log_path, mode, args.frames)
        framebuffers[mode] = sha256(cwd / "arches-out.png")

    comparison = compare_pt(stages["pt-only"], stages["mixed"], args.pt_width * args.pt_height)
    if framebuffers["pt-only"] != framebuffers["mixed"]:
        raise ValueError("final PT framebuffer differs between the two runs")
    write_csv(run_dir / "stages.csv", stages["pt-only"] + stages["mixed"])
    write_csv(run_dir / "pt-comparison.csv", comparison)
    manifest["final_pt_png_sha256"] = framebuffers["pt-only"]
    manifest["status"] = "complete"
    save_manifest()
    print(f"Comparison: {run_dir / 'pt-comparison.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Phase 5 comparison failed: {exc}")
