#!/usr/bin/env python3
"""Compare the M1 serial, TM-partitioned, and thread-interleaved workloads."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from experiment_io import read_records, read_serial_stages, run_logged, sha256, validate_intervals, write_csv


ROOT = Path(__file__).resolve().parents[2]
KERNEL_SOURCE = ROOT / "src" / "trax-kernel"
RUNTIME = ROOT.parent / "arches-runtime"
SPLITS = ("tm", "thread")
COUNTERS = ("pixels", "windows", "rt_rays", "dram_read_bytes", "dram_write_bytes",
            "l1_hits", "l1_half_misses", "l1_misses", "l2_hits", "l2_half_misses", "l2_misses")
ISSUE_COUNTERS = ("pt_issue_cycles", "denoiser_issue_cycles", "overlap_issue_cycles")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    runtime = Path(os.environ.get("ARCHES_RUNTIME_ROOT", RUNTIME))
    parser.add_argument("--arches-bin", type=Path,
                        default=Path(os.environ.get("ARCHES_BIN", runtime / "release" / "arches")))
    parser.add_argument("--dataset-dir", type=Path,
                        default=Path(os.environ.get("ARCHES_DATASET_DIR", ROOT / "datasets")))
    parser.add_argument("--config-dir", type=Path, help="default: config-files beside the simulator")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "m1-phase6-parallel")
    parser.add_argument("--scene", default="cornell-box")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--bounces", type=int, default=2)
    parser.add_argument("--pt-width", type=int, default=16)
    parser.add_argument("--pt-height", type=int, default=16)
    parser.add_argument("--den-width", type=int, default=16)
    parser.add_argument("--den-height", type=int, default=16)
    parser.add_argument("--den-channels", type=int, default=8)
    parser.add_argument("--pt-share", type=int, default=50)
    parser.add_argument("--max-threads", type=int, default=2)
    parser.add_argument("--stack-size", type=int, default=65536)
    args = parser.parse_args()
    if args.frames < 2 or args.bounces < 0:
        parser.error("the comparison requires at least two frames and nonnegative bounces")
    if not 1 <= args.pt_share <= 99 or not 2 <= args.max_threads <= 16:
        parser.error("pt-share must be 1 through 99 and max-threads must be 2 through 16")
    if not 65536 <= args.stack_size <= 1048576 or args.stack_size & (args.stack_size - 1):
        parser.error("stack-size must be a power of two from 65536 through 1048576")
    for name, multiple in (("pt_width", 4), ("pt_height", 8), ("den_width", 8),
                           ("den_height", 8), ("den_channels", 8)):
        value = getattr(args, name)
        if value < multiple or value % multiple:
            parser.error(f"--{name.replace('_', '-')} must be a positive multiple of {multiple}")

    args.arches_bin = args.arches_bin.resolve()
    args.dataset_dir = args.dataset_dir.resolve()
    args.config_dir = (args.config_dir or args.arches_bin.parent / "config-files").resolve()
    if not args.arches_bin.is_file() or not os.access(args.arches_bin, os.X_OK):
        parser.error(f"build Arches first or point --arches-bin to an executable: {args.arches_bin}")
    if not (args.dataset_dir / f"{args.scene}.obj").is_file():
        parser.error(f"scene OBJ not found under --dataset-dir: {args.dataset_dir}")
    if not args.config_dir.is_dir():
        parser.error(f"set --config-dir to the simulator's DRAM configuration directory: {args.config_dir}")
    return args


def make_runs(args, run_dir):
    common = [
        str(args.arches_bin), f"--config-dir={run_dir / 'config-files'}",
        f"--dataset-dir={args.dataset_dir}", f"--scene-name={args.scene}",
        f"--framebuffer-width={args.pt_width}", f"--framebuffer-height={args.pt_height}",
        f"--bounces={args.bounces}", f"--max-threads={args.max_threads}", f"--stack-size={args.stack_size}",
        f"--den-width={args.den_width}", f"--den-height={args.den_height}",
        f"--den-channels={args.den_channels}", "--den-passes=1", "--logging-interval=10000",
    ]
    runs = {
        "serial": {"cwd": str(run_dir / "serial"),
                   "argv": [*common, "--workload=pt", f"--kernel-path={run_dir / 'serial.elf'}",
                            f"--serial-frames={args.frames}", "--serial-stats=1"]},
    }
    for split in SPLITS:
        runs[split] = {
            "cwd": str(run_dir / split),
            "argv": [*common, "--workload=parallel", f"--kernel-path={run_dir / 'parallel.elf'}",
                     f"--parallel-frames={args.frames}", f"--parallel-split={split}", f"--pt-share={args.pt_share}"],
        }
    return runs


def validate_work_row(row, expected, channels, store_key, context):
    stores = expected["pixels"] + 64 * channels * expected["windows"]
    checks = {**expected, store_key: stores, "dram_write_bytes": 4 * stores}
    for key, value in checks.items():
        if int(row[key]) != value:
            raise ValueError(f"{context}: expected {key}={value}, got {row[key]}")


def read_rounds(log_path, args, serial):
    rows = read_records(log_path, "Parallel round: ")
    if len(rows) != args.frames + 1:
        raise ValueError(f"{log_path}: expected {args.frames + 1} parallel rounds")
    validate_intervals(log_path, rows)
    for index, row in enumerate(rows):
        pt_frame = index if index < args.frames else -1
        den_frame = index - 1
        has_pt, has_den = pt_frame >= 0, den_frame >= 0
        pt_stage = serial[2 * pt_frame] if has_pt else None
        den_stage = serial[2 * den_frame + 1] if has_den else None
        expected = {
            "round": index, "pt_frame": pt_frame, "den_frame": den_frame,
            "pt_slot": pt_frame % 2 if has_pt else -1, "den_slot": den_frame % 2 if has_den else -1,
            "pixels": int(pt_stage["pixels"]) if has_pt else 0,
            "windows": int(den_stage["windows"]) if has_den else 0,
            "rt_rays": int(pt_stage["rt_rays"]) if has_pt else 0,
        }
        context = f"{log_path}: round {index}"
        validate_work_row(row, expected, args.den_channels, "stores", context)
        pt, den, overlap = (int(row[key]) for key in ISSUE_COUNTERS)
        if (not 0 <= overlap <= min(pt, den) or pt + den - overlap > int(row["cycles"])
                or bool(pt) != has_pt or bool(den) != has_den):
            raise ValueError(f"{context}: inconsistent PT, denoiser, or overlap issue cycles")
    return rows


def summarize(log_path, mode, rows):
    summary = {}
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            key, _, value = line.partition(": ")
            if key in ("Cycles", "Barriers", "Clock rate"):
                summary[key] = value.strip()
    cycles = int(summary["Cycles"])
    clock_mhz = float(summary["Clock rate"].split()[0])
    barriers = int(summary["Barriers"])
    measured = int(rows[-1]["end_cycle"])
    if barriers != len(rows) or cycles < measured or clock_mhz <= 0:
        raise ValueError(f"{log_path}: performance summary disagrees with barrier records")

    totals = {"mode": mode, "simulation_cycles": cycles, "cycles_through_final_barrier": measured,
              "clock_mhz": clock_mhz, "barriers": barriers}
    totals.update({key: sum(int(row[key]) for row in rows) for key in COUNTERS})
    for key in ISSUE_COUNTERS:
        totals[key] = sum(int(row[key]) for row in rows) if mode in SPLITS else None
    if mode == "serial":
        totals["overlap_issue_cycles"] = 0
    for cache in ("l1", "l2"):
        hits, half, misses = (totals[f"{cache}_{kind}"] for kind in ("hits", "half_misses", "misses"))
        accesses = hits + half + misses
        totals[f"{cache}_hit_rate"] = hits / accesses if accesses else None
    for direction in ("read", "write"):
        totals[f"dram_{direction}_gbps"] = totals[f"dram_{direction}_bytes"] * clock_mhz / (1000 * measured)
    return totals


def compare_runs(run_dir, args):
    serial_log = run_dir / "serial" / "run.log"
    serial = read_serial_stages(serial_log, "mixed", args.frames)
    for row in serial:
        pt = row["phase"] == "pt"
        expected = {"pixels": args.pt_width * args.pt_height if pt else 0,
                    "windows": 0 if pt else (args.den_width // 8) * (args.den_height // 8)}
        if not pt:
            expected["rt_rays"] = 0
        validate_work_row(row, expected, args.den_channels, "dram_stores", serial_log)

    baseline = summarize(serial_log, "serial", serial)
    summaries = [baseline]
    round_rows = []
    final_png = sha256(run_dir / "serial" / "arches-out.png")
    for split in SPLITS:
        folder = run_dir / split
        if sha256(folder / "arches-out.png") != final_png:
            raise ValueError(f"{folder}: final PT image differs from serial")
        log_path = folder / "run.log"
        rounds = read_rounds(log_path, args, serial)
        totals = summarize(log_path, split, rounds)
        if totals["clock_mhz"] != baseline["clock_mhz"]:
            raise ValueError(f"{log_path}: simulator clock differs from serial")
        summaries.append(totals)
        round_rows.extend({"mode": split, **row} for row in rounds)

    for totals in summaries:
        totals["frames"] = args.frames
        totals["requested_pt_share"] = args.pt_share if totals["mode"] in SPLITS else None
        totals["speedup_vs_serial"] = baseline["simulation_cycles"] / totals["simulation_cycles"]
    write_csv(run_dir / "serial-stages.csv", serial)
    write_csv(run_dir / "parallel-rounds.csv", round_rows)
    write_csv(run_dir / "comparison.csv", summaries)
    return final_png


def main():
    args = parse_args()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines()
    parent = args.out.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Phase 6 results: {run_dir}", flush=True)

    runs = make_runs(args, run_dir)
    manifest = {
        "status": "incomplete",
        "git_head": git_head,
        "git_status": git_status,
        "arches_sha256": sha256(args.arches_bin),
        "scene_obj_sha256": sha256(args.dataset_dir / f"{args.scene}.obj"),
        "runs": runs,
    }

    def save_manifest():
        pending = run_dir / ".manifest.json.tmp"
        pending.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.replace(run_dir / "manifest.json")

    save_manifest()
    configs = run_dir / "config-files"
    config_files = sorted(path for path in args.config_dir.glob("*.yaml") if path.is_file())
    if not config_files:
        raise ValueError(f"{args.config_dir}: no DRAM YAML files found")
    configs.mkdir()
    for path in config_files:
        shutil.copyfile(path, configs / path.name)
    manifest["config_sha256"] = {path.name: sha256(configs / path.name) for path in config_files}

    # Make splits spaces in target paths. This temporary path is relative to the Makefile.
    kernel_root = RUNTIME / "kernels" / "trax"
    kernel_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase6-", dir=kernel_root) as build_dir:
        relative_dir = os.path.relpath(build_dir, KERNEL_SOURCE)
        build = ["make", f"RISCV_OUTPUT_DIR={relative_dir}", "riscv/serial", "riscv/parallel"]
        manifest["build"] = {"cwd": str(KERNEL_SOURCE), "argv": build,
                             "environment": {name: os.environ[name] for name in
                                             ("RISCV_CXX", "RISCV_FLAGS") if name in os.environ}}
        save_manifest()
        run_logged(build, KERNEL_SOURCE, run_dir / "build.log")
        for kernel in ("serial", "parallel"):
            shutil.copyfile(Path(build_dir) / kernel, run_dir / f"{kernel}.elf")

    manifest["elf_sha256"] = {kernel: sha256(run_dir / f"{kernel}.elf") for kernel in ("serial", "parallel")}
    save_manifest()
    for mode in (*SPLITS, "serial"):
        run = runs[mode]
        print(f"Running {mode} ({args.frames} frames)...", flush=True)
        cwd = Path(run["cwd"])
        cwd.mkdir()
        run_logged(run["argv"], cwd, cwd / "run.log")

    manifest["final_pt_png_sha256"] = compare_runs(run_dir, args)
    manifest["status"] = "complete"
    save_manifest()
    print(f"Comparison: {run_dir / 'comparison.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Phase 6 comparison failed: {exc}")
