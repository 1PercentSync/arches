#!/usr/bin/env python3
"""Run Serial vs Parallel (ByTM 50/50) PT + Arm NSS v1 Low comparison on Arches.

Usage:
  python3 scripts/nss/run-nss-compare.py \
    --nss-assets-dir /root/work/nss/assets/low_960x540 \
    --out-dir /root/work/nss/exp_960x540_sponza
"""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNTIME = ROOT.parent / "arches-runtime"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_log(text: str) -> dict:
    def find_section(name: str) -> str:
        parts = re.split(r"-+" + re.escape(name) + r"-+", text)
        return parts[-1] if len(parts) >= 2 else ""

    def grab_int(pat: str, src: str = text):
        m = re.search(pat, src, re.M)
        return int(m.group(1)) if m else None

    def grab_float(pat: str, src: str = text):
        m = re.search(pat, src, re.M)
        return float(m.group(1)) if m else None

    dram = find_section("DRAM")
    l2 = find_section("L2$")
    l1 = find_section("L1d$")
    mma = find_section("MMA Unit")
    par = find_section("Parallel NSS Issue")
    rtc = find_section("RT Core")

    def cache_stats(sec: str) -> dict:
        h = grab_int(r"^Hits:\s*(\d+)", sec) or 0
        hm = grab_int(r"^Half Misses:\s*(\d+)", sec) or 0
        ms = grab_int(r"^Misses:\s*(\d+)", sec) or 0
        uc = grab_int(r"^Uncached Requests:\s*(\d+)", sec) or 0
        tot = h + hm + ms
        return {
            "hits": h, "half_misses": hm, "misses": ms, "uncached": uc,
            "hit_rate": (h / tot) if tot else 0.0,
        }

    return {
        "cycles": grab_int(r"^Cycles:\s*(\d+)"),
        "frame_time_ms": grab_float(r"^Frame time:\s*([0-9.eE+-]+)\s*ms"),
        "sim_time_s": grab_float(r"^Simulation time:\s*([0-9.eE+-]+)\s*s"),
        "sim_rate_khz": grab_float(r"^Simulation rate:\s*([0-9.eE+-]+)\s*KHz"),
        "rays": grab_int(r"^Rays:\s*(\d+)", rtc),
        "dram_loads": grab_int(r"^Loads:\s*(\d+)", dram),
        "dram_stores": grab_int(r"^Stores:\s*(\d+)", dram),
        "dram_read_gbps": grab_float(r"DRAM Read:\s*([0-9.]+)\s*GB/s", dram),
        "l1": cache_stats(l1),
        "l2": cache_stats(l2),
        "mma_requests": grab_int(r"MMA requests:\s*(\d+)", mma),
        "mma_ok": grab_int(r"MMA statuses:\s*ok\s+(\d+)", mma),
        "mma_macs": grab_int(r"multiply-adds\s+(\d+)", mma),
        "pt_issue_cycles": grab_int(r"PT issue cycles:\s*(\d+)", par),
        "nss_issue_cycles": grab_int(r"NSS issue cycles:\s*(\d+)", par),
        "overlap_issue_cycles": grab_int(r"Overlap issue cycles:\s*(\d+)", par),
    }


def run_one(mode: str, args, out_dir: Path) -> dict:
    runtime = Path(args.runtime)
    arches = runtime / "release/arches"
    kernels = runtime / "kernels/trax"
    run_dir = out_dir / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    workload = "serial-nss" if mode == "serial" else "parallel-nss"
    elf_name = (workload + "-scratch") if args.nss_scratch else workload
    cmd = [
        str(arches),
        f"--workload={workload}",
        f"--kernel-path={kernels / elf_name}",
        f"--dataset-dir={args.dataset_dir}",
        f"--scene-name={args.scene}",
        f"--framebuffer-width={args.width}",
        f"--framebuffer-height={args.height}",
        f"--bounces={args.bounces}",
        f"--nss-assets-dir={args.nss_assets_dir}",
        f"--nss-output={run_dir / 'nss-out.png'}",
        f"--nss-scratch={1 if args.nss_scratch else 0}",
        f"--stack-size={args.stack_size}",
        f"--mma-engines={args.mma_engines}",
        f"--mma-macs-per-cycle={args.mma_macs}",
        f"--logging-interval={args.log_interval}",
    ]
    if args.max_threads > 0:
        cmd.append(f"--max-threads={args.max_threads}")
    if mode == "serial":
        cmd.append(f"--serial-frames={args.frames}")
    else:
        cmd.append(f"--parallel-frames={args.frames}")
        cmd.append("--parallel-split=tm")
        cmd.append(f"--pt-share={args.pt_share}")

    t0 = time.time()
    log_path = run_dir / "run.log"
    with log_path.open("w") as lf:
        proc = subprocess.run(cmd, cwd=run_dir, stdout=lf, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    text = log_path.read_text()
    if proc.returncode != 0:
        raise RuntimeError(f"{mode} failed (rc={proc.returncode}), see {log_path}:\n" + text[-1500:])
    stats = parse_log(text)
    stats["wall_s"] = round(wall, 2)
    stats["pt_png_sha256"] = sha256(run_dir / "arches-out.png")
    stats["nss_png_sha256"] = sha256(run_dir / "nss-out.png")
    assert stats["mma_requests"] == stats["mma_ok"] and stats["mma_ok"] > 0, f"MMA errors in {mode}: {stats}"
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime", default=str(DEFAULT_RUNTIME))
    p.add_argument("--dataset-dir", default="/root/datasets")
    p.add_argument("--scene", default="sponza")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--bounces", type=int, default=2)
    p.add_argument("--frames", type=int, default=3)
    p.add_argument("--pt-share", type=int, default=50)
    p.add_argument("--mma-engines", type=int, default=4)
    p.add_argument("--mma-macs", type=int, default=64)
    p.add_argument("--stack-size", type=int, default=2048)
    p.add_argument("--max-threads", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=50000)
    p.add_argument("--nss-assets-dir", required=True)
    p.add_argument("--nss-scratch", action="store_true")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for mode in ("serial", "parallel"):
        print(f"=== Running {mode} ({args.scene} {args.width}x{args.height}, {args.bounces} bounces, {args.frames} frames) ===", flush=True)
        res[mode] = run_one(mode, args, out_dir)
        print(json.dumps(res[mode], indent=2), flush=True)

    s, par = res["serial"], res["parallel"]
    summary = {
        "config": vars(args),
        "serial": s,
        "parallel": par,
        "speedup_parallel_vs_serial": s["cycles"] / par["cycles"],
        "pt_output_match": s["pt_png_sha256"] == par["pt_png_sha256"],
        "nss_output_match": s["nss_png_sha256"] == par["nss_png_sha256"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    print(f"Serial cycles:   {s['cycles']:,} ({s['frame_time_ms']:.3f} ms, wall {s['wall_s']}s)")
    print(f"Parallel cycles: {par['cycles']:,} ({par['frame_time_ms']:.3f} ms, wall {par['wall_s']}s)")
    print(f"Speedup (serial/parallel): {summary['speedup_parallel_vs_serial']:.3f}x")
    print(f"L1 hit rate: serial={s['l1']['hit_rate']*100:.2f}%, parallel={par['l1']['hit_rate']*100:.2f}%")
    print(f"L2 hit rate: serial={s['l2']['hit_rate']*100:.2f}%, parallel={par['l2']['hit_rate']*100:.2f}%")
    print(f"PT output match: {summary['pt_output_match']} | NSS output match: {summary['nss_output_match']}")


if __name__ == "__main__":
    main()
