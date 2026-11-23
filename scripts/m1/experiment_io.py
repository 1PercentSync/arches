"""Log and file helpers shared by the M1 experiment runners."""

import csv
import hashlib
from pathlib import Path
import subprocess


def run_logged(argv, cwd, log_path):
    with log_path.open("wb") as log:
        result = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{Path(argv[0]).name} exited with {result.returncode}; see {log_path}")


def read_records(log_path, prefix):
    with log_path.open(encoding="utf-8", errors="replace") as log:
        return [dict(field.split("=", 1) for field in line[len(prefix):].split())
                for line in log if line.startswith(prefix)]


def validate_intervals(log_path, rows):
    end = 0
    for row in rows:
        start = int(row["start_cycle"])
        cycles = int(row["cycles"])
        if start != end or cycles <= 0 or start + cycles != int(row["end_cycle"]):
            raise ValueError(f"{log_path}: invalid cycle interval starting at {start}")
        end = int(row["end_cycle"])
    return end


def read_serial_stages(log_path, mode, frames):
    rows = read_records(log_path, "Serial phase: ")
    second_stage = {"pt-only": "idle", "mixed": "denoiser"}[mode]
    expected = [(str(frame), phase) for frame in range(frames) for phase in ("pt", second_stage)]
    if ([(row["frame"], row["phase"]) for row in rows] != expected
            or any(row["mode"] != mode for row in rows)):
        raise ValueError(f"{log_path}: expected {2 * frames} ordered phases for {mode}")
    validate_intervals(log_path, rows)
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
