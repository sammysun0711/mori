#!/usr/bin/env python3
"""Print XGMI results with between-run sample standard deviations."""
import argparse
import csv
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--expanded", action="store_true", help="Show read/write rows and bandwidth through 256 MiB")
    p.add_argument("--statistic", choices=("median", "mean"), default="median")
    a = p.parse_args()
    with open(a.results / "summary.csv") as f:
        rows = list(csv.DictReader(f))
    index = {(r["suite"], r["name"], int(r["size_bytes"])): r for r in rows}

    def cell(mode, op, size, metric):
        suite = "hidden" if mode == "hidden" else "baseline"
        name = f"hidden_{op}_{size}" if mode == "hidden" else f"{mode}_{op}"
        if mode == "hidden" and size == 268435456 and (suite, name, size) not in index:
            return "—"
        r = index[suite, name, size]
        if int(r["repeats"]) != 3 or int(r["batch"]) != 1:
            raise ValueError(f"Expected 3 repetitions and batch 1 for {name}, size {size}")
        if not r.get(f"{metric}_stddev"):
            raise ValueError("Missing sample SD; regenerate summary.csv with evaluation/analyze.py")
        sd = float(r[f"{metric}_stddev"])
        # Preserve small nonzero variation instead of displaying it as ±0.00.
        sd_text = f"{sd:.2g}" if 0 < sd < 0.01 else f"{sd:.2f}"
        return f"{float(r[f'{metric}_{a.statistic}']):.2f} ± {sd_text}"

    if a.expanded:
        output = [
            "| Mode / operation | 1 KiB latency (µs) | 1 MiB BW (GB/s) | 64 MiB BW (GB/s) | 256 MiB BW (GB/s) |",
            "|---|---:|---:|---:|---:|",
        ]
    else:
        output = [
            "| Configuration | 1 KiB write latency | 1 KiB read latency | 64 MiB write bandwidth | 64 MiB read bandwidth |",
            "|---|---:|---:|---:|---:|",
        ]
    for mode, label in (
        ("single", "Single process"),
        ("ipc", "IPC, all GPUs visible"),
        ("hidden", "IPC, one GPU visible per process"),
    ):
        if a.expanded:
            for op in ("write", "read"):
                values = [cell(mode, op, size, "batch_latency_us" if size == 1024 else "bandwidth_gbs")
                          for size in (1024, 1048576, 67108864, 268435456)]
                output.append("| " + " | ".join([f"{label}, {op}", *values]) + " |")
        else:
            values = []
            for size, metric, unit in ((1024, "batch_latency_us", "µs"), (67108864, "bandwidth_gbs", "GB/s")):
                for op in ("write", "read"):
                    values.append(f"{cell(mode, op, size, metric)} {unit}")
            output.append("| " + " | ".join([label, *values]) + " |")
    output.extend(["", f"Values are {a.statistic} ± sample SD of three independent run averages (n−1 denominator). "
                   "SD describes between-run variation, not per-transfer jitter or a confidence interval."])
    print("\n".join(output))


if __name__ == "__main__":
    main()
