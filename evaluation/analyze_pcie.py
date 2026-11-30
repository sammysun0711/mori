#!/usr/bin/env python3
"""Validate PCIe records and export CSV summaries, plots, and a report."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, required=True, help="Directory containing a completed PCIe run")
args = parser.parse_args()
out = args.results.resolve()
records = [json.loads(l) for l in (out / "measurements.jsonl").read_text().splitlines()]
manifest = [json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()]
if not manifest or any(m["returncode"] != 0 for m in manifest):
    raise RuntimeError("Benchmark process failed or no completed runs")
by_run = defaultdict(list)
groups = defaultdict(list)
for r in records:
    for k in ("gpu", "streams", "numa_node", "verified_host_pages", "size_bytes", "iters", "warmup", "rep"):
        r[k] = int(r[k])
    for k in ("total_us", "avg_bw_gbs", "latency_us"):
        r[k] = float(r[k])
    assert r["validation"] == "OK"
    assert abs(r["total_us"] / r["iters"] - r["latency_us"]) < 0.00001
    assert abs(r["size_bytes"] / (r["latency_us"] * 1000) - r["avg_bw_gbs"]) < 0.00001
    assert r["numa_node"] == 0 and r["verified_host_pages"] == 65536
    by_run[r["run_id"]].append(r)
    groups[r["gpu"], r["direction"], r["size_bytes"]].append(r)
assert len(by_run) == len(manifest)
assert all(len(rs) == 6 for rs in by_run.values())
assert len(groups) == 24  # 2 GPUs x 2 directions x 6 sizes
repetitions = {len(rs) for rs in groups.values()}
assert len(repetitions) == 1, "Incomplete repetition set"
repeats = repetitions.pop()


def write_csv(name, rows):
    with open(out / name, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


write_csv("measurements.csv", records)
summary = []
for (gpu, direction, size), rs in sorted(groups.items()):
    row = dict(gpu=gpu, direction=direction, size_bytes=size, repeats=len(rs))
    for metric in ("avg_bw_gbs", "latency_us"):
        values = [r[metric] for r in rs]
        for name, fn in (("median", median), ("min", min), ("max", max)):
            row[f"{metric}_{name}"] = fn(values)
    summary.append(row)
write_csv("summary.csv", summary)
index = {(r["gpu"], r["direction"], r["size_bytes"]):r for r in summary}

plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
for (gpu, direction), color in zip(((0,"h2d"),(0,"d2h"),(1,"h2d"),(1,"d2h")),
                                  ("#2463a7", "#c96b20", "#27a198", "#a34e91")):
    rs = sorted([r for r in summary if r["gpu"] == gpu and r["direction"] == direction], key=lambda r:r["size_bytes"])
    x = [r["size_bytes"] for r in rs]
    label = f"Host → GPU {gpu}" if direction == "h2d" else f"GPU {gpu} → host"
    for ax, metric in zip(axes, ("avg_bw_gbs", "latency_us")):
        ax.plot(x, [r[f"{metric}_median"] for r in rs], "-o", color=color, label=label, markersize=4)
        ax.fill_between(x, [r[f"{metric}_min"] for r in rs], [r[f"{metric}_max"] for r in rs], color=color, alpha=.15)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024,65536,1048576,16777216,67108864,268435456],
                      ["1 KiB","64 KiB","1 MiB","16 MiB","64 MiB","256 MiB"])
        ax.tick_params(axis="x", rotation=20)
        ax.set_xlabel("Message size")
        ax.grid(alpha=.2)
axes[0].axhline(32 * 16 * (128/130) / 8, color="#888888", linestyle="--", linewidth=1,
                label="PCIe 5 ×16 encoding ceiling")
axes[0].set_ylim(bottom=0)
axes[0].set_ylabel("One-direction payload bandwidth (GB/s)")
axes[0].legend(fontsize=8)
axes[1].set_yscale("log")
axes[1].set_ylabel("Copy + completion latency (µs)")
fig.suptitle(f"MI308X PCIe 5.0 ×16 • pinned NUMA-local host memory • medians and ranges of {repeats} runs")
fig.savefig(out / "pcie_bandwidth.png", dpi=180)
fig.savefig(out / "pcie_bandwidth.svg")
plt.close(fig)

bulk_rows = []
latency_rows = []
for gpu in (0,1):
    for direction in ("h2d","d2h"):
        label = f"Host → GPU {gpu}" if direction == "h2d" else f"GPU {gpu} → host"
        a = index[gpu,direction,67108864]
        b = index[gpu,direction,268435456]
        bulk_rows.append(f"| {label} | {a['avg_bw_gbs_median']:.2f} | {b['avg_bw_gbs_median']:.2f} | "
                         f"{b['avg_bw_gbs_min']:.2f}–{b['avg_bw_gbs_max']:.2f} | "
                         f"{b['avg_bw_gbs_median']/ (32 * 16 * (128/130) / 8) * 100:.1f}% |")
        small = index[gpu,direction,1024]
        medium = index[gpu,direction,1048576]
        latency_rows.append(f"| {label} | {small['latency_us_median']:.2f} | {medium['avg_bw_gbs_median']:.2f} | {medium['latency_us_median']:.2f} |")
environment = json.loads((out / "environment.json").read_text())
h2d = [index[g,"h2d",268435456]["avg_bw_gbs_median"] for g in (0,1)]
d2h = [index[g,"d2h",268435456]["avg_bw_gbs_median"] for g in (0,1)]
date = manifest[0]["started_utc"][:10]
saved_report_link = os.path.relpath(ROOT / "mori_io_report.html", out)
benchmark_source_link = os.path.relpath(ROOT / "pcie_bandwidth.cpp", out)
report = f"""# Measured PCIe bandwidth — MI308X, {date}

At 256 MiB, pinned host-to-GPU copies reach **{min(h2d):.2f}–{max(h2d):.2f} GB/s**, and GPU-to-host copies reach **{min(d2h):.2f}–{max(d2h):.2f} GB/s** on GPUs 0–1. These are measured application payload rates, one direction and one GPU at a time. Each figure is the median of {repeats} independent runs.

| Transfer | 64 MiB (GB/s) | 256 MiB (GB/s) | 256 MiB run range (GB/s) | Fraction of Gen5 ×16 encoding ceiling |
|---|---:|---:|---:|---:|
{chr(10).join(bulk_rows)}

The GPUs and all inspected upstream PCIe links are negotiated at **32 GT/s ×16 (PCIe 5.0)**. After 128b/130b encoding, the one-direction limit is approximately 63.02 GB/s, before PCIe transaction overhead. The measured rates correspond to about {min(h2d)/(32*16*(128/130)/8)*100:.0f}% for host-to-GPU and {min(d2h)/(32*16*(128/130)/8)*100:.0f}% for GPU-to-host. They are not bidirectional sums or eight-GPU aggregate bandwidth.

![PCIe size sweep](pcie_bandwidth.png)

Small messages remain dominated by submission and completion overhead:

| Transfer | 1 KiB completion latency (µs) | 1 MiB bandwidth (GB/s) | 1 MiB completion latency (µs) |
|---|---:|---:|---:|
{chr(10).join(latency_rows)}

**Comparison with the earlier XGMI evaluation.** The earlier MORI tests measured about 48–49 GB/s between GPU 0 and GPU 1; see the [saved performance report]({saved_report_link}). Those historical results and this run measure different source/destination memory and copy paths. A GPU → host → GPU transfer has two PCIe legs. Direct GPU-to-GPU PCIe P2P is not measured here; normal peer-copy APIs on this XGMI-connected pair select the XGMI path.

**Method.** A standalone [HIP benchmark]({benchmark_source_link}) performs `hipMemcpyAsync` between a device allocation and explicitly pinned host RAM. The 256 MiB host mapping uses `mbind(MPOL_BIND)` to NUMA node 0, first-touch initialization, and `hipHostRegister`. All **65,536 host pages** were queried using `move_pages` and verified on node 0 before each run. The mapping uses 4 KiB pages with transparent huge pages disabled for that allocation. Both GPUs report NUMA affinity 0. Benchmark threads are bound to CPU cores 8–15, and HIP visibility is restricted to GPUs 0–1. PCI bus addresses are `0000:0a:00.0` and `0000:80:00.0`; ROCm is {environment['rocm']}.

Six message sizes were tested: 1 KiB, 64 KiB, 1 MiB, 16 MiB, 64 MiB, and 256 MiB. Each size uses 100 warmup copies followed by {records[0]['iters']:,} timed copies, one request outstanding at a time. Copies rotate through 64 nonblocking streams, followed by a timing-disabled HIP event and CPU spin-polling. The host whole-loop timer includes submission and completion overhead, matching the policy of the earlier XGMI reference. Allocation, pinning, placement checks, initialization, warmup, and data validation are excluded from timing. Bandwidth is `bytes × iterations / elapsed seconds / 1e9`.

Source and destination are initialized differently. Every measured size is checked byte-for-byte after completion. All **{len(manifest)} runs and {len(records)} size observations passed validation**, and bandwidth/latency arithmetic was independently cross-checked during analysis. Test order is reversed on alternate repetitions. The initial short smoke test is excluded from reported statistics.

The host is shared: GPUs 2 and 4–7 had other allocations or activity when these measurements began. GPUs 0–1 were idle beforehand. Other workloads can still contend for CPU memory or shared resources; three repetitions provide a small repeatability sample, not tail-latency statistics. Clock/power settings and system-wide memory policy were not changed. The benchmark does not attribute each copy to a particular SDMA engine and does not measure pageable-memory copies, simultaneous bidirectional traffic, or concurrent multi-GPU PCIe saturation.

**Reproduction.** From the MORI repository root, build the evaluation targets and choose a fresh output directory:

```bash
bash evaluation/build.sh
bash evaluation/test.sh --static
python evaluation/run_pcie.py --repeats 3 --out evaluation/runs/pcie_rerun
python evaluation/analyze_pcie.py --results evaluation/runs/pcie_rerun
```

A single measurement command is:

```bash
HIP_VISIBLE_DEVICES=0,1 taskset -c 8-15 \\
  build-evaluation/evaluation/pcie_bandwidth 0 h2d 1000 100 64 0
# Change h2d to d2h for GPU-to-host, or GPU argument 0 to 1 for the other GPU.
```

The [summary CSV](summary.csv) retains medians and ranges. The [measurement CSV](measurements.csv), [command manifest](manifest.jsonl), [environment/topology](environment.json), individual CSV/log files, and before/after GPU telemetry preserve the full experiment. The plot is available as PNG and SVG. MORI source files were not changed.
"""
(out / "REPORT.md").write_text(report)
files = ["REPORT.md","summary.csv","measurements.csv","pcie_bandwidth.png","pcie_bandwidth.svg"]
(out / "artifact_sha256.json").write_text(json.dumps(
    {name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in files},indent=2)+"\n")
print(f"Validated {len(manifest)} runs / {len(records)} observations; {repeats} repeats per configuration.")
print("\n".join(bulk_rows))
print("Report:", out / "REPORT.md")
