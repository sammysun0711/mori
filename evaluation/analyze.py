#!/usr/bin/env python3
"""Generate CSV summaries and exportable figures from the saved measurements."""
import csv
import argparse
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, required=True, help="Directory containing the completed benchmark suites")
OUT = parser.parse_args().results.resolve()
groups = defaultdict(list)
rows = []
for suite in ("baseline", "batch", "tuning", "hidden"):
    p = OUT / suite / "measurements.jsonl"
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        r = json.loads(line)
        c, p, m = r["case"], r["params"], r["metrics"]
        row = dict(suite=suite, name=c["name"], rep=r["rep"], mode=c["mode"],
                   op=c.get("op", "write"), size_bytes=p["msg_size"],
                   batch=p["batch_size"], contiguous=c.get("contiguous", False),
                   session=c.get("session", True), streams=c.get("streams", 64),
                   bandwidth_gbs=m["avg_bw_gbps"], batch_latency_us=r["batch_latency_us"],
                   amortized_transfer_us=r["amortized_transfer_us"])
        rows.append(row)
        groups[(suite, c["name"], p["msg_size"])].append(row)

def write_csv(name, data):
    with open(OUT / name, "w") as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)

write_csv("measurements.csv", rows)
summary = []
for key, rs in sorted(groups.items()):
    row = {k:v for k,v in rs[0].items() if k not in (
        "rep", "bandwidth_gbs", "batch_latency_us", "amortized_transfer_us")}
    row["repeats"] = len(rs)
    for metric in ("bandwidth_gbs", "batch_latency_us", "amortized_transfer_us"):
        values = [r[metric] for r in rs]
        for stat, fn in (("median", median), ("mean", mean), ("min", min), ("max", max)):
            row[f"{metric}_{stat}"] = fn(values)
        # Between-run sample SD, using n-1; unavailable with only one observation.
        row[f"{metric}_stddev"] = stdev(values) if len(values) > 1 else None
    summary.append(row)
write_csv("summary.csv", summary)

plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
colors = {"single_write":"#2463a7", "single_read":"#27a198", "ipc_write":"#c96b20", "ipc_read":"#a34e91"}
labels = {"single_write":"Single-process write", "single_read":"Single-process read",
          "ipc_write":"IPC write (all GPUs visible)", "ipc_read":"IPC read (all GPUs visible)"}
for name, color in colors.items():
    rs = sorted([r for r in summary if r["suite"]=="baseline" and r["name"]==name],key=lambda r:r["size_bytes"])
    if not rs:continue
    x = [r["size_bytes"] for r in rs]
    for ax, metric in zip(axes, ["bandwidth_gbs", "batch_latency_us"]):
        ax.plot(x,[r[f"{metric}_median"] for r in rs],label=labels[name],color=color)
        ax.fill_between(x,[r[f"{metric}_min"] for r in rs],[r[f"{metric}_max"] for r in rs],color=color,alpha=.15)
        ax.set_xscale("log",base=2)
        ax.grid(alpha=.2)
        ax.set_xticks([8,1024,65536,1048576,16777216,268435456], ["8 B","1 KiB","64 KiB","1 MiB","16 MiB","256 MiB"])
        ax.tick_params(axis="x",rotation=20)
        ax.set_xlabel("Message size (batch = 1)")
axes[0].set_ylabel("Payload bandwidth (GB/s, decimal)")
axes[0].set_ylim(bottom=0)
axes[1].set_ylabel("Completion latency (µs)")
axes[1].set_yscale("log")
axes[0].legend(fontsize=8)
fig.suptitle("MORI XGMI • MI308X GPU 0 ↔ 1 • medians and ranges of 3 runs")
fig.savefig(OUT / "message_sweep.png",dpi=180)
fig.savefig(OUT / "message_sweep.svg")
plt.close(fig)

if any(r["suite"]=="batch" for r in summary):
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax, size in zip(axes,(1024,65536,1048576)):
        for op, color in (("write","#2463a7"),("read","#c96b20")):
            for contig,style in ((False,"--o"),(True,"-o")):
                rs=sorted([r for r in summary if r["suite"]=="batch" and r["size_bytes"]==size and r["op"]==op and r["contiguous"]==contig],key=lambda r:r["batch"])
                ax.plot([r["batch"] for r in rs],[r["bandwidth_gbs_median"] for r in rs],style,color=color,label=op+(" contiguous" if contig else " strided"))
        ax.set_xscale("log",base=2)
        ax.set_xticks([8,32,128],["8","32","128"])
        ax.set_xlabel("Transfers per batch")
        ax.set_ylabel("Payload bandwidth (GB/s)")
        ax.set_ylim(bottom=0)
        ax.set_title({1024:"1 KiB per transfer",65536:"64 KiB per transfer",1048576:"1 MiB per transfer"}[size])
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Cross-process XGMI • all GPUs visible • median of 3 runs")
    fig.savefig(OUT / "batch_layout.png",dpi=180)
    fig.savefig(OUT / "batch_layout.svg")
    plt.close(fig)

if any(r["suite"]=="hidden" for r in summary):
    fig, ax = plt.subplots(figsize=(7,4.4),layout="constrained")
    for op,offset,color in (("write",-.18,"#2463a7"),("read",.18,"#c96b20")):
        rs=[]
        for name in (f"single_{op}", f"ipc_{op}", f"hidden_{op}_1024"):
            rs.append(next(r for r in summary if r["name"]==name and r["size_bytes"]==1024))
        y=[r["batch_latency_us_median"] for r in rs]
        errors=[[v-r["batch_latency_us_min"] for v,r in zip(y,rs)],
                [r["batch_latency_us_max"]-v for v,r in zip(y,rs)]]
        bars=ax.bar([i+offset for i in range(3)],y,width=.34,label=op,color=color,yerr=errors,capsize=3)
        ax.bar_label(bars,fmt="%.2f",padding=5)
    ax.set_xticks([0,1,2],["Single process", "IPC: all GPUs visible", "IPC: one GPU per process"])
    ax.tick_params(axis="x",labelsize=9)
    ax.set_ylim(0,31)
    ax.set_ylabel("1 KiB completion latency (µs)")
    ax.set_title("GPU visibility changes small-write latency\nMedian and range of 3 runs; batch = 1")
    ax.legend()
    ax.set_axisbelow(True)
    ax.grid(axis="y",alpha=.2)
    fig.savefig(OUT / "ipc_visibility.png",dpi=180)
    fig.savefig(OUT / "ipc_visibility.svg")
    plt.close(fig)

native = []
for p in sorted((OUT / "hip_reference").glob("*.csv")):
    with open(p) as f:
        for row in csv.DictReader(f):
            if row["validation"] != "OK":raise RuntimeError(p)
            row["file"] = p.name
            native.append(row)
if native:
    ng = defaultdict(list)
    for r in native:ng[(r["source"],r["destination"],r["streams"],r["size_bytes"])].append(r)
    nsummary=[]
    for key, rs in ng.items():
        bw = [float(r["avg_bw_gbs"]) for r in rs]
        lat = [float(r["batch_latency_us"]) for r in rs]
        nsummary.append(dict(zip(("source","destination","streams","size_bytes"),key),
                             repeats=len(rs), bandwidth_gbs_median=median(bw),
                             bandwidth_gbs_min=min(bw), bandwidth_gbs_max=max(bw),
                             latency_us_median=median(lat), bandwidth_gbs_mean=mean(bw),
                             bandwidth_gbs_stddev=stdev(bw) if len(bw)>1 else None,
                             latency_us_mean=mean(lat),
                             latency_us_stddev=stdev(lat) if len(lat)>1 else None))
    write_csv("hip_reference_summary.csv", nsummary)
print(f"Summarized {len(rows)} measurements into {len(summary)} configurations; {len(native)} direct HIP points")
