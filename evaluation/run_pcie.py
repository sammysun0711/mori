#!/usr/bin/env python3
"""Run pinned host/device PCIe bandwidth tests serially on GPUs 0 and 1."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import subprocess
import time
from _paths import require_binary, resolve_build_dir, runtime_environment

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Fresh output directory, for example evaluation/runs/pcie-test")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--build-dir", help="CMake build directory (default: MORI_EVAL_BUILD_DIR or build-evaluation)")
    a = p.parse_args()
    if a.repeats < 1 or a.iters < 1:
        p.error("repeats and iters must be positive")
    build_dir = resolve_build_dir(a.build_dir)
    binary = require_binary(build_dir / "evaluation/pcie_bandwidth")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "manifest.jsonl").exists():
        raise RuntimeError("Choose a fresh output directory; refusing to mix campaigns")
    env = runtime_environment(build_dir)
    # Runtime visibility is limited to the GPUs used by this experiment.
    env["HIP_VISIBLE_DEVICES"] = "0,1"
    relevant = {k:v for k,v in env.items() if k.startswith(("HIP_", "HSA_", "ROCR_", "ROCM_", "LD_LIBRARY_PATH"))}
    topology = {}
    for bus in ("0000:0a:00.0", "0000:80:00.0"):
        path = Path("/sys/bus/pci/devices") / bus
        parents = [path.resolve(), *path.resolve().parents]
        topology[bus] = [{"path":str(q), **{k:(q/k).read_text().strip() for k in (
            "current_link_speed", "current_link_width", "max_link_speed", "max_link_width",
            "numa_node", "local_cpulist") if (q/k).exists()}} for q in parents if (q / "current_link_speed").exists()]
    (out / "environment.json").write_text(json.dumps(dict(
        environment=relevant, topology=topology,
        rocm=Path("/opt/rocm/.info/version").read_text().strip()), indent=2)+"\n")
    with open(out / "gpu_before.json", "w") as f:
        subprocess.run(["rocm-smi", "--showuse", "--showpids", "--showmeminfo", "vram", "--json"], stdout=f, check=True)
    plan = [(gpu, direction) for gpu in (0, 1) for direction in ("h2d", "d2h")]
    for rep in range(1, a.repeats + 1):
        for gpu, direction in plan if rep % 2 else plan[::-1]:
            name = f"gpu{gpu}_{direction}_r{rep}"
            cmd = ["taskset", "-c", "8-15", str(binary), str(gpu), direction,
                   str(a.iters), "100", "64", "0"]
            start = time.monotonic()
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
            with open(out / f"{name}.csv", "x") as stdout, open(out / f"{name}.log", "x") as stderr:
                proc = subprocess.run(cmd, env=env, stdout=stdout, stderr=stderr, timeout=180)
            record = dict(run_id=name, gpu=gpu, direction=direction, rep=rep, command=cmd,
                          started_utc=stamp, elapsed_s=time.monotonic()-start, returncode=proc.returncode)
            with open(out / "manifest.jsonl", "a") as f:
                f.write(json.dumps(record)+"\n")
            if proc.returncode:
                raise RuntimeError(f"{name} failed; see {name}.log")
            with open(out / f"{name}.csv") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 6 or any(r["validation"] != "OK" for r in rows):
                raise RuntimeError(f"{name}: missing measurements or validation failure")
            with open(out / "measurements.jsonl", "a") as f:
                for r in rows:
                    r.update(run_id=name, rep=rep)
                    f.write(json.dumps(r)+"\n")
            print(f"{name}: 6 sizes, peak {max(float(r['avg_bw_gbs']) for r in rows):.2f} GB/s, "
                  f"validation OK, {time.monotonic()-start:.1f}s", flush=True)
    with open(out / "gpu_after.json", "w") as f:
        subprocess.run(["rocm-smi", "--showuse", "--showpids", "--showmeminfo", "vram", "--json"], stdout=f, check=True)


if __name__ == "__main__":
    main()
