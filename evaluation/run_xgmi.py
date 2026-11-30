#!/usr/bin/env python3
"""Run the unmodified MORI C++ benchmark serially; retain commands and raw logs."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from _paths import REPO_ROOT, require_binary, resolve_build_dir, runtime_environment


def free_ports():
    for port in range(21000, 31000, 3):
        held = []
        try:
            for p in range(port, port + 3):
                s = socket.socket()
                held.append(s)
                s.bind(("127.0.0.1", p))
            return port
        except OSError:
            pass
        finally:
            for s in held:
                s.close()
    raise RuntimeError("No three consecutive control ports available")


def run_case(out, case, rep, build_dir):
    name = f"{case['name']}_r{rep}"
    raw = out / "logs" / f"{name}.jsonl"
    if raw.exists():
        raise RuntimeError(f"Refusing to overwrite {raw}; choose a new output directory")
    env = runtime_environment(build_dir)
    env.update(
        MORI_PERF_OUT=str(raw), MORI_PERF_RUN_ID=name,
        MORI_PERF_COMMIT=subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        MORI_SOCKET_IFNAME="lo", MORI_BOOTSTRAP_TIMEOUT="30",
    )
    args = [str(build_dir / "tests/cpp/bench_engine"), "--backend", "xgmi", "--op", case.get("op", "write"),
            "--iters", str(case.get("iters", 1000)), "--warmup-iters", str(case.get("warmup", 100)),
            "--log-level", "warning", "--num-streams", str(case.get("streams", 64)),
            "--num-events", "64", "--transfer-batch-size", str(case.get("batch", 1))]
    if case.get("session", True):
        args += ["--enable-sess"]
    if case.get("contiguous", False):
        args += ["--batch-contiguous"]
    if "size" in case:
        args += ["--buffer-size", str(case["size"])]
    else:
        args += ["--all", "--sweep-start", "8", "--sweep-max", str(256 * 2**20)]
    src, dst = case.get("src", 0), case.get("dst", 1)
    if case["mode"] == "single":
        commands = [["taskset", "-c", "8-15"] + args + [
            "--xgmi-single-process", "--src-gpu", str(src), "--dst-gpu", str(dst)]]
    else:
        hidden = case["mode"] == "ipc-hidden"
        args += ["--master-ip", "127.0.0.1", "--self-ip", "127.0.0.1",
                 "--port", str(free_ports()), "--gpu", str(0 if hidden else src),
                 "--target-dev-offset", str(0 if hidden else dst - src)]
        commands = [["taskset", "-c", "16-23"] + args + ["--rank", "1"],
                    ["taskset", "-c", "8-15"] + args + ["--rank", "0"]]
    manifest = dict(case, rep=rep, run_id=name, commands=commands,
                    env_overrides={k: v for k, v in env.items() if env.get(k) != os.environ.get(k)},
                    started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    processes, logs = [], []
    start = time.monotonic()
    try:
        for i, cmd in enumerate(commands):
            log = open(out / "logs" / f"{name}_{i}.log", "w")
            logs.append(log)
            process_env = dict(env)
            if case["mode"] == "ipc-hidden":
                process_env["HIP_VISIBLE_DEVICES"] = str(dst if i == 0 else src)
                manifest.setdefault("per_process_env", []).append(
                    {"HIP_VISIBLE_DEVICES": process_env["HIP_VISIBLE_DEVICES"]})
            processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                              env=process_env, cwd=REPO_ROOT, start_new_session=True))
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError(f"Benchmark failed: {name}; inspect logs")
            if time.monotonic() - start > 180:
                raise TimeoutError(name)
            time.sleep(0.1)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError(f"Benchmark failed: {name}")
    finally:
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        for log in logs:
            log.close()
        manifest.update(elapsed_s=time.monotonic() - start,
                        returncodes=[p.returncode for p in processes])
        with open(out / "manifest.jsonl", "a") as f:
            f.write(json.dumps(manifest) + "\n")
    # Only the initiator checks peer checksums and prints the validation result.
    for i in [len(commands) - 1]:
        text = (out / "logs" / f"{name}_{i}.log").read_text()
        if "validation: OK" not in text:
            raise RuntimeError(f"Missing validation: {name}, process {i}")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    with open(out / "measurements.jsonl", "a") as f:
        for r in rows:
            m, p = r["metrics"], r["params"]
            r.update(case=case, rep=rep,
                     batch_latency_us=m["avg_lat_us"],
                     amortized_transfer_us=m["avg_lat_us"] / p["batch_size"])
            f.write(json.dumps(r) + "\n")
    peak = max(r["metrics"]["avg_bw_gbps"] for r in rows)
    print(f"{name}: {len(rows)} points, peak {peak:.2f} GB/s, validation OK, "
          f"{time.monotonic()-start:.1f}s", flush=True)


def cases(suite):
    if suite in ("smoke", "baseline"):
        for mode in (("single", "ipc", "ipc-hidden") if suite == "smoke" else ("single", "ipc")):
            for op in ("write", "read"):
                c = dict(name=f"{mode}_{op}", mode=mode, op=op)
                if suite == "smoke":
                    c.update(size=1048576, iters=100)
                yield c
    if suite == "batch":
        for op in ("write", "read"):
            for size in (1024, 65536, 1048576):
                for batch in (8, 32, 128):
                    for contiguous in (False, True):
                        layout = "contig" if contiguous else "strided"
                        yield dict(name=f"ipc_{op}_{size}_b{batch}_{layout}", mode="ipc",
                                   op=op, size=size, batch=batch, contiguous=contiguous, iters=500)
    if suite == "tuning":
        for size in (1024, 67108864):
            for streams in (1, 4, 64):
                for session in (False, True):
                    yield dict(name=f"ipc_write_{size}_streams{streams}_sess{int(session)}",
                               mode="ipc", size=size, streams=streams, session=session)
    if suite == "hidden":
        for op in ("write", "read"):
            for size in (1024, 1048576, 67108864):
                yield dict(name=f"hidden_{op}_{size}", mode="ipc-hidden", size=size, op=op)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=["smoke", "baseline", "batch", "tuning", "hidden", "hip-reference"], required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--build-dir", help="CMake build directory (default: MORI_EVAL_BUILD_DIR or build-evaluation)")
    p.add_argument("--iters", type=int, help="Override timed iterations, including the HIP reference")
    p.add_argument("--warmup-iters", type=int, help="Override warmup iterations")
    a = p.parse_args()
    if a.repeats < 1 or (a.iters is not None and a.iters < 1) or (a.warmup_iters is not None and a.warmup_iters < 0):
        p.error("repeats/iters must be positive and warmup-iters must be nonnegative")
    build_dir = resolve_build_dir(a.build_dir)
    binary = require_binary(build_dir / ("evaluation/hip_peer_reference" if a.suite == "hip-reference" else "tests/cpp/bench_engine"))
    out = a.out.resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    if a.suite == "hip-reference":
        for rep in range(1, a.repeats + 1):
            for src, dst in ((0, 1), (1, 0)):
                cmd = ["taskset", "-c", "8-15", str(binary), str(src), str(dst), "64",
                       str(a.iters if a.iters is not None else 1000),
                       str(a.warmup_iters if a.warmup_iters is not None else 100)]
                path = out / f"hip_{src}_{dst}_r{rep}.csv"
                with open(path, "x") as f:
                    subprocess.run(cmd, stdout=f, check=True, timeout=90, env=runtime_environment(build_dir))
                with open(out / "manifest.jsonl", "a") as f:
                    f.write(json.dumps(dict(command=cmd, rep=rep, output=str(path))) + "\n")
                print(f"Direct HIP {src}->{dst}, repeat {rep}: OK", flush=True)
        return
    plan = list(cases(a.suite))
    for case in plan:
        if a.iters is not None:
            case["iters"] = a.iters
        if a.warmup_iters is not None:
            case["warmup"] = a.warmup_iters
    for rep in range(1, a.repeats + 1):
        # Reverse alternate repetitions to reduce systematic order bias.
        for case in plan if rep % 2 else plan[::-1]:
            run_case(out, case, rep, build_dir)


if __name__ == "__main__":
    main()
