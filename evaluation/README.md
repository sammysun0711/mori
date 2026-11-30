# MORI-IO evaluation

Run every command below from the **MORI repository root**, the directory containing `CMakeLists.txt` and `evaluation/`. No machine-specific checkout path is needed.

## Reproduce the XGMI table

If the benchmark is already built:

```bash
bash evaluation/reproduce_xgmi_table.sh
```

For first-time setup:

```bash
git submodule update --init 3rdparty/spdlog 3rdparty/msgpack-c
python -m pip install -r evaluation/requirements.txt
bash evaluation/build.sh
bash evaluation/test.sh --static
bash evaluation/reproduce_xgmi_table.sh
```

The reproducer uses physical GPUs **0–1**, takes about **3–4 minutes**, and prints the table as **median ± sample standard deviation** across three independent runs. Use idle GPUs and an environment without additional `ROCR_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` masks. The script configures HIP visibility and the original SDMA defaults itself.

New results go into a unique **`evaluation/runs/repro_xgmi.XXXXXX/`** directory, printed at startup. The source folder stays free of run-specific output.

| Output inside the run directory | Contents |
|---|---|
| `table.md` | Three configurations, with 1 KiB latency and 64 MiB bandwidth |
| `table_expanded.md` | Separate read/write rows, with bandwidth through 256 MiB |
| `summary.csv` | Means, medians, sample SD, and min/max ranges |
| `measurements.csv` | Individual run averages |
| `baseline/`, `hidden/` | Command manifests, validation output, and raw logs |
| `*.png`, `*.svg` | Bandwidth and latency plots |

To select a fresh output directory and display mean ± SD instead:

```bash
mori_repro_out="evaluation/runs/xgmi-$(date -u +%Y%m%dT%H%M%SZ)"
bash evaluation/reproduce_xgmi_table.sh "$mori_repro_out"
python evaluation/print_xgmi_table.py \
  --results "$mori_repro_out" --expanded --statistic mean
```

The chosen directory must not already exist; its parent is created automatically.

## What the reproducer measures

| Configuration | GPU visibility | Workload |
|---|---|---|
| Single process | One process owns buffers on GPUs 0 and 1 | Read/write sweeps from 8 B to 256 MiB |
| IPC, all GPUs visible | Both processes see all eight GPUs; transfers use GPUs 0–1 | Read/write sweeps from 8 B to 256 MiB |
| IPC, one GPU per process | Initiator sees physical GPU 0; target sees physical GPU 1 | Read/write at 1 KiB, 1 MiB, and 64 MiB |

In the last mode, **both processes select logical GPU 0** because each sees only one GPU. Write moves data from physical GPU 0 to GPU 1; read moves it in the reverse direction.

Settings: session enabled, batch size 1, 64 streams/events, 100 warmups, 1,000 timed iterations, and three repetitions. Initiator CPU affinity is cores 8–15; the target uses cores 16–23. Adapt these CPU/NUMA choices before running on a different host.

The wrapper runs the `baseline` and `hidden` suites, checks exit codes and `validation: OK`, and generates the summary. The restricted-visibility 256 MiB cells remain `—` because that size was not tested in the original workload. SD uses the n−1 denominator and describes variation between run averages, not per-transfer jitter or confidence intervals.

## Build and correctness checks

Requirements: Linux, a ROCm development toolchain, CMake ≥3.19, Ninja, Python ≥3.10, and NUMA development headers/library (`libnuma-dev` on Ubuntu). The first CMake configure fetches GoogleTest. PyTorch and MPI are not required for this evaluation build.

`build.sh` builds these Release executables in `build-evaluation/`:

| Executable | Path |
|---|---|
| MORI benchmark | `build-evaluation/tests/cpp/bench_engine` |
| Direct HIP peer-copy reference | `build-evaluation/evaluation/hip_peer_reference` |
| Pinned host ↔ GPU PCIe benchmark | `build-evaluation/evaluation/pcie_bandwidth` |

```bash
bash evaluation/test.sh --static   # Syntax, entry points, and library loading
bash evaluation/test.sh --smoke    # Short GPU correctness checks on GPUs 0–1
```

The smoke test covers all three XGMI modes, both HIP peer-copy directions, and both PCIe copy directions. It creates a fresh directory under `evaluation/runs/`. Its short reference-copy iteration counts are for correctness, not performance reporting.

All scripts default to `build-evaluation/`. To choose a different build directory:

```bash
export MORI_EVAL_BUILD_DIR=build-evaluation-local
bash evaluation/build.sh -DGPU_TARGETS=gfx942
bash evaluation/test.sh --static
bash evaluation/reproduce_xgmi_table.sh
```

Relative build paths are resolved from the MORI root. `ROCM_PATH` selects the ROCm installation; `MORI_EVAL_JOBS` controls build parallelism. CMake caches contain absolute locations: use a fresh build directory when switching between host/container mount paths. The runners also accept `--build-dir`.

## Other benchmarks

Each command needs a fresh output directory:

```bash
python evaluation/run_xgmi.py --suite batch --repeats 3 --out evaluation/runs/batch-example
python evaluation/run_xgmi.py --suite tuning --repeats 3 --out evaluation/runs/tuning-example
python evaluation/run_xgmi.py --suite hip-reference --repeats 3 --out evaluation/runs/hip-example
python evaluation/run_pcie.py --repeats 3 --out evaluation/runs/pcie-example
python evaluation/analyze_pcie.py --results evaluation/runs/pcie-example
```

`batch` compares separate and contiguous entries. `tuning` varies streams and sessions. PCIe tests use pinned host memory on NUMA node 0. The XGMI runner accepts `--iters` and `--warmup-iters` overrides; the PCIe runner accepts `--iters`. Keep defaults for performance comparisons.

For a full campaign, keep all suites together and execute them serially:

```bash
mkdir -p evaluation/runs
mori_eval_out=$(mktemp -d "$PWD/evaluation/runs/full.XXXXXX")
(
  set -e
  for mori_eval_suite in baseline batch tuning hidden hip-reference; do
    mori_eval_stage="$mori_eval_suite"
    if [ "$mori_eval_suite" = hip-reference ]; then mori_eval_stage=hip_reference; fi
    python evaluation/run_xgmi.py --suite "$mori_eval_suite" --repeats 3 \
      --out "$mori_eval_out/$mori_eval_stage"
  done
  python evaluation/run_pcie.py --repeats 3 --out "$mori_eval_out/pcie"
  python evaluation/analyze.py --results "$mori_eval_out"
  python evaluation/analyze_pcie.py --results "$mori_eval_out/pcie"
  python evaluation/print_xgmi_table.py --results "$mori_eval_out" --expanded
)
```

Analysis always takes an explicit `--results` directory, so it cannot accidentally read an old campaign.

## Files kept in this folder

- `build.sh`, `CMakeLists.txt`, and the two C++ reference sources build the tools.
- `run_xgmi.py`, `run_pcie.py`, and `reproduce_xgmi_table.sh` run measurements.
- `analyze.py`, `analyze_pcie.py`, and `print_xgmi_table.py` summarize new runs.
- `_paths.py` shares checkout-relative build-path and library-path setup between the two runners. It contains no machine-specific checkout path.
- `test.sh` checks the workflow; `requirements.txt` lists the plotting dependency.
- `mori_io_report.html` is the retained, self-contained historical report. Its charts and downloadable summary/run CSVs are embedded, so it works without the removed result folders or report-generation scripts. It is not regenerated by new benchmark runs.

This README is the single reproduction guide. Previous raw result folders, separate report assets, duplicate Markdown reports, and the one-off HTML generator/template were removed. New measurements and plots stay under the ignored `evaluation/runs/` directory.
