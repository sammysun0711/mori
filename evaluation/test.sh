#!/usr/bin/env bash
# Check entry points and optionally run a short GPU correctness campaign.
set -euo pipefail
mori_eval_mode="${1:---static}"
if [[ "$mori_eval_mode" == "--help" ]]; then
  cat <<'EOF'
Usage: bash evaluation/test.sh [--static|--smoke]

--static  Check script syntax, path resolution, and built executable loading (default).
--smoke   Also validate all three XGMI modes, both HIP peer-copy directions, and
          host<->GPU PCIe copies. Uses physical GPUs 0-1 and CPU cores 8-23.

Build first: bash evaluation/build.sh
MORI_EVAL_BUILD_DIR selects the same custom build directory as build.sh/runners.
Each GPU check writes into a new evaluation/runs/smoke.XXXXXX directory.
EOF
  exit 0
fi
if (( $# > 1 )) || [[ "$mori_eval_mode" != "--static" && "$mori_eval_mode" != "--smoke" ]]; then
  printf '%s\n' 'Use --static or --smoke (see --help).' >&2
  exit 2
fi
mori_eval_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mori_eval_root="$(dirname -- "$mori_eval_dir")"
cd -- "$mori_eval_root"
mori_eval_build="${MORI_EVAL_BUILD_DIR:-build-evaluation}"
if [[ "$mori_eval_build" != /* ]]; then mori_eval_build="$mori_eval_root/$mori_eval_build"; fi
export MORI_EVAL_BUILD_DIR="$mori_eval_build"
export LD_LIBRARY_PATH="$mori_eval_build/src/io:$mori_eval_build/src/application:${LD_LIBRARY_PATH:-}"
for mori_eval_script in evaluation/*.sh; do bash -n "$mori_eval_script"; done
python - <<'PY'
import ast
from pathlib import Path
for path in sorted(Path('evaluation').glob('*.py')):
    ast.parse(path.read_text(), filename=str(path))
print('Shell and Python syntax: OK')
PY
python evaluation/run_xgmi.py --help > /dev/null
python evaluation/run_pcie.py --help > /dev/null
python evaluation/print_xgmi_table.py --help > /dev/null
"$mori_eval_build/tests/cpp/bench_engine" --help > /dev/null
"$mori_eval_build/evaluation/hip_peer_reference" --help > /dev/null
if [[ ! -x "$mori_eval_build/evaluation/pcie_bandwidth" ]]; then
  printf '%s\n' 'Missing pcie_bandwidth; run bash evaluation/build.sh first.' >&2
  exit 1
fi
printf '%s\n' 'Path resolution, runner entry points, and shared-library loading: OK'
if [[ "$mori_eval_mode" == "--static" ]]; then exit 0; fi
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" || -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  printf '%s\n' 'Use an environment without ROCR/CUDA device masks so physical GPUs 0-1 are selected.' >&2
  exit 1
fi
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_FORCE_DEV_KERNARG=1
unset HSA_ENABLE_SDMA HSA_ENABLE_PEER_SDMA MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD
mkdir -p evaluation/runs
mori_eval_output="$(mktemp -d "$mori_eval_dir/runs/smoke.XXXXXX")"
python evaluation/run_xgmi.py --suite smoke --repeats 1 --out "$mori_eval_output/xgmi"
python evaluation/run_xgmi.py --suite hip-reference --repeats 1 --iters 10 --warmup-iters 10 \
  --out "$mori_eval_output/hip_reference"
python evaluation/run_pcie.py --repeats 1 --iters 10 --out "$mori_eval_output/pcie"
printf '\nGPU correctness smoke checks passed. Logs: %s\n' "$mori_eval_output"
