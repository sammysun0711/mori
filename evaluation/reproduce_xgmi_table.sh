#!/usr/bin/env bash
# Repeat the original baseline + hidden suites and print the requested table.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  printf '%s\n' 'Usage: bash evaluation/reproduce_xgmi_table.sh [NEW_OUTPUT_DIRECTORY]' \
    'Uses physical GPUs 0 and 1 and CPU cores 8-23 on the original host.' \
    'Runs three repeats of baseline and hidden suites (about 3-4 minutes).' \
    'Default output: a new evaluation/runs/repro_xgmi.XXXXXX directory.' \
    'Build first with bash evaluation/build.sh; MORI_EVAL_BUILD_DIR selects another build.'
  exit 0
fi
if (( $# > 1 )); then
  printf '%s\n' 'Expected at most one output directory argument.' >&2
  exit 2
fi
xgmi_eval_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
xgmi_workspace="$(dirname -- "$xgmi_eval_dir")"
cd -- "$xgmi_workspace"
mori_eval_build="${MORI_EVAL_BUILD_DIR:-build-evaluation}"
if [[ "$mori_eval_build" != /* ]]; then mori_eval_build="$xgmi_workspace/$mori_eval_build"; fi
export MORI_EVAL_BUILD_DIR="$mori_eval_build"
if [[ ! -x "$mori_eval_build/tests/cpp/bench_engine" ]]; then
  printf '%s\n' 'Missing bench_engine; run bash evaluation/build.sh first.' >&2
  exit 1
fi
# These masks would change which physical GPUs the original HIP ordinals name.
if [[ -n "${ROCR_VISIBLE_DEVICES:-}" || -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  printf '%s\n' 'The original environment had no ROCR_VISIBLE_DEVICES or CUDA_VISIBLE_DEVICES mask.' \
    'Use that environment to keep the physical GPU mapping reproducible.' >&2
  exit 1
fi
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_FORCE_DEV_KERNARG=1
# Restore the default SDMA choices used by the original measurements, in this script only.
unset HSA_ENABLE_SDMA HSA_ENABLE_PEER_SDMA MORI_IO_XGMI_SCATTER_GATHER_THRESHOLD

if (( $# == 1 )); then
  mkdir -p -- "$(dirname -- "$1")"
  mkdir -- "$1"  # Require a fresh directory, preserving previous results.
  xgmi_output_dir="$(cd -- "$1" && pwd)"
else
  mkdir -p -- "$xgmi_eval_dir/runs"
  xgmi_output_dir="$(mktemp -d "$xgmi_eval_dir/runs/repro_xgmi.XXXXXX")"
fi
printf 'Output: %s\n' "$xgmi_output_dir"
printf 'Current source commit: '
git -C "$xgmi_workspace" rev-parse HEAD
python evaluation/run_xgmi.py --suite baseline --repeats 3 --out "$xgmi_output_dir/baseline"
python evaluation/run_xgmi.py --suite hidden --repeats 3 --out "$xgmi_output_dir/hidden"
python evaluation/analyze.py --results "$xgmi_output_dir"
python evaluation/print_xgmi_table.py --results "$xgmi_output_dir" | tee "$xgmi_output_dir/table.md"
python evaluation/print_xgmi_table.py --results "$xgmi_output_dir" --expanded > "$xgmi_output_dir/table_expanded.md"
printf '\nCSV: %s/summary.csv\nTable: %s/table.md\nExpanded table: %s/table_expanded.md\n' \
  "$xgmi_output_dir" "$xgmi_output_dir" "$xgmi_output_dir"
