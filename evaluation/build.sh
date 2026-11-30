#!/usr/bin/env bash
# Build just the MORI-IO evaluation targets in an independent CMake tree.
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: bash evaluation/build.sh [additional CMake configure arguments]

Builds bench_engine, hip_peer_reference, and pcie_bandwidth.
Environment:
  MORI_EVAL_BUILD_DIR  Build directory, relative to the MORI repo or absolute
                      (default: build-evaluation).
  MORI_EVAL_JOBS       Build parallelism (default: 12).
  ROCM_PATH           ROCm installation (fallback: ROCM_HOME, then /opt/rocm).

Example: bash evaluation/build.sh -DGPU_TARGETS=gfx942
Use a fresh build directory when switching between host/container paths.
EOF
  exit 0
fi
mori_eval_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mori_eval_root="$(dirname -- "$mori_eval_dir")"
mori_eval_build="${MORI_EVAL_BUILD_DIR:-build-evaluation}"
if [[ "$mori_eval_build" != /* ]]; then mori_eval_build="$mori_eval_root/$mori_eval_build"; fi
mori_eval_rocm="${ROCM_PATH:-${ROCM_HOME:-/opt/rocm}}"
mori_eval_ninja="$(command -v ninja)"
if [[ ! -f "$mori_eval_rocm/lib/cmake/hip-lang/hip-lang-config.cmake" ]]; then
  printf 'ROCm development toolchain not found at %s; set ROCM_PATH.\n' "$mori_eval_rocm" >&2
  exit 1
fi
if [[ -f "$mori_eval_build/CMakeCache.txt" ]]; then
  mori_eval_cached_root="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$mori_eval_build/CMakeCache.txt")"
  if [[ -n "$mori_eval_cached_root" && "$mori_eval_cached_root" != "$mori_eval_root" ]]; then
    printf 'Build cache belongs to %s. Set MORI_EVAL_BUILD_DIR to a fresh directory for %s.\n' \
      "$mori_eval_cached_root" "$mori_eval_root" >&2
    exit 1
  fi
fi
cmake -S "$mori_eval_root" -B "$mori_eval_build" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$mori_eval_ninja" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$mori_eval_rocm/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER="$mori_eval_rocm/llvm/bin/amdclang++" \
  -DROCM_PATH="$mori_eval_rocm" -DMORI_ROCM_PATH="$mori_eval_rocm" \
  -DUSE_ROCM=ON -DBUILD_APPLICATION=ON -DBUILD_IO=ON -DBUILD_TESTS=ON -DBUILD_EVALUATION=ON \
  -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DWITH_MPI=OFF \
  -DBUILD_PYBINDS=OFF -DBUILD_SHMEM=OFF -DBUILD_CCO=OFF -DBUILD_OPS=OFF \
  -DBUILD_COLLECTIVE=OFF -DBUILD_UMBP=OFF -DBUILD_METRICS=OFF \
  -DBUILD_NETMON=OFF -DBUILD_XGMI_NETMON=OFF -DMORI_USE_LIBFABRIC=OFF "$@"
cmake --build "$mori_eval_build" --target mori_io_evaluation --parallel "${MORI_EVAL_JOBS:-12}"
printf '\nBuilt:\n  %s/tests/cpp/bench_engine\n  %s/evaluation/hip_peer_reference\n  %s/evaluation/pcie_bandwidth\n' \
  "$mori_eval_build" "$mori_eval_build" "$mori_eval_build"
