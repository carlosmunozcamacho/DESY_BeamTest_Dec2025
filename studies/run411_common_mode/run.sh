#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
output="${1:-${project_dir}/outputs/run411_common_mode_correction}"
run430="${2:-${project_dir}/outputs/pedestal_noise_run430/Run430_aligned.root}"
run411="${3:-${project_dir}/outputs/run411_aligned/Run411_aligned.root}"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

mkdir -p "${output}/cache_run430" "${output}/cache_run411" "${output}/plots"

make -C "${project_dir}" \
  build/extract_run411_common_mode build/fit_run411_common_mode \
  ROOT_CONFIG="${root_config}"

"${project_dir}/build/extract_run411_common_mode" \
  --input "${run430}" \
  --output "${output}/cache_run430"

"${project_dir}/build/extract_run411_common_mode" \
  --input "${run411}" \
  --output "${output}/cache_run411"

MPLCONFIGDIR="${output}/.matplotlib" \
  python3 "${project_dir}/studies/run411_common_mode/analyze_common_mode.py" \
    --pedestal-cache "${output}/cache_run430" \
    --beam-cache "${output}/cache_run411" \
    --output "${output}"

"${project_dir}/build/fit_run411_common_mode" \
  --signals "${output}/run411_signals.csv" \
  --reference \
    "${project_dir}/outputs/run411_aligned/recommended_3x3_energy.root" \
  --output "${output}"

python3 "${project_dir}/studies/run411_common_mode/finalize_summary.py" \
  --output "${output}"
