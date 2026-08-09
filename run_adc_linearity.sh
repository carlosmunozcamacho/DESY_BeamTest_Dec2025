#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" build/analyze_adc_linearity \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/analyze_adc_linearity" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --manifest "${project_dir}/config/adc_linearity_runs.csv" \
  --calibration \
    "${project_dir}/outputs/adc_s5_s14_gaussian/calibration.csv" \
  --input-template \
    "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output \
    "${project_dir}/outputs/adc_linearity_s5_s14_effectively_unsaturated" \
  --max-saturation-fraction 0.05 \
  --use-measured-1gev-anchor \
  --require-recommended-point-fits \
  "$@"
