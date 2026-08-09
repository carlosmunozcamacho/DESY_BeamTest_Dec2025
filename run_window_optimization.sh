#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" build/optimize_adc_window ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/optimize_adc_window" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --run-map "${project_dir}/config/calibration_runs.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${project_dir}/outputs/crystal12_window_scan" \
  --crystal 12 \
  --scan-start-min 3 \
  --scan-start-max 7 \
  --max-width 15 \
  --pedestal-samples 3 \
  --fit-window-sigma 2.0 \
  "$@"
