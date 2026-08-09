#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
executable="${project_dir}/build/plot_phase_scan_smoothed_unnormalized_density"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

custom_input=false
custom_output=false
for argument in "$@"; do
  case "${argument}" in
    --template-input) custom_input=true ;;
    --output) custom_output=true ;;
  esac
done

input_args=()
output_args=()
if ! ${custom_input}; then
  input_args=(--template-input \
    "${project_dir}/outputs/phase_scan_template_validation")
fi
if ! ${custom_output}; then
  output_args=(--output \
    "${project_dir}/outputs/phase_scan_smoothed_unnormalized_density")
fi

make -C "${project_dir}" \
  ROOT_CONFIG="${root_config}" \
  build/plot_phase_scan_smoothed_unnormalized_density

exec "${executable}" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --phase-manifest "${project_dir}/config/phase_scan_runs.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --policy "${project_dir}/outputs/run411_neighbor_window_scan/channel_policy.csv" \
  --neighbor-calibration \
    "${project_dir}/outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv" \
  --density-plots-only \
  "${input_args[@]}" \
  "${output_args[@]}" \
  "$@"
