#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

signal_run=411
pedestal_run=430
diagnostic_run=false
caller_output=false
coefficient_mode=final
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--signal-run" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    signal_run="${arguments[index + 1]}"
  elif [[ "${arguments[index]}" == "--pedestal-run" ]] &&
       ((index + 1 < ${#arguments[@]})); then
    pedestal_run="${arguments[index + 1]}"
  elif [[ "${arguments[index]}" == "--max-events" ]] &&
       ((index + 1 < ${#arguments[@]})) &&
       [[ "${arguments[index + 1]}" != "-1" ]]; then
    diagnostic_run=true
  elif [[ "${arguments[index]}" == "--output" ]]; then
    caller_output=true
  elif [[ "${arguments[index]}" == "--coefficient-mode" ]] &&
       ((index + 1 < ${#arguments[@]})); then
    coefficient_mode="${arguments[index + 1]}"
  fi
done

default_output="${project_dir}/outputs/run${signal_run}_cluster_diagnostics"
if [[ "${coefficient_mode}" == "local" ]]; then
  default_output="${default_output}_local"
fi
if [[ "${diagnostic_run}" == true && "${caller_output}" == false ]]; then
  default_output="${default_output}_smoke"
fi

make -C "${project_dir}" build/diagnose_cluster ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/diagnose_cluster" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --calibration "${project_dir}/outputs/adc_s3_s16_gaussian/channel_calibration.csv" \
  --detailed-calibration "${project_dir}/outputs/adc_s3_s16_gaussian/calibration.csv" \
  --coefficient-mode final \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${default_output}" \
  --signal-run "${signal_run}" \
  --pedestal-run "${pedestal_run}" \
  --central-crystal 12 \
  --neighbors 6,7,8,11,13,16,17,18 \
  --window-start 3 \
  --window-end 16 \
  --pedestal-samples 3 \
  --fit-window-sigma 2.0 \
  --strict-resolution 0.15 \
  --policies both \
  "$@"
