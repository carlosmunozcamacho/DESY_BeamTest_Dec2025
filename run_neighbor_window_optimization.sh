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
channel_policy=valid
limited_run=false
caller_output=false
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--signal-run" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    signal_run="${arguments[index + 1]}"
  elif [[ "${arguments[index]}" == "--channel-policy" ]] &&
       ((index + 1 < ${#arguments[@]})); then
    channel_policy="${arguments[index + 1]}"
  elif { [[ "${arguments[index]}" == "--max-events" ]] ||
         [[ "${arguments[index]}" == "--max-calibration-events" ]]; } &&
       ((index + 1 < ${#arguments[@]})) &&
       [[ "${arguments[index + 1]}" != "-1" ]]; then
    limited_run=true
  elif [[ "${arguments[index]}" == "--output" ]]; then
    caller_output=true
  fi
done

default_output="${project_dir}/outputs/run${signal_run}_neighbor_window_scan"
if [[ "${channel_policy}" == "strict" ||
      "${channel_policy}" == "recommended" ]]; then
  default_output="${default_output}_strict"
fi
if [[ "${limited_run}" == true && "${caller_output}" == false ]]; then
  default_output="${default_output}_smoke"
fi

make -C "${project_dir}" build/optimize_neighbor_window \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/optimize_neighbor_window" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --run-map "${project_dir}/config/calibration_runs.csv" \
  --reference-calibration \
    "${project_dir}/outputs/adc_s5_s14_gaussian/channel_calibration.csv" \
  --reference-detailed-calibration \
    "${project_dir}/outputs/adc_s5_s14_gaussian/calibration.csv" \
  --baseline-cluster-scan \
    "${project_dir}/outputs/run411_cluster_diagnostics_s5_s14/cluster_scan.csv" \
  --input-template \
    "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${default_output}" \
  --signal-run "${signal_run}" \
  --pedestal-run 430 \
  --central-crystal 12 \
  --neighbors 6,7,8,11,13,16,17,18 \
  --candidate-neighbors 7,8,11,16,18 \
  --central-window-start 5 \
  --central-window-end 14 \
  --scan-start-min 3 \
  --scan-start-max 7 \
  --max-width 15 \
  --pedestal-samples 3 \
  --fit-window-sigma 2.0 \
  --channel-policy "${channel_policy}" \
  --strict-resolution 0.15 \
  "$@"
