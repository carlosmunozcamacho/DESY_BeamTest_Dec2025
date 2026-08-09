#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

policy=both
signal_run=411
limited_run=false
caller_output=false
arguments=("$@")
passthrough=()
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  argument="${arguments[index]}"
  if [[ "${argument}" == "--policy" ]]; then
    if ((index + 1 >= ${#arguments[@]})); then
      echo "error: --policy requires strict, valid, or both" >&2
      exit 2
    fi
    policy="${arguments[index + 1]}"
    ((index += 1))
    continue
  fi

  passthrough+=("${argument}")
  if [[ "${argument}" == "--signal-run" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    signal_run="${arguments[index + 1]}"
  elif [[ "${argument}" == "--max-events" ]] &&
       ((index + 1 < ${#arguments[@]})) &&
       [[ "${arguments[index + 1]}" != "-1" ]]; then
    limited_run=true
  elif [[ "${argument}" == "--output" ]]; then
    caller_output=true
  fi
done

if [[ "${policy}" != "strict" && "${policy}" != "valid" &&
      "${policy}" != "both" ]]; then
  echo "error: --policy must be strict, valid, or both" >&2
  exit 2
fi
if [[ "${policy}" == "both" && "${caller_output}" == true ]]; then
  echo "error: --output requires --policy strict or --policy valid" >&2
  exit 2
fi

make -C "${project_dir}" build/evaluate_phase_corrected_cluster \
  ROOT_CONFIG="${root_config}"

run_policy() {
  local selected_policy="$1"
  local input_suffix=""
  local policy_label="valid"
  if [[ "${selected_policy}" == "strict" ]]; then
    input_suffix="_strict"
    policy_label="recommended_res15"
  fi

  local output="${project_dir}/outputs/run${signal_run}_phase_corrected_3x3_${selected_policy}"
  if [[ "${limited_run}" == true ]]; then
    output="${output}_smoke"
  fi

  local output_args=(--output "${output}")
  if [[ "${caller_output}" == true ]]; then
    output_args=()
  fi

  "${project_dir}/build/evaluate_phase_corrected_cluster" \
    --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
    --run-map "${project_dir}/config/calibration_runs.csv" \
    --channel-policy \
      "${project_dir}/outputs/run411_neighbor_window_scan${input_suffix}/channel_policy.csv" \
    --neighbor-calibration \
      "${project_dir}/outputs/run411_neighbor_window_scan${input_suffix}/neighbor_calibration_scan.csv" \
    --baseline-scan \
      "${project_dir}/outputs/run411_neighbor_window_scan${input_suffix}/neighbor_window_scan.csv" \
    --baseline-reference \
      "${project_dir}/outputs/run411_reassociated_cluster_optimization_${selected_policy}/candidate_results.csv" \
    --policy-label "${policy_label}" \
    --input-template \
      "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
    "${output_args[@]}" \
    --signal-run "${signal_run}" \
    --pedestal-run 430 \
    "${passthrough[@]}"
}

if [[ "${policy}" == "both" ]]; then
  run_policy strict
  run_policy valid
else
  run_policy "${policy}"
fi
