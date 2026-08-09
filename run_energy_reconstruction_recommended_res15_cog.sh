#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
run_number=411
diagnostic=false
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--run" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    run_number="${arguments[index + 1]}"
  elif [[ "${arguments[index]}" == "--max-events" ]] &&
       ((index + 1 < ${#arguments[@]})) &&
       [[ "${arguments[index + 1]}" != "-1" ]]; then
    diagnostic=true
  fi
done

output="${project_dir}/outputs/run${run_number}_energy_recommended_res15_cog1sigma"
if [[ "${diagnostic}" == true ]]; then
  output="${project_dir}/outputs/run${run_number}_energy_recommended_res15_cog1sigma_diagnostic"
fi

exec "${project_dir}/run_energy_reconstruction_recommended_res15.sh" \
  --cog-log-weight 4.0 \
  --cog-cut-sigma 1.0 \
  --output "${output}" \
  "$@"
