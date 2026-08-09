#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

run_number=411
diagnostic_run=false
caller_output=false
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--run" ]] &&
     ((index + 1 < ${#arguments[@]})); then
    run_number="${arguments[index + 1]}"
  elif [[ "${arguments[index]}" == "--max-events" ]] &&
       ((index + 1 < ${#arguments[@]})) &&
       [[ "${arguments[index + 1]}" != "-1" ]]; then
    diagnostic_run=true
  elif [[ "${arguments[index]}" == "--output" ]]; then
    caller_output=true
  fi
done
default_output="${project_dir}/outputs/run${run_number}_energy"
if [[ "${diagnostic_run}" == true && "${caller_output}" == false ]]; then
  default_output="${project_dir}/outputs/run${run_number}_energy_diagnostic"
fi

make -C "${project_dir}" build/reconstruct_energy ROOT_CONFIG="${root_config}"

# User arguments come last so an explicit --output or any other option wins.
exec "${project_dir}/build/reconstruct_energy" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --calibration "${project_dir}/outputs/adc_s3_s16_gaussian/channel_calibration.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${default_output}" \
  --run "${run_number}" \
  --beam-energy-gev 1.0 \
  --central-crystal 12 \
  --cluster-crystals 6,7,8,11,12,13,16,17,18 \
  --window-start 3 \
  --window-end 16 \
  --pedestal-samples 3 \
  --fit-window-sigma 2.0 \
  --channel-policy valid \
  "$@"
