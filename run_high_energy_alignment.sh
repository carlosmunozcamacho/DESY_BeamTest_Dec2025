#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs_file="${RUNS_FILE:-${project_dir}/config/high_energy_runs.csv}"
raw_directory="${RAW_DIRECTORY:-${DATA_ROOT:-${project_dir}/data/raw}}"
output_directory="${ALIGNED_DIRECTORY:-${project_dir}/outputs/high_energy_aligned}"
force=0

if [[ "${1:-}" == "--force" ]]; then
  force=1
elif [[ $# -ne 0 ]]; then
  echo "Usage: $0 [--force]" >&2
  exit 2
fi

mkdir -p "${output_directory}"

# A third calibrate_tot column is present in the dense manifests.  Consume it
# separately so the human-readable energy label remains just the energy.
while IFS=, read -r run energy _calibrate_tot; do
  if [[ "${run}" == "run" || -z "${run}" ]]; then
    continue
  fi
  input="${raw_directory}/Run$(printf '%03d' "${run}").root"
  output="${output_directory}/Run$(printf '%03d' "${run}")_aligned.root"
  if [[ -f "${output}" && ${force} -eq 0 ]]; then
    echo "Run ${run} (${energy} GeV): aligned file already exists; skipping"
    continue
  fi
  temporary="${output}.partial.$$"
  arguments=(--input "${input}" --output "${temporary}")
  if [[ ${force} -eq 1 ]]; then
    arguments+=(--force)
  fi
  rm -f "${temporary}"
  if "${project_dir}/run_fpga_realignment.sh" "${arguments[@]}"; then
    mv -f "${temporary}" "${output}"
  else
    rm -f "${temporary}"
    exit 1
  fi
done < "${runs_file}"
