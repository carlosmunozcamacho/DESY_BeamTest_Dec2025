#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs_file="${project_dir}/config/high_energy_dense_runs.csv"
output_directory="${DENSE_OUTPUT_DIRECTORY:-${project_dir}/outputs/high_energy_tot_dense}"

RUNS_FILE="${runs_file}" \
  "${project_dir}/run_high_energy_alignment.sh"

"${project_dir}/run_high_energy_tot_analysis.sh" \
  --runs "${runs_file}" \
  --output "${output_directory}" \
  "$@"
