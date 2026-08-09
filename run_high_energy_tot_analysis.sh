#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" build/analyze_high_energy_tot \
  ROOT_CONFIG="${root_config}"

output_directory="outputs/high_energy_tot"
explicit_output=0
diagnostic=0
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--output" && $((index + 1)) -lt ${#arguments[@]} ]]; then
    output_directory="${arguments[index + 1]}"
    explicit_output=1
  elif [[ "${arguments[index]}" == "--max-events" ]]; then
    diagnostic=1
  fi
done
if [[ ${diagnostic} -eq 1 && ${explicit_output} -eq 0 ]]; then
  output_directory="outputs/high_energy_tot_diagnostic"
fi
output_args=()
if [[ ${explicit_output} -eq 0 ]]; then
  output_args=(--output "${output_directory}")
fi

cd "${project_dir}"
"${project_dir}/build/analyze_high_energy_tot" "${output_args[@]}" "$@"

report="${output_directory}/high_energy_tot_report.pdf"
cropped="${output_directory}/.high_energy_tot_report_cropped.pdf"
if command -v pdfcrop >/dev/null 2>&1 && [[ -f "${report}" ]]; then
  pdfcrop "${report}" "${cropped}" >/dev/null
  mv "${cropped}" "${report}"
fi
