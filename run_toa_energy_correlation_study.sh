#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" \
  ROOT_CONFIG="${root_config}" \
  build/analyze_toa_energy_correlation

output_dir="${project_dir}/outputs/toa_energy_correlation"
arguments=("$@")
for ((index = 0; index < ${#arguments[@]}; ++index)); do
  if [[ "${arguments[index]}" == "--output" ]]; then
    if ((index + 1 >= ${#arguments[@]})); then
      echo "error: --output requires a directory" >&2
      exit 2
    fi
    output_dir="${arguments[index + 1]}"
  fi
done

cd "${project_dir}"
./build/analyze_toa_energy_correlation "$@"

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-toa-energy}" \
  python3 "${project_dir}/scripts/bootstrap_toa_energy_correction.py" \
  --input "${output_dir}"
