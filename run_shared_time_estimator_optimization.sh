#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

has_output=false
has_limit=false
for argument in "$@"; do
  [[ "${argument}" == "--output" ]] && has_output=true
  [[ "${argument}" == "--max-events" ]] && has_limit=true
done
if ${has_limit} && ! ${has_output}; then
  echo "error: --max-events requires an explicit --output directory" >&2
  exit 2
fi

output_args=()
if ! ${has_output}; then
  output_args=(--output "${project_dir}/outputs/crystal12_shared_time_estimator")
fi

make -C "${project_dir}" build/optimize_shared_time_estimator \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/optimize_shared_time_estimator" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  "${output_args[@]}" \
  --training-run 397 \
  --confirmation-run 411 \
  --pedestal-run 430 \
  --crystal 12 \
  --fit-start 4 \
  --fit-end 18 \
  --shift-min -1.0 \
  --shift-max 1.0 \
  --shift-step 0.05 \
  --macroblock-width 200 \
  --fit-window-sigma 2.0 \
  "$@"
