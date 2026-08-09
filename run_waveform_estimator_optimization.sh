#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

diagnostic=false
custom_output=false
for argument in "$@"; do
  case "${argument}" in
    --max-events) diagnostic=true ;;
    --output) custom_output=true ;;
  esac
done
if ${diagnostic} && ! ${custom_output}; then
  echo "error: --max-events requires a separate --output directory" >&2
  exit 2
fi

make -C "${project_dir}" build/optimize_waveform_estimator \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/optimize_waveform_estimator" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${project_dir}/outputs/crystal12_waveform_estimator" \
  --signal-run 397 \
  --pedestal-run 430 \
  --crystal 12 \
  --pedestal-samples 3 \
  --box-start 3 \
  --box-end 16 \
  --fit-start 3 \
  --fit-end 19 \
  --macroblock-width 200 \
  --fit-window-sigma 2.0 \
  "$@"
