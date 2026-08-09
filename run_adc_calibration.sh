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
    --only-run|--max-events) diagnostic=true ;;
    --output) custom_output=true ;;
  esac
done
if ${diagnostic} && ! ${custom_output}; then
  echo "error: --only-run/--max-events require a separate --output directory" >&2
  exit 2
fi

make -C "${project_dir}" ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/calibrate_adc" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --run-map "${project_dir}/config/calibration_runs.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --output "${project_dir}/outputs/adc_s5_s14_gaussian" \
  --window-start 5 \
  --window-end 14 \
  --pedestal-samples 3 \
  --fit-window-sigma 2.0 \
  "$@"
