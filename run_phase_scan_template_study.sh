#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

custom_output=false
diagnostic=false
for argument in "$@"; do
  case "${argument}" in
    --output) custom_output=true ;;
    --max-phase-events|--max-run-events) diagnostic=true ;;
  esac
done
if ${diagnostic} && ! ${custom_output}; then
  echo "error: diagnostic event limits require an explicit --output" >&2
  exit 2
fi

output_args=()
if ! ${custom_output}; then
  output_args=(--output "${project_dir}/outputs/run411_phase_scan_templates_robust")
fi

make -C "${project_dir}" build/evaluate_phase_scan_templates \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/evaluate_phase_scan_templates" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --phase-manifest "${project_dir}/config/phase_scan_runs.csv" \
  --input-template "${DATA_ROOT:-${project_dir}/data/raw}/Run%03d.root" \
  --aligned-input "${project_dir}/outputs/run411_aligned/Run411_aligned.root" \
  --policy "${project_dir}/outputs/run411_neighbor_window_scan/channel_policy.csv" \
  --neighbor-calibration \
    "${project_dir}/outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv" \
  "${output_args[@]}" \
  "$@"
