#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
output_dir="${project_dir}/outputs/run411_all_s6_s9_channel_templates"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" \
  ROOT_CONFIG="${root_config}" \
  build/evaluate_run411_short_window_templates \
  build/test_channel_template_fit
"${project_dir}/build/test_channel_template_fit"

cd "${project_dir}"
approved_hash="$(
  sha256sum outputs/phase_scan_template_validation/phase_templates.csv |
    awk '{print $1}'
)"
robust_hash="$(
  sha256sum outputs/run411_phase_scan_templates_robust/phase_templates.csv |
    awk '{print $1}'
)"
[[ "${approved_hash}" == "${robust_hash}" ]] || {
  printf 'Approved and robust phase-template CSVs differ.\n' >&2
  exit 1
}

./build/evaluate_run411_short_window_templates

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-run411-s6-s9-template}" \
python3 scripts/compare_run411_short_window_templates.py

products=(
  short_window_template_study.root
  short_window_template_report.pdf
  central_template_calibration.csv
  event_template_energy.csv
  template_energy_summary.csv
  summary.txt
  plots/central_template_calibration.png
  plots/channel_time_shifts.png
  plots/channel_fit_examples.png
  plots/template_energy.png
  four_way_resolution_comparison.csv
  four_way_resolution_comparison.png
  four_way_resolution_comparison.pdf
  paired_bootstrap_summary.csv
  comparison_summary.txt
)
for product in "${products[@]}"; do
  [[ -s "${output_dir}/${product}" ]] || {
    printf 'Missing or empty product: %s\n' "${output_dir}/${product}" >&2
    exit 1
  }
done

printf 'Run 411 all-[6,9] central-template study complete: %s\n' "${output_dir}"
