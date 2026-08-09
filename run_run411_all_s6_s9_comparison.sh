#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="${ROOT_PREFIX:-$("${root_config}" --prefix)}"
root_libdir="$("${root_config}" --libdir)"
root_bin="${root_prefix}/bin/root"
output_dir="${project_dir}/outputs/run411_all_s6_s9_comparison"
central_calibration_dir="${project_dir}/outputs/adc_c12_s6_s9_gaussian"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

mkdir -p "${output_dir}"

reference_root="${project_dir}/outputs/run411_aligned/recommended_3x3_energy.root"
reference_pdf="${project_dir}/outputs/run411_aligned/recommended_3x3_energy.pdf"
reference_root_hash="$(sha256sum "${reference_root}" | awk '{print $1}')"
reference_pdf_hash="$(sha256sum "${reference_pdf}" | awk '{print $1}')"

"${project_dir}/run_adc_calibration.sh" \
  --output "${central_calibration_dir}" \
  --window-start 6 \
  --window-end 9 \
  --only-run 397

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-run411-s6-s9}" \
python3 "${project_dir}/scripts/build_run411_all_s6_s9_policy.py" \
  --base-policy \
    "${project_dir}/outputs/run411_neighbor_window_scan/channel_policy.csv" \
  --central-calibration \
    "${central_calibration_dir}/channel_calibration.csv" \
  --neighbor-calibration \
    "${project_dir}/outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv" \
  --output-policy "${output_dir}/channel_policy_all_s6_s9.csv" \
  --output-calibration "${output_dir}/central_s6_s9_matched_calibration.csv" \
  --output-plot "${output_dir}/central_s6_s9_calibration.png"

cd "${project_dir}"
"${root_bin}" -l -b -q \
  'macros/reconstruct_aligned_energy.C("outputs/run411_aligned/Run411_aligned.root","outputs/run411_all_s6_s9_comparison/baseline_dual_box.root",1.0,"outputs/run411_neighbor_window_scan/channel_policy.csv","outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv","events",5,14)'

"${root_bin}" -l -b -q \
  'macros/reconstruct_aligned_energy.C("outputs/run411_aligned/Run411_aligned.root","outputs/run411_all_s6_s9_comparison/all_s6_s9.root",1.0,"outputs/run411_all_s6_s9_comparison/channel_policy_all_s6_s9.csv","outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv","events",6,9)'

"${root_bin}" -l -b -q \
  'macros/compare_run411_window_reconstructions.C("outputs/run411_all_s6_s9_comparison/baseline_dual_box.root","outputs/run411_all_s6_s9_comparison/all_s6_s9.root","outputs/run411_all_s6_s9_comparison")'

products=(
  baseline_dual_box.root
  baseline_dual_box.pdf
  all_s6_s9.root
  all_s6_s9.pdf
  central_s6_s9_matched_calibration.csv
  central_s6_s9_calibration.png
  central_s6_s9_calibration.pdf
  energy_fits.png
  energy_overlay.png
  paired_energy_comparison.png
  run411_window_comparison_report.pdf
  run411_window_comparison.root
  resolution_comparison.csv
  paired_event_energies.csv
  summary.txt
)
for product in "${products[@]}"; do
  [[ -s "${output_dir}/${product}" ]] || {
    printf 'Missing or empty product: %s\n' "${output_dir}/${product}" >&2
    exit 1
  }
done

[[ "$(sha256sum "${reference_root}" | awk '{print $1}')" == "${reference_root_hash}" ]]
[[ "$(sha256sum "${reference_pdf}" | awk '{print $1}')" == "${reference_pdf_hash}" ]]

printf 'Comparison complete: %s\n' "${output_dir}"
