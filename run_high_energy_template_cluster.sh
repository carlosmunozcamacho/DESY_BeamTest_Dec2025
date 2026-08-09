#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" build/evaluate_high_energy_template_cluster \
  ROOT_CONFIG="${root_config}"

exec "${project_dir}/build/evaluate_high_energy_template_cluster" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --aligned-input \
    "${project_dir}/outputs/high_energy_aligned/Run336_aligned.root" \
  --reference-input \
    "${project_dir}/outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root" \
  --policy \
    "${project_dir}/outputs/run411_neighbor_window_scan/channel_policy.csv" \
  --neighbor-calibration \
    "${project_dir}/outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv" \
  --adc-scale-input \
    "${project_dir}/outputs/run411_aligned/recommended_3x3_energy.root" \
  --template-input \
    "${project_dir}/outputs/phase_scan_template_validation/phase_scan_template_validation.root" \
  --template-metadata \
    "${project_dir}/outputs/run411_phase_scan_templates_robust/template_channel_calibration.csv" \
  --template-summary \
    "${project_dir}/outputs/run411_phase_scan_templates_robust/summary.txt" \
  --output "${project_dir}/outputs/run336_high_energy_template_cluster" \
  "$@"
