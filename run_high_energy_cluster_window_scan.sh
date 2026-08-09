#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runs="${project_dir}/config/high_energy_dense_runs.csv"
base="${project_dir}/outputs/high_energy_cluster_window_scan"

run_variant() {
  local name="$1"
  shift
  "${project_dir}/run_high_energy_tot_analysis.sh" \
    --runs "${runs}" \
    --output "${base}/${name}" \
    "$@"
}

run_variant 3x3_s5_s14 \
  --cluster 3x3 \
  --neighbor-window-start 5 \
  --neighbor-window-end 14 \
  --adc-calibration \
  "${project_dir}/outputs/adc_s5_s14_gaussian/channel_calibration.csv"

run_variant 3x3_s3_s16 \
  --cluster 3x3 \
  --neighbor-window-start 3 \
  --neighbor-window-end 16 \
  --adc-calibration \
  "${project_dir}/outputs/adc_s3_s16_gaussian/channel_calibration.csv"

run_variant 13crystal_s5_s14 \
  --cluster-crystals 2,6,7,8,10,11,12,13,14,16,17,18,22 \
  --neighbor-window-start 5 \
  --neighbor-window-end 14 \
  --adc-calibration \
  "${project_dir}/outputs/adc_s5_s14_gaussian/channel_calibration.csv"

for outer_crystal in 2 10 14 22; do
  case "${outer_crystal}" in
    2) crystals="2,6,7,8,11,12,13,16,17,18" ;;
    10) crystals="6,7,8,10,11,12,13,16,17,18" ;;
    14) crystals="6,7,8,11,12,13,14,16,17,18" ;;
    22) crystals="6,7,8,11,12,13,16,17,18,22" ;;
  esac
  run_variant "outer${outer_crystal}_s5_s14" \
    --cluster-crystals "${crystals}" \
    --neighbor-window-start 5 \
    --neighbor-window-end 14 \
    --adc-calibration \
    "${project_dir}/outputs/adc_s5_s14_gaussian/channel_calibration.csv"
done
