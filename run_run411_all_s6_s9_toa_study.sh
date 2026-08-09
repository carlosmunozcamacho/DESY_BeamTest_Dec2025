#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
output_dir="${project_dir}/outputs/run411_all_s6_s9_toa_central"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

make -C "${project_dir}" \
  ROOT_CONFIG="${root_config}" \
  build/analyze_toa_energy_correlation \
  build/test_toa_energy_correction
"${project_dir}/build/test_toa_energy_correction"

cd "${project_dir}"
./build/analyze_toa_energy_correlation \
  --run411-reference \
    outputs/run411_all_s6_s9_comparison/all_s6_s9.root \
  --policy \
    outputs/run411_all_s6_s9_comparison/channel_policy_all_s6_s9.csv \
  --run411-central-window-start 6 \
  --run411-central-window-end 9 \
  --run411-only \
  --output outputs/run411_all_s6_s9_toa_central

MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-run411-s6-s9-toa}" \
python3 scripts/compare_run411_s6_s9_toa.py \
  --window-comparison outputs/run411_all_s6_s9_comparison \
  --toa-study outputs/run411_all_s6_s9_toa_central

products=(
  toa_energy_correlation.root
  toa_energy_correlation_report.pdf
  plots/run411/toa_energy_correlation_crystal_12.png
  plots/energy_resolution_comparison.png
  resolution_summary.csv
  event_energy_run411.csv
  channel_toa_correlation_run411.csv
  summary.txt
  three_way_resolution_comparison.csv
  three_way_resolution_comparison.png
  three_way_resolution_comparison.pdf
  paired_bootstrap_summary.csv
  paired_bootstrap_resolution_delta.png
  paired_bootstrap_resolution_delta.pdf
  comparison_summary.txt
)
for product in "${products[@]}"; do
  [[ -s "${output_dir}/${product}" ]] || {
    printf 'Missing or empty product: %s\n' "${output_dir}/${product}" >&2
    exit 1
  }
done

printf 'Run 411 all-[6,9] central-ToA study complete: %s\n' "${output_dir}"
