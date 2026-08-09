#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
raw_directory="${RAW_DIRECTORY:-${DATA_ROOT:-${project_dir}/data/raw}}"
output="${project_dir}/outputs/final_fixed_runs_316_412_997_998"
force_alignment=0
plots_only=0

usage() {
  printf '%s\n' \
    "Usage: $0 [--force-alignment] [--plots-only]" \
    "" \
    "Align and analyze Runs 316, 412, 997, and 998 with the frozen final" \
    "ADC/dense-ToT calibration and cluster_response_v2 correction." \
    "Run 997 uses the separately built scanned-anchor realigner." \
    "" \
    "  --force-alignment  intentionally replace the four aligned ROOT files" \
    "  --plots-only       reuse the existing hybrid ROOT file and redraw plots"
}

while (($#)); do
  case "$1" in
    --force-alignment)
      force_alignment=1
      ;;
    --plots-only)
      plots_only=1
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

mkdir -p "${output}/aligned" "${output}/aligned_inputs" \
  "${output}/logs" "${output}/hybrid_analysis"

align_standard_run() {
  local run="$1"
  local input="${raw_directory}/Run${run}.root"
  local destination="${output}/aligned/Run${run}_aligned.root"
  local partial="${destination}.partial"
  if [[ -f "${destination}" && ${force_alignment} -eq 0 ]]; then
    printf 'Keeping existing aligned Run %s\n' "${run}"
    return
  fi
  [[ -f "${input}" ]] || { printf 'Missing %s\n' "${input}" >&2; exit 1; }
  "${project_dir}/run_fpga_realignment.sh" \
    --input "${input}" --output "${partial}" --force \
    2>&1 | tee "${output}/logs/realign_Run${run}_production.log"
  mv -f "${partial}" "${destination}"
}

align_scanned_anchor_run997() {
  local input="${raw_directory}/Run997.root"
  local destination="${output}/aligned/Run997_aligned.root"
  local partial="${destination}.partial"
  if [[ -f "${destination}" && ${force_alignment} -eq 0 ]]; then
    printf '%s\n' 'Keeping existing scanned-anchor aligned Run 997'
    return
  fi
  [[ -f "${input}" ]] || { printf 'Missing %s\n' "${input}" >&2; exit 1; }
  make -C "${project_dir}" build/realign_fpga_root_scanned_anchor \
    ROOT_CONFIG="${root_config}"
  "${project_dir}/build/realign_fpga_root_scanned_anchor" \
    --input "${input}" --output "${partial}" --force \
    2>&1 | tee "${output}/logs/realign_Run997.log"
  mv -f "${partial}" "${destination}"
}

if [[ ${plots_only} -eq 0 ]]; then
  align_standard_run 316
  align_standard_run 412
  align_scanned_anchor_run997
  align_standard_run 998

  for run in $(seq 317 338); do
    source_file="${project_dir}/outputs/high_energy_aligned/Run${run}_aligned.root"
    [[ -f "${source_file}" ]] || {
      printf 'Missing frozen-calibration input %s\n' "${source_file}" >&2
      exit 1
    }
    ln -sfn "${source_file}" \
      "${output}/aligned_inputs/Run${run}_aligned.root"
  done
  for run in 316 412 997 998; do
    ln -sfn "${output}/aligned/Run${run}_aligned.root" \
      "${output}/aligned_inputs/Run${run}_aligned.root"
  done

  "${project_dir}/run_high_energy_tot_analysis.sh" \
    --runs "${project_dir}/config/final_fixed_runs_316_412_997_998.csv" \
    --input-template "${output}/aligned_inputs/Run%03d_aligned.root" \
    --output "${output}/hybrid_analysis" \
    --policy "${project_dir}/outputs/run411_neighbor_window_scan/channel_policy.csv" \
    --neighbor-calibration \
      "${project_dir}/outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv" \
    --adc-scale-root \
      "${project_dir}/outputs/run411_aligned/recommended_3x3_energy.root" \
    2>&1 | tee "${output}/logs/hybrid_analysis.log"

  for table in dense_tot_channel_calibration.csv \
               dense_tot_calibration_nodes.csv \
               dense_tot_response_closure_nodes.csv; do
    cmp "${project_dir}/outputs/high_energy_tot_dense_regularized_eval/${table}" \
        "${output}/hybrid_analysis/${table}"
  done
  printf '%s\n' 'Dense ToT calibration tables match the frozen final copies byte-for-byte.'
fi

[[ -f "${output}/hybrid_analysis/high_energy_tot_analysis.root" ]] || {
  printf '%s\n' 'Missing hybrid analysis ROOT file; omit --plots-only first.' >&2
  exit 1
}

cd "${project_dir}"
"${root_prefix}/bin/root" -l -b -q \
  'macros/analyze_final_fixed_runs_316_412_997_998.C(".",1.5,520,0.0,6.0)' \
  2>&1 | tee "${output}/logs/final_comparison_plots.log"

for product in final_fixed_run_analysis_report.pdf resolution_comparison.csv \
               selection_summary.csv central_tot_multiplicity.csv summary.md; do
  [[ -s "${output}/final_plots/${product}" ]] || {
    printf 'Missing or empty final product: %s\n' "${product}" >&2
    exit 1
  }
done

printf 'Final report: %s\n' \
  "${output}/final_plots/final_fixed_run_analysis_report.pdf"
