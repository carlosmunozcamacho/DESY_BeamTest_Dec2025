#!/usr/bin/env bash
set -euo pipefail

# Rebuild the frozen cluster-response-v2 calibration and final control plots in
# an isolated project root, then compare deterministic outputs with a reference
# production directory.  Reference files are never modified.

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_CONFIG="${ROOT_CONFIG:-root-config}"
ROOT_PREFIX="${ROOT_PREFIX:-$("${ROOT_CONFIG}" --prefix)}"
ROOT_BIN="${ROOT_PREFIX}/bin/root"
CHECK_DIR="${CHECK_DIR:-${PROJECT_DIR}/outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2_reproduction_check}"
STAGE_PROJECT="${CHECK_DIR}/project_root"

# DATA_PROJECT_DIR points to a checkout/data area containing the two required
# ROOT inputs.  REFERENCE_BASE contains the frozen CSV/PNG outputs against
# which the deterministic products are compared.  They default to this
# checkout, but can point to a protected collaboration analysis area.
DATA_PROJECT_DIR="${DATA_PROJECT_DIR:-${PROJECT_DIR}}"
REFERENCE_BASE="${REFERENCE_BASE:-${DATA_PROJECT_DIR}/outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2}"
HYBRID_ROOT="${HYBRID_ROOT:-${DATA_PROJECT_DIR}/outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root}"
ADC_SCALE_ROOT="${ADC_SCALE_ROOT:-${DATA_PROJECT_DIR}/outputs/run411_aligned/recommended_3x3_energy.root}"
STAGE_BASE="${STAGE_PROJECT}/outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2"

if [[ ! -x "${ROOT_BIN}" ]]; then
  echo "ERROR: ROOT executable not found: ${ROOT_BIN}" >&2
  exit 1
fi

check_sha256() {
  local expected="$1"
  local path="$2"
  local actual
  actual="$(sha256sum "${path}" | awk '{print $1}')"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: frozen-input checksum mismatch: ${path}" >&2
    echo "  expected ${expected}" >&2
    echo "  actual   ${actual}" >&2
    exit 1
  fi
}

ensure_link() {
  local source="$1"
  local destination="$2"
  mkdir -p "$(dirname -- "${destination}")"
  if [[ -L "${destination}" ]]; then
    if [[ "$(readlink -f -- "${destination}")" != "$(readlink -f -- "${source}")" ]]; then
      echo "ERROR: existing staging link has a different target: ${destination}" >&2
      exit 1
    fi
    return
  fi
  if [[ -e "${destination}" ]]; then
    echo "ERROR: refusing to replace non-symlink staging input: ${destination}" >&2
    exit 1
  fi
  ln -s "${source}" "${destination}"
}

check_sha256 \
  "64bd8ccf96e7e7804923cf8b676d70ce1fdae076e6874d02b7b75a82263c608d" \
  "${HYBRID_ROOT}"
check_sha256 \
  "d89c12c0e70d76aa310b98eb88262ff64750038d9c2ea0d1a04ae127095e0fdd" \
  "${ADC_SCALE_ROOT}"
check_sha256 \
  "69f7a7dbfab2317349bf2c95c10d05531c6fd39b80ba5a98df0483da50acbe53" \
  "${PROJECT_DIR}/config/high_energy_dense_regularized_evaluation.csv"
check_sha256 \
  "e79cce91a8002274d45b027e5b3d8d0c91f16fa97917eb84bdea0973554520ed" \
  "${PROJECT_DIR}/macros/build_strict_cluster_response_calibration_v2.C"
check_sha256 \
  "8eded20538396a8894518f144eaf00baf7a7723291905a751af9f91273846426" \
  "${REFERENCE_BASE}/cluster_response_calibration.csv"

ensure_link \
  "${HYBRID_ROOT}" \
  "${STAGE_PROJECT}/outputs/high_energy_tot_dense_regularized_eval/high_energy_tot_analysis.root"
ensure_link \
  "${ADC_SCALE_ROOT}" \
  "${STAGE_PROJECT}/outputs/run411_aligned/recommended_3x3_energy.root"
ensure_link \
  "${PROJECT_DIR}/config/high_energy_dense_regularized_evaluation.csv" \
  "${STAGE_PROJECT}/config/high_energy_dense_regularized_evaluation.csv"

mkdir -p "${CHECK_DIR}/logs"
cd "${PROJECT_DIR}"

"${ROOT_BIN}" -l -b -q \
  "macros/build_strict_cluster_response_calibration_v2.C(\"${STAGE_PROJECT}\",2.0,4,240,40)" \
  2>&1 | tee "${CHECK_DIR}/logs/build_calibration.log"

# The final July-20 plots used 520 bins over 0--6 GeV.  Using 0.7--5.8 GeV
# changes the binning, Gaussian seeds, and quoted resolutions.
"${ROOT_BIN}" -l -b -q \
  "macros/make_cluster_corrected_energy_summary_seven_plots_v2.C(\"${STAGE_PROJECT}\",1.5,true,520,0.0,6.0,\"validation\",\"all\",false,2.0,false)" \
  2>&1 | tee "${CHECK_DIR}/logs/final_seven_plots.log"

"${ROOT_BIN}" -l -b -q \
  "macros/plot_cluster_response_correction_clear.C(\"${STAGE_PROJECT}\",1.8,0.5)" \
  2>&1 | tee "${CHECK_DIR}/logs/clear_correction_plot.log"

exact_files=(
  "cluster_response_calibration.csv"
  "cluster_response_run_status.csv"
  "cluster_response_calibration.png"
  "plots/cluster_corrected_energy_summary_large_plus_adc1_validation_v3_unnormalized.csv"
  "plots/cluster_corrected_energy_summary_large_plus_adc1_validation_v3_unnormalized.png"
  "plots/cluster_corrected_energy_summary_small_without_adc1_all_v3_unnormalized.csv"
  "plots/cluster_corrected_energy_summary_small_without_adc1_all_v3_unnormalized.png"
  "plots/cluster_corrected_energy_summary_intermediate_2p2_to_4p8_validation_v2.csv"
  "plots/cluster_corrected_energy_summary_intermediate_2p2_to_4p8_validation_v2.png"
  "plots/cluster_corrected_energy_summary_calibration_runs_combined_validation.csv"
  "plots/cluster_corrected_energy_summary_calibration_runs_combined_validation.png"
  "plots/cluster_corrected_resolution_summary_three_sets.png"
  "plots/cluster_corrected_resolution_summary_calibration_vs_small.png"
  "plots/cluster_corrected_resolution_summary_hgcroc_vs_discrete.png"
  "clear_response_figure/cluster_response_correction_clear.png"
)

failures=0
for relative_path in "${exact_files[@]}"; do
  if cmp -s \
      "${REFERENCE_BASE}/${relative_path}" \
      "${STAGE_BASE}/${relative_path}"; then
    printf 'PASS  %s\n' "${relative_path}"
  else
    printf 'FAIL  %s\n' "${relative_path}" >&2
    failures=$((failures + 1))
  fi
done

if (( failures != 0 )); then
  echo "ERROR: ${failures} deterministic output comparison(s) failed." >&2
  exit 1
fi

echo
echo "Cluster-response-v2 reproduction passed (${#exact_files[@]} exact comparisons)."
echo "Staged outputs: ${STAGE_BASE}"
echo "Logs: ${CHECK_DIR}/logs"
echo "PDF and ROOT byte hashes are intentionally not compared because regenerated"
echo "containers carry serialization metadata; their deterministic PNG/CSV content is checked."
