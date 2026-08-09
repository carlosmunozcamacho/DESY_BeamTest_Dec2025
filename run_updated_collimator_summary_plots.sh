#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="${ROOT_PREFIX:-$("${root_config}" --prefix)}"
root_libdir="$("${root_config}" --libdir)"
root_bin="${root_prefix}/bin/root"
old_directory="${project_dir}/outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/plots"
new_directory="${project_dir}/outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/plots_with_new_collimator_runs"

[[ -x "${root_bin}" ]] || {
  printf 'ROOT executable not found: %s\n' "${root_bin}" >&2
  exit 1
}

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

original_names=(
  cluster_corrected_energy_summary_small_without_adc1_all_v3.png
  cluster_corrected_resolution_summary_calibration_vs_small.png
  cluster_corrected_resolution_summary_hgcroc_vs_discrete.png
)
before_hashes=()
for name in "${original_names[@]}"; do
  path="${old_directory}/${name}"
  [[ -f "${path}" ]] || { printf 'Missing %s\n' "${path}" >&2; exit 1; }
  before_hashes+=("$(sha256sum "${path}" | awk '{print $1}')")
done

mkdir -p "${new_directory}"
cd "${project_dir}"
"${root_bin}" -l -b -q \
  'macros/make_updated_collimator_summary_plots.C(".",1.5,520,0.0,6.0)' \
  2>&1 | tee "${new_directory}/generation.log"

for index in "${!original_names[@]}"; do
  path="${old_directory}/${original_names[index]}"
  after="$(sha256sum "${path}" | awk '{print $1}')"
  if [[ "${after}" != "${before_hashes[index]}" ]]; then
    printf 'Original plot changed unexpectedly: %s\n' "${path}" >&2
    exit 1
  fi
done

stems=(
  cluster_corrected_energy_summary_small_without_adc1_all_v3
  cluster_corrected_resolution_summary_calibration_vs_small
  cluster_corrected_resolution_summary_all_runs_large_vs_small
  cluster_corrected_resolution_summary_hgcroc_vs_discrete
)
for stem in "${stems[@]}"; do
  for extension in png pdf root csv; do
    product="${new_directory}/${stem}.${extension}"
    [[ -s "${product}" ]] || {
      printf 'Missing or empty output: %s\n' "${product}" >&2
      exit 1
    }
  done
done

printf 'Original plots unchanged. Updated figures: %s\n' "${new_directory}"
