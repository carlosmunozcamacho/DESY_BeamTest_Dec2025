#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_config="${ROOT_CONFIG:-root-config}"
root_prefix="$("${root_config}" --prefix)"
root_libdir="$("${root_config}" --libdir)"
run=430
raw_input=""
output=""
positionals=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run)
      [[ $# -ge 2 ]] || { echo "error: --run needs a value" >&2; exit 2; }
      run="$2"
      shift 2
      ;;
    --input)
      [[ $# -ge 2 ]] || { echo "error: --input needs a value" >&2; exit 2; }
      raw_input="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || { echo "error: --output needs a value" >&2; exit 2; }
      output="$2"
      shift 2
      ;;
    --help|-h)
      cat <<'EOF'
Usage: ./run_pedestal_noise_analysis.sh [options] [INPUT_ROOT [OUTPUT_DIR]]

  --run N       run label used in filenames/plots (default: 430)
  --input FILE  raw misaligned ROOT input
  --output DIR  isolated output directory

The two historical positional arguments remain supported.  Use --run 579 for
the independent December pedestal validation run.
EOF
      exit 0
      ;;
    --*)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
    *)
      positionals+=("$1")
      shift
      ;;
  esac
done

if [[ ${#positionals[@]} -gt 2 ]]; then
  echo "error: at most INPUT_ROOT and OUTPUT_DIR positional arguments are allowed" >&2
  exit 2
fi
raw_input="${raw_input:-${positionals[0]:-${DATA_ROOT:-${project_dir}/data/raw}/Run${run}.root}}"
output="${output:-${positionals[1]:-${project_dir}/outputs/pedestal_noise_run${run}}}"
aligned="${output}/Run${run}_aligned.root"
cache="${output}/cache"

export ROOTSYS="${root_prefix}"
export PATH="${root_prefix}/bin:${PATH}"
export LD_LIBRARY_PATH="${root_libdir}:${LD_LIBRARY_PATH:-}"

mkdir -p "${output}"

if [[ ! -f "${aligned}" ]]; then
  "${project_dir}/run_fpga_realignment.sh" \
    --input "${raw_input}" \
    --output "${aligned}"
fi

make -C "${project_dir}" build/extract_pedestal_noise \
  ROOT_CONFIG="${root_config}"

"${project_dir}/build/extract_pedestal_noise" \
  --input "${aligned}" \
  --mapping "${project_dir}/eeemcal_desy_dec2025_mapping.csv" \
  --output "${cache}"

MPLCONFIGDIR="${output}/.matplotlib" \
  python3 "${project_dir}/scripts/analyze_pedestal_noise.py" \
    --cache "${cache}" \
    --output "${output}" \
    --run "${run}"
