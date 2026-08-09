#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${project_dir}/run_energy_reconstruction.sh" \
  --channel-policy recommended \
  --max-channel-resolution 0.15 \
  --exclude-empty-crystals \
  --output "${project_dir}/outputs/run411_energy_recommended_res15" \
  "$@"
