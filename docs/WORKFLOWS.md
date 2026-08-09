# Workflow and commands

All commands below are run from the repository root.  Set `DATA_ROOT` to the
directory containing approved raw `RunNNN.root` files and set `ROOT_CONFIG` if
ROOT is not on `PATH`.

```bash
export DATA_ROOT=/path/to/december-2025/root-files
export ROOT_CONFIG=/opt/root/bin/root-config   # optional
```

## Dependency graph

```mermaid
flowchart TD
  RAW[Raw RunNNN.root] --> ADC[ADC gain matching]
  RAW --> ALIGN[FPGA timestamp alignment]
  ADC --> CWIN[Central-window scan]
  CWIN --> ADC514[Recalibrate central window 5-14]
  ADC514 --> NWIN[Neighbour scan and matched 6-9 calibration]
  NWIN --> POLICY[Valid-channel policy and dual-window coefficients]
  ALIGN --> R411[Aligned Run 411]
  POLICY --> R411E[1 GeV 3x3 reconstruction]
  R411 --> R411E
  ALIGN --> DENSE[Aligned dense high-energy runs]
  POLICY --> TOT[Dense hybrid ADC/ToT calibration]
  R411E --> TOT
  DENSE --> TOT
  TOT --> CLUSTER[Strict cluster-response correction]
  CLUSTER --> FINAL[Final 1-5 GeV resolutions and validation plots]
```

## 1. Build and test

```bash
make test-all
python3 scripts/check_release.py
```

Every C++ executable accepts `--help`.

## 2. Reproduce the integration-window selection

The frozen settings were selected in stages; do not interpret the following
intermediate calibration as final.

```bash
# Broad initial calibration used by the central-window scan.
./run_adc_calibration.sh \
  --window-start 3 --window-end 16 \
  --output outputs/adc_s3_s16_gaussian

# Scan lower limit 3--7 and all possible widths up to 15 samples.
./run_cluster_window_optimization.sh

# Recalibrate the selected central window.
./run_adc_calibration.sh \
  --window-start 5 --window-end 14 \
  --output outputs/adc_s5_s14_gaussian

# Build the equal-window diagnostic needed by the neighbour scan.
./run_cluster_diagnostics.sh \
  --calibration outputs/adc_s5_s14_gaussian/channel_calibration.csv \
  --detailed-calibration outputs/adc_s5_s14_gaussian/calibration.csv \
  --window-start 5 --window-end 14 \
  --output outputs/run411_cluster_diagnostics_s5_s14

# Independently calibrate every tested neighbour window and select [6,9].
./run_neighbor_window_optimization.sh
```

The final interfaces produced by the last command are
`channel_policy.csv`, `neighbor_calibration_scan.csv`, and
`neighbor_window_scan.csv`.

## 3. Align and reconstruct Run 411

```bash
mkdir -p outputs/run411_aligned

./run_fpga_realignment.sh \
  --input "${DATA_ROOT}/Run411.root" \
  --output outputs/run411_aligned/Run411_aligned.root

root -l -b -q \
  'macros/reconstruct_aligned_energy.C("outputs/run411_aligned/Run411_aligned.root","outputs/run411_aligned/recommended_3x3_energy.root",1.0,"outputs/run411_neighbor_window_scan/channel_policy.csv","outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv")'
```

The macro writes the requested ROOT file and a same-stem PDF containing energy
and fit controls.

## 4. Align the dense high-energy scan

```bash
RUNS_FILE=config/high_energy_dense_regularized_evaluation.csv \
  ALIGNED_DIRECTORY=outputs/high_energy_aligned \
  ./run_high_energy_alignment.sh
```

Existing aligned files are retained unless `--force` is supplied.

## 5. Dense ADC/ToT calibration and reconstruction

```bash
./run_high_energy_tot_analysis.sh \
  --runs config/high_energy_dense_regularized_evaluation.csv \
  --input-template 'outputs/high_energy_aligned/Run%03d_aligned.root' \
  --output outputs/high_energy_tot_dense_regularized_eval \
  --policy outputs/run411_neighbor_window_scan/channel_policy.csv \
  --neighbor-calibration \
    outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv \
  --adc-scale-root outputs/run411_aligned/recommended_3x3_energy.root \
  --neighbor-window-start 6 --neighbor-window-end 9
```

This recovered December executable fixes the central window to `[5,14]` and
the pedestal to samples 0--2 internally.  A custom neighbour window is
accepted only together with a matching `--adc-calibration` table.

Use `--max-events` together with a separate output directory for a smoke test.
Do not use a limited run to overwrite a production calibration.

## 6. Frozen cluster-response correction

```bash
root -l -b -q \
  'macros/build_strict_cluster_response_calibration_v2.C(".",2.0,4,240,40)'

root -l -b -q \
  'macros/make_cluster_corrected_energy_summary_seven_plots_v2.C(".",1.5,true,520,0.0,6.0,"validation","all",false,2.0,false)'

root -l -b -q \
  'macros/plot_cluster_response_correction_clear.C(".",1.8,0.5)'
```

The first macro is the recovered frozen December source.  The latter commands
use the final 1.5-sigma Gaussian convention and validation-event selection.

## 7. Exact frozen-product check

When the two required ROOT intermediates and established reference plots are
available locally:

```bash
DATA_PROJECT_DIR=/path/to/december-analysis \
REFERENCE_BASE=/path/to/cluster_response_v2 \
ROOT_CONFIG=/opt/root/bin/root-config \
  ./run_cluster_response_v2_reproduction_check.sh
```

The check validates input/source checksums, rebuilds in an isolated directory,
and compares deterministic CSV/PNG products byte for byte.  PDF and ROOT byte
hashes are not compared because serialization metadata can change.

## 8. Supporting studies

The following wrappers write to separate output directories and do not change
the nominal calibration:

- `run_adc_linearity.sh`
- `run_pedestal_noise_analysis.sh`
- `run_toa_energy_correlation_study.sh`
- `run_phase_scan_template_validation.sh`
- `run_phase_scan_template_study.sh`
- `run_waveform_estimator_optimization.sh`
- `run_shared_time_estimator_optimization.sh`
- `run_reassociated_cluster_optimization.sh`
- `run_phase_corrected_cluster.sh`
- `run_high_energy_cluster_window_scan.sh`
- `run_high_energy_template_cluster.sh`

Inspect `--help` for the underlying executable and use `--max-events` plus an
explicit diagnostic output for fast tests.

### Phase-template prerequisite order

The robust template products used by the downstream Run 411 and 5 GeV studies
are built with:

```bash
./run_phase_scan_template_study.sh
./run_phase_scan_template_validation.sh
```

The first command writes `outputs/run411_phase_scan_templates_robust`; the
second supplies the all-event visual validation products.  Only after both
have completed should `run_run411_all_s6_s9_template_study.sh` or
`run_high_energy_template_cluster.sh` be run.

### Exceptional Run 997 alignment

Run 997 starts outside the initial same-row phase assumed by the normal
campaign realigner.  Use the isolated scanned-anchor implementation:

```bash
studies/run997_scanned_anchor_alignment/run_fpga_realignment.sh \
  --input "${DATA_ROOT}/Run997.root" \
  --output outputs/high_energy_aligned/Run997_aligned.root
```

The normal realigner remains the default for other runs.

### Independent pedestal Run 579 check

The following sequence reconstructs both pedestal runs, trains the Run-430
common-noise model, exports the identical 3x3 feature definition for Run 579,
and performs the independent comparison:

```bash
./run_pedestal_noise_analysis.sh --run 430
./run_pedestal_noise_analysis.sh --run 579
./studies/run411_common_mode/run.sh

make build/extract_run411_common_mode
./build/extract_run411_common_mode \
  --input outputs/pedestal_noise_run579/Run579_aligned.root \
  --output outputs/pedestal_noise_run579/cache_standard_3x3

python3 studies/pedestal_run579_validation/compare_pedestal_runs.py
```

Both pedestal files are aligned before crystal/cluster correlations are
formed.  The comparator writes a new subdirectory and never alters either
per-run noise analysis.
