# EEE-mCal DESY December 2025 analysis

This repository contains the reconstruction and validation code used for the
December 2025 DESY beam test of the 25-crystal EEE-mCal prototype.  Each
PbWO4 crystal is read by 16 SiPM channels.  The software covers FPGA fragment
alignment, ADC gain matching, integration-window optimization, hybrid ADC/ToT
energy reconstruction, and the principal detector/electronics studies carried
out during the campaign.

Raw and aligned event files are not distributed with the software.  The
analysis reads them from a user-configurable data directory and writes all
generated products beneath `outputs/`, which is ignored by Git.  See
[docs/SCOPE.md](docs/SCOPE.md) for the repository scope and
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the validated workflows.

## Nominal December reconstruction

The final reconstruction used by the analysis is:

- pedestal: mean of ADC samples 0--2;
- central crystal: crystal 12, ADC integration window `[5,14]`;
- neighbouring crystals: `{6,7,8,11,13,16,17,18}`, window `[6,9]`;
- cluster: fixed full 3x3;
- channel selection: channels with a valid relative calibration, with the
  per-crystal missing-channel correction applied;
- high energy: a single non-zero ToT word supersedes ADC for that channel;
  multiple ToT words reject the channel/event, and saturated ADC without ToT is
  invalid;
- final high-energy event selection: all 16 central channels in ToT and no
  channel at the censored ToT code 4088;
- final ToT response: dense, smooth channel calibration followed by the frozen
  cluster-response correction.

The exact selection logic is documented in
[docs/METHODS.md](docs/METHODS.md), and the executable dependency graph is in
[docs/WORKFLOWS.md](docs/WORKFLOWS.md).  Every shell entry point is indexed in
[docs/WRAPPERS.md](docs/WRAPPERS.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | ROOT-based C++14-or-later command-line applications. |
| `include/` | Testable numerical and reconstruction components. |
| `macros/` | Final ROOT macros for aligned Run 411 and high-energy summaries. |
| `scripts/` | Python diagnostics, bootstrap checks, and plotting utilities. |
| `studies/` | Isolated common-noise, pedestal cross-check, and Run-997 alignment studies. |
| `tools/fpga_alignment/` | Standalone schema-discovering FPGA alignment macro. |
| `config/` | December run manifests. |
| `reference/calibration/` | Small frozen calibration interfaces used to audit/reuse the final choices. |
| `tests/` | Unit and regression tests that do not require beam-test event files. |
| `run_*.sh` | Reproducible workflow wrappers. |
| `docs/` | Data schema, algorithms, program/wrapper reference, reproducibility, and validation notes. |

## Requirements

The code was validated with:

- Linux (Ubuntu 22.04 in the original environment);
- GNU Make 4.3 and g++ 11.4;
- ROOT 6.22/01 or newer (the Makefile selects a compatible C++ standard);
- Python 3.10;
- NumPy, SciPy, pandas, and Matplotlib (see `requirements.txt`);
- optional `pdfcrop` for trimming ROOT-generated control reports.

ROOT does not need to be installed at a particular path.  If `root-config` is
not on `PATH`, pass it explicitly:

```bash
make ROOT_CONFIG=/opt/root/bin/root-config
```

## Data location

Raw data are not part of this repository.  By default the wrappers look for:

```text
data/raw/RunNNN.root
```

Set `DATA_ROOT` to use another directory:

```bash
export DATA_ROOT=/path/to/approved/december-2025-root-files
```

The expected ROOT schema and the handling of `adc`, `toa`, `tot`, and
`timestamps` are described in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

## Build and source-level tests

```bash
make ROOT_CONFIG=/opt/root/bin/root-config test-all
```

`test-all` builds the analysis applications, runs the C++ unit tests, and runs
the pedestal/common-mode Python tests.  The command does not read beam data.
Static repository checks can be run separately:

```bash
python3 scripts/check_release.py
```

Event-level checks requiring local event files are documented in
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
The completed validation results are recorded in
[docs/VALIDATION_STATUS.md](docs/VALIDATION_STATUS.md).

## Quick start

### 1. Align a run

The production-compatible compiled realigner is:

```bash
./run_fpga_realignment.sh \
  --input "${DATA_ROOT}/Run411.root" \
  --output outputs/run411_aligned/Run411_aligned.root
```

For a self-contained, schema-discovering alternative that preserves additional
branches, see [tools/fpga_alignment/README.md](tools/fpga_alignment/README.md).

### 2. Rebuild the final ADC gain matching

```bash
./run_adc_calibration.sh \
  --window-start 5 --window-end 14 \
  --output outputs/adc_s5_s14_gaussian
```

This reads the 25 centered-beam runs in `config/calibration_runs.csv`.  The
right-hand signal peak is fitted channel by channel, and all valid channels are
matched to a common peak position.  Full window-optimization commands are in
[docs/WORKFLOWS.md](docs/WORKFLOWS.md).

### 3. Reconstruct the 1 GeV reference run

After alignment and neighbour-window calibration:

```bash
root -l -b -q \
  'macros/reconstruct_aligned_energy.C("outputs/run411_aligned/Run411_aligned.root","outputs/run411_aligned/recommended_3x3_energy.root")'
```

The macro uses the frozen valid-channel policy and dual-box integration windows
unless explicit paths/options are supplied.

### 4. Rebuild the dense high-energy ADC/ToT analysis

Align the configured runs, then run:

```bash
RUNS_FILE=config/high_energy_dense_regularized_evaluation.csv \
  ./run_high_energy_alignment.sh

./run_high_energy_tot_analysis.sh \
  --runs config/high_energy_dense_regularized_evaluation.csv \
  --input-template 'outputs/high_energy_aligned/Run%03d_aligned.root' \
  --output outputs/high_energy_tot_dense_regularized_eval \
  --policy outputs/run411_neighbor_window_scan/channel_policy.csv \
  --neighbor-calibration \
    outputs/run411_neighbor_window_scan/neighbor_calibration_scan.csv \
  --adc-scale-root outputs/run411_aligned/recommended_3x3_energy.root
```

Build the frozen cluster-level response and final control figures with the
commands in [docs/WORKFLOWS.md](docs/WORKFLOWS.md).

## Reference calibrations

`reference/calibration/` contains compact, derived calibration tables—not raw
events.  They document the frozen December choices and allow byte-level
comparison after a rerun.  Their provenance and checksums are described in
[reference/README.md](reference/README.md).

## Support and contributions

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing changes.  In
particular, analysis changes must write to a new output directory, preserve the
frozen reference tables, and include a test or a documented event-level
comparison.

## License

This software is distributed under the [MIT License](LICENSE).
