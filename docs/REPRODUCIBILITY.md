# Reproducibility and validation

## Test tiers

### Tier 1: static repository checks

```bash
python3 scripts/check_release.py
```

This checks required files, CSV schemas, mapping uniqueness, shell syntax,
Python syntax, forbidden personal/report paths, editor artifacts, and frozen
reference checksums.  It does not need ROOT or beam data.

### Tier 2: numerical and ROOT source tests

```bash
make ROOT_CONFIG=/opt/root/bin/root-config test-all
```

This builds every command-line application, executes the header-level
C++ tests and ROOT-dependent Gaussian/alignment payload tests, runs the Python
pedestal/common-mode tests, starts every Python CLI with `--help`, and asks
ROOT/Cling to load every analysis macro.  These checks use synthetic
arrays/histograms and do not read collaboration ROOT files.

The repository was checked with:

| Component | Version |
| --- | --- |
| OS | Ubuntu 22.04 |
| g++ | 11.4.0 |
| GNU Make | 4.3 |
| ROOT | 6.22/01 |
| Python | 3.10.12 |

These are the validated compiler/interpreter versions, not strict upper
bounds.  Python package constraints are in `requirements.txt`; use a clean
virtual environment so the resolver selects a mutually compatible NumPy/SciPy
pair.  The ambient analysis workstation contains independently installed
packages and is not presented as a reproducible Python environment lockfile.

### Tier 3: Run 411 alignment regression

With locally available raw data, run the standalone aligner and compare it with the
established production-aligned file:

```bash
mkdir -p release_check

root -l -b -q \
  'tools/fpga_alignment/align_fpga_events.C("data/raw/Run411.root","release_check/Run411_aligned.root")'

root -l -b -q \
  'tools/fpga_alignment/compare_aligned_event_trees.C("release_check/Run411_aligned.root","/path/to/reference/Run411_aligned.root")'
```

Expected accounting:

- input rows: 84,078;
- aligned events: 83,960;
- timestamp-incomplete/ambiguous rows: 118;
- cadence: 20;
- fixed primitive payload: identical to the established aligned tree.

### Tier 4: frozen cluster-response reproduction

The exact December cluster-response builder is preserved and pinned by source
hash.  The established source has SHA-256
`c7d369da9310719af948a59157940435282824b300aa8b392c895a74adfdca6d`;
the repository copy differs only by its documentation header and has SHA-256
`e79cce91a8002274d45b027e5b3d8d0c91f16fa97917eb84bdea0973554520ed`.
Run:

```bash
DATA_PROJECT_DIR=/path/to/december-analysis \
REFERENCE_BASE=/path/to/cluster_response_v2 \
  ./run_cluster_response_v2_reproduction_check.sh
```

The script verifies hashes for:

- the 85 MB hybrid reconstruction intermediate;
- the Run 411 absolute-scale ROOT product;
- the dense-run manifest;
- the frozen cluster-response source;
- the frozen cluster-response CSV.

It then regenerates the calibration and final controls in isolation and
requires exact byte equality for deterministic CSV and PNG outputs.  ROOT/PDF
container bytes are intentionally not hashed because timestamps and
serialization metadata may differ even when their physics content agrees.

## Reference calibration tables

`reference/calibration/` contains the compact interfaces needed to audit the
nominal choices.  The source-level workflow writes equivalent files beneath
`outputs/`.  To compare a rerun:

```bash
(cd reference && sha256sum -c MANIFEST.sha256)
cmp reference/calibration/adc/channel_calibration.csv \
    outputs/adc_s5_s14_gaussian/channel_calibration.csv
```

Fit-output ROOT/PDF files are generated locally and are not versioned;
event-level products remain in the user's external data/output area.

## Reproducible analysis practices

- Record the exact run-manifest checksum with every production output.
- Never run a `--max-events` diagnostic into a nominal output directory.
- Keep alignment provenance trees with the aligned events.
- Split training and validation by aligned `trigger_id`, not source row number.
- Recalibrate after any integration-window, threshold, gain, or channel-mask
  change.
- Treat Gaussian core fits as resolution estimators, not full distribution
  models; preserve the control histogram and fit range.
- Write new calibration versions rather than overwriting frozen tables.
