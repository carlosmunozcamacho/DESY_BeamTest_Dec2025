# Run 411 common-mode correction study

This isolated study trains electronics-noise corrections on the aligned
pedestal Run 430, freezes them, and applies them to the unchanged 41,263-event
Run 411 reconstruction. It does not modify any established calibration or
baseline output.

Run from the repository root:

```bash
./studies/run411_common_mode/run.sh
```

The default output is `outputs/run411_common_mode_correction`.

The recommended correction is a 27-feature linear Wiener/ridge predictor of
the exact calibrated dual-window 3x3 pedestal fluctuation. Its inputs are only
samples 0--2, averaged separately in each of the nine crystal hardware blocks.
Thus a physical signal beginning at sample 3 cannot enter the correction.
Ridge strength and method validation use Run 430 only.

Same-time unused-input and outer-channel estimators are retained as
diagnostics. They are not recommended because unused inputs near the central
crystal show signal-correlated pickup and outer mapped channels can contain
shower leakage.

Headline result:

- baseline: `4.03 +/- 0.02%`;
- pulse-safe correction: `3.95 +/- 0.02%`;
- paired change: `-0.072 +/- 0.012` percentage points.

See `summary.txt`, `run411_common_mode_report.pdf`,
`plots/run411_energy_baseline_vs_common_mode.pdf`, and the CSV tables for the
complete validation.
