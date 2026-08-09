# Shell workflow wrappers

All top-level `run_*.sh` files are convenience entry points.  Run them from any
directory: each locates the repository root, obtains ROOT through
`ROOT_CONFIG`, prepends ROOT's actual `--libdir`, builds only what it needs, and
writes beneath a stage-specific `outputs/` directory.  Analysis options are
normally forwarded to the underlying executable; inspect that executable with
`--help` when the wrapper itself has no dedicated help text.

Before reading raw data:

```bash
export DATA_ROOT=/path/to/approved/december-root-files
export ROOT_CONFIG=/opt/root/bin/root-config   # omit when root-config is on PATH
```

Never use `--max-events` with a nominal output directory.  The principal
wrappers enforce a separate diagnostic output; for exploratory wrappers,
provide one explicitly.

## Nominal reconstruction and reproducibility

| Wrapper | What it does |
| --- | --- |
| `run_adc_calibration.sh` | Build the final `[5,14]`, samples-0--2 pedestal ADC gain matching; CLI arguments can reproduce earlier window scans. |
| `run_neighbor_window_optimization.sh` | Independently recalibrate every neighbour candidate and select `[6,9]`. |
| `run_fpga_realignment.sh` | Build/run the fixed-schema December FPGA fragment realigner. |
| `run_high_energy_alignment.sh` | Align every run in a chosen high-energy manifest while retaining existing files unless forced. |
| `run_high_energy_tot_analysis.sh` | Run one dense hybrid ADC/ToT calibration/reconstruction configuration. |
| `run_dense_high_energy_tot_analysis.sh` | Align and analyze the original dense high-energy manifest. |
| `run_final_fixed_runs_316_412_997_998.sh` | Apply the frozen calibration to the later validation runs; Run 997 uses its isolated anchor scan. |
| `run_updated_collimator_summary_plots.sh` | Redraw the frozen large/small-collimator comparisons into a new directory. |
| `run_cluster_response_v2_reproduction_check.sh` | Rebuild the final cluster correction in isolation and byte-compare deterministic products. |

## ADC, cluster, and timestamp selection studies

| Wrapper | What it does |
| --- | --- |
| `run_window_optimization.sh` | Original crystal-12 lower-limit/width ADC scan. |
| `run_cluster_window_optimization.sh` | Run-411 cluster-window scan including pedestal-noise controls. |
| `run_cluster_diagnostics.sh` | Compare masks/crystal sums/fixed clusters for Run 411 and Run 430. |
| `run_timestamp_audit.sh` | Diagnose FPGA offsets and reassociate fragments without rewriting the input tree. |
| `run_reassociated_cluster_optimization.sh` | Train/validate fixed and event-dependent crystal subsets on reassociated events. |
| `run_energy_reconstruction.sh` | Historical raw-run reconstruction with one common window. |
| `run_energy_reconstruction_cog.sh` | Add a one-sigma log-weighted position cut to the historical reconstruction. |
| `run_energy_reconstruction_recommended_res15.sh` | Historical recommended-fit/channel-resolution mask comparison. |
| `run_energy_reconstruction_recommended_res15_cog.sh` | Combine that strict channel mask with the position cut. |
| `run_high_energy_cluster_window_scan.sh` | Compare neighbour windows and selected outer-ring additions at high energy. |

## Waveform, phase, ToA, and linearity studies

| Wrapper | What it does |
| --- | --- |
| `run_waveform_estimator_optimization.sh` | Compare box integration with fixed-time waveform estimators. |
| `run_shared_time_estimator_optimization.sh` | Fit a shared event time and per-channel amplitudes. |
| `run_phase_corrected_cluster.sh` | Apply phase-dependent box corrections to Run 411. |
| `run_phase_scan_template_study.sh` | Build the robust fine-phase templates and Run-411 evaluation products. |
| `run_phase_scan_template_validation.sh` | Rebuild templates only and create smoothness/data controls. |
| `run_phase_scan_template_density_plots.sh` | Plot normalized all-event phase-scan density with template overlays. |
| `run_phase_scan_template_unnormalized_density_plots.sh` | Plot the same validation view in unnormalized template units. |
| `run_phase_scan_raw_adc_density_plots.sh` | Plot all phase-scan events in raw pedestal-subtracted ADC units. |
| `run_phase_scan_smoothed_unnormalized_density_plots.sh` | Plot all events in smoothed unnormalized units. |
| `run_run411_all_s6_s9_comparison.sh` | Recalibrate crystal 12 and compare dual boxes with common `[6,9]`. |
| `run_run411_all_s6_s9_toa_study.sh` | Add the held-out central-crystal ToA correction to common `[6,9]`. |
| `run_run411_all_s6_s9_template_study.sh` | Fit phase-scan template amplitude/time only over central samples `[6,9]`. |
| `run_high_energy_template_cluster.sh` | Replace 5 GeV neighbour ADC boxes with templates in the outer-cluster test. |
| `run_toa_energy_correlation_study.sh` | Train/validate channel-wise periodic energy-versus-ToA corrections. |
| `run_adc_linearity.sh` | Final effectively-unsaturated ADC-linearity study: <=5% saturation, measured 1 GeV anchor, recommended peak fits. |

## Electronics noise

| Wrapper | What it does |
| --- | --- |
| `run_pedestal_noise_analysis.sh` | Align and analyze any pedestal run (`--run 430` or `--run 579`). |
| `studies/run411_common_mode/run.sh` | Train/tune/lockbox a pulse-safe Run-430 common-mode model and evaluate Run 411. |
| `studies/run997_scanned_anchor_alignment/run_fpga_realignment.sh` | Exceptional Run-997 alignment; not a general replacement. |

The more detailed prerequisite ordering and exact nominal commands are in
[WORKFLOWS.md](WORKFLOWS.md).  Program-level inputs and outputs are in
[PROGRAMS.md](PROGRAMS.md).
