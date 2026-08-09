# Program reference

## Compiled applications

Build one application with `make build/<name>` and inspect its complete CLI
with `build/<name> --help`.

| Executable | Status | Purpose |
| --- | --- | --- |
| `calibrate_adc` | Baseline | Fit centered-beam channel peaks and produce relative ADC coefficients and waveform controls. |
| `diagnose_cluster` | Validation | Compare channel policies, pedestal noise, crystal sums, and fixed clusters for one signal run. |
| `optimize_adc_window` | Historical study | Scan single-crystal integration windows; retained to reproduce the early crystal-12 study. |
| `optimize_cluster_window` | Parameter selection | Scan common cluster windows using Run 411 and pedestal Run 430. |
| `optimize_neighbor_window` | Baseline input builder | Recalibrate each candidate neighbour window and select the frozen `[6,9]` estimator. |
| `audit_timestamps` | Diagnostic | Quantify FPGA displacement and build trigger reassociation maps without rewriting the event tree. |
| `realign_fpga_root` | Baseline | Rebuild the fixed December event schema from timestamp-associated FPGA fragments. |
| `reconstruct_energy` | Historical/diagnostic | Reconstruct raw-run clusters with one common ADC window; not the final aligned dual-window macro. |
| `analyze_high_energy_tot` | Baseline | Dense channel-wise ToT calibration and hybrid ADC/ToT 3x3 reconstruction. |
| `analyze_adc_linearity` | Study | Fit channel response versus beam energy after excluding any run with significant ToT/saturation. |
| `analyze_toa_energy_correlation` | Study | Train and validate periodic channel-wise energy-versus-ToA corrections. |
| `extract_pedestal_noise` | Study/input builder | Export aligned per-sample pedestal arrays and channel metadata for Python noise analysis. |
| `optimize_reassociated_cluster` | Study | Compare fixed and event-dependent clusters on timestamp-reassociated events. |
| `optimize_waveform_estimator` | Study | Compare box integration and fixed-time waveform estimators. |
| `optimize_shared_time_estimator` | Study | Fit a shared event time and channel amplitudes. |
| `evaluate_phase_corrected_cluster` | Study | Apply phase-dependent box corrections to aligned Run 411. |
| `evaluate_phase_scan_templates` | Study | Build smooth fine-phase waveform templates and evaluate template reconstruction. |
| `evaluate_run411_short_window_templates` | Study | Fit template amplitude/time using only samples `[6,9]` in central crystal 12. |
| `evaluate_high_energy_template_cluster` | Study | Replace neighbour ADC boxes with phase-scan template estimates in the 5 GeV cluster test. |
| `plot_phase_scan_template_density_unnormalized` | Control plot | Draw unnormalized all-event phase-scan density with the frozen template overlay. |
| `plot_phase_scan_smoothed_unnormalized_density` | Control plot | Draw the smoothed unnormalized phase-scan density controls. |

The C++ files use a deliberate include-based composition pattern: some
executables include another application source after defining `*_NO_MAIN`.
This avoids duplicating campaign-specific parsers and fit code, but it means the
transitive source dependencies listed in `Makefile` are required.

## ROOT macros

| Macro | Status | Purpose |
| --- | --- | --- |
| `reconstruct_aligned_energy.C` | Baseline | Apply the valid-channel dual-box 3x3 reconstruction to an aligned ROOT file. |
| `build_strict_cluster_response_calibration_v2.C` | Frozen baseline | Build the strict training-only cluster response correction. |
| `make_cluster_corrected_energy_summary_two_pads_v4.C` | Helper/baseline | Implements the calibrated event loading and Gaussian core-fit utilities used by the final summaries. |
| `make_cluster_corrected_energy_summary_seven_plots_v2.C` | Baseline controls | Produce the final large/small/intermediate energy and resolution comparisons. |
| `plot_cluster_response_correction_clear.C` | Baseline control | Plot the cluster response correction with reduced visual clutter. |
| `analyze_final_fixed_runs_316_412_997_998.C` | Validation | Compare later 1.0, 1.4, 2.4, and 5 GeV runs with frozen calibration. |
| `make_updated_collimator_summary_plots.C` | Validation | Update the large-versus-small collimator comparisons without modifying original plots. |
| `compare_run411_window_reconstructions.C` | Study | Compare baseline dual boxes with common `[6,9]` reconstruction. |
| `export_regularized_tot_curves.C` | Control/export | Export final smooth channel ToT curves. |
| `audit_adc_linearity_target.C` | Diagnostic | Targeted interactive check of one ADC-linearity channel/run. |

Macros are invoked from the repository root, for example:

```bash
root -l -b -q 'macros/export_regularized_tot_curves.C()'
```

## Python utilities

| Script | Purpose |
| --- | --- |
| `analyze_pedestal_noise.py` | Per-channel RMS, physical/hardware correlation matrices, half-ASIC coherent-noise decomposition, and direct/alternating sums. |
| `bootstrap_toa_energy_correction.py` | Paired bootstrap validation of a frozen ToA correction. |
| `compare_run411_s6_s9_toa.py` | Numerical/graphical comparison of dual-box, common-window, and ToA-corrected Run 411. |
| `build_run411_all_s6_s9_policy.py` | Build a policy using the separately calibrated crystal-12 `[6,9]` coefficients. |
| `plot_phase_template_validation.py` | Template smoothness and phase-scan validation controls. |
| `evaluate_phase_template_bootstrap.py` | Paired macroblock bootstrap for the phase-template comparison. |
| `compare_run411_short_window_templates.py` | Four-way Run 411 window/ToA/template comparison. |
| `bootstrap_high_energy_template_cluster.py` | Paired bootstrap for the high-energy neighbour-template study. |
| `evaluate_high_energy_cog.py` | Fixed log-weighted 3x3 center-of-gravity cut study. |
| `optimize_high_energy_event_corrections.py` | Held-out neighbour/position response-correction study. |
| `optimize_joint_tot_covariance.py` | Joint ToT calibration and regularized covariance-weighting study. |
| `plot_high_energy_outer_crystal_scan.py` | Summarize outer-ring additions at 4 and 5 GeV. |
| `plot_dense_tot_calibration_curves.py` | Plot final dense per-channel ToT calibration curves. |
| `check_release.py` | Static public-release sanity checks. |

## Isolated study programs

| Path | Purpose |
| --- | --- |
| `studies/run411_common_mode/extract_common_mode_features.cpp` | Export Run 411 and pedestal block/time common-mode predictors. |
| `studies/run411_common_mode/fit_common_mode_variants.cpp` | Apply frozen model variants and write paired energy fits. |
| `studies/run411_common_mode/analyze_common_mode.py` | Train/tune/lockbox the common-noise model without signal leakage. |
| `studies/pedestal_run579_validation/compare_pedestal_runs.py` | Compare independent aligned pedestal Runs 430 and 579. |
| `studies/run997_scanned_anchor_alignment/` | Exceptional later-anchor realigner for Run 997. |
| `studies/dynamic_range/plot_dynamic_range.py` | ToT endpoint, ADC quantization, and 18--20 GeV resolution projections. |

## Standalone FPGA alignment tool

`tools/fpga_alignment/align_fpga_events.C` is independent of the analysis
headers and discovers the number of FPGAs and fixed branch policies from the
ROOT schema.  It preserves additional compatible branches and writes detailed
provenance.  See its dedicated README for parameters and genericity limits.

## Workflow wrappers

The top-level `run_*.sh` files:

- locate the repository root;
- find ROOT through `ROOT_CONFIG`/`ROOT_PREFIX`;
- choose safe, stage-specific output directories;
- build only the required executable;
- pass the frozen December defaults while allowing explicit CLI overrides.

They are conveniences, not hidden analysis logic.  The underlying executable
and complete arguments are printed by `bash -x ./run_...` if an invocation must
be audited.
