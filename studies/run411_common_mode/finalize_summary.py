#!/usr/bin/env python3
"""Combine pedestal validation and ROOT fit results into one study summary."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def row_map(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row[key]: row for row in csv.DictReader(stream)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def run() -> None:
    options = parse_args()
    fits = row_map(options.output / "run411_fit_results.csv", "variant")
    robust = row_map(options.output / "run411_robust_metrics.csv", "variant")
    validation = row_map(
        options.output / "run430_model_validation.csv", "variant"
    )
    with (options.output / "paired_gaussian_bootstrap_summary.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        bootstrap = next(csv.DictReader(stream))

    baseline = fits["baseline"]
    primary = fits["strict_block_time"]
    experimental = fits["experimental_strict_plus_unused"]
    outer = fits["experimental_outer_same_time"]
    shuffled = fits["shuffled_primary_control"]
    shifted = fits["one_event_shift_primary_control"]
    base_robust = robust["baseline"]
    primary_robust = robust["strict_block_time"]
    pedestal = validation["strict_block_time"]

    baseline_resolution = float(baseline["independent_resolution_percent"])
    primary_resolution = float(primary["independent_resolution_percent"])
    delta = primary_resolution - baseline_resolution
    relative = 100.0 * (1.0 - primary_resolution / baseline_resolution)
    peak_shift = 100.0 * (
        float(primary["fixed_fit_mean_on_baseline_scale"])
        / float(baseline["fixed_fit_mean_on_baseline_scale"])
        - 1.0
    )

    prior = (options.output / "analysis_summary.txt").read_text(encoding="utf-8")
    text = (
        "Run 411 common-mode correction: final result\n"
        "============================================\n\n"
        "The correction was trained only on aligned pedestal Run 430 and was\n"
        "then frozen before application to Run 411. The event selection,\n"
        "valid-channel calibration, crystal-12 [5,14] window, neighbor [6,9]\n"
        "window, fixed full 3x3 cluster, and 41,263 selected events are unchanged.\n\n"
        "Recommended pulse-safe estimator\n"
        "--------------------------------\n"
        "The 27 predictors are the sample-0,1,2 means of each of the nine\n"
        "16-channel crystal hardware blocks, represented as premean, slope and\n"
        "curvature. A Run-430 ridge/Wiener regression predicts the calibrated\n"
        "3x3 electronics-noise fluctuation, which is subtracted once per event.\n"
        "Because no sample >=3 enters the predictor, a physical pulse cannot\n"
        "enter the correction by construction.\n\n"
        f"Run 430 lockbox cluster RMS: "
        f"{float(pedestal['lockbox_rms_before']):.3f} -> "
        f"{float(pedestal['lockbox_rms_after']):.3f} calibrated-signal units\n"
        f"Run 430 lockbox RMS reduction: "
        f"{float(pedestal['lockbox_rms_reduction_percent']):.3f}%\n"
        f"Run 430 lockbox variance reduction: "
        f"{100.0 * (1.0 - (float(pedestal['lockbox_rms_after']) / float(pedestal['lockbox_rms_before'])) ** 2):.3f}%\n\n"
        "Run 411 exact historical right-peak Gaussian fit\n"
        "------------------------------------------------\n"
        f"Baseline: {baseline_resolution:.6f} +/- "
        f"{float(baseline['independent_resolution_error_percent']):.6f}%\n"
        f"Corrected: {primary_resolution:.6f} +/- "
        f"{float(primary['independent_resolution_error_percent']):.6f}%\n"
        f"Difference (corrected - baseline): {delta:.6f} percentage points\n"
        f"Relative resolution improvement: {relative:.3f}%\n"
        f"Paired Gaussian-fit bootstrap: {delta:.6f} +/- "
        f"{float(bootstrap['bootstrap_standard_error']):.6f} percentage points\n"
        f"Bootstrap 16-84% interval: "
        f"[{float(bootstrap['bootstrap_q16']):.6f}, "
        f"{float(bootstrap['bootstrap_q84']):.6f}] percentage points\n"
        f"Corrected peak shift on unchanged baseline GeV scale: "
        f"{peak_shift:.5f}%\n"
        f"Baseline chi2/ndf: {float(baseline['independent_chi2']):.1f}/"
        f"{baseline['independent_ndf']}\n"
        f"Corrected chi2/ndf: {float(primary['independent_chi2']):.1f}/"
        f"{primary['independent_ndf']}\n\n"
        "Fit and tail cross-checks\n"
        "-------------------------\n"
        f"Frozen-baseline-range resolution: "
        f"{float(baseline['fixed_resolution_percent']):.6f}% -> "
        f"{float(primary['fixed_resolution_percent']):.6f}%\n"
        f"r68/median: {float(base_robust['r68_over_median_percent']):.6f}% -> "
        f"{float(primary_robust['r68_over_median_percent']):.6f}%\n"
        f"RMS90/median: "
        f"{float(base_robust['rms90_over_median_percent']):.6f}% -> "
        f"{float(primary_robust['rms90_over_median_percent']):.6f}%\n"
        "Both core Gaussian fits remain provisional descriptions because their\n"
        "chi2/ndf values are poor; the robust widths show that the long low-energy\n"
        "tail is nearly unchanged, as expected for an electronics correction.\n\n"
        "Diagnostics not adopted\n"
        "-----------------------\n"
        f"The strict-plus-unused-input diagnostic reaches "
        f"{float(experimental['independent_resolution_percent']):.6f}%, but its\n"
        f"peak on the baseline scale is "
        f"{float(experimental['fixed_fit_mean_on_baseline_scale']):.6f} GeV.\n"
        "Unused inputs in the central half-ASIC have signal-correlated pickup,\n"
        "and same-time outer mapped channels may contain shower leakage. Those\n"
        "methods can therefore subtract physical response and are not recommended.\n"
        f"The outer mapped same-time diagnostic worsens the result to "
        f"{float(outer['independent_resolution_percent']):.6f}%.\n"
        f"The shuffled and one-event-shift controls give "
        f"{float(shuffled['independent_resolution_percent']):.6f}% and "
        f"{float(shifted['independent_resolution_percent']):.6f}%, respectively.\n"
        "Their degradation confirms that the gain requires event-matched\n"
        "presamples rather than an arbitrary added fluctuation.\n\n"
        "Detailed machine-readable results\n"
        "---------------------------------\n"
        "run430_model_validation.csv\n"
        "run411_fit_results.csv\n"
        "run411_robust_metrics.csv\n"
        "paired_gaussian_bootstrap_summary.csv\n"
        "feature_support.csv\n"
        "model_coefficients.csv\n"
        "primary_effective_presample_weights.csv\n"
        "primary_model_metadata.csv\n\n"
        "Pre-fit extraction and transfer diagnostics\n"
        "-------------------------------------------\n"
        + prior
    )
    (options.output / "summary.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run()
