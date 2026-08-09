#!/usr/bin/env python3
"""Compare the four Run 411 window, ToA, and template reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def gaussian_shape(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    """Return a unit-height Gaussian shape."""
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


def profile_display_height(
    centers: np.ndarray,
    density: np.ndarray,
    counts: np.ndarray,
    mean: float,
    sigma: float,
    fit_low: float,
    fit_high: float,
) -> float:
    """Profile only the Gaussian height on the displayed histogram.

    The established ROOT fits supply the mean, sigma, and fit interval.  Their
    fitted count height cannot be overlaid directly after changing histogram
    binning and vertical normalization, so profile one display-only height
    while keeping every resolution-defining parameter frozen.
    """
    selected = (
        (centers >= fit_low)
        & (centers <= fit_high)
        & np.isfinite(density)
        & (counts > 0)
    )
    shape = gaussian_shape(centers[selected], mean, sigma)
    if not np.any(selected) or not np.any(shape > 0.0):
        raise RuntimeError("cannot profile Gaussian display height")
    # Use inverse-Poisson-variance weighting in density space.  The common
    # factors cancel, leaving counts as the inverse relative variance.
    weights = counts[selected].astype(float)
    return float(
        np.sum(weights * shape * density[selected])
        / np.sum(weights * shape * shape)
    )


def fractional_rms(values: np.ndarray) -> float:
    """Return the sample RMS divided by the sample mean."""
    return float(np.std(values, ddof=1) / np.mean(values))


def paired_bootstrap(
    reference: np.ndarray,
    candidate: np.ndarray,
    bootstraps: int,
    seed: int,
) -> Dict[str, float]:
    """Bootstrap candidate-minus-reference RMS/mean on paired events."""
    if reference.shape != candidate.shape or reference.ndim != 1:
        raise ValueError("paired bootstrap inputs must be equal-length vectors")
    rng = np.random.default_rng(seed)
    deltas = np.empty(bootstraps, dtype=float)
    block_size = 100
    for first in range(0, bootstraps, block_size):
        count = min(block_size, bootstraps - first)
        indices = rng.integers(
            0, len(reference), size=(count, len(reference)), endpoint=False
        )
        reference_sample = reference[indices]
        candidate_sample = candidate[indices]
        reference_resolution = np.std(
            reference_sample, axis=1, ddof=1
        ) / np.mean(reference_sample, axis=1)
        candidate_resolution = np.std(
            candidate_sample, axis=1, ddof=1
        ) / np.mean(candidate_sample, axis=1)
        deltas[first : first + count] = 100.0 * (
            candidate_resolution - reference_resolution
        )
    return {
        "reference_resolution": fractional_rms(reference),
        "candidate_resolution": fractional_rms(candidate),
        "delta_percentage_points": 100.0
        * (fractional_rms(candidate) - fractional_rms(reference)),
        "bootstrap_std_percentage_points": float(np.std(deltas, ddof=1)),
        "ci95_low_percentage_points": float(np.quantile(deltas, 0.025)),
        "ci95_high_percentage_points": float(np.quantile(deltas, 0.975)),
        "fraction_delta_ge_zero": float(np.mean(deltas >= 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--window-comparison",
        type=Path,
        default=Path("outputs/run411_all_s6_s9_comparison"),
    )
    parser.add_argument(
        "--toa-study",
        type=Path,
        default=Path("outputs/run411_all_s6_s9_toa_central"),
    )
    parser.add_argument(
        "--template-study",
        type=Path,
        default=Path("outputs/run411_all_s6_s9_channel_templates"),
    )
    parser.add_argument("--bootstraps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=23072026)
    args = parser.parse_args()
    if args.bootstraps < 100:
        raise ValueError("--bootstraps must be at least 100")

    window_summary = pd.read_csv(
        args.window_comparison / "resolution_comparison.csv"
    )
    toa_summary = pd.read_csv(args.toa_study / "resolution_summary.csv")
    template_summary = pd.read_csv(
        args.template_study / "template_energy_summary.csv"
    )
    window_events = pd.read_csv(
        args.window_comparison / "paired_event_energies.csv"
    )
    toa_events = pd.read_csv(args.toa_study / "event_energy_run411.csv")
    template_events = pd.read_csv(
        args.template_study / "event_template_energy.csv"
    )

    for name, frame in [
        ("window", window_events),
        ("ToA", toa_events),
        ("template", template_events),
    ]:
        if frame["event_number"].duplicated().any():
            raise RuntimeError(f"duplicate event number in {name} events")

    events = (
        window_events.merge(
            toa_events[
                [
                    "event_number",
                    "standard_energy_gev",
                    "central_corrected_energy_gev",
                ]
            ],
            on="event_number",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            template_events[
                [
                    "event_number",
                    "all_s6_s9_energy_gev",
                    "template_energy_gev",
                ]
            ],
            on="event_number",
            how="inner",
            validate="one_to_one",
            suffixes=("", "_template_input"),
        )
        .sort_values("event_number")
        .reset_index(drop=True)
    )
    expected = len(window_events)
    if len(events) != expected or len(toa_events) != expected or len(template_events) != expected:
        raise RuntimeError("the four reconstructions do not contain identical events")
    short = events["all_s6_s9_energy_gev"].to_numpy(dtype=float)
    closure_toa = float(
        np.max(
            np.abs(
                short
                - events["standard_energy_gev"].to_numpy(dtype=float)
            )
        )
    )
    closure_template = float(
        np.max(
            np.abs(
                short
                - events[
                    "all_s6_s9_energy_gev_template_input"
                ].to_numpy(dtype=float)
            )
        )
    )
    if max(closure_toa, closure_template) > 5.0e-11:
        raise RuntimeError(
            "common-[6,9] event closure failed: "
            f"ToA={closure_toa}, template={closure_template}"
        )

    baseline = window_summary.loc[
        window_summary["variant"].eq("baseline_dual_box")
    ].iloc[0]
    no_correction = toa_summary.loc[
        toa_summary["variant"].eq("standard_all_s6_s9")
    ].iloc[0]
    toa = toa_summary.loc[
        toa_summary["variant"].eq("toa_central_all_s6_s9")
    ].iloc[0]
    template = template_summary.iloc[0]

    rows: List[Dict[str, object]] = [
        {
            "variant": "dual_box_baseline",
            "central_estimator": "box [5,14]",
            "neighbor_estimator": "box [6,9]",
            "correction": "none",
            "energy_column": "baseline_energy_gev",
            "summary": baseline,
        },
        {
            "variant": "all_s6_s9_no_correction",
            "central_estimator": "box [6,9]",
            "neighbor_estimator": "box [6,9]",
            "correction": "none",
            "energy_column": "standard_energy_gev",
            "summary": no_correction,
        },
        {
            "variant": "all_s6_s9_central_toa",
            "central_estimator": "box [6,9]",
            "neighbor_estimator": "box [6,9]",
            "correction": "central ToA, fivefold out of fold",
            "energy_column": "central_corrected_energy_gev",
            "summary": toa,
        },
        {
            "variant": "all_s6_s9_central_channel_template",
            "central_estimator": "channel template amplitude and time, [6,9]",
            "neighbor_estimator": "box [6,9]",
            "correction": "none",
            "energy_column": "template_energy_gev",
            "summary": template,
        },
    ]
    output_rows: List[Dict[str, object]] = []
    for row in rows:
        summary = row["summary"]
        output_rows.append(
            {
                "variant": row["variant"],
                "central_estimator": row["central_estimator"],
                "neighbor_estimator": row["neighbor_estimator"],
                "correction": row["correction"],
                "events": len(events),
                "fit_mean_gev": float(summary["fit_mean_gev"]),
                "fit_sigma_gev": float(summary["fit_sigma_gev"]),
                "resolution": float(summary["resolution"]),
                "resolution_error": float(summary["resolution_error"]),
                "fit_low_gev": float(summary["fit_low_gev"]),
                "fit_high_gev": float(summary["fit_high_gev"]),
            }
        )
    comparison = pd.DataFrame(output_rows)
    baseline_resolution = float(comparison.iloc[0]["resolution"])
    comparison["delta_vs_dual_box_percentage_points"] = 100.0 * (
        comparison["resolution"] - baseline_resolution
    )
    comparison.to_csv(
        args.template_study / "four_way_resolution_comparison.csv",
        index=False,
    )

    fit_low = float(no_correction["fit_low_gev"])
    fit_high = float(no_correction["fit_high_gev"])
    paired = events.loc[
        events["standard_energy_gev"].between(
            fit_low, fit_high, inclusive="both"
        )
    ].copy()
    no_correction_values = paired["standard_energy_gev"].to_numpy(dtype=float)
    toa_values = paired["central_corrected_energy_gev"].to_numpy(dtype=float)
    template_values = paired["template_energy_gev"].to_numpy(dtype=float)
    bootstrap_rows: List[Dict[str, object]] = []
    for index, (name, reference, candidate) in enumerate(
        [
            (
                "central_template_minus_no_correction",
                no_correction_values,
                template_values,
            ),
            ("central_template_minus_central_toa", toa_values, template_values),
        ]
    ):
        statistics = paired_bootstrap(
            reference, candidate, args.bootstraps, args.seed + index
        )
        bootstrap_rows.append(
            {
                "comparison": name,
                "events_in_frozen_short_fit_range": len(paired),
                "metric": "paired_rms_over_mean_in_short_fit_range",
                **statistics,
            }
        )
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap.to_csv(
        args.template_study / "paired_bootstrap_summary.csv", index=False
    )

    colors = ["#202020", "#d55e00", "#0072b2", "#009e73"]
    labels = [
        r"Dual box: C12 $[5,14]$, neighbors $[6,9]$",
        r"All $[6,9]$, no correction",
        r"All $[6,9]$ + central ToA correction",
        r"All $[6,9]$ + central channel templates",
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(14.2, 5.5), constrained_layout=True
    )
    bins = np.linspace(0.72, 1.28, 113)
    bin_width = float(bins[1] - bins[0])
    x_dense = np.linspace(bins[0], bins[-1], 1000)
    for color, label, row, output_row in zip(
        colors, labels, rows, output_rows
    ):
        values = events[str(row["energy_column"])].to_numpy(dtype=float)
        counts, _ = np.histogram(values, bins=bins)
        # Normalize to the complete event sample, including events outside
        # the displayed x range.  This avoids the range-dependent rescaling
        # performed by matplotlib's density=True.
        density = counts.astype(float) / (len(values) * bin_width)
        axes[0].stairs(
            density,
            bins,
            linewidth=1.7,
            color=color,
            label=(
                f"{label}\n"
                rf"$\sigma/\mu={100.0 * float(output_row['resolution']):.3f}"
                rf"\pm{100.0 * float(output_row['resolution_error']):.3f}\%$"
            ),
        )
        centers = 0.5 * (bins[:-1] + bins[1:])
        display_height = profile_display_height(
            centers,
            density,
            counts,
            float(output_row["fit_mean_gev"]),
            float(output_row["fit_sigma_gev"]),
            float(output_row["fit_low_gev"]),
            float(output_row["fit_high_gev"]),
        )
        fit_mask = (x_dense >= float(output_row["fit_low_gev"])) & (
            x_dense <= float(output_row["fit_high_gev"])
        )
        axes[0].plot(
            x_dense[fit_mask],
            display_height
            * gaussian_shape(
                x_dense[fit_mask],
                float(output_row["fit_mean_gev"]),
                float(output_row["fit_sigma_gev"]),
            ),
            color=color,
            linestyle="--",
            linewidth=1.25,
        )
    axes[0].set_title("Run 411 reconstructed-energy distributions")
    axes[0].set_xlabel("Reconstructed energy [GeV]")
    axes[0].set_ylabel("Probability density (normalized to all events)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.0)
    axes[0].text(
        0.015,
        0.018,
        "Dashed: fitted $\\mu,\\sigma$; display height profiled; "
        "shown only inside fit interval",
        transform=axes[0].transAxes,
        fontsize=7.8,
        color="#404040",
    )

    positions = np.arange(len(comparison))
    resolutions = 100.0 * comparison["resolution"].to_numpy(dtype=float)
    errors = 100.0 * comparison["resolution_error"].to_numpy(dtype=float)
    for index, (x_value, value, error, color) in enumerate(zip(
        positions, resolutions, errors, colors
    )
    ):
        axes[1].errorbar(
            x_value,
            value,
            yerr=error,
            fmt="o",
            markersize=8,
            capsize=4,
            color=color,
        )
        last_point = index + 1 == len(positions)
        axes[1].annotate(
            rf"${value:.3f}\pm{error:.3f}\%$",
            (x_value, value),
            xytext=(-8 if last_point else 0, 11),
            textcoords="offset points",
            ha="right" if last_point else "center",
            fontsize=8.8,
        )
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(
        [
            "Dual box",
            "All [6,9]",
            "All [6,9]\n+ central ToA",
            "All [6,9]\n+ central templates",
        ]
    )
    axes[1].set_ylabel(r"Gaussian core resolution $\sigma/\mu$ [\%]")
    axes[1].set_title("Resolution comparison")
    axes[1].set_ylim(3.7, 5.9)
    axes[1].set_xlim(-0.25, 3.35)
    axes[1].grid(axis="y", alpha=0.3)
    figure_base = args.template_study / "four_way_resolution_comparison"
    fig.savefig(figure_base.with_suffix(".png"), dpi=190)
    fig.savefig(figure_base.with_suffix(".pdf"))
    plt.close(fig)

    template_resolution = float(comparison.iloc[3]["resolution"])
    short_resolution = float(comparison.iloc[1]["resolution"])
    toa_resolution = float(comparison.iloc[2]["resolution"])
    baseline_excess = short_resolution - baseline_resolution
    recovered = short_resolution - template_resolution
    with (args.template_study / "comparison_summary.txt").open(
        "w", encoding="utf-8"
    ) as output:
        output.write(
            "Run 411 four-way integration-window, ToA, and template comparison\n\n"
        )
        for row in output_rows:
            output.write(
                f"{row['variant']}: "
                f"{100.0 * float(row['resolution']):.9f} +/- "
                f"{100.0 * float(row['resolution_error']):.9f}%\n"
            )
        output.write(
            "\nCentral-template improvement relative to uncorrected "
            f"all-[6,9]: {100.0 * recovered:.9f} percentage points "
            f"({100.0 * recovered / short_resolution:.6f}% relative).\n"
        )
        output.write(
            "Central-template improvement relative to central ToA: "
            f"{100.0 * (toa_resolution - template_resolution):.9f} "
            "percentage points.\n"
        )
        output.write(
            "Residual degradation relative to dual-box baseline: "
            f"{100.0 * (template_resolution - baseline_resolution):.9f} "
            "percentage points.\n"
        )
        output.write(
            "Fraction of short-window excess over baseline recovered by "
            f"templates: {100.0 * recovered / baseline_excess:.6f}%.\n"
        )
        for row in bootstrap_rows:
            output.write(
                f"{row['comparison']} paired bootstrap: "
                f"{float(row['delta_percentage_points']):.9f} pp; "
                f"95% CI [{float(row['ci95_low_percentage_points']):.9f}, "
                f"{float(row['ci95_high_percentage_points']):.9f}] pp.\n"
            )
        output.write(
            "Maximum common-[6,9] event-energy closure residual: "
            f"{max(closure_toa, closure_template):.3e} GeV.\n"
        )


if __name__ == "__main__":
    main()
