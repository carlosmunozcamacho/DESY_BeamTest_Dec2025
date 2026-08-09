#!/usr/bin/env python3
"""Compare the Run 411 dual-box and common-[6,9] ToA reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fractional_rms(values: np.ndarray) -> float:
    """Return the sample RMS divided by the sample mean."""
    return float(np.std(values, ddof=1) / np.mean(values))


def gaussian_pdf(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    """Evaluate a normalized Gaussian density."""
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (
        np.sqrt(2.0 * np.pi) * sigma
    )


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
    parser.add_argument("--bootstraps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=23072026)
    args = parser.parse_args()
    if args.bootstraps < 100:
        raise ValueError("--bootstraps must be at least 100")

    window_summary = pd.read_csv(
        args.window_comparison / "resolution_comparison.csv"
    )
    window_events = pd.read_csv(
        args.window_comparison / "paired_event_energies.csv"
    )
    toa_summary = pd.read_csv(args.toa_study / "resolution_summary.csv")
    toa_events = pd.read_csv(args.toa_study / "event_energy_run411.csv")

    if window_events["event_number"].duplicated().any():
        raise RuntimeError("duplicate event number in window comparison")
    if toa_events["event_number"].duplicated().any():
        raise RuntimeError("duplicate event number in ToA study")
    events = window_events.merge(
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
    if len(events) != len(window_events) or len(events) != len(toa_events):
        raise RuntimeError("the three reconstructions do not contain identical events")
    closure = np.max(
        np.abs(
            events["all_s6_s9_energy_gev"].to_numpy(dtype=float)
            - events["standard_energy_gev"].to_numpy(dtype=float)
        )
    )
    if closure > 5.0e-11:
        raise RuntimeError(f"common-[6,9] event-energy closure failed: {closure}")

    baseline = window_summary.loc[
        window_summary["variant"].eq("baseline_dual_box")
    ].iloc[0]
    short = toa_summary.loc[
        toa_summary["variant"].eq("standard_all_s6_s9")
    ].iloc[0]
    corrected = toa_summary.loc[
        toa_summary["variant"].eq("toa_central_all_s6_s9")
    ].iloc[0]

    baseline_resolution = float(baseline["resolution"])
    short_resolution = float(short["resolution"])
    corrected_resolution = float(corrected["resolution"])
    excess = short_resolution - baseline_resolution
    recovered = short_resolution - corrected_resolution

    rows = [
        {
            "variant": "dual_box_baseline",
            "central_window": "[5,14]",
            "neighbor_window": "[6,9]",
            "toa_correction": "none",
            "events": len(events),
            "fit_mean_gev": float(baseline["fit_mean_gev"]),
            "fit_sigma_gev": float(baseline["fit_sigma_gev"]),
            "resolution": baseline_resolution,
            "resolution_error": float(baseline["resolution_error"]),
            "fit_low_gev": float(baseline["fit_low_gev"]),
            "fit_high_gev": float(baseline["fit_high_gev"]),
            "delta_vs_dual_box_percentage_points": 0.0,
        },
        {
            "variant": "all_s6_s9_no_toa",
            "central_window": "[6,9]",
            "neighbor_window": "[6,9]",
            "toa_correction": "none",
            "events": len(events),
            "fit_mean_gev": float(short["fit_mean_gev"]),
            "fit_sigma_gev": float(short["fit_sigma_gev"]),
            "resolution": short_resolution,
            "resolution_error": float(short["resolution_error"]),
            "fit_low_gev": float(short["fit_low_gev"]),
            "fit_high_gev": float(short["fit_high_gev"]),
            "delta_vs_dual_box_percentage_points": 100.0 * excess,
        },
        {
            "variant": "all_s6_s9_central_toa",
            "central_window": "[6,9]",
            "neighbor_window": "[6,9]",
            "toa_correction": "crystal 12, fivefold out of fold",
            "events": len(events),
            "fit_mean_gev": float(corrected["fit_mean_gev"]),
            "fit_sigma_gev": float(corrected["fit_sigma_gev"]),
            "resolution": corrected_resolution,
            "resolution_error": float(corrected["resolution_error"]),
            "fit_low_gev": float(corrected["fit_low_gev"]),
            "fit_high_gev": float(corrected["fit_high_gev"]),
            "delta_vs_dual_box_percentage_points": 100.0
            * (corrected_resolution - baseline_resolution),
        },
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.toa_study / "three_way_resolution_comparison.csv", index=False)

    low = float(short["fit_low_gev"])
    high = float(short["fit_high_gev"])
    paired = events.loc[
        events["standard_energy_gev"].between(low, high, inclusive="both")
    ].copy()
    standard_values = paired["standard_energy_gev"].to_numpy(dtype=float)
    corrected_values = paired["central_corrected_energy_gev"].to_numpy(dtype=float)
    standard_rms = fractional_rms(standard_values)
    corrected_rms = fractional_rms(corrected_values)
    rng = np.random.default_rng(args.seed)
    bootstrap_delta = np.empty(args.bootstraps, dtype=float)
    # Generate in blocks to keep memory bounded for the 41k-event sample.
    block_size = 100
    for first in range(0, args.bootstraps, block_size):
        count = min(block_size, args.bootstraps - first)
        indices = rng.integers(
            0, len(paired), size=(count, len(paired)), endpoint=False
        )
        sampled_standard = standard_values[indices]
        sampled_corrected = corrected_values[indices]
        standard_boot = np.std(sampled_standard, axis=1, ddof=1) / np.mean(
            sampled_standard, axis=1
        )
        corrected_boot = np.std(sampled_corrected, axis=1, ddof=1) / np.mean(
            sampled_corrected, axis=1
        )
        bootstrap_delta[first : first + count] = 100.0 * (
            corrected_boot - standard_boot
        )
    bootstrap_row = pd.DataFrame(
        [
            {
                "comparison": "all_s6_s9_central_toa_minus_no_toa",
                "events_in_frozen_short_fit_range": len(paired),
                "metric": "paired_rms_over_mean_in_short_fit_range",
                "uncorrected_resolution": standard_rms,
                "corrected_resolution": corrected_rms,
                "delta_percentage_points": 100.0
                * (corrected_rms - standard_rms),
                "bootstrap_std_percentage_points": float(
                    np.std(bootstrap_delta, ddof=1)
                ),
                "ci95_low_percentage_points": float(
                    np.quantile(bootstrap_delta, 0.025)
                ),
                "ci95_high_percentage_points": float(
                    np.quantile(bootstrap_delta, 0.975)
                ),
                "bootstrap_fraction_delta_ge_zero": float(
                    np.mean(bootstrap_delta >= 0.0)
                ),
            }
        ]
    )
    bootstrap_row.to_csv(args.toa_study / "paired_bootstrap_summary.csv", index=False)

    colors = ["#202020", "#d55e00", "#0072b2"]
    labels = [
        r"Dual box: C12 $[5,14]$, neighbors $[6,9]$",
        r"All $[6,9]$, no ToA correction",
        r"All $[6,9]$ + central ToA correction",
    ]
    energy_columns = [
        "baseline_energy_gev",
        "standard_energy_gev",
        "central_corrected_energy_gev",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)
    bins = np.linspace(0.72, 1.28, 113)
    x_dense = np.linspace(bins[0], bins[-1], 1000)
    for color, label, column, row in zip(
        colors, labels, energy_columns, rows
    ):
        values = events[column].to_numpy(dtype=float)
        axes[0].hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            color=color,
            label=(
                f"{label}\n"
                rf"$\sigma/\mu={100.0 * row['resolution']:.3f}"
                rf"\pm{100.0 * row['resolution_error']:.3f}\%$"
            ),
        )
        fit_mask = (x_dense >= row["fit_low_gev"]) & (
            x_dense <= row["fit_high_gev"]
        )
        axes[0].plot(
            x_dense[fit_mask],
            gaussian_pdf(
                x_dense[fit_mask], row["fit_mean_gev"], row["fit_sigma_gev"]
            ),
            color=color,
            linestyle="--",
            linewidth=1.4,
        )
    axes[0].set_title("Run 411 reconstructed-energy distributions")
    axes[0].set_xlabel("Reconstructed energy [GeV]")
    axes[0].set_ylabel("Normalized event density")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8.5)

    x_positions = np.arange(3)
    resolutions = 100.0 * comparison["resolution"].to_numpy(dtype=float)
    errors = 100.0 * comparison["resolution_error"].to_numpy(dtype=float)
    for x_value, y_value, error, color in zip(
        x_positions, resolutions, errors, colors
    ):
        axes[1].errorbar(
            x_value,
            y_value,
            yerr=error,
            fmt="o",
            markersize=8,
            capsize=4,
            color=color,
            linewidth=1.5,
        )
        axes[1].annotate(
            rf"${y_value:.3f}\pm{error:.3f}\%$",
            (x_value, y_value),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[1].set_xticks(x_positions)
    axes[1].set_xticklabels(
        ["Dual box", "All [6,9]", "All [6,9]\n+ central ToA"]
    )
    axes[1].set_ylabel(r"Gaussian core resolution $\sigma/\mu$ [\%]")
    axes[1].set_title("Resolution comparison")
    axes[1].set_ylim(3.7, 5.9)
    axes[1].grid(axis="y", alpha=0.3)
    fig.savefig(args.toa_study / "three_way_resolution_comparison.png", dpi=190)
    fig.savefig(args.toa_study / "three_way_resolution_comparison.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    axis.hist(
        bootstrap_delta,
        bins=55,
        density=True,
        histtype="stepfilled",
        alpha=0.25,
        color="#0072b2",
        edgecolor="#0072b2",
        linewidth=1.5,
    )
    axis.axvline(0.0, color="black", linestyle="--", linewidth=1.3)
    low_ci, high_ci = np.quantile(bootstrap_delta, [0.025, 0.975])
    axis.axvline(low_ci, color="#0072b2", linestyle=":", linewidth=1.4)
    axis.axvline(high_ci, color="#0072b2", linestyle=":", linewidth=1.4)
    axis.set_title("Paired Run 411 bootstrap: central ToA correction")
    axis.set_xlabel("corrected - uncorrected RMS/mean [percentage points]")
    axis.set_ylabel("Density")
    axis.grid(alpha=0.25)
    fig.savefig(args.toa_study / "paired_bootstrap_resolution_delta.png", dpi=190)
    fig.savefig(args.toa_study / "paired_bootstrap_resolution_delta.pdf")
    plt.close(fig)

    with (args.toa_study / "comparison_summary.txt").open("w") as output:
        output.write("Run 411 three-way integration-window and ToA comparison\n\n")
        for row in rows:
            output.write(
                f"{row['variant']}: {100.0 * row['resolution']:.9f} +/- "
                f"{100.0 * row['resolution_error']:.9f}%\n"
            )
        output.write(
            f"\nCentral ToA improvement relative to uncorrected all-[6,9]: "
            f"{100.0 * recovered:.9f} percentage points "
            f"({100.0 * recovered / short_resolution:.6f}% relative).\n"
        )
        output.write(
            f"Residual degradation relative to the dual-box baseline: "
            f"{100.0 * (corrected_resolution - baseline_resolution):.9f} "
            f"percentage points "
            f"({100.0 * (corrected_resolution / baseline_resolution - 1.0):.6f}% relative).\n"
        )
        output.write(
            f"Fraction of the short-window resolution excess recovered by ToA: "
            f"{100.0 * recovered / excess:.6f}%.\n"
        )
        output.write(
            "Paired RMS/mean bootstrap delta (corrected - uncorrected): "
            f"{float(bootstrap_row.iloc[0]['delta_percentage_points']):.9f} pp, "
            f"95% CI [{low_ci:.9f}, {high_ci:.9f}] pp.\n"
        )
        output.write(f"Maximum all-[6,9] event-energy closure residual: {closure:.3e} GeV.\n")


if __name__ == "__main__":
    main()
