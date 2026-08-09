#!/usr/bin/env python3
"""Paired bootstrap check of the held-out ToA correction.

The primary result remains the frozen-range Gaussian fit from the C++ study.
This script uses RMS/mean inside the event set selected by the frozen standard
fit interval as a fit-independent paired stability check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIANTS = {
    "toa_central": "central_corrected_energy_gev",
    "toa_full3x3": "full3x3_corrected_energy_gev",
}


def fractional_rms(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1) / np.mean(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17012026)
    args = parser.parse_args()
    if args.bootstraps < 100:
        raise ValueError("--bootstraps must be at least 100")

    resolution = pd.read_csv(args.input / "resolution_summary.csv")
    rows: list[dict[str, object]] = []
    distributions: dict[tuple[int, str], np.ndarray] = {}

    for run in (411, 336):
        events = pd.read_csv(args.input / f"event_energy_run{run}.csv")
        if run == 336:
            events = events.loc[events["training"] == 0].copy()
        standard_row = resolution.loc[
            (resolution["run"] == run) & (resolution["variant"] == "standard")
        ].iloc[0]
        low = float(standard_row["fit_low_gev"])
        high = float(standard_row["fit_high_gev"])
        events = events.loc[
            events["standard_energy_gev"].between(low, high, inclusive="both")
        ].reset_index(drop=True)
        standard = events["standard_energy_gev"].to_numpy(dtype=float)
        standard_resolution = fractional_rms(standard)
        rng = np.random.default_rng(args.seed + run)
        indices = rng.integers(
            0, len(events), size=(args.bootstraps, len(events)), endpoint=False
        )
        standard_samples = standard[indices]
        standard_bootstrap = np.std(standard_samples, axis=1, ddof=1) / np.mean(
            standard_samples, axis=1
        )

        for variant, column in VARIANTS.items():
            corrected = events[column].to_numpy(dtype=float)
            corrected_resolution = fractional_rms(corrected)
            corrected_samples = corrected[indices]
            corrected_bootstrap = np.std(
                corrected_samples, axis=1, ddof=1
            ) / np.mean(corrected_samples, axis=1)
            delta = 100.0 * (corrected_bootstrap - standard_bootstrap)
            distributions[(run, variant)] = delta
            rows.append(
                {
                    "run": run,
                    "variant": variant,
                    "events_in_frozen_standard_fit_range": len(events),
                    "metric": "paired_rms_over_mean_in_standard_fit_range",
                    "standard_resolution": standard_resolution,
                    "corrected_resolution": corrected_resolution,
                    "delta_percentage_points": 100.0
                    * (corrected_resolution - standard_resolution),
                    "bootstrap_std_percentage_points": float(
                        np.std(delta, ddof=1)
                    ),
                    "ci95_low_percentage_points": float(
                        np.quantile(delta, 0.025)
                    ),
                    "ci95_high_percentage_points": float(
                        np.quantile(delta, 0.975)
                    ),
                    "bootstrap_fraction_delta_ge_zero": float(np.mean(delta >= 0)),
                }
            )

    pd.DataFrame(rows).to_csv(
        args.input / "paired_bootstrap_summary.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    colors = {"toa_central": "#1772c4", "toa_full3x3": "#d62f27"}
    labels = {"toa_central": "central ToA", "toa_full3x3": "full 3x3 ToA"}
    for axis, run in zip(axes, (411, 336)):
        all_constant = True
        for variant in VARIANTS:
            delta = distributions[(run, variant)]
            if np.allclose(delta, delta[0]):
                axis.axvline(
                    delta[0], color=colors[variant], linewidth=3,
                    label=f"{labels[variant]}: {delta[0]:+.4f} pp"
                )
            else:
                all_constant = False
                axis.hist(
                    delta, bins=45, density=True, histtype="step", linewidth=2,
                    color=colors[variant], label=labels[variant]
                )
        axis.axvline(0.0, color="black", linestyle="--", linewidth=1.5)
        axis.set_title(f"Run {run} paired bootstrap")
        axis.set_xlabel("corrected - standard resolution [percentage points]")
        axis.set_ylabel("density")
        axis.grid(alpha=0.3)
        axis.legend(frameon=False)
        if all_constant:
            axis.set_xlim(-0.01, 0.01)
    fig.savefig(args.input / "plots" / "paired_bootstrap_resolution_delta.png", dpi=180)
    fig.savefig(args.input / "paired_bootstrap_resolution_delta.pdf")


if __name__ == "__main__":
    main()
