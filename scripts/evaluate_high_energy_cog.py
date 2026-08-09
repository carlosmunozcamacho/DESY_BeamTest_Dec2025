#!/usr/bin/env python3
"""Evaluate a fixed log-weighted 3x3 COG cut on held-out energy events."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def gaussian(x: np.ndarray, amplitude: float, mean: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * np.square((x - mean) / sigma))


def robust_center_sigma(values: Iterable[float]) -> Tuple[float, float]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if array.size < 20:
        return math.nan, math.nan
    center = float(np.median(array))
    sigma = 1.4826 * float(np.median(np.abs(array - center)))
    if not sigma > 0.0:
        sigma = float(np.std(array, ddof=1))
    for _ in range(2):
        selected = array[np.abs(array - center) < 3.0 * sigma]
        if selected.size < 20:
            break
        center = float(np.mean(selected))
        sigma = float(np.std(selected, ddof=1))
    return center, sigma


def fit_resolution(
    values: Iterable[float], fit_low: float, fit_high: float
) -> Tuple[float, float, float, int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    core = array[(array >= fit_low) & (array <= fit_high)]
    if core.size < 100:
        return math.nan, math.nan, math.nan, int(core.size)
    counts, edges = np.histogram(core, bins=60, range=(fit_low, fit_high))
    centers = 0.5 * (edges[:-1] + edges[1:])
    nonzero = counts > 0
    initial_mean = float(np.mean(core))
    initial_sigma = float(np.std(core, ddof=1))
    try:
        parameters, _ = curve_fit(
            gaussian,
            centers[nonzero],
            counts[nonzero],
            p0=(float(np.max(counts)), initial_mean, initial_sigma),
            sigma=np.sqrt(counts[nonzero]),
            absolute_sigma=True,
            bounds=(
                (0.0, fit_low, 0.2 * initial_sigma),
                (10.0 * float(np.max(counts)), fit_high, 3.0 * initial_sigma),
            ),
            maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return math.nan, math.nan, math.nan, int(core.size)
    mean = float(parameters[1])
    sigma = abs(float(parameters[2]))
    return sigma / mean, mean, sigma, int(core.size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        default="outputs/high_energy_tot_dense/event_reconstruction.csv",
    )
    parser.add_argument(
        "--resolutions",
        default="outputs/high_energy_tot_dense/energy_resolution.csv",
    )
    parser.add_argument(
        "--output", default="outputs/high_energy_tot_dense/cog_study"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.events)
    resolutions = pd.read_csv(args.resolutions)
    reference = resolutions[
        resolutions["model"] == "dense_local_monotone_energy_holdout"
    ].set_index("run")
    strict_reference = resolutions[
        resolutions["model"]
        == "dense_local_monotone_energy_holdout_all16_tot_no_upper_code"
    ].set_index("run")

    rows: list[dict[str, float | int | str]] = []
    impact_runs = {322, 323, 327}
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    impact_index = 0
    for run, group in events.groupby("run", sort=True):
        run = int(run)
        if run not in reference.index:
            continue
        beam = float(group["beam_energy_gev"].iloc[0])
        quality = group[
            (group["rejection"] == 0)
            & (group["eventwise_valid"] == 1)
            & (group["cog_valid"] == 1)
        ].copy()
        peak_training = quality[
            (quality["training"] == 1)
            & (quality["energy_local_energy_holdout_gev"] > 0.7 * beam)
            & (quality["energy_local_energy_holdout_gev"] < 1.3 * beam)
        ]
        center_x, sigma_x = robust_center_sigma(peak_training["cog_x"])
        center_y, sigma_y = robust_center_sigma(peak_training["cog_y"])
        validation = quality[quality["training"] == 0].copy()
        fit_low = float(reference.loc[run, "fit_low"])
        fit_high = float(reference.loc[run, "fit_high"])
        strict = validation[
            (validation["all_central_tot"] == 1)
            & (validation["capped_tot_channels"] == 0)
        ]
        uncut_fit = fit_resolution(
            validation["energy_local_energy_holdout_gev"], fit_low, fit_high
        )
        strict_fit_low = float(strict_reference.loc[run, "fit_low"])
        strict_fit_high = float(strict_reference.loc[run, "fit_high"])
        strict_uncut_fit = fit_resolution(
            strict["energy_local_energy_holdout_gev"],
            strict_fit_low,
            strict_fit_high,
        )
        for nsigma in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
            position_cut = (
                (np.abs(validation["cog_x"] - center_x) <= nsigma * sigma_x)
                & (np.abs(validation["cog_y"] - center_y) <= nsigma * sigma_y)
            )
            selected = validation[position_cut]
            strict_selected = selected[
                (selected["all_central_tot"] == 1)
                & (selected["capped_tot_channels"] == 0)
            ]
            cut_fit = fit_resolution(
                selected["energy_local_energy_holdout_gev"], fit_low, fit_high
            )
            strict_cut_fit = fit_resolution(
                strict_selected["energy_local_energy_holdout_gev"],
                strict_fit_low,
                strict_fit_high,
            )
            rows.append(
                {
                    "run": run,
                    "beam_energy_gev": beam,
                    "nsigma": nsigma,
                    "cog_center_x": center_x,
                    "cog_sigma_x": sigma_x,
                    "cog_center_y": center_y,
                    "cog_sigma_y": sigma_y,
                    "validation_events": len(validation),
                    "selected_events": len(selected),
                    "selection_efficiency": len(selected) / len(validation),
                    "matched_uncut_resolution": uncut_fit[0],
                    "matched_uncut_mean_gev": uncut_fit[1],
                    "cog_cut_resolution": cut_fit[0],
                    "cog_cut_mean_gev": cut_fit[1],
                    "root_uncut_resolution": float(reference.loc[run, "resolution"]),
                    "strict_validation_events": len(strict),
                    "strict_selected_events": len(strict_selected),
                    "strict_selection_efficiency": (
                        len(strict_selected) / len(strict) if len(strict) else math.nan
                    ),
                    "strict_matched_uncut_resolution": strict_uncut_fit[0],
                    "strict_matched_uncut_mean_gev": strict_uncut_fit[1],
                    "strict_cog_cut_resolution": strict_cut_fit[0],
                    "strict_cog_cut_mean_gev": strict_cut_fit[1],
                    "root_strict_uncut_resolution": float(
                        strict_reference.loc[run, "resolution"]
                    ),
                }
            )
        if run in impact_runs:
            axis = axes[impact_index]
            impact_index += 1
            core = validation[
                (validation["energy_local_energy_holdout_gev"] >= fit_low)
                & (validation["energy_local_energy_holdout_gev"] <= fit_high)
            ]
            axis.hist2d(core["cog_x"], core["cog_y"], bins=60, cmap="viridis")
            rectangle = plt.Rectangle(
                (center_x - sigma_x, center_y - sigma_y),
                2.0 * sigma_x,
                2.0 * sigma_y,
                fill=False,
                color="red",
                linewidth=1.5,
            )
            axis.add_patch(rectangle)
            axis.set_title(f"Run {run}, {beam:.1f} GeV")
            axis.set_xlabel("3x3 log-weighted COG x")
            axis.set_ylabel("3x3 log-weighted COG y")
    figure.savefig(output / "anomalous_run_cog.png", dpi=160)
    plt.close(figure)

    scan = pd.DataFrame(rows)
    scan.to_csv(output / "cog_cut_scan.csv", index=False)
    one_sigma = scan[np.isclose(scan["nsigma"], 1.0)].copy()
    figure, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True, constrained_layout=True)
    axes[0].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["matched_uncut_resolution"].to_numpy(),
        "o-",
        label="Inclusive, no COG cut",
    )
    axes[0].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["cog_cut_resolution"].to_numpy(),
        "o-",
        label="Inclusive, rectangular 1 sigma COG cut",
    )
    axes[0].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["strict_matched_uncut_resolution"].to_numpy(),
        "s--",
        label="All 16 ToTs/no 4088, no COG cut",
    )
    axes[0].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["strict_cog_cut_resolution"].to_numpy(),
        "s--",
        label="All 16 ToTs/no 4088 + COG cut",
    )
    axes[0].set_ylabel("Gaussian-core resolution [%]")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["selection_efficiency"].to_numpy(),
        "o-",
        label="Inclusive",
    )
    axes[1].plot(
        one_sigma["beam_energy_gev"].to_numpy(),
        100.0 * one_sigma["strict_selection_efficiency"].to_numpy(),
        "s--",
        label="All 16 ToTs/no 4088",
    )
    axes[1].set_xlabel("Beam energy [GeV]")
    axes[1].set_ylabel("1 sigma COG-cut efficiency [%]")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.savefig(output / "cog_cut_resolution_summary.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
