#!/usr/bin/env python3
"""Joint central-ToT calibration and regularized covariance weighting study."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, lsq_linear


HIGH_STAT_RUNS = (321, 326, 331, 336)
SIPM_COLUMNS = tuple(f"central_sipm{i}_energy_holdout_gev" for i in range(16))


def gaussian(x: np.ndarray, amplitude: float, mean: float, sigma: float) -> np.ndarray:
    return amplitude * np.exp(-0.5 * np.square((x - mean) / sigma))


def robust_center_width(values: np.ndarray) -> Tuple[float, float]:
    finite = values[np.isfinite(values)]
    center = float(np.median(finite))
    width = 1.4826 * float(np.median(np.abs(finite - center)))
    if not width > 0.0:
        width = float(np.std(finite, ddof=1))
    for _ in range(2):
        selected = finite[np.abs(finite - center) < 3.0 * width]
        if selected.size < 100:
            break
        center = float(np.mean(selected))
        width = float(np.std(selected, ddof=1))
    return center, width


def fit_resolution(
    values: Iterable[float], fit_range: Tuple[float, float] | None = None
) -> Tuple[float, float, float, int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array) & (array > 0.0)]
    if array.size < 100:
        return math.nan, math.nan, math.nan, int(array.size)
    center, width = robust_center_width(array)
    low = center - 2.5 * width if fit_range is None else fit_range[0]
    high = center + 2.5 * width if fit_range is None else fit_range[1]
    core = array[(array >= low) & (array <= high)]
    center, width = robust_center_width(core)
    counts, edges = np.histogram(core, bins=60, range=(low, high))
    centers = 0.5 * (edges[:-1] + edges[1:])
    use = counts > 0
    try:
        parameters, covariance = curve_fit(
            gaussian,
            centers[use],
            counts[use],
            p0=(float(np.max(counts)), center, width),
            sigma=np.sqrt(counts[use]),
            absolute_sigma=True,
            bounds=(
                (0.0, center - width, 0.3 * width),
                (10.0 * float(np.max(counts)), center + width, 2.0 * width),
            ),
            maxfev=20000,
        )
    except (RuntimeError, ValueError):
        return math.nan, math.nan, math.nan, int(core.size)
    mean = float(parameters[1])
    sigma = abs(float(parameters[2]))
    if not np.all(np.isfinite(covariance)) or not mean > 0.0 or not sigma > 0.0:
        return math.nan, math.nan, math.nan, int(core.size)
    return sigma / mean, mean, sigma, int(core.size)


def strict_events(events: pd.DataFrame) -> pd.DataFrame:
    return events[
        (events["rejection"] == 0)
        & (events["eventwise_valid"] == 1)
        & (events["all_central_tot"] == 1)
        & (events["capped_tot_channels"] == 0)
        & (events["cog_valid"] == 1)
    ].copy()


def solve_joint_gains(
    matrix: np.ndarray, target: np.ndarray, regularization: float
) -> np.ndarray:
    normalized = matrix / target[:, None]
    augmented = np.vstack(
        [normalized, math.sqrt(regularization) * np.eye(normalized.shape[1])]
    )
    rhs = np.concatenate(
        [np.ones(normalized.shape[0]), math.sqrt(regularization) * np.ones(16)]
    )
    return lsq_linear(augmented, rhs, bounds=(0.5, 1.5)).x


def joint_run_nodes(training: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    targets: list[float] = []
    runs: list[int] = []
    for run, group in training.groupby("run", sort=True):
        if len(group) < 100:
            continue
        rows.append(np.median(group.loc[:, SIPM_COLUMNS].to_numpy(), axis=0))
        beam = float(group["beam_energy_gev"].iloc[0])
        targets.append(beam - float(np.median(group["neighbor_energy_gev"])))
        runs.append(int(run))
    return np.vstack(rows), np.asarray(targets), np.asarray(runs)


def select_joint_regularization(matrix: np.ndarray, target: np.ndarray) -> float:
    candidates = np.logspace(-4, 4, 25)
    best = float(candidates[-1])
    best_score = math.inf
    for regularization in candidates:
        errors: list[float] = []
        for omitted in range(matrix.shape[0]):
            use = np.arange(matrix.shape[0]) != omitted
            gains = solve_joint_gains(matrix[use], target[use], float(regularization))
            response = float(matrix[omitted] @ gains / target[omitted])
            errors.append(abs(response - 1.0))
        score = float(np.median(errors) + 0.35 * np.quantile(errors, 0.90))
        if score < best_score:
            best_score = score
            best = float(regularization)
    return best


def covariance_weights(channels: np.ndarray, shrinkage: float) -> np.ndarray:
    location = np.median(channels, axis=0)
    residual = channels - location
    covariance = np.cov(residual, rowvar=False)
    diagonal = np.diag(np.diag(covariance))
    regularized = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    scale = float(np.trace(regularized) / regularized.shape[0])
    regularized += 1.0e-8 * max(scale, 1.0e-12) * np.eye(regularized.shape[0])
    inverse_location = np.linalg.solve(regularized, location)
    weights = inverse_location * float(np.sum(location)) / float(location @ inverse_location)
    # Negative weights are fragile and difficult to interpret physically.
    weights = np.maximum(weights, 0.0)
    return weights * float(np.sum(location)) / float(location @ weights)


def fractional_width(total: np.ndarray) -> float:
    center, width = robust_center_width(total)
    return width / center


def select_covariance_shrinkage(frame: pd.DataFrame, gains: np.ndarray) -> float:
    candidates = np.asarray((0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0))
    best = 1.0
    best_score = math.inf
    event_number = frame["event_number"].to_numpy()
    channels = frame.loc[:, SIPM_COLUMNS].to_numpy() * gains[None, :]
    neighbor = frame["neighbor_energy_gev"].to_numpy()
    for shrinkage in candidates:
        scores: list[float] = []
        for parity in (0, 1):
            fit = event_number % 2 == parity
            evaluate = ~fit
            weights = covariance_weights(channels[fit], float(shrinkage))
            scores.append(fractional_width(neighbor[evaluate] + channels[evaluate] @ weights))
        score = float(np.mean(scores))
        if score < best_score:
            best_score = score
            best = float(shrinkage)
    return best


def cog_parameters(training: pd.DataFrame) -> Tuple[float, float, float, float]:
    center_x, sigma_x = robust_center_width(training["cog_x"].to_numpy())
    center_y, sigma_y = robust_center_width(training["cog_y"].to_numpy())
    return center_x, sigma_x, center_y, sigma_y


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
        "--output",
        default="outputs/high_energy_tot_dense/joint_tot_covariance_study",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.events)
    missing = [column for column in SIPM_COLUMNS if column not in events.columns]
    if missing:
        raise RuntimeError(f"event file lacks per-SiPM columns: {missing}")
    strict = strict_events(events)
    training_all = strict[strict["training"] == 1]
    joint_matrix, joint_target, joint_runs = joint_run_nodes(training_all)
    regularization = select_joint_regularization(joint_matrix, joint_target)
    joint_gains = solve_joint_gains(joint_matrix, joint_target, regularization)

    rows: list[dict[str, float | int | str]] = []
    weight_rows: list[dict[str, float | int | str]] = []
    for run in HIGH_STAT_RUNS:
        run_events = strict[strict["run"] == run]
        training = run_events[run_events["training"] == 1]
        validation = run_events[run_events["training"] == 0]
        beam = float(run_events["beam_energy_gev"].iloc[0])
        base_training_channels = training.loc[:, SIPM_COLUMNS].to_numpy()
        base_validation_channels = validation.loc[:, SIPM_COLUMNS].to_numpy()
        neighbor_training = training["neighbor_energy_gev"].to_numpy()
        neighbor_validation = validation["neighbor_energy_gev"].to_numpy()

        center_x, sigma_x, center_y, sigma_y = cog_parameters(training)
        training_cog_mask = (
            (np.abs(training["cog_x"].to_numpy() - center_x) <= sigma_x)
            & (np.abs(training["cog_y"].to_numpy() - center_y) <= sigma_y)
        )
        validation_cog_mask = (
            (np.abs(validation["cog_x"].to_numpy() - center_x) <= sigma_x)
            & (np.abs(validation["cog_y"].to_numpy() - center_y) <= sigma_y)
        )
        published = pd.read_csv(args.resolutions)
        published_row = published[
            (published["run"] == run)
            & (
                published["model"]
                == "dense_local_monotone_energy_holdout_all16_tot_no_upper_code"
            )
        ].iloc[0]
        common_fit_range = (
            float(published_row["fit_low"]),
            float(published_row["fit_high"]),
        )
        for cut_name, training_mask, validation_mask in (
            (
                "none",
                np.ones(len(training), dtype=bool),
                np.ones(len(validation), dtype=bool),
            ),
            ("cog_1sigma", training_cog_mask, validation_cog_mask),
        ):
            selected_training = training.iloc[np.flatnonzero(training_mask)]
            selected_training_channels = base_training_channels[training_mask]
            shrinkage_base = select_covariance_shrinkage(
                selected_training, np.ones(16)
            )
            covariance_base = covariance_weights(
                selected_training_channels, shrinkage_base
            )
            shrinkage_joint = select_covariance_shrinkage(
                selected_training, joint_gains
            )
            covariance_joint = covariance_weights(
                selected_training_channels * joint_gains[None, :],
                shrinkage_joint,
            )
            selected_validation_channels = base_validation_channels[validation_mask]
            selected_neighbor = neighbor_validation[validation_mask]
            estimators = {
                "baseline": selected_neighbor
                + np.sum(selected_validation_channels, axis=1),
                "joint_calibration": selected_neighbor
                + (selected_validation_channels * joint_gains[None, :]).sum(axis=1),
                "covariance_weighted": selected_neighbor
                + selected_validation_channels @ covariance_base,
                "joint_plus_covariance": selected_neighbor
                + (selected_validation_channels * joint_gains[None, :])
                @ covariance_joint,
            }
            for method, energy in estimators.items():
                fit = fit_resolution(energy, common_fit_range)
                rows.append(
                    {
                        "run": run,
                        "beam_energy_gev": beam,
                        "method": method,
                        "cog_cut": cut_name,
                        "validation_events": len(validation),
                        "selected_events": int(np.sum(validation_mask)),
                        "selection_efficiency": float(np.mean(validation_mask)),
                        "fit_mean_gev": fit[1],
                        "fit_sigma_gev": fit[2],
                        "resolution": fit[0],
                        "published_baseline_resolution": float(
                            published_row["resolution"]
                        ),
                        "joint_regularization": regularization,
                        "covariance_shrinkage": (
                            shrinkage_joint
                            if method == "joint_plus_covariance"
                            else shrinkage_base
                            if method == "covariance_weighted"
                            else math.nan
                        ),
                        "cog_center_x": center_x,
                        "cog_sigma_x": sigma_x,
                        "cog_center_y": center_y,
                        "cog_sigma_y": sigma_y,
                    }
                )
            for sipm in range(16):
                weight_rows.append(
                    {
                        "run": run,
                        "cog_cut": cut_name,
                        "sipm": sipm,
                        "joint_gain": joint_gains[sipm],
                        "covariance_weight": covariance_base[sipm],
                        "joint_covariance_weight": covariance_joint[sipm],
                        "base_shrinkage": shrinkage_base,
                        "joint_shrinkage": shrinkage_joint,
                    }
                )

    results = pd.DataFrame(rows)
    results.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(output / "channel_weights.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    colors = {
        "baseline": "black",
        "joint_calibration": "tab:blue",
        "covariance_weighted": "tab:orange",
        "joint_plus_covariance": "tab:green",
    }
    labels = {
        "baseline": "Current 16 ToTs/no 4088",
        "joint_calibration": "Joint calibration",
        "covariance_weighted": "Covariance weights",
        "joint_plus_covariance": "Joint + covariance",
    }
    for axis, cut_name, title in zip(
        axes,
        ("none", "cog_1sigma"),
        ("No position cut", "With fixed 1 sigma COG cut"),
    ):
        for method in colors:
            selected = results[
                (results["method"] == method) & (results["cog_cut"] == cut_name)
            ]
            axis.plot(
                selected["beam_energy_gev"].to_numpy(),
                100.0 * selected["resolution"].to_numpy(),
                "o-",
                color=colors[method],
                label=labels[method],
            )
        axis.set_title(title)
        axis.set_xlabel("Beam energy [GeV]")
        axis.set_ylabel("Validation Gaussian-core resolution [%]")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(output / "resolution_comparison.png", dpi=170)
    plt.close(figure)

    weights = pd.DataFrame(weight_rows)
    displayed_weights = weights[weights["cog_cut"] == "none"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    axes[0].plot(range(16), joint_gains, "o-")
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Joint calibration gains")
    for axis, column, title in (
        (axes[1], "covariance_weight", "Covariance weights"),
        (axes[2], "joint_covariance_weight", "Weights after joint calibration"),
    ):
        for run in HIGH_STAT_RUNS:
            selected = displayed_weights[displayed_weights["run"] == run]
            axis.plot(
                selected["sipm"].to_numpy(),
                selected[column].to_numpy(),
                "o-",
                label=f"Run {run}",
            )
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.legend()
    for axis in axes:
        axis.set_xlabel("Central crystal SiPM")
        axis.grid(alpha=0.25)
    figure.savefig(output / "channel_weights.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
