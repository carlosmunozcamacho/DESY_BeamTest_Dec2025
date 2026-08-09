#!/usr/bin/env python3
"""Train lossless neighbor/position corrections and validate on held-out events."""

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


def robust_location_width(values: np.ndarray) -> Tuple[float, float]:
    values = values[np.isfinite(values)]
    center = float(np.median(values))
    width = 1.4826 * float(np.median(np.abs(values - center)))
    for _ in range(2):
        selected = values[np.abs(values - center) < 3.0 * width]
        if selected.size < 100:
            break
        center = float(np.mean(selected))
        width = float(np.std(selected, ddof=1))
    return center, width


def fit_resolution(values: Iterable[float]) -> Tuple[float, float, float, int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array) & (array > 0.0)]
    if array.size < 100:
        return math.nan, math.nan, math.nan, int(array.size)
    center, width = robust_location_width(array)
    low = center - 2.5 * width
    high = center + 2.5 * width
    core = array[(array >= low) & (array <= high)]
    counts, edges = np.histogram(core, bins=60, range=(low, high))
    centers = 0.5 * (edges[:-1] + edges[1:])
    use = counts > 0
    try:
        parameters, _ = curve_fit(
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
    return sigma / mean, mean, sigma, int(core.size)


def robust_fractional_width(values: np.ndarray) -> float:
    center, width = robust_location_width(values)
    return width / center


def position_matrix(x: np.ndarray, y: np.ndarray, center: Tuple[float, float]) -> np.ndarray:
    dx = x - center[0]
    dy = y - center[1]
    return np.column_stack(
        [np.ones_like(dx), dx, dy, dx * dx, dy * dy, dx * dy]
    )


def train_position_model(
    frame: pd.DataFrame, energy: np.ndarray, beam: float
) -> Tuple[Tuple[float, float], np.ndarray]:
    center = (float(np.median(frame["cog_x"])), float(np.median(frame["cog_y"])))
    matrix = position_matrix(
        frame["cog_x"].to_numpy(), frame["cog_y"].to_numpy(), center
    )
    response = energy / beam
    use = np.isfinite(response) & (response > 0.75) & (response < 1.25)
    coefficients = np.zeros(matrix.shape[1])
    coefficients[0] = float(np.median(response[use]))
    for _ in range(4):
        coefficients, *_ = np.linalg.lstsq(matrix[use], response[use], rcond=None)
        residual = response - matrix @ coefficients
        _, width = robust_location_width(residual[use])
        use = use & (np.abs(residual) < 3.0 * width)
    return center, coefficients


def position_correct(
    frame: pd.DataFrame,
    energy: np.ndarray,
    center: Tuple[float, float],
    coefficients: np.ndarray,
) -> np.ndarray:
    predicted = position_matrix(
        frame["cog_x"].to_numpy(), frame["cog_y"].to_numpy(), center
    ) @ coefficients
    reference = float(coefficients[0])
    valid = np.isfinite(predicted) & (predicted > 0.5 * reference)
    result = np.full_like(energy, np.nan, dtype=float)
    result[valid] = energy[valid] * reference / predicted[valid]
    return result


def optimize_neighbor_weight(frame: pd.DataFrame) -> Tuple[float, float]:
    total = frame["energy_local_energy_holdout_gev"].to_numpy()
    neighbor = frame["neighbor_energy_gev"].to_numpy()
    central = total - neighbor
    best_alpha = 1.0
    best_objective = math.inf
    for alpha in np.linspace(0.0, 1.4, 141):
        candidate = central + alpha * neighbor
        objective = robust_fractional_width(candidate)
        if objective < best_objective:
            best_alpha = float(alpha)
            best_objective = objective
    baseline_median = float(np.median(total))
    candidate_median = float(np.median(central + best_alpha * neighbor))
    return best_alpha, baseline_median / candidate_median


def train_time_model(
    frame: pd.DataFrame, energy: np.ndarray, bins: int = 20
) -> Tuple[np.ndarray, np.ndarray, float]:
    event_number = frame["event_number"].to_numpy(dtype=float)
    edges = np.linspace(float(np.min(event_number)), float(np.max(event_number)), bins + 1)
    centers: list[float] = []
    response: list[float] = []
    global_median = float(np.median(energy))
    for low, high in zip(edges[:-1], edges[1:]):
        use = (event_number >= low) & (
            event_number <= high if high == edges[-1] else event_number < high
        )
        values = energy[use]
        values = values[np.isfinite(values)]
        if values.size < 50:
            continue
        centers.append(0.5 * (low + high))
        response.append(float(np.median(values)))
    return np.asarray(centers), np.asarray(response), global_median


def time_correct(
    frame: pd.DataFrame,
    energy: np.ndarray,
    centers: np.ndarray,
    response: np.ndarray,
    reference: float,
) -> np.ndarray:
    predicted = np.interp(
        frame["event_number"].to_numpy(dtype=float), centers, response
    )
    return energy * reference / predicted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        default="outputs/high_energy_tot_dense/event_reconstruction.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/high_energy_tot_dense/event_correction_study",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.events)
    rows: list[dict[str, float | int]] = []
    for run, group in events.groupby("run", sort=True):
        quality = group[
            (group["rejection"] == 0)
            & (group["eventwise_valid"] == 1)
            & (group["cog_valid"] == 1)
        ].copy()
        training = quality[quality["training"] == 1].copy()
        validation = quality[quality["training"] == 0].copy()
        if len(training) < 500 or len(validation) < 500:
            continue
        beam = float(group["beam_energy_gev"].iloc[0])
        base_training = training["energy_local_energy_holdout_gev"].to_numpy()
        base_validation = validation["energy_local_energy_holdout_gev"].to_numpy()

        alpha, alpha_scale = optimize_neighbor_weight(training)
        alpha_training = alpha_scale * (
            base_training
            + (alpha - 1.0) * training["neighbor_energy_gev"].to_numpy()
        )
        alpha_validation = alpha_scale * (
            base_validation
            + (alpha - 1.0) * validation["neighbor_energy_gev"].to_numpy()
        )

        position_center, position_coefficients = train_position_model(
            training, base_training, beam
        )
        position_validation = position_correct(
            validation, base_validation, position_center, position_coefficients
        )
        time_centers, time_response, time_reference = train_time_model(
            training, base_training
        )
        time_validation = time_correct(
            validation,
            base_validation,
            time_centers,
            time_response,
            time_reference,
        )
        combined_center, combined_coefficients = train_position_model(
            training, alpha_training, beam
        )
        combined_training = position_correct(
            training,
            alpha_training,
            combined_center,
            combined_coefficients,
        )
        combined_validation = position_correct(
            validation,
            alpha_validation,
            combined_center,
            combined_coefficients,
        )
        combined_time_centers, combined_time_response, combined_time_reference = (
            train_time_model(training, combined_training)
        )
        combined_time_validation = time_correct(
            validation,
            combined_validation,
            combined_time_centers,
            combined_time_response,
            combined_time_reference,
        )

        base_fit = fit_resolution(base_validation)
        alpha_fit = fit_resolution(alpha_validation)
        position_fit = fit_resolution(position_validation)
        time_fit = fit_resolution(time_validation)
        combined_fit = fit_resolution(combined_validation)
        combined_time_fit = fit_resolution(combined_time_validation)
        rows.append(
            {
                "run": int(run),
                "beam_energy_gev": beam,
                "training_events": len(training),
                "validation_events": len(validation),
                "neighbor_alpha": alpha,
                "neighbor_scale": alpha_scale,
                "base_resolution": base_fit[0],
                "neighbor_weighted_resolution": alpha_fit[0],
                "position_corrected_resolution": position_fit[0],
                "time_corrected_resolution": time_fit[0],
                "combined_resolution": combined_fit[0],
                "combined_time_resolution": combined_time_fit[0],
                "base_mean_gev": base_fit[1],
                "neighbor_weighted_mean_gev": alpha_fit[1],
                "position_corrected_mean_gev": position_fit[1],
                "time_corrected_mean_gev": time_fit[1],
                "combined_mean_gev": combined_fit[1],
                "combined_time_mean_gev": combined_time_fit[1],
                "time_peak_to_peak_fraction": (
                    (float(np.max(time_response)) - float(np.min(time_response)))
                    / time_reference
                ),
                "cog_center_x": position_center[0],
                "cog_center_y": position_center[1],
                "position_constant": position_coefficients[0],
                "position_x": position_coefficients[1],
                "position_y": position_coefficients[2],
                "position_x2": position_coefficients[3],
                "position_y2": position_coefficients[4],
                "position_xy": position_coefficients[5],
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(output / "event_correction_results.csv", index=False)

    figure, axes = plt.subplots(2, 1, figsize=(10, 9), constrained_layout=True)
    energy = result["beam_energy_gev"].to_numpy()
    for column, label, style in (
        ("base_resolution", "Uncorrected", "o-"),
        ("neighbor_weighted_resolution", "Neighbor weighted", "s-"),
        ("position_corrected_resolution", "COG response corrected", "^-"),
        ("time_corrected_resolution", "Time response corrected", "v-"),
        ("combined_resolution", "Neighbor + COG response", "d-"),
        ("combined_time_resolution", "Neighbor + COG + time", "p-"),
    ):
        axes[0].plot(energy, 100.0 * result[column].to_numpy(), style, label=label)
    axes[0].set_ylabel("Validation Gaussian-core resolution [%]")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(energy, result["neighbor_alpha"].to_numpy(), "o-")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Beam energy [GeV]")
    axes[1].set_ylabel("Training-optimized neighbor weight")
    axes[1].grid(alpha=0.25)
    figure.savefig(output / "event_correction_summary.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
