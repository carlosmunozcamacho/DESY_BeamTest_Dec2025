#!/usr/bin/env python3
"""Evaluate the December H2GCROC dynamic range and resolution projections.

The script is deliberately read-only with respect to established analysis
products.  It reads the frozen December ToT calibration, Run-430 pedestal
noise validation, and final 1--5 GeV resolution table, then writes an isolated
set of CSV and figure products under ``outputs/dec_dynamic_range``.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator


# The PDF figures are intended to occupy one portrait report page.  Use fonts
# that remain readable after a wide two-panel canvas is scaled to text width.
plt.rcParams.update(
    {
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 12.0,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.0,
    }
)


CURRENT_BEAM_RANGE_GEV = 6.111581112
OBSERVED_CODE_RANGE_GEV = 6.099917
TARGET_18_GEV = 18.0
TARGET_20_GEV = 20.0
NEIGHBOR_FRACTION = 0.2173951113
NOMINAL_TOT_CODE = 4095.0
OBSERVED_UPPER_CODE = 4088.0
# The detector uses 9 mm^2 SiPMs.  The H2GCROC3 characterization quotes
# approximately 20 fC ENC in calibration/high-gain mode and 35 fC in
# physics/low-gain mode for that active area, hence 35/20 = 1.75.  This is an
# illustrative mode-change proxy, not a prediction for a particular register
# setting on the December board.
SIPM_AREA_MM2 = 9.0
ENC_CALIBRATION_FC_9MM2 = 20.0
ENC_PHYSICS_FC_9MM2 = 35.0
ENC_SCALE_9MM2 = ENC_PHYSICS_FC_9MM2 / ENC_CALIBRATION_FC_9MM2
FIXED_CODE_SCALE_20GEV = TARGET_20_GEV / CURRENT_BEAM_RANGE_GEV


@dataclass(frozen=True)
class ResolutionPoint:
    run: int
    energy: float
    resolution: float
    error: float


DISCRETE_REFERENCE = (
    ResolutionPoint(-1, 1.0, 0.0504164, 0.00156839),
    ResolutionPoint(-1, 2.0, 0.0304726, 0.000853231),
    ResolutionPoint(-1, 3.0, 0.0226759, 0.000502732),
    ResolutionPoint(-1, 4.0, 0.0177265, 0.000434440),
    ResolutionPoint(-1, 5.0, 0.0153133, 0.000386697),
)


@dataclass(frozen=True)
class CalibrationNode:
    tot: float
    energy: float
    derivative: float


@dataclass(frozen=True)
class ResponseCorrection:
    center: float
    scale: float
    c0: float
    c1: float
    c2: float


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_final_resolution(path: Path) -> list[ResolutionPoint]:
    points: list[ResolutionPoint] = []
    for row in read_csv(path):
        if row["fit_valid"] != "1":
            continue
        points.append(
            ResolutionPoint(
                run=int(row["run"]),
                energy=float(row["beam_energy_gev"]),
                resolution=float(row["resolution"]),
                error=float(row["resolution_error"]),
            )
        )
    return sorted(points, key=lambda point: point.energy)


def read_lockbox_noise(path: Path) -> tuple[float, float]:
    for row in read_csv(path):
        if row["variant"] == "strict_block_time":
            return float(row["lockbox_rms_before"]), float(
                row["lockbox_rms_after"]
            )
    raise RuntimeError(f"strict_block_time is missing from {path}")


def read_energy_scale(path: Path) -> float:
    for row in read_csv(path):
        if row["variant"] == "baseline":
            return float(row["gev_per_signal"])
    raise RuntimeError(f"baseline is missing from {path}")


def read_quantization_variance(path: Path) -> tuple[float, float, float]:
    """Return central, neighbor, and total variance in signal-unit squared."""

    central = 0.0
    neighbor = 0.0
    for row in read_csv(path):
        samples = int(row["window_end"]) - int(row["window_start"]) + 1
        weight = float(row["weight"])
        # One ideal ADC code has variance Delta^2/12.  The mean of the three
        # pedestal samples is subtracted once for every integrated sample.
        channel_variance = weight * weight * (
            samples / 12.0 + samples * samples / (3.0 * 12.0)
        )
        if int(row["crystal"]) == 12:
            central += channel_variance
        else:
            neighbor += channel_variance
    return central, neighbor, central + neighbor


def fit_resolution_model(
    points: Sequence[ResolutionPoint], noise_gev: float
) -> tuple[float, float, float]:
    """Fit R^2 = A^2 + B^2/E + N^2/E^2 with N fixed.

    Squared resolutions make A^2 and B^2 linear parameters.  Their weights
    are propagated from the measured resolution uncertainties.
    """

    energy = np.asarray([point.energy for point in points], dtype=float)
    resolution = np.asarray([point.resolution for point in points], dtype=float)
    error = np.asarray([point.error for point in points], dtype=float)
    response = resolution * resolution - (noise_gev / energy) ** 2
    response_error = 2.0 * resolution * error
    design = np.column_stack((np.ones_like(energy), 1.0 / energy))
    weight = np.diag(1.0 / response_error**2)
    covariance = np.linalg.inv(design.T @ weight @ design)
    coefficient = covariance @ design.T @ weight @ response
    a = math.sqrt(max(0.0, float(coefficient[0])))
    b = math.sqrt(max(0.0, float(coefficient[1])))
    prediction = resolution_model(energy, a, b, noise_gev, 1.0)
    chi2 = float(np.sum(((prediction - resolution) / error) ** 2))
    return a, b, chi2


def resolution_model(
    energy: np.ndarray | float,
    constant: float,
    stochastic: float,
    noise_gev: float,
    noise_scale: float,
) -> np.ndarray:
    values = np.asarray(energy, dtype=float)
    return np.sqrt(
        constant * constant
        + stochastic * stochastic / values
        + (noise_scale * noise_gev / values) ** 2
    )


def load_calibration(
    nodes_path: Path, response_path: Path
) -> tuple[dict[int, list[CalibrationNode]], dict[int, ResponseCorrection]]:
    nodes: dict[int, list[CalibrationNode]] = {}
    for row in read_csv(nodes_path):
        if int(row["phase_aware"]) != 0 or int(row["requested_nodes"]) != 8:
            continue
        sipm = int(row["sipm"])
        nodes.setdefault(sipm, []).append(
            CalibrationNode(
                tot=float(row["tot_node"]),
                energy=float(row["energy_per_sipm_gev"]),
                derivative=float(row["derivative_gev_per_tot"]),
            )
        )
    for values in nodes.values():
        values.sort(key=lambda node: node.tot)

    response: dict[int, ResponseCorrection] = {}
    for row in read_csv(response_path):
        if int(row["phase_aware"]) != 0 or int(row["requested_nodes"]) != 8:
            continue
        response[int(row["sipm"])] = ResponseCorrection(
            center=float(row["response_center"]),
            scale=float(row["response_scale"]),
            c0=float(row["response_c0"]),
            c1=float(row["response_c1"]),
            c2=float(row["response_c2"]),
        )
    return nodes, response


def evaluate_base(nodes: Sequence[CalibrationNode], raw_tot: float) -> float:
    if raw_tot <= nodes[0].tot:
        return nodes[0].energy + nodes[0].derivative * (raw_tot - nodes[0].tot)
    if raw_tot >= nodes[-1].tot:
        return nodes[-1].energy + nodes[-1].derivative * (
            raw_tot - nodes[-1].tot
        )
    for left, right in zip(nodes[:-1], nodes[1:]):
        if raw_tot > right.tot:
            continue
        width = right.tot - left.tot
        t = (raw_tot - left.tot) / width
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        return (
            h00 * left.energy
            + h10 * width * left.derivative
            + h01 * right.energy
            + h11 * width * right.derivative
        )
    raise RuntimeError("failed to identify PCHIP interval")


def evaluate_calibration(
    nodes: Sequence[CalibrationNode],
    response: ResponseCorrection,
    raw_tot: float,
) -> float:
    base = evaluate_base(nodes, raw_tot)
    z = (base - response.center) / response.scale
    return response.c0 + response.c1 * z + response.c2 * z * z


def style_axis(axis: plt.Axes) -> None:
    axis.tick_params(which="both", direction="in", top=True, right=True)
    axis.tick_params(which="major", length=7)
    axis.tick_params(which="minor", length=4)
    axis.xaxis.set_minor_locator(AutoMinorLocator())
    axis.yaxis.set_minor_locator(AutoMinorLocator())


def requirement_edges(energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lower = np.sqrt((2.0 / np.sqrt(energy)) ** 2 + 1.0**2)
    upper = np.sqrt((3.0 / np.sqrt(energy)) ** 2 + 2.0**2)
    return lower, upper


def plot_resolution_projection(
    output: Path,
    points: Sequence[ResolutionPoint],
    constant: float,
    stochastic: float,
    noise_gev: float,
    corrected_noise_gev: float,
) -> None:
    figure, axes = plt.subplots(
        1, 2, figsize=(14.4, 7.2), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    measured_energy = np.asarray([point.energy for point in points])
    measured_resolution = 100.0 * np.asarray(
        [point.resolution for point in points]
    )
    measured_error = 100.0 * np.asarray([point.error for point in points])
    discrete_energy = np.asarray([point.energy for point in DISCRETE_REFERENCE])
    discrete_resolution = 100.0 * np.asarray(
        [point.resolution for point in DISCRETE_REFERENCE]
    )
    discrete_error = 100.0 * np.asarray(
        [point.error for point in DISCRETE_REFERENCE]
    )

    for axis, maximum in zip(axes, (6.0, 20.4)):
        energy = np.linspace(0.55 if maximum < 10 else 0.8, maximum, 900)
        lower, upper = requirement_edges(energy)
        axis.fill_between(
            energy,
            lower,
            upper,
            color="#b9f3f4",
            edgecolor="#00a8b5",
            linewidth=0.9,
            alpha=0.78,
            label=r"$(2$--$3\%)/\sqrt{E}\oplus(1$--$2\%)$",
            zorder=0,
        )

        current = 100.0 * resolution_model(
            energy, constant, stochastic, noise_gev, 1.0
        )
        current_corrected = 100.0 * resolution_model(
            energy, constant, stochastic, corrected_noise_gev, 1.0
        )
        mode_uncorrected = 100.0 * resolution_model(
            energy, constant, stochastic, noise_gev, ENC_SCALE_9MM2
        )
        mode_corrected = 100.0 * resolution_model(
            energy, constant, stochastic, corrected_noise_gev, ENC_SCALE_9MM2
        )
        fixed_uncorrected = 100.0 * resolution_model(
            energy, constant, stochastic, noise_gev, FIXED_CODE_SCALE_20GEV
        )
        fixed_corrected = 100.0 * resolution_model(
            energy,
            constant,
            stochastic,
            corrected_noise_gev,
            FIXED_CODE_SCALE_20GEV,
        )

        axis.plot(
            energy,
            current,
            color="#0b32b8",
            linewidth=2.2,
            label="Current-range fit",
            zorder=3,
        )
        axis.plot(
            energy,
            current_corrected,
            color="#278f7a",
            linewidth=1.7,
            linestyle=":",
            label="Current range + common-noise correction",
            zorder=3,
        )
        axis.fill_between(
            energy,
            mode_corrected,
            mode_uncorrected,
            color="#f4b942",
            alpha=0.30,
            edgecolor="#b87700",
            linewidth=0.8,
            label=r"20 GeV: 9 mm$^2$ mode proxy ($k_N=1.75$)",
            zorder=2,
        )
        axis.plot(
            energy,
            mode_corrected,
            color="#b87700",
            linewidth=1.7,
            linestyle="-",
            zorder=3,
        )
        axis.plot(
            energy,
            mode_uncorrected,
            color="#b87700",
            linewidth=1.5,
            linestyle="--",
            zorder=3,
        )
        axis.fill_between(
            energy,
            fixed_corrected,
            fixed_uncorrected,
            color="#ef8a62",
            alpha=0.20,
            edgecolor="#a50f15",
            linewidth=0.8,
            label=r"20 GeV: fixed-code stress test ($k_N=3.27$)",
            zorder=2,
        )
        axis.plot(
            energy,
            fixed_corrected,
            color="#a50f15",
            linewidth=1.7,
            linestyle="-",
            zorder=3,
        )
        axis.plot(
            energy,
            fixed_uncorrected,
            color="#a50f15",
            linewidth=1.5,
            linestyle="--",
            zorder=3,
        )
        axis.errorbar(
            measured_energy,
            measured_resolution,
            yerr=measured_error,
            color="#001dcc",
            marker="o",
            markersize=5.5,
            linewidth=1.2,
            capsize=3,
            linestyle="none",
            label="December data",
            zorder=5,
        )
        axis.errorbar(
            discrete_energy,
            discrete_resolution,
            yerr=discrete_error,
            color="#d7301f",
            marker="^",
            markersize=6.0,
            linewidth=1.1,
            capsize=3,
            linestyle="none",
            label="Discrete electronics",
            zorder=5,
        )
        axis.set_xlim(0.55 if maximum < 10 else 0.8, maximum)
        axis.set_ylim(0.7, 6.5)
        axis.set_xlabel(r"Beam energy $E$ [GeV]")
        style_axis(axis)

    axes[0].set_ylabel(r"Energy resolution $\sigma/E$ [\%]")
    axes[0].set_title("Measured 1--5 GeV region")
    axes[1].set_title("Projection to the enlarged dynamic range")
    axes[1].axvline(
        CURRENT_BEAM_RANGE_GEV,
        color="0.35",
        linestyle=":",
        linewidth=1.4,
        label="Current estimated endpoint",
    )
    axes[1].axvline(TARGET_20_GEV, color="#a50f15", linestyle=":", linewidth=1.1)
    axes[1].text(
        CURRENT_BEAM_RANGE_GEV + 0.18,
        6.22,
        "6.11",
        color="0.30",
        fontsize=9,
        rotation=90,
        va="top",
    )
    axes[1].text(20.18, 6.22, "20", color="#a50f15", fontsize=9, rotation=90, va="top", ha="right")

    handles, labels = axes[1].get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    legend_labels = [
        "December data",
        "Discrete electronics",
        "Current-range fit",
        "Current range + common-noise correction",
        r"20 GeV: 9 mm$^2$ mode proxy ($k_N=1.75$)",
        r"20 GeV: fixed-code stress test ($k_N=3.27$)",
        r"$(2$--$3\%)/\sqrt{E}\oplus(1$--$2\%)$",
        "Current estimated endpoint",
    ]
    axes[1].legend(
        [label_to_handle[label] for label in legend_labels],
        legend_labels,
        loc="upper right",
        fontsize=8.2,
        ncol=2,
        frameon=True,
        framealpha=0.96,
    )
    figure.suptitle(
        "December H2GCROC resolution: measured response and dynamic-range projections",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"resolution_projection_18_20gev.{suffix}", dpi=220)
    plt.close(figure)


def plot_tot_endpoint(
    output: Path,
    nodes: dict[int, list[CalibrationNode]],
    response: dict[int, ResponseCorrection],
) -> tuple[int, list[tuple[int, float, float, float]]]:
    endpoint_rows: list[tuple[int, float, float, float]] = []
    for sipm in sorted(nodes):
        endpoint_4088 = evaluate_calibration(
            nodes[sipm], response[sipm], OBSERVED_UPPER_CODE
        )
        endpoint_4095 = evaluate_calibration(
            nodes[sipm], response[sipm], NOMINAL_TOT_CODE
        )
        beam_endpoint = 16.0 * endpoint_4095 / (1.0 - NEIGHBOR_FRACTION)
        endpoint_rows.append((sipm, endpoint_4088, endpoint_4095, beam_endpoint))
    limiting = min(endpoint_rows, key=lambda row: row[2])[0]

    figure, (axis, bars) = plt.subplots(
        1, 2, figsize=(14.4, 7.0), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    palette = plt.get_cmap("tab20")
    for sipm in sorted(nodes):
        values = nodes[sipm]
        support = np.linspace(values[0].tot, values[-1].tot, 240)
        extrapolation = np.linspace(values[-1].tot, NOMINAL_TOT_CODE, 130)
        color = "#c51b2d" if sipm == limiting else palette(sipm)
        alpha = 1.0 if sipm == limiting else 0.55
        linewidth = 3.0 if sipm == limiting else 1.15
        axis.plot(
            support,
            [evaluate_calibration(values, response[sipm], x) for x in support],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
        )
        axis.plot(
            extrapolation,
            [
                evaluate_calibration(values, response[sipm], x)
                for x in extrapolation
            ],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            linestyle="--",
        )
        if sipm == limiting:
            axis.scatter(
                [node.tot for node in values],
                [evaluate_calibration(values, response[sipm], node.tot) for node in values],
                color=color,
                edgecolor="white",
                linewidth=0.7,
                s=34,
                zorder=6,
                label=f"Limiting channel: crystal 12, SiPM {sipm}",
            )

    axis.axvline(
        OBSERVED_UPPER_CODE,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label="Observed upper code 4088",
    )
    axis.set_xlim(800, 4150)
    axis.set_ylim(0.055, 0.385)
    axis.set_xlabel("Raw ToT code")
    axis.set_ylabel("Calibrated energy per SiPM [GeV]")
    axis.set_title("Per-channel calibration and endpoint extrapolation")
    style_axis(axis)
    secondary = axis.secondary_yaxis(
        "right",
        functions=(
            lambda value: 16.0 * value / (1.0 - NEIGHBOR_FRACTION),
            lambda value: value * (1.0 - NEIGHBOR_FRACTION) / 16.0,
        ),
    )
    secondary.set_ylabel("Beam-equivalent energy [GeV]")
    axis.legend(loc="upper left", fontsize=10, framealpha=0.96)

    sipms = np.asarray([row[0] for row in endpoint_rows])
    beam_endpoints = np.asarray([row[3] for row in endpoint_rows])
    bar_colors = ["#c51b2d" if sipm == limiting else "#5c88c4" for sipm in sipms]
    bars.bar(sipms, beam_endpoints, color=bar_colors, edgecolor="black", linewidth=0.45)
    bars.axhline(
        CURRENT_BEAM_RANGE_GEV,
        color="#c51b2d",
        linestyle="--",
        linewidth=1.4,
        label=f"First-channel endpoint: {CURRENT_BEAM_RANGE_GEV:.2f} GeV",
    )
    bars.set_xlabel("Crystal-12 SiPM")
    bars.set_ylabel("Beam-equivalent endpoint at code 4095 [GeV]")
    bars.set_title("Channel-by-channel endpoint")
    bars.set_xticks(sipms)
    bars.set_ylim(5.8, max(7.6, 1.05 * float(np.max(beam_endpoints))))
    bars.legend(loc="upper left", fontsize=10, framealpha=0.96)
    style_axis(bars)
    bars.xaxis.set_minor_locator(AutoMinorLocator(1))

    figure.suptitle(
        "December dense ToT calibration and conservative first-channel range",
        fontsize=15,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"tot_dynamic_range_endpoint.{suffix}", dpi=220)
    plt.close(figure)
    return limiting, endpoint_rows


def write_resolution_csv(
    path: Path,
    points: Sequence[ResolutionPoint],
    constant: float,
    stochastic: float,
    noise_gev: float,
    corrected_noise_gev: float,
) -> None:
    measured = {point.energy: point for point in points}
    discrete = {point.energy: point for point in DISCRETE_REFERENCE}
    energies = sorted(set([point.energy for point in points] + [6.0, 10.0, 18.0, 20.0]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "beam_energy_gev",
            "measured_resolution",
            "measured_resolution_error",
            "discrete_resolution",
            "discrete_resolution_error",
            "current_fit_uncorrected",
            "current_fit_common_mode",
            "mode_9mm2_k1p75_uncorrected",
            "mode_9mm2_k1p75_common_mode",
            "fixed_code_k3p272_uncorrected",
            "fixed_code_k3p272_common_mode",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for energy in energies:
            point = measured.get(energy)
            discrete_point = discrete.get(energy)
            row: dict[str, float | str] = {
                "beam_energy_gev": energy,
                "measured_resolution": "" if point is None else point.resolution,
                "measured_resolution_error": "" if point is None else point.error,
                "discrete_resolution": (
                    "" if discrete_point is None else discrete_point.resolution
                ),
                "discrete_resolution_error": (
                    "" if discrete_point is None else discrete_point.error
                ),
                "current_fit_uncorrected": float(
                    resolution_model(energy, constant, stochastic, noise_gev, 1.0)
                ),
                "current_fit_common_mode": float(
                    resolution_model(
                        energy, constant, stochastic, corrected_noise_gev, 1.0
                    )
                ),
                "mode_9mm2_k1p75_uncorrected": float(
                    resolution_model(
                        energy, constant, stochastic, noise_gev, ENC_SCALE_9MM2
                    )
                ),
                "mode_9mm2_k1p75_common_mode": float(
                    resolution_model(
                        energy,
                        constant,
                        stochastic,
                        corrected_noise_gev,
                        ENC_SCALE_9MM2,
                    )
                ),
                "fixed_code_k3p272_uncorrected": float(
                    resolution_model(
                        energy,
                        constant,
                        stochastic,
                        noise_gev,
                        FIXED_CODE_SCALE_20GEV,
                    )
                ),
                "fixed_code_k3p272_common_mode": float(
                    resolution_model(
                        energy,
                        constant,
                        stochastic,
                        corrected_noise_gev,
                        FIXED_CODE_SCALE_20GEV,
                    )
                ),
            }
            writer.writerow(row)


def write_endpoint_csv(
    path: Path, endpoint_rows: Iterable[tuple[int, float, float, float]]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sipm",
                "energy_per_sipm_at_4088_gev",
                "energy_per_sipm_at_4095_gev",
                "beam_equivalent_endpoint_4095_gev",
            ]
        )
        writer.writerows(endpoint_rows)


def write_summary(
    path: Path,
    limiting: int,
    endpoint_rows: Sequence[tuple[int, float, float, float]],
    pedestal_rms: float,
    corrected_rms: float,
    energy_scale: float,
    quantization_rms_gev: float,
    constant: float,
    stochastic: float,
    chi2: float,
    points: Sequence[ResolutionPoint],
) -> None:
    endpoint = next(row for row in endpoint_rows if row[0] == limiting)
    noise_gev = pedestal_rms * energy_scale
    corrected_noise_gev = corrected_rms * energy_scale
    gain_18 = CURRENT_BEAM_RANGE_GEV / TARGET_18_GEV
    gain_20 = CURRENT_BEAM_RANGE_GEV / TARGET_20_GEV
    one_gev = next(point for point in points if math.isclose(point.energy, 1.0))
    values = {
        "mode_uncorrected": float(
            resolution_model(1.0, constant, stochastic, noise_gev, ENC_SCALE_9MM2)
        ),
        "mode_common_mode": float(
            resolution_model(
                1.0, constant, stochastic, corrected_noise_gev, ENC_SCALE_9MM2
            )
        ),
        "fixed20_uncorrected": float(
            resolution_model(
                1.0, constant, stochastic, noise_gev, FIXED_CODE_SCALE_20GEV
            )
        ),
        "fixed20_common_mode": float(
            resolution_model(
                1.0,
                constant,
                stochastic,
                corrected_noise_gev,
                FIXED_CODE_SCALE_20GEV,
            )
        ),
    }
    with path.open("w", encoding="utf-8") as handle:
        handle.write("December H2GCROC dynamic-range projection\n")
        handle.write("===========================================\n\n")
        handle.write(f"Limiting central SiPM: {limiting}\n")
        handle.write(f"Per-SiPM endpoint at code 4088: {endpoint[1]:.12f} GeV\n")
        handle.write(f"Per-SiPM endpoint at code 4095: {endpoint[2]:.12f} GeV\n")
        handle.write(f"Observed-code beam endpoint: {OBSERVED_CODE_RANGE_GEV:.6f} GeV\n")
        handle.write(f"Nominal-code beam endpoint: {CURRENT_BEAM_RANGE_GEV:.9f} GeV\n")
        handle.write(f"18 GeV signal factor: {gain_18:.9f} (range factor {1.0/gain_18:.6f})\n")
        handle.write(f"20 GeV signal factor: {gain_20:.9f} (range factor {1.0/gain_20:.6f})\n\n")
        handle.write(f"Run-430 lockbox pedestal RMS: {pedestal_rms:.6f} signal units\n")
        handle.write(f"Run-430 corrected lockbox RMS: {corrected_rms:.6f} signal units\n")
        handle.write(f"Energy scale: {energy_scale:.12g} GeV/signal unit\n")
        handle.write(f"Pedestal-noise energy RMS: {1000.0*noise_gev:.6f} MeV\n")
        handle.write(
            "Common-mode-corrected pedestal-noise energy RMS: "
            f"{1000.0*corrected_noise_gev:.6f} MeV\n"
        )
        handle.write(f"9 mm2 mode proxy k_N: {ENC_SCALE_9MM2:.9f}\n")
        handle.write(
            "9 mm2 mode-proxy noise at new setting: "
            f"{1000.0*ENC_SCALE_9MM2*noise_gev:.6f} MeV uncorrected, "
            f"{1000.0*ENC_SCALE_9MM2*corrected_noise_gev:.6f} MeV common-mode corrected\n"
        )
        handle.write(f"Fixed-code 20 GeV k_N: {FIXED_CODE_SCALE_20GEV:.9f}\n")
        handle.write(
            "Fixed-code noise at new setting: "
            f"{1000.0*FIXED_CODE_SCALE_20GEV*noise_gev:.6f} MeV uncorrected, "
            f"{1000.0*FIXED_CODE_SCALE_20GEV*corrected_noise_gev:.6f} MeV common-mode corrected\n"
        )
        handle.write(f"Ideal 10-bit quantization RMS now: {1000.0*quantization_rms_gev:.6f} MeV\n")
        handle.write(f"Ideal quantization RMS at 18 GeV range: {1000.0*quantization_rms_gev/gain_18:.6f} MeV\n")
        handle.write(f"Ideal quantization RMS at 20 GeV range: {1000.0*quantization_rms_gev/gain_20:.6f} MeV\n\n")
        handle.write(f"Resolution fit A: {100.0*constant:.6f}%\n")
        handle.write(f"Resolution fit B: {100.0*stochastic:.6f}% sqrt(GeV)\n")
        handle.write(f"Resolution fit chi2/ndf: {chi2:.6f}/{len(points)-2}\n")
        handle.write(f"Measured final Run-411 resolution: {100.0*one_gev.resolution:.6f}%\n")
        handle.write(
            "Projected 1 GeV 9 mm2 mode proxy: "
            f"{100.0*values['mode_common_mode']:.6f}% common-mode corrected, "
            f"{100.0*values['mode_uncorrected']:.6f}% uncorrected\n"
        )
        handle.write(
            "Projected 1 GeV fixed-code 20 GeV stress test: "
            f"{100.0*values['fixed20_common_mode']:.6f}% common-mode corrected, "
            f"{100.0*values['fixed20_uncorrected']:.6f}% uncorrected\n"
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="repository root (default: inferred from script path)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output directory (default: ROOT/outputs/dec_dynamic_range)",
    )
    return parser.parse_args()


def main() -> None:
    options = parse_arguments()
    root = options.root.resolve()
    output = (
        options.output.resolve()
        if options.output is not None
        else root / "outputs" / "dec_dynamic_range"
    )
    output.mkdir(parents=True, exist_ok=True)

    final_resolution = root / (
        "outputs/high_energy_tot_dense_regularized_eval/cluster_response_v2/"
        "plots/cluster_corrected_energy_summary_large_plus_adc1_validation_v3.csv"
    )
    validation = root / (
        "outputs/run411_common_mode_correction/run430_model_validation.csv"
    )
    fit_results = root / "outputs/run411_common_mode_correction/run411_fit_results.csv"
    channel_weights = root / (
        "outputs/run411_common_mode_correction/cache_run430/cluster_channels.csv"
    )
    calibration_nodes = root / (
        "outputs/high_energy_tot_dense_regularized_eval/"
        "dense_tot_calibration_nodes.csv"
    )
    response_correction = root / (
        "outputs/high_energy_tot_dense_regularized_eval/"
        "dense_tot_channel_calibration.csv"
    )

    points = read_final_resolution(final_resolution)
    pedestal_rms, corrected_rms = read_lockbox_noise(validation)
    energy_scale = read_energy_scale(fit_results)
    noise_gev = pedestal_rms * energy_scale
    corrected_noise_gev = corrected_rms * energy_scale
    central_qvar, neighbor_qvar, total_qvar = read_quantization_variance(
        channel_weights
    )
    del central_qvar, neighbor_qvar
    quantization_rms_gev = math.sqrt(total_qvar) * energy_scale
    constant, stochastic, chi2 = fit_resolution_model(points, noise_gev)

    nodes, response = load_calibration(calibration_nodes, response_correction)
    limiting, endpoint_rows = plot_tot_endpoint(output, nodes, response)
    if limiting != 5:
        raise RuntimeError(f"expected limiting SiPM 5, found {limiting}")
    limiting_row = next(row for row in endpoint_rows if row[0] == limiting)
    if not math.isclose(limiting_row[2], 0.298934578501, rel_tol=2.0e-10):
        raise RuntimeError("limiting-channel endpoint does not reproduce the frozen value")

    plot_resolution_projection(
        output,
        points,
        constant,
        stochastic,
        noise_gev,
        corrected_noise_gev,
    )
    write_resolution_csv(
        output / "resolution_projection.csv",
        points,
        constant,
        stochastic,
        noise_gev,
        corrected_noise_gev,
    )
    write_endpoint_csv(output / "tot_channel_endpoints.csv", endpoint_rows)
    write_summary(
        output / "summary.txt",
        limiting,
        endpoint_rows,
        pedestal_rms,
        corrected_rms,
        energy_scale,
        quantization_rms_gev,
        constant,
        stochastic,
        chi2,
        points,
    )


if __name__ == "__main__":
    main()
