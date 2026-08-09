#!/usr/bin/env python3
"""Plot robust phase-template weights and smoothness diagnostics."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/desy-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/phase_scan_template_validation"),
    )
    return parser.parse_args()


def load_phase_weights(path: Path) -> tuple[FloatArray, FloatArray]:
    weight_sum = np.zeros((25, 16), dtype=np.float64)
    downweighted_sum = np.zeros((25, 16), dtype=np.float64)
    channel_count = np.zeros((25, 16), dtype=np.float64)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            crystal = int(row["crystal"])
            phase = int(row["original_phase"])
            weight_sum[crystal, phase] += float(row["mean_robust_weight"])
            downweighted_sum[crystal, phase] += int(row["downweighted_bins"])
            channel_count[crystal, phase] += 1.0
    if np.any(channel_count != 16.0):
        raise ValueError("phase-weight table does not contain 16 SiPMs per cell")
    mean_weight = weight_sum / channel_count
    downweighted_fraction = downweighted_sum / (channel_count * 20.0)
    return mean_weight, downweighted_fraction


def load_roughness(path: Path) -> tuple[FloatArray, FloatArray]:
    raw: list[float] = []
    smooth: list[float] = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            raw.append(float(row["roughness_raw"]))
            smooth.append(float(row["roughness_smooth"]))
    return (
        np.asarray(raw, dtype=np.float64),
        np.asarray(smooth, dtype=np.float64),
    )


def add_heatmap(
    axis: plt.Axes,
    values: FloatArray,
    title: str,
    colorbar_label: str,
    minimum: float,
    maximum: float,
) -> None:
    image = axis.imshow(
        values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=minimum,
        vmax=maximum,
        cmap="viridis",
    )
    axis.set_title(title)
    axis.set_xlabel("Original phase index")
    axis.set_ylabel("Crystal")
    axis.set_xticks(np.arange(16))
    axis.set_yticks(np.arange(0, 25, 2))
    colorbar = axis.figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label(colorbar_label)


def main() -> None:
    args = parse_args()
    mean_weight, downweighted_fraction = load_phase_weights(
        args.input / "phase_template_weight_summary.csv"
    )
    raw_roughness, smooth_roughness = load_roughness(
        args.input / "template_channel_calibration.csv"
    )

    figure, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    add_heatmap(
        axes[0, 0],
        mean_weight,
        "Mean robust weight by crystal and original phase",
        "Mean weight",
        0.0,
        1.0,
    )
    add_heatmap(
        axes[0, 1],
        downweighted_fraction,
        "Fraction of fine bins downweighted",
        "Fraction",
        0.0,
        max(0.5, float(np.max(downweighted_fraction))),
    )

    phases = np.arange(16)
    axes[1, 0].errorbar(
        phases,
        np.mean(mean_weight, axis=0),
        yerr=np.std(mean_weight, axis=0),
        marker="o",
        capsize=3,
    )
    axes[1, 0].set_xlabel("Original phase index")
    axes[1, 0].set_ylabel("Robust weight (crystal mean +/- RMS)")
    axes[1, 0].set_title("Phase 6 is the dominant coarse-wrap artifact")
    axes[1, 0].set_xticks(phases)
    axes[1, 0].set_ylim(0.0, 1.05)
    axes[1, 0].grid(alpha=0.25)

    finite = (
        np.isfinite(raw_roughness)
        & np.isfinite(smooth_roughness)
        & (raw_roughness > 0.0)
        & (smooth_roughness > 0.0)
    )
    axes[1, 1].scatter(
        raw_roughness[finite], smooth_roughness[finite], s=14, alpha=0.65
    )
    limits = [
        float(min(np.min(raw_roughness[finite]), np.min(smooth_roughness[finite]))),
        float(max(np.max(raw_roughness[finite]), np.max(smooth_roughness[finite]))),
    ]
    axes[1, 1].plot(limits, limits, linestyle="--", color="black")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlim(limits)
    axes[1, 1].set_ylim(limits)
    axes[1, 1].set_xlabel("Raw normalized curvature")
    axes[1, 1].set_ylabel("Robust-template normalized curvature")
    axes[1, 1].set_title("Smoothing reduction for all 400 channels")
    axes[1, 1].grid(alpha=0.25, which="both")

    figure.suptitle("Phase-scan template extraction diagnostics", fontsize=16)
    figure.tight_layout()
    output_base = args.input / "plots" / "phase_template_smoothing_diagnostics"
    figure.savefig(output_base.with_suffix(".png"), dpi=180)
    figure.savefig(output_base.with_suffix(".pdf"))
    plt.close(figure)

    phase_six = float(np.mean(mean_weight[:, 6]))
    other = float(np.mean(np.delete(mean_weight, 6, axis=1)))
    print(
        f"Mean robust weight: phase 6 = {phase_six:.4f}, "
        f"other phases = {other:.4f}"
    )


if __name__ == "__main__":
    main()
