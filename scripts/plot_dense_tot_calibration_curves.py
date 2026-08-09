#!/usr/bin/env python3
"""Plot the selected dense ToT calibration curves without event clouds."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nodes",
        default="outputs/high_energy_tot_dense/dense_tot_calibration_nodes.csv",
    )
    parser.add_argument(
        "--closure-nodes",
        default=(
            "outputs/high_energy_tot_dense/"
            "dense_tot_response_closure_nodes.csv"
        ),
    )
    parser.add_argument(
        "--output",
        default=(
            "outputs/high_energy_tot_dense/plots/"
            "dense_tot_calibration_curves_only"
        ),
    )
    return parser.parse_args()


def hermite_evaluate(
    query: np.ndarray,
    x_nodes: Sequence[float],
    y_nodes: Sequence[float],
    derivatives: Sequence[float],
) -> np.ndarray:
    """Evaluate the stored monotone cubic, including linear extrapolation."""
    x = np.asarray(x_nodes, dtype=float)
    y = np.asarray(y_nodes, dtype=float)
    derivative = np.asarray(derivatives, dtype=float)
    if x.size < 2 or x.size != y.size or x.size != derivative.size:
        raise ValueError("invalid monotone-cubic node arrays")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("calibration x nodes are not strictly increasing")

    result = np.empty_like(query, dtype=float)
    below = query <= x[0]
    above = query >= x[-1]
    result[below] = y[0] + derivative[0] * (query[below] - x[0])
    result[above] = y[-1] + derivative[-1] * (query[above] - x[-1])

    inside = ~(below | above)
    interval = np.searchsorted(x, query[inside], side="right") - 1
    width = x[interval + 1] - x[interval]
    t = (query[inside] - x[interval]) / width
    h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
    h10 = t**3 - 2.0 * t**2 + t
    h01 = -2.0 * t**3 + 3.0 * t**2
    h11 = t**3 - t**2
    result[inside] = (
        h00 * y[interval]
        + h10 * width * derivative[interval]
        + h01 * y[interval + 1]
        + h11 * width * derivative[interval + 1]
    )
    return result


def main() -> None:
    args = parse_args()
    nodes = pd.read_csv(args.nodes)
    closure = pd.read_csv(args.closure_nodes)
    nodes = nodes[nodes["phase_aware"].eq(0)].copy()
    closure = closure[closure["phase_aware"].eq(0)].copy()

    figure, axes = plt.subplots(
        4, 4, figsize=(15.5, 11.5), sharex=True, sharey=True,
        constrained_layout=True,
    )
    for sipm, axis in enumerate(axes.flat):
        channel_nodes = nodes[nodes["sipm"].eq(sipm)].sort_values("node_index")
        channel_closure = closure[closure["sipm"].eq(sipm)].sort_values(
            "node_index"
        )
        if len(channel_nodes) < 4 or len(channel_closure) < 4:
            raise RuntimeError(f"missing calibration nodes for SiPM {sipm}")

        tot = np.linspace(850.0, 3650.0, 900)
        base = hermite_evaluate(
            tot,
            channel_nodes["tot_node"],
            channel_nodes["energy_per_sipm_gev"],
            channel_nodes["derivative_gev_per_tot"],
        )
        final = hermite_evaluate(
            base,
            channel_closure["uncorrected_energy_per_sipm_gev"],
            channel_closure["corrected_energy_per_sipm_gev"],
            channel_closure["derivative"],
        )
        supported = (tot >= float(channel_nodes["tot_node"].min())) & (
            tot <= float(channel_nodes["tot_node"].max())
        )

        axis.plot(
            tot,
            base,
            color="0.45",
            linestyle="--",
            linewidth=1.2,
            label="Local PCHIP before closure",
        )
        axis.plot(
            tot[supported],
            final[supported],
            color="#17823b",
            linewidth=2.1,
            label="Final dense calibration",
        )
        axis.plot(
            tot[~supported],
            final[~supported],
            color="#17823b",
            linewidth=1.2,
            linestyle=":",
            label="Linear endpoint extrapolation",
        )
        axis.axvline(
            float(channel_nodes["tot_node"].min()), color="0.75", linewidth=0.7
        )
        axis.axvline(
            float(channel_nodes["tot_node"].max()), color="0.75", linewidth=0.7
        )
        axis.set_title(f"Crystal 12, SiPM {sipm}")
        axis.grid(alpha=0.2)
        if sipm // 4 == 3:
            axis.set_xlabel("ToT code")
        if sipm % 4 == 0:
            axis.set_ylabel("Calibrated energy / SiPM [GeV]")

    axes[0, 0].legend(loc="upper left", fontsize=7.3)
    figure.suptitle(
        "Dense local monotone ToT calibration curves (no sample-phase term)",
        fontsize=14,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=190)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    main()
