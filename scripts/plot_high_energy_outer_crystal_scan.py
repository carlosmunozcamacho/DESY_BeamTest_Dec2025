#!/usr/bin/env python3
"""Summarize held-out outer-crystal additions at 4 and 5 GeV.

Read the isolated configurations produced by
``run_high_energy_cluster_window_scan.sh``, match validation events by aligned
trigger ID, and compare robust resolutions against the fixed 3x3 reference.
The output CSV/plots are a cluster-choice diagnostic, not a calibration input.
Run ``python3 scripts/plot_high_energy_outer_crystal_scan.py --help`` from the
repository root for path overrides.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL = "dense_local_monotone_energy_holdout_all16_tot_no_upper_code"
RUNS = (331, 336)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", default="outputs/high_energy_cluster_window_scan"
    )
    parser.add_argument(
        "--output", default="outputs/high_energy_outer_crystal_scan_summary"
    )
    return parser.parse_args()


def strict_rows(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data[data["model"].eq(MODEL) & data["run"].isin(RUNS)].copy()


def strict_events(path: Path, run: int) -> pd.DataFrame:
    data = pd.read_csv(path)
    return data[
        data["run"].eq(run)
        & data["training"].eq(0)
        & data["rejection"].eq(0)
        & data["eventwise_valid"].eq(1)
        & data["all_central_tot"].eq(1)
        & data["capped_tot_channels"].eq(0)
    ][["trigger_id", "energy_local_energy_holdout_gev"]].copy()


def robust_resolution(values: pd.Series) -> float:
    array = values.to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    median = float(np.median(array))
    return 0.5 * float(np.quantile(array, 0.84) - np.quantile(array, 0.16)) / median


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    variants = {
        "3x3": "3x3_s5_s14",
        "+ crystal 2": "outer2_s5_s14",
        "+ crystal 10": "outer10_s5_s14",
        "+ crystal 14": "outer14_s5_s14",
        "+ crystal 22": "outer22_s5_s14",
        "+ all four": "13crystal_s5_s14",
    }

    fit_frames: list[pd.DataFrame] = []
    for label, directory in variants.items():
        frame = strict_rows(root / directory / "energy_resolution.csv")
        frame["configuration"] = label
        fit_frames.append(frame)
    fits = pd.concat(fit_frames, ignore_index=True)

    base_directory = root / variants["3x3"]
    matched_rows: list[dict[str, float | int | str]] = []
    for run in RUNS:
        base = strict_events(base_directory / "event_reconstruction.csv", run)
        base = base.rename(columns={"energy_local_energy_holdout_gev": "base"})
        full_count = len(base)
        for label, directory in list(variants.items())[1:]:
            extension = strict_events(
                root / directory / "event_reconstruction.csv", run
            ).rename(columns={"energy_local_energy_holdout_gev": "extended"})
            matched = base.merge(extension, on="trigger_id", how="inner")
            base_resolution = robust_resolution(matched["base"])
            extended_resolution = robust_resolution(matched["extended"])
            matched_rows.append(
                {
                    "run": run,
                    "beam_energy_gev": 4.0 if run == 331 else 5.0,
                    "configuration": label,
                    "base_validation_events": full_count,
                    "matched_events": len(matched),
                    "retained_fraction": len(matched) / full_count,
                    "matched_base_r68": base_resolution,
                    "matched_extended_r68": extended_resolution,
                    "delta_r68": extended_resolution - base_resolution,
                }
            )
    matched = pd.DataFrame(matched_rows)
    fits.merge(
        matched,
        on=["run", "beam_energy_gev", "configuration"],
        how="left",
    ).to_csv(output / "outer_crystal_high_energy_scan.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), constrained_layout=True)
    labels = list(variants)
    positions = np.arange(len(labels), dtype=float)
    offsets = {331: -0.11, 336: 0.11}
    colors = {331: "tab:blue", 336: "tab:red"}
    for run in RUNS:
        selected = fits[fits["run"].eq(run)].set_index("configuration").loc[labels]
        axes[0].errorbar(
            positions + offsets[run],
            100.0 * selected["resolution"],
            yerr=100.0 * selected["resolution_error"],
            fmt="o",
            capsize=2.5,
            color=colors[run],
            label=f"{int(selected['beam_energy_gev'].iloc[0])} GeV",
        )
    axes[0].set_xticks(positions, labels, rotation=28, ha="right")
    axes[0].set_ylabel(r"Gaussian-core resolution $\sigma/\mu$ [%]")
    axes[0].set_title("Independent strict selections")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend()

    extension_labels = labels[1:]
    extension_positions = np.arange(len(extension_labels), dtype=float)
    for run in RUNS:
        selected = matched[matched["run"].eq(run)].set_index("configuration").loc[
            extension_labels
        ]
        axes[1].plot(
            extension_positions + offsets[run],
            100.0 * selected["delta_r68"].to_numpy(),
            "o",
            color=colors[run],
            label=f"{int(selected['beam_energy_gev'].iloc[0])} GeV",
        )
        for position, (_, row) in zip(extension_positions, selected.iterrows()):
            axes[1].annotate(
                f"{100.0 * row['retained_fraction']:.0f}%",
                (position + offsets[run], 100.0 * row["delta_r68"]),
                xytext=(0, 7 if run == 331 else -12),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=colors[run],
            )
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_xticks(
        extension_positions, extension_labels, rotation=28, ha="right"
    )
    axes[1].set_ylabel(r"Matched $\Delta(R_{68}/\mathrm{median})$ [percentage points]")
    axes[1].set_title("Same-event comparison (labels: retained events)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend()
    figure.savefig(output / "outer_crystal_high_energy_scan.png", dpi=190)
    figure.savefig(output / "outer_crystal_high_energy_scan.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
