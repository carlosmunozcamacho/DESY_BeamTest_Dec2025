#!/usr/bin/env python3
"""Paired macroblock bootstrap for the phase-template Run411 comparison."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/desy-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("outputs/run411_phase_scan_templates/event_comparison.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/run411_phase_scan_templates/bootstrap"),
    )
    parser.add_argument("--macroblock-width", type=int, default=200)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=411)
    return parser.parse_args()


def robust_resolution(values: FloatArray) -> float:
    q16, median, q84 = np.quantile(values, [0.16, 0.50, 0.84])
    if not np.isfinite(median) or median <= 0.0:
        raise ValueError("robust resolution requires a positive finite median")
    return float(0.5 * (q84 - q16) / median)


def load_blocks(
    path: Path, macroblock_width: int
) -> tuple[list[FloatArray], list[FloatArray]]:
    if macroblock_width <= 0:
        raise ValueError("macroblock width must be positive")
    grouped: DefaultDict[int, tuple[list[float], list[float]]] = defaultdict(
        lambda: ([], [])
    )
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            block = int(row["event_number"]) // macroblock_width
            grouped[block][0].append(float(row["dual_box_3x3_energy_gev"]))
            grouped[block][1].append(
                float(row["phase_template_neighbors_energy_gev"])
            )
    if len(grouped) < 10:
        raise ValueError("fewer than ten trigger macroblocks")
    baseline: list[FloatArray] = []
    candidate: list[FloatArray] = []
    for block in sorted(grouped):
        baseline.append(np.asarray(grouped[block][0], dtype=np.float64))
        candidate.append(np.asarray(grouped[block][1], dtype=np.float64))
    return baseline, candidate


def concatenate_selected(blocks: Sequence[FloatArray], indices: IntArray) -> FloatArray:
    return np.concatenate([blocks[int(index)] for index in indices])


def main() -> None:
    args = parse_args()
    if args.replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    baseline_blocks, candidate_blocks = load_blocks(
        args.events, args.macroblock_width
    )
    baseline = np.concatenate(baseline_blocks)
    candidate = np.concatenate(candidate_blocks)
    baseline_resolution = robust_resolution(baseline)
    candidate_resolution = robust_resolution(candidate)
    observed = candidate_resolution - baseline_resolution

    rng = np.random.default_rng(args.seed)
    differences = np.empty(args.replicates, dtype=np.float64)
    block_count = len(baseline_blocks)
    for replicate in range(args.replicates):
        indices = rng.integers(0, block_count, block_count)
        sampled_baseline = concatenate_selected(baseline_blocks, indices)
        sampled_candidate = concatenate_selected(candidate_blocks, indices)
        differences[replicate] = robust_resolution(
            sampled_candidate
        ) - robust_resolution(sampled_baseline)
    low, median, high = np.quantile(differences, [0.025, 0.50, 0.975])

    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "paired_robust_bootstrap.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "events",
                "macroblocks",
                "macroblock_width",
                "replicates",
                "seed",
                "baseline_robust_resolution",
                "neighbor_template_robust_resolution",
                "candidate_minus_baseline",
                "bootstrap_median_difference",
                "ci95_low",
                "ci95_high",
            ]
        )
        writer.writerow(
            [
                baseline.size,
                block_count,
                args.macroblock_width,
                args.replicates,
                args.seed,
                baseline_resolution,
                candidate_resolution,
                observed,
                median,
                low,
                high,
            ]
        )

    figure, axis = plt.subplots(figsize=(8.0, 5.2))
    axis.hist(100.0 * differences, bins=50, histtype="stepfilled", alpha=0.65)
    axis.axvline(100.0 * observed, color="black", linewidth=2, label="Observed")
    axis.axvline(100.0 * low, color="tab:red", linestyle="--", label="95% interval")
    axis.axvline(100.0 * high, color="tab:red", linestyle="--")
    axis.axvline(0.0, color="0.4", linestyle=":")
    axis.set_xlabel("Neighbor-template minus dual-box robust resolution [percentage points]")
    axis.set_ylabel("Bootstrap replicates")
    axis.set_title("Run411 paired trigger-macroblock bootstrap")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(args.output / "paired_robust_bootstrap.png", dpi=180)
    figure.savefig(args.output / "paired_robust_bootstrap.pdf")
    plt.close(figure)

    print(
        f"Observed robust difference: {100.0 * observed:.4f} percentage points; "
        f"95% CI [{100.0 * low:.4f}, {100.0 * high:.4f}]"
    )


if __name__ == "__main__":
    main()
