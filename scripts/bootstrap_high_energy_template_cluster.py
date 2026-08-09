#!/usr/bin/env python3
"""Paired macroblock bootstrap for the Run336 outer-crystal study."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/desy-matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

BASELINE_COLUMN = "template_3x3_target_matched_gev"


@dataclass(frozen=True)
class Candidate:
    name: str
    label: str
    energy_column: str
    availability_columns: tuple[str, ...]


@dataclass(frozen=True)
class EventData:
    event_number: IntArray
    baseline: FloatArray
    candidate_energy: dict[str, FloatArray]
    availability: dict[str, BoolArray]


@dataclass(frozen=True)
class BootstrapResult:
    candidate: Candidate
    events: int
    macroblocks: int
    baseline_resolution: float
    candidate_resolution: float
    observed_difference: float
    bootstrap_median: float
    ci95_low: float
    ci95_high: float


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        "outer2",
        "Template 3x3 + C2",
        "template_3x3_plus_2_target_matched_gev",
        ("outer2_available",),
    ),
    Candidate(
        "outer10",
        "Template 3x3 + C10",
        "template_3x3_plus_10_target_matched_gev",
        ("outer10_available",),
    ),
    Candidate(
        "outer14",
        "Template 3x3 + C14",
        "template_3x3_plus_14_target_matched_gev",
        ("outer14_available",),
    ),
    Candidate(
        "outer22",
        "Template 3x3 + C22",
        "template_3x3_plus_22_target_matched_gev",
        ("outer22_available",),
    ),
    Candidate(
        "outer_all4",
        "Template 3x3 + all four",
        "template_3x3_plus_all4_target_matched_gev",
        (
            "outer2_available",
            "outer10_available",
            "outer14_available",
            "outer22_available",
        ),
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=Path(
            "outputs/run336_high_energy_template_cluster/event_comparison.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/run336_high_energy_template_cluster/bootstrap"),
    )
    parser.add_argument("--macroblock-width", type=int, default=200)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=336)
    return parser.parse_args()


def robust_resolution(values: FloatArray) -> float:
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("robust resolution requires finite values")
    q16, median, q84 = np.quantile(values, [0.16, 0.50, 0.84])
    if not np.isfinite(median) or median <= 0.0:
        raise ValueError("robust resolution requires a positive finite median")
    return float(0.5 * (q84 - q16) / median)


def required_columns(candidates: Sequence[Candidate]) -> set[str]:
    columns: set[str] = {"event_number", BASELINE_COLUMN}
    for candidate in candidates:
        columns.add(candidate.energy_column)
        columns.update(candidate.availability_columns)
    return columns


def load_events(path: Path, candidates: Sequence[Candidate]) -> EventData:
    event_numbers: list[int] = []
    baseline: list[float] = []
    candidate_energy: dict[str, list[float]] = {
        candidate.name: [] for candidate in candidates
    }
    availability_names: set[str] = {
        column
        for candidate in candidates
        for column in candidate.availability_columns
    }
    availability: dict[str, list[bool]] = {
        column: [] for column in availability_names
    }

    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required_columns(candidates) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {', '.join(sorted(missing))}"
            )
        for row in reader:
            event_numbers.append(int(row["event_number"]))
            baseline.append(float(row[BASELINE_COLUMN]))
            for candidate in candidates:
                candidate_energy[candidate.name].append(
                    float(row[candidate.energy_column])
                )
            for column in availability_names:
                value = int(row[column])
                if value not in (0, 1):
                    raise ValueError(f"{column} must contain only zero or one")
                availability[column].append(bool(value))

    event_array = np.asarray(event_numbers, dtype=np.int64)
    baseline_array = np.asarray(baseline, dtype=np.float64)
    if event_array.size == 0:
        raise ValueError(f"{path} has no events")
    if np.unique(event_array).size != event_array.size:
        raise ValueError("event_number must be unique for paired bootstrapping")
    if not np.all(np.isfinite(baseline_array)):
        raise ValueError("baseline energy contains non-finite values")

    energy_arrays: dict[str, FloatArray] = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in candidate_energy.items()
    }
    availability_arrays: dict[str, BoolArray] = {
        name: np.asarray(values, dtype=np.bool_)
        for name, values in availability.items()
    }
    result = EventData(
        event_number=event_array,
        baseline=baseline_array,
        candidate_energy=energy_arrays,
        availability=availability_arrays,
    )
    for candidate in candidates:
        mask = candidate_mask(result, candidate)
        if not np.all(np.isfinite(energy_arrays[candidate.name][mask])):
            raise ValueError(
                f"candidate {candidate.name} has non-finite energy on its "
                "availability mask"
            )
    return result


def candidate_mask(events: EventData, candidate: Candidate) -> BoolArray:
    mask = np.ones(events.event_number.size, dtype=np.bool_)
    for column in candidate.availability_columns:
        mask &= events.availability[column]
    return mask


def paired_macroblocks(
    events: EventData, candidate: Candidate, macroblock_width: int
) -> tuple[list[FloatArray], list[FloatArray]]:
    if macroblock_width <= 0:
        raise ValueError("macroblock width must be positive")
    mask = candidate_mask(events, candidate)
    block_ids = events.event_number[mask] // macroblock_width
    selected_baseline = events.baseline[mask]
    selected_candidate = events.candidate_energy[candidate.name][mask]
    baseline_blocks: list[FloatArray] = []
    candidate_blocks: list[FloatArray] = []
    for block_id in np.unique(block_ids):
        in_block = block_ids == block_id
        baseline_blocks.append(selected_baseline[in_block])
        candidate_blocks.append(selected_candidate[in_block])
    if len(baseline_blocks) < 10:
        raise ValueError(
            f"candidate {candidate.name} has fewer than ten macroblocks"
        )
    return baseline_blocks, candidate_blocks


def concatenate_selected(
    blocks: Sequence[FloatArray], indices: IntArray
) -> FloatArray:
    return np.concatenate([blocks[int(index)] for index in indices])


def bootstrap_candidate(
    events: EventData,
    candidate: Candidate,
    macroblock_width: int,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[BootstrapResult, FloatArray]:
    baseline_blocks, candidate_blocks = paired_macroblocks(
        events, candidate, macroblock_width
    )
    baseline = np.concatenate(baseline_blocks)
    candidate_values = np.concatenate(candidate_blocks)
    baseline_resolution = robust_resolution(baseline)
    candidate_resolution = robust_resolution(candidate_values)
    observed = candidate_resolution - baseline_resolution

    block_count = len(baseline_blocks)
    differences = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        indices = rng.integers(0, block_count, block_count)
        sampled_baseline = concatenate_selected(baseline_blocks, indices)
        sampled_candidate = concatenate_selected(candidate_blocks, indices)
        differences[replicate] = robust_resolution(
            sampled_candidate
        ) - robust_resolution(sampled_baseline)
    low, median_difference, high = np.quantile(
        differences, [0.025, 0.50, 0.975]
    )
    result = BootstrapResult(
        candidate=candidate,
        events=int(baseline.size),
        macroblocks=block_count,
        baseline_resolution=baseline_resolution,
        candidate_resolution=candidate_resolution,
        observed_difference=observed,
        bootstrap_median=float(median_difference),
        ci95_low=float(low),
        ci95_high=float(high),
    )
    return result, differences


def write_summary(
    path: Path,
    results: Sequence[BootstrapResult],
    macroblock_width: int,
    replicates: int,
    seed: int,
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "candidate",
                "label",
                "availability_mask",
                "events",
                "macroblocks",
                "macroblock_width",
                "replicates",
                "seed",
                "baseline_r68_over_median",
                "candidate_r68_over_median",
                "candidate_minus_baseline",
                "bootstrap_median_difference",
                "ci95_low",
                "ci95_high",
                "difference_percentage_points",
                "ci95_low_percentage_points",
                "ci95_high_percentage_points",
            ]
        )
        for result in results:
            writer.writerow(
                [
                    result.candidate.name,
                    result.candidate.label,
                    "+".join(result.candidate.availability_columns),
                    result.events,
                    result.macroblocks,
                    macroblock_width,
                    replicates,
                    seed,
                    result.baseline_resolution,
                    result.candidate_resolution,
                    result.observed_difference,
                    result.bootstrap_median,
                    result.ci95_low,
                    result.ci95_high,
                    100.0 * result.observed_difference,
                    100.0 * result.ci95_low,
                    100.0 * result.ci95_high,
                ]
            )


def draw_summary(path: Path, results: Sequence[BootstrapResult]) -> None:
    labels = [
        result.candidate.label.replace("Template 3x3 + ", "+ ")
        for result in results
    ]
    positions = np.arange(len(results), dtype=np.float64)
    observed = 100.0 * np.asarray(
        [result.observed_difference for result in results], dtype=np.float64
    )
    low = 100.0 * np.asarray(
        [result.ci95_low for result in results], dtype=np.float64
    )
    high = 100.0 * np.asarray(
        [result.ci95_high for result in results], dtype=np.float64
    )
    errors = np.vstack((observed - low, high - observed))

    figure, axis = plt.subplots(figsize=(7.4, 4.5))
    axis.errorbar(
        observed,
        positions,
        xerr=errors,
        fmt="o",
        color="tab:blue",
        ecolor="tab:blue",
        capsize=3.0,
        linewidth=1.4,
    )
    axis.axvline(0.0, color="black", linewidth=1.0, linestyle=":")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel(
        r"Candidate minus template 3x3 $R_{68}/\mathrm{median}$ "
        "[percentage points]"
    )
    axis.set_title(
        "Run 336: paired outer-crystal comparisons\n"
        "Points: observed; bars: macroblock-bootstrap 95% CI",
        fontsize=12,
    )
    axis.grid(axis="x", alpha=0.25)
    for position, result in zip(positions, results):
        axis.annotate(
            f"N={result.events}",
            (high[int(position)], position),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
        )
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=190)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    events = load_events(args.events, CANDIDATES)
    seed_sequence = np.random.SeedSequence(args.seed)
    child_seeds = seed_sequence.spawn(len(CANDIDATES))
    results: list[BootstrapResult] = []
    for candidate, child_seed in zip(CANDIDATES, child_seeds):
        result, _ = bootstrap_candidate(
            events,
            candidate,
            args.macroblock_width,
            args.replicates,
            np.random.default_rng(child_seed),
        )
        results.append(result)

    args.output.mkdir(parents=True, exist_ok=True)
    write_summary(
        args.output / "paired_robust_bootstrap.csv",
        results,
        args.macroblock_width,
        args.replicates,
        args.seed,
    )
    draw_summary(args.output / "paired_robust_bootstrap", results)

    for result in results:
        print(
            f"{result.candidate.name:10s}: "
            f"delta={100.0 * result.observed_difference:+.4f} pp, "
            f"95% CI [{100.0 * result.ci95_low:+.4f}, "
            f"{100.0 * result.ci95_high:+.4f}] pp "
            f"(N={result.events}, blocks={result.macroblocks})"
        )


if __name__ == "__main__":
    main()
