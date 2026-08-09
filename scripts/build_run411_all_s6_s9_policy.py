#!/usr/bin/env python3
"""Build a Run-411 policy with a matched [6,9] crystal-12 calibration."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Mapping, MutableMapping, Sequence

import matplotlib.pyplot as plt


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-policy", type=Path, required=True)
    parser.add_argument("--central-calibration", type=Path, required=True)
    parser.add_argument("--neighbor-calibration", type=Path, required=True)
    parser.add_argument("--output-policy", type=Path, required=True)
    parser.add_argument("--output-calibration", type=Path, required=True)
    parser.add_argument("--output-plot", type=Path, required=True)
    parser.add_argument("--neighbor-window-id", type=int, default=48)
    return parser.parse_args()


def read_rows(path: Path) -> tuple[List[str], List[Dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuntimeError(f"{path}: missing CSV header")
        return list(reader.fieldnames), list(reader)


def require_columns(path: Path, fieldnames: Sequence[str], names: Sequence[str]) -> None:
    missing = [name for name in names if name not in fieldnames]
    if missing:
        raise RuntimeError(f"{path}: missing columns {missing}")


def matched_target(path: Path, window_id: int) -> float:
    fieldnames, rows = read_rows(path)
    require_columns(path, fieldnames, ["window_id", "start", "end", "global_target"])
    values: List[float] = []
    for row in rows:
        if int(row["window_id"]) != window_id:
            continue
        if int(row["start"]) != 6 or int(row["end"]) != 9:
            raise RuntimeError(f"{path}: window {window_id} is not [6,9]")
        values.append(float(row["global_target"]))
    if not values:
        raise RuntimeError(f"{path}: no rows for window {window_id}")
    target = values[0]
    if any(abs(value - target) > 1.0e-9 * max(1.0, abs(target)) for value in values):
        raise RuntimeError(f"{path}: inconsistent matched response targets")
    return target


def main() -> None:
    args = parse_arguments()
    policy_fields, policy_rows = read_rows(args.base_policy)
    require_columns(
        args.base_policy,
        policy_fields,
        [
            "detector_channel",
            "crystal",
            "sipm",
            "hardware_channel",
            "reference_s5_s14_coefficient",
        ],
    )
    calibration_fields, calibration_rows = read_rows(args.central_calibration)
    require_columns(
        args.central_calibration,
        calibration_fields,
        [
            "detector_channel",
            "crystal",
            "sipm",
            "hardware_channel",
            "run",
            "fit_mean",
            "fit_sigma_over_mean",
            "fit_performance",
            "fit_valid",
            "coefficient_recommended",
        ],
    )
    target = matched_target(args.neighbor_calibration, args.neighbor_window_id)

    policy_by_detector: Dict[int, MutableMapping[str, str]] = {
        int(row["detector_channel"]): row for row in policy_rows
    }
    central_by_detector: Dict[int, Mapping[str, str]] = {}
    for row in calibration_rows:
        if int(row["crystal"]) != 12:
            raise RuntimeError(f"{args.central_calibration}: contains a non-crystal-12 row")
        detector = int(row["detector_channel"])
        if detector in central_by_detector:
            raise RuntimeError(f"duplicate central detector channel {detector}")
        if row["fit_valid"] != "1" or row["coefficient_recommended"] != "1":
            raise RuntimeError(f"central detector channel {detector} lacks a recommended fit")
        central_by_detector[detector] = row
    if len(central_by_detector) != 16:
        raise RuntimeError(f"expected 16 central channels, found {len(central_by_detector)}")

    matched_rows: List[Dict[str, str]] = []
    for detector, calibration in sorted(
        central_by_detector.items(), key=lambda item: int(item[1]["sipm"])
    ):
        if detector not in policy_by_detector:
            raise RuntimeError(f"central detector channel {detector} is absent from the policy")
        policy = policy_by_detector[detector]
        if int(policy["crystal"]) != 12 or policy["sipm"] != calibration["sipm"]:
            raise RuntimeError(f"mapping mismatch for central detector channel {detector}")
        fit_mean = float(calibration["fit_mean"])
        if not fit_mean > 0.0:
            raise RuntimeError(f"non-positive [6,9] fit mean for detector {detector}")
        baseline_coefficient = float(policy["reference_s5_s14_coefficient"])
        coefficient = target / fit_mean
        policy["reference_s5_s14_coefficient_original"] = policy[
            "reference_s5_s14_coefficient"
        ]
        policy["reference_s5_s14_coefficient"] = f"{coefficient:.12g}"
        policy["analysis_coefficient_source"] = "matched_c12_s6_s9"
        matched_rows.append(
            {
                "detector_channel": str(detector),
                "crystal": "12",
                "sipm": calibration["sipm"],
                "hardware_channel": calibration["hardware_channel"],
                "run": calibration["run"],
                "window_start": "6",
                "window_end": "9",
                "matched_target": f"{target:.12g}",
                "fit_mean": calibration["fit_mean"],
                "fit_sigma_over_mean": calibration["fit_sigma_over_mean"],
                "fit_performance": calibration["fit_performance"],
                "matched_coefficient": f"{coefficient:.12g}",
                "baseline_s5_s14_coefficient": f"{baseline_coefficient:.12g}",
                "coefficient_ratio": f"{coefficient / baseline_coefficient:.12g}",
            }
        )

    for row in policy_rows:
        if int(row["crystal"]) != 12:
            row["reference_s5_s14_coefficient_original"] = row[
                "reference_s5_s14_coefficient"
            ]
            row["analysis_coefficient_source"] = "reference_s5_s14"

    args.output_policy.parent.mkdir(parents=True, exist_ok=True)
    output_policy_fields = policy_fields + [
        "reference_s5_s14_coefficient_original",
        "analysis_coefficient_source",
    ]
    with args.output_policy.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_policy_fields)
        writer.writeheader()
        writer.writerows(policy_rows)

    calibration_output_fields = list(matched_rows[0].keys())
    with args.output_calibration.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=calibration_output_fields)
        writer.writeheader()
        writer.writerows(matched_rows)

    sipm = [int(row["sipm"]) for row in matched_rows]
    fit_means = [float(row["fit_mean"]) for row in matched_rows]
    baseline = [float(row["baseline_s5_s14_coefficient"]) for row in matched_rows]
    matched = [float(row["matched_coefficient"]) for row in matched_rows]
    ratios = [float(row["coefficient_ratio"]) for row in matched_rows]

    figure, axes = plt.subplots(3, 1, figsize=(10.0, 10.0), sharex=True)
    axes[0].plot(sipm, fit_means, "o-", color="tab:blue")
    axes[0].set_ylabel("[6,9] fitted mean\n[ADC counts]")
    axes[0].grid(alpha=0.3)
    axes[0].set_title(
        f"Crystal 12 matched [6,9] calibration; common target = {target:.3f}"
    )
    axes[1].plot(sipm, baseline, "o-", label="baseline [5,14]", color="black")
    axes[1].plot(sipm, matched, "s-", label="matched [6,9]", color="tab:red")
    axes[1].set_ylabel("Calibration coefficient")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[2].plot(sipm, ratios, "o-", color="tab:purple")
    axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    axes[2].set_ylabel("[6,9] / [5,14]\ncoefficient")
    axes[2].set_xlabel("Crystal-12 SiPM")
    axes[2].set_xticks(range(16))
    axes[2].grid(alpha=0.3)
    figure.tight_layout()
    args.output_plot.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_plot, dpi=180)
    figure.savefig(args.output_plot.with_suffix(".pdf"))
    plt.close(figure)

    print(f"Matched target: {target:.12g}")
    print(f"Wrote {args.output_policy}")
    print(f"Wrote {args.output_calibration}")
    print(f"Wrote {args.output_plot}")


if __name__ == "__main__":
    main()
