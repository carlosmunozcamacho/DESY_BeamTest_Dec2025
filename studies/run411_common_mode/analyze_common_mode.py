#!/usr/bin/env python3
"""Train Run-430 common-mode models and apply them, frozen, to Run 411."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
from pathlib import Path
from typing import Callable, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SAMPLES = 20
GROUPS = 16
CLUSTER_CHANNELS = 144
PED_SAMPLES = 3
CLUSTER_CRYSTALS = (6, 7, 8, 11, 12, 13, 16, 17, 18)
LAMBDA_GRID = np.logspace(-6.0, 3.0, 19)


@dataclasses.dataclass(frozen=True)
class Cache:
    events: np.ndarray
    baseline: np.ndarray
    channel_q: np.ndarray
    channel_ped: np.ndarray
    unmapped_median: np.ndarray
    unmapped_mean: np.ndarray
    mapped_median: np.ndarray
    outer_median: np.ndarray
    monitor_count: np.ndarray


@dataclasses.dataclass(frozen=True)
class FeatureSet:
    name: str
    label: str
    names: tuple[str, ...]
    pedestal: np.ndarray
    beam: np.ndarray
    signal_safe: bool


@dataclasses.dataclass(frozen=True)
class RidgeModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    active: np.ndarray
    coefficient: np.ndarray
    ridge_lambda: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        filled = np.where(
            np.isfinite(features), features, self.feature_mean[np.newaxis, :]
        )
        standardized = (
            filled[:, self.active] - self.feature_mean[self.active][np.newaxis, :]
        ) / self.feature_scale[self.active][np.newaxis, :]
        return standardized @ self.coefficient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pedestal-cache", required=True, type=Path)
    parser.add_argument("--beam-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def read_key_value(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {row["key"]: row["value"] for row in rows}


def read_cache(path: Path) -> Cache:
    summary = read_key_value(path / "extraction_summary.csv")
    rows = int(summary["selected_entries"])

    def load(name: str, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
        array = np.fromfile(path / name, dtype=dtype)
        expected = math.prod(shape)
        if array.size != expected:
            raise RuntimeError(
                f"{path / name}: expected {expected} values, found {array.size}"
            )
        return array.reshape(shape)

    return Cache(
        events=load("event_u32.bin", "<u4", (rows,)),
        baseline=load("baseline_signal_f64.bin", "<f8", (rows,)),
        channel_q=load(
            "channel_q_f32.bin", "<f4", (rows, CLUSTER_CHANNELS)
        ).astype(np.float64),
        channel_ped=load(
            "channel_ped_f32.bin",
            "<f4",
            (rows, CLUSTER_CHANNELS, PED_SAMPLES),
        ).astype(np.float64),
        unmapped_median=load(
            "unmapped_median_f32.bin", "<f4", (rows, GROUPS, SAMPLES)
        ).astype(np.float64),
        unmapped_mean=load(
            "unmapped_mean_f32.bin", "<f4", (rows, GROUPS, SAMPLES)
        ).astype(np.float64),
        mapped_median=load(
            "mapped_median_f32.bin", "<f4", (rows, GROUPS, SAMPLES)
        ).astype(np.float64),
        outer_median=load(
            "outer_median_f32.bin", "<f4", (rows, GROUPS, SAMPLES)
        ).astype(np.float64),
        monitor_count=load(
            "unmapped_count_u8.bin", "u1", (rows, GROUPS)
        ).astype(np.int16),
    )


def read_cluster_channels(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != CLUSTER_CHANNELS:
        raise RuntimeError(f"{path}: expected {CLUSTER_CHANNELS} rows")
    fields = (
        "cluster_index",
        "detector_channel",
        "crystal",
        "sipm",
        "hardware_channel",
        "half_asic",
        "window_start",
        "window_end",
    )
    result: dict[str, np.ndarray] = {
        field: np.asarray([int(row[field]) for row in rows], dtype=np.int64)
        for field in fields
    }
    for field in ("coefficient", "missing_channel_correction", "weight"):
        result[field] = np.asarray(
            [float(row[field]) for row in rows], dtype=np.float64
        )
    return result


def block_presamples(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    blocks: list[np.ndarray] = []
    names: list[str] = []
    for crystal in CLUSTER_CRYSTALS:
        mask = channels["crystal"] == crystal
        if np.count_nonzero(mask) != 16:
            raise RuntimeError(f"crystal {crystal}: expected 16 channels")
        values = np.mean(cache.channel_ped[:, mask, :], axis=1)
        blocks.append(values)
        names.extend(f"C{crystal}_s{sample}" for sample in range(PED_SAMPLES))
    return np.stack(blocks, axis=1), tuple(names)


def block_time_basis(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    raw, _ = block_presamples(cache, channels)
    mean = np.mean(raw, axis=2)
    slope = raw[:, :, 2] - raw[:, :, 0]
    curvature = raw[:, :, 2] - 2.0 * raw[:, :, 1] + raw[:, :, 0]
    features = np.concatenate((mean, slope, curvature), axis=1)
    names = tuple(
        [f"C{crystal}_premean" for crystal in CLUSTER_CRYSTALS]
        + [f"C{crystal}_slope" for crystal in CLUSTER_CRYSTALS]
        + [f"C{crystal}_curvature" for crystal in CLUSTER_CRYSTALS]
    )
    return features, names


def half_time_basis(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    halves = tuple(sorted(set(int(value) for value in channels["half_asic"])))
    raw: list[np.ndarray] = []
    for half in halves:
        raw.append(
            np.mean(cache.channel_ped[:, channels["half_asic"] == half, :], axis=1)
        )
    stacked = np.stack(raw, axis=1)
    mean = np.mean(stacked, axis=2)
    slope = stacked[:, :, 2] - stacked[:, :, 0]
    curvature = (
        stacked[:, :, 2] - 2.0 * stacked[:, :, 1] + stacked[:, :, 0]
    )
    names = tuple(
        [f"H{half}_premean" for half in halves]
        + [f"H{half}_slope" for half in halves]
        + [f"H{half}_curvature" for half in halves]
    )
    return np.concatenate((mean, slope, curvature), axis=1), names


def block_direct_alternate(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    direct: list[np.ndarray] = []
    alternate: list[np.ndarray] = []
    names: list[str] = []
    for crystal in CLUSTER_CRYSTALS:
        crystal_mask = channels["crystal"] == crystal
        even = crystal_mask & (channels["hardware_channel"] % 2 == 0)
        odd = crystal_mask & (channels["hardware_channel"] % 2 == 1)
        even_mean = np.mean(cache.channel_ped[:, even, :], axis=1)
        odd_mean = np.mean(cache.channel_ped[:, odd, :], axis=1)
        direct.append(0.5 * (even_mean + odd_mean))
        alternate.append(0.5 * (even_mean - odd_mean))
    stacked = np.concatenate(
        (np.stack(direct, axis=1), np.stack(alternate, axis=1)), axis=1
    )
    for mode in ("D", "A"):
        for crystal in CLUSTER_CRYSTALS:
            names.extend(f"C{crystal}_{mode}_s{sample}" for sample in range(3))
    return stacked.reshape(stacked.shape[0], -1), tuple(names)


def residual_waveform(values: np.ndarray) -> np.ndarray:
    return values - np.mean(values[:, :, :PED_SAMPLES], axis=2, keepdims=True)


def unused_integrals(
    cache: Cache, channels: dict[str, np.ndarray], use_mean: bool = False
) -> tuple[np.ndarray, tuple[str, ...]]:
    halves = tuple(sorted(set(int(value) for value in channels["half_asic"])))
    values = cache.unmapped_mean if use_mean else cache.unmapped_median
    residual = residual_waveform(values[:, halves, :])
    short = np.sum(residual[:, :, 6:10], axis=2)
    long = np.sum(residual[:, :, 5:15], axis=2)
    names = tuple(
        [f"H{half}_unused_short" for half in halves]
        + [f"H{half}_unused_long" for half in halves]
    )
    return np.concatenate((short, long), axis=1), names


def unused_waveform(
    cache: Cache, channels: dict[str, np.ndarray], use_mean: bool = False
) -> tuple[np.ndarray, tuple[str, ...]]:
    halves = tuple(sorted(set(int(value) for value in channels["half_asic"])))
    values = cache.unmapped_mean if use_mean else cache.unmapped_median
    residual = residual_waveform(values[:, halves, :])
    names = tuple(
        f"H{half}_unused_s{sample}" for half in halves for sample in range(SAMPLES)
    )
    return residual.reshape(residual.shape[0], -1), names


def outer_same_time(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    cluster_halves = sorted(set(int(value) for value in channels["half_asic"]))
    available = [
        half
        for half in cluster_halves
        if np.any(np.isfinite(cache.outer_median[:, half, :]))
    ]
    values = residual_waveform(cache.outer_median[:, available, :])
    short = np.sum(values[:, :, 6:10], axis=2)
    long = np.sum(values[:, :, 5:15], axis=2)
    names = tuple(
        [f"H{half}_outer_short" for half in available]
        + [f"H{half}_outer_long" for half in available]
    )
    return np.concatenate((short, long), axis=1), names


def make_feature_sets(
    pedestal: Cache, beam: Cache, channels: dict[str, np.ndarray]
) -> list[FeatureSet]:
    builders: list[
        tuple[
            str,
            str,
            bool,
            Callable[[Cache, dict[str, np.ndarray]], tuple[np.ndarray, tuple[str, ...]]],
        ]
    ] = [
        (
            "strict_block_mean",
            "Strict: 9 block premeans",
            True,
            lambda cache, meta: (
                np.mean(block_presamples(cache, meta)[0], axis=2),
                tuple(f"C{crystal}_premean" for crystal in CLUSTER_CRYSTALS),
            ),
        ),
        (
            "strict_half_time",
            "Strict: 7 half-ASIC time bases",
            True,
            half_time_basis,
        ),
        (
            "strict_block_time",
            "Strict: 9 block time bases",
            True,
            block_time_basis,
        ),
        (
            "strict_block_direct_alternate",
            "Strict: block direct + alternate",
            True,
            block_direct_alternate,
        ),
        (
            "strict_channel_presamples",
            "Strict: all 144 channel presamples",
            True,
            lambda cache, _: (
                cache.channel_ped.reshape(cache.channel_ped.shape[0], -1),
                tuple(
                    f"ch{channel}_s{sample}"
                    for channel in range(CLUSTER_CHANNELS)
                    for sample in range(PED_SAMPLES)
                ),
            ),
        ),
        (
            "experimental_unused_integrals",
            "Experimental: unused-input integrals",
            False,
            unused_integrals,
        ),
        (
            "experimental_unused_waveform",
            "Experimental: unused-input waveform",
            False,
            unused_waveform,
        ),
        (
            "experimental_unused_mean_waveform",
            "Experimental: unused-input mean waveform",
            False,
            lambda cache, meta: unused_waveform(cache, meta, use_mean=True),
        ),
        (
            "experimental_outer_same_time",
            "Unsafe diagnostic: outer mapped same-time",
            False,
            outer_same_time,
        ),
    ]

    result: list[FeatureSet] = []
    built: dict[str, tuple[np.ndarray, np.ndarray, tuple[str, ...]]] = {}
    for name, label, safe, builder in builders:
        ped_features, names = builder(pedestal, channels)
        beam_features, beam_names = builder(beam, channels)
        if names != beam_names or ped_features.shape[1] != len(names):
            raise RuntimeError(f"{name}: inconsistent feature schema")
        built[name] = (ped_features, beam_features, names)
        result.append(
            FeatureSet(
                name=name,
                label=label,
                names=names,
                pedestal=ped_features,
                beam=beam_features,
                signal_safe=safe,
            )
        )

    strict_ped, strict_beam, strict_names = built["strict_block_time"]
    unused_ped, unused_beam, unused_names = built[
        "experimental_unused_waveform"
    ]
    result.append(
        FeatureSet(
            name="experimental_strict_plus_unused",
            label="Experimental: strict + unused waveform",
            names=strict_names + unused_names,
            pedestal=np.concatenate((strict_ped, unused_ped), axis=1),
            beam=np.concatenate((strict_beam, unused_beam), axis=1),
            signal_safe=False,
        )
    )
    return result


def standardization(
    features: np.ndarray, selection: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = features[selection]
    feature_mean = np.nanmean(train, axis=0)
    feature_mean = np.where(np.isfinite(feature_mean), feature_mean, 0.0)
    filled = np.where(np.isfinite(train), train, feature_mean[np.newaxis, :])
    feature_scale = np.std(filled, axis=0, ddof=1)
    active = np.isfinite(feature_scale) & (feature_scale > 1.0e-10)
    feature_scale = np.where(active, feature_scale, 1.0)
    return feature_mean, feature_scale, active


def standardized(
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    active: np.ndarray,
) -> np.ndarray:
    filled = np.where(
        np.isfinite(features), features, feature_mean[np.newaxis, :]
    )
    return (
        filled[:, active] - feature_mean[active][np.newaxis, :]
    ) / feature_scale[active][np.newaxis, :]


def fit_ridge(
    features: np.ndarray,
    target: np.ndarray,
    selection: np.ndarray,
    ridge_lambda: float,
) -> RidgeModel:
    feature_mean, feature_scale, active = standardization(features, selection)
    matrix = standardized(
        features[selection], feature_mean, feature_scale, active
    )
    centered_target = target[selection] - np.mean(target[selection])
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    projected = u.T @ centered_target
    shrinkage = singular / (
        singular * singular + matrix.shape[0] * ridge_lambda
    )
    coefficient = vt.T @ (shrinkage * projected)
    return RidgeModel(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        active=active,
        coefficient=coefficient,
        ridge_lambda=ridge_lambda,
    )


def rms(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1))


def robust_rms(values: np.ndarray) -> float:
    q16, q84 = np.quantile(values, (0.16, 0.84))
    return float(0.5 * (q84 - q16))


def tune_model(
    feature_set: FeatureSet,
    target: np.ndarray,
    train: np.ndarray,
    tune: np.ndarray,
) -> tuple[RidgeModel, list[tuple[float, float]]]:
    feature_mean, feature_scale, active = standardization(
        feature_set.pedestal, train
    )
    matrix = standardized(
        feature_set.pedestal[train], feature_mean, feature_scale, active
    )
    tune_matrix = standardized(
        feature_set.pedestal[tune], feature_mean, feature_scale, active
    )
    centered_target = target[train] - np.mean(target[train])
    u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    projected = u.T @ centered_target
    trials: list[tuple[float, float]] = []
    best: RidgeModel | None = None
    best_rms = math.inf
    for ridge_lambda in LAMBDA_GRID:
        shrinkage = singular / (
            singular * singular + matrix.shape[0] * float(ridge_lambda)
        )
        coefficient = vt.T @ (shrinkage * projected)
        model = RidgeModel(
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            active=active,
            coefficient=coefficient,
            ridge_lambda=float(ridge_lambda),
        )
        corrected = target[tune] - tune_matrix @ coefficient
        current = rms(corrected)
        trials.append((float(ridge_lambda), current))
        if current < best_rms:
            best_rms = current
            best = model
    if best is None:
        raise RuntimeError(f"{feature_set.name}: no ridge model was fitted")
    return best, trials


def crystal_signals(
    cache: Cache, channels: dict[str, np.ndarray]
) -> np.ndarray:
    weighted = cache.channel_q * channels["weight"][np.newaxis, :]
    return np.stack(
        [
            np.sum(weighted[:, channels["crystal"] == crystal], axis=1)
            for crystal in CLUSTER_CRYSTALS
        ],
        axis=1,
    )


def cog_and_central_fraction(
    cache: Cache, channels: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals = crystal_signals(cache, channels)
    total = np.sum(signals, axis=1)
    central_index = CLUSTER_CRYSTALS.index(12)
    fraction = np.divide(
        signals[:, central_index],
        total,
        out=np.full_like(total, np.nan),
        where=total != 0.0,
    )
    weights = np.zeros_like(signals)
    positive = (signals > 0.0) & (total[:, np.newaxis] > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights[positive] = np.maximum(
            0.0,
            4.0
            + np.log(
                signals[positive]
                / np.broadcast_to(total[:, np.newaxis], signals.shape)[positive]
            ),
        )
    sum_weight = np.sum(weights, axis=1)
    x_positions = np.asarray(
        [crystal % 5 for crystal in CLUSTER_CRYSTALS], dtype=np.float64
    )
    y_positions = np.asarray(
        [crystal // 5 for crystal in CLUSTER_CRYSTALS], dtype=np.float64
    )
    x = np.divide(
        weights @ x_positions,
        sum_weight,
        out=np.full_like(sum_weight, np.nan),
        where=sum_weight > 0.0,
    )
    y = np.divide(
        weights @ y_positions,
        sum_weight,
        out=np.full_like(sum_weight, np.nan),
        where=sum_weight > 0.0,
    )
    return x, y, fraction


def write_rows(path: Path, fieldnames: Iterable[str], rows: Iterable[dict]) -> None:
    fields = list(fieldnames)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run() -> None:
    options = parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    plot_directory = options.output / "plots"
    plot_directory.mkdir(exist_ok=True)

    pedestal = read_cache(options.pedestal_cache)
    beam = read_cache(options.beam_cache)
    channels = read_cluster_channels(
        options.pedestal_cache / "cluster_channels.csv"
    )
    beam_channels = read_cluster_channels(
        options.beam_cache / "cluster_channels.csv"
    )
    for key in channels:
        if not np.array_equal(channels[key], beam_channels[key]):
            raise RuntimeError(f"Run 430/411 channel metadata differ in {key}")

    closure_pedestal = pedestal.channel_q @ channels["weight"]
    closure_beam = beam.channel_q @ channels["weight"]
    pedestal_difference = np.max(
        np.abs(closure_pedestal - pedestal.baseline)
    )
    beam_difference = np.max(np.abs(closure_beam - beam.baseline))
    if pedestal_difference > 0.02 or beam_difference > 0.02:
        raise RuntimeError(
            "cached baseline does not close against channel integrals: "
            f"{pedestal_difference}, {beam_difference}"
        )

    feature_sets = make_feature_sets(pedestal, beam, channels)
    index = np.arange(pedestal.events.size)
    phase = (index // 200) % 5
    split_masks = {
        "training": (phase == 0) | (phase == 1),
        "tuning": phase == 2,
        "validation": phase == 3,
        "lockbox": phase == 4,
    }

    metrics: list[dict] = []
    tuned_models: dict[str, RidgeModel] = {}
    for feature_set in feature_sets:
        model, trials = tune_model(
            feature_set,
            pedestal.baseline,
            split_masks["training"],
            split_masks["tuning"],
        )
        tuned_models[feature_set.name] = model
        row: dict[str, object] = {
            "variant": feature_set.name,
            "label": feature_set.label,
            "signal_safe": int(feature_set.signal_safe),
            "features_total": feature_set.pedestal.shape[1],
            "features_active": int(np.count_nonzero(model.active)),
            "ridge_lambda": model.ridge_lambda,
        }
        for split, mask in split_masks.items():
            before = pedestal.baseline[mask]
            correction = model.predict(feature_set.pedestal[mask])
            after = before - correction
            row[f"{split}_entries"] = int(np.count_nonzero(mask))
            row[f"{split}_rms_before"] = rms(before)
            row[f"{split}_rms_after"] = rms(after)
            row[f"{split}_rms_reduction_percent"] = 100.0 * (
                1.0 - rms(after) / rms(before)
            )
            row[f"{split}_robust_before"] = robust_rms(before)
            row[f"{split}_robust_after"] = robust_rms(after)
        metrics.append(row)

        write_rows(
            options.output / f"ridge_scan_{feature_set.name}.csv",
            ("ridge_lambda", "tuning_rms"),
            (
                {"ridge_lambda": ridge_lambda, "tuning_rms": tuning_rms}
                for ridge_lambda, tuning_rms in trials
            ),
        )

    metric_fields = list(metrics[0].keys())
    write_rows(options.output / "run430_model_validation.csv", metric_fields, metrics)

    # The headline model is fixed by the signal-safety audit and Run-430-only
    # validation; no Run-411 quantity participates in this choice.
    primary_name = "strict_block_time"
    final_models: dict[str, RidgeModel] = {}
    all_pedestal = np.ones(pedestal.events.size, dtype=bool)
    beam_signals: dict[str, np.ndarray] = {"baseline": beam.baseline.copy()}
    correction_by_variant: dict[str, np.ndarray] = {}
    support_rows: list[dict] = []
    coefficient_rows: list[dict] = []

    for feature_set in feature_sets:
        ridge_lambda = tuned_models[feature_set.name].ridge_lambda
        model = fit_ridge(
            feature_set.pedestal,
            pedestal.baseline,
            all_pedestal,
            ridge_lambda,
        )
        final_models[feature_set.name] = model
        correction = model.predict(feature_set.beam)
        correction_by_variant[feature_set.name] = correction
        beam_signals[feature_set.name] = beam.baseline - correction

        train_standardized = standardized(
            feature_set.pedestal,
            model.feature_mean,
            model.feature_scale,
            model.active,
        )
        beam_standardized = standardized(
            feature_set.beam,
            model.feature_mean,
            model.feature_scale,
            model.active,
        )
        active_indices = np.flatnonzero(model.active)
        for coefficient_index, feature_index in enumerate(active_indices):
            support_rows.append(
                {
                    "variant": feature_set.name,
                    "feature": feature_set.names[feature_index],
                    "run430_mean_z": float(
                        np.mean(train_standardized[:, coefficient_index])
                    ),
                    "run430_std_z": float(
                        np.std(train_standardized[:, coefficient_index], ddof=1)
                    ),
                    "run411_mean_z": float(
                        np.mean(beam_standardized[:, coefficient_index])
                    ),
                    "run411_std_z": float(
                        np.std(beam_standardized[:, coefficient_index], ddof=1)
                    ),
                }
            )
            coefficient_rows.append(
                {
                    "variant": feature_set.name,
                    "feature": feature_set.names[feature_index],
                    "coefficient_per_standard_deviation": float(
                        model.coefficient[coefficient_index]
                    ),
                    "feature_run430_mean": float(
                        model.feature_mean[feature_index]
                    ),
                    "feature_run430_scale": float(
                        model.feature_scale[feature_index]
                    ),
                    "effective_coefficient_per_adc": float(
                        model.coefficient[coefficient_index]
                        / model.feature_scale[feature_index]
                    ),
                }
            )

    rng = np.random.default_rng(411430)
    primary_correction = correction_by_variant[primary_name]
    beam_signals["shuffled_primary_control"] = (
        beam.baseline - rng.permutation(primary_correction)
    )
    beam_signals["one_event_shift_primary_control"] = (
        beam.baseline - np.roll(primary_correction, 1)
    )

    write_rows(
        options.output / "feature_support.csv",
        support_rows[0].keys(),
        support_rows,
    )
    write_rows(
        options.output / "model_coefficients.csv",
        coefficient_rows[0].keys(),
        coefficient_rows,
    )

    primary_feature_set = next(
        item for item in feature_sets if item.name == primary_name
    )
    primary_model = final_models[primary_name]
    active_positions = {
        primary_feature_set.names[feature_index]: coefficient_index
        for coefficient_index, feature_index in enumerate(
            np.flatnonzero(primary_model.active)
        )
    }

    def effective(name: str) -> float:
        feature_index = primary_feature_set.names.index(name)
        coefficient_index = active_positions[name]
        return float(
            primary_model.coefficient[coefficient_index]
            / primary_model.feature_scale[feature_index]
        )

    raw_weight_rows = []
    for crystal in CLUSTER_CRYSTALS:
        premean = effective(f"C{crystal}_premean")
        slope = effective(f"C{crystal}_slope")
        curvature = effective(f"C{crystal}_curvature")
        raw_weight_rows.append(
            {
                "crystal": crystal,
                "sample0_weight_per_block_mean_adc": premean / 3.0
                - slope
                + curvature,
                "sample1_weight_per_block_mean_adc": premean / 3.0
                - 2.0 * curvature,
                "sample2_weight_per_block_mean_adc": premean / 3.0
                + slope
                + curvature,
            }
        )
    write_rows(
        options.output / "primary_effective_presample_weights.csv",
        raw_weight_rows[0].keys(),
        raw_weight_rows,
    )
    primary_intercept = 0.0
    for coefficient_index, feature_index in enumerate(
        np.flatnonzero(primary_model.active)
    ):
        primary_intercept -= (
            primary_model.coefficient[coefficient_index]
            / primary_model.feature_scale[feature_index]
            * primary_model.feature_mean[feature_index]
        )
    write_rows(
        options.output / "primary_model_metadata.csv",
        (
            "variant",
            "ridge_lambda",
            "features",
            "raw_linear_intercept_signal_units",
            "application",
        ),
        (
            {
                "variant": primary_name,
                "ridge_lambda": primary_model.ridge_lambda,
                "features": int(np.count_nonzero(primary_model.active)),
                "raw_linear_intercept_signal_units": primary_intercept,
                "application": (
                    "correction=intercept+sum_crystal_sample("
                    "weight*mean_ADC_over_16_channels); "
                    "corrected_signal=baseline_signal-correction"
                ),
            },
        ),
    )

    signal_fields = ["event_number", *beam_signals.keys()]
    with (options.output / "run411_signals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(signal_fields)
        for row_index, event in enumerate(beam.events):
            writer.writerow(
                [int(event)]
                + [
                    f"{beam_signals[name][row_index]:.12g}"
                    for name in beam_signals
                ]
            )

    # Non-parametric controls use no Gaussian or Run-411 tuning.
    robust_rows: list[dict] = []
    baseline_median = float(np.median(beam.baseline))
    for name, values in beam_signals.items():
        median = float(np.median(values))
        q05, q16, q84, q95 = np.quantile(values, (0.05, 0.16, 0.84, 0.95))
        central90 = values[(values >= q05) & (values <= q95)]
        robust_rows.append(
            {
                "variant": name,
                "entries": values.size,
                "median_signal": median,
                "median_shift_vs_baseline_percent": 100.0
                * (median / baseline_median - 1.0),
                "r68_over_median_percent": 100.0
                * (0.5 * (q84 - q16) / median),
                "rms90_over_median_percent": 100.0
                * (np.std(central90, ddof=1) / median),
                "full_rms_over_median_percent": 100.0
                * (np.std(values, ddof=1) / median),
            }
        )
    write_rows(
        options.output / "run411_robust_metrics.csv",
        robust_rows[0].keys(),
        robust_rows,
    )

    # Cross-validated channel-level noise check for the primary model.
    primary_features = primary_feature_set
    primary_tuned = tuned_models[primary_name]
    training = split_masks["training"]
    lockbox = split_masks["lockbox"]
    mean, scale, active = standardization(primary_features.pedestal, training)
    x_train = standardized(primary_features.pedestal[training], mean, scale, active)
    x_lockbox = standardized(
        primary_features.pedestal[lockbox], mean, scale, active
    )
    y_train = pedestal.channel_q[training]
    y_centered = y_train - np.mean(y_train, axis=0, keepdims=True)
    u, singular, vt = np.linalg.svd(x_train, full_matrices=False)
    projected = u.T @ y_centered
    shrinkage = singular / (
        singular * singular
        + x_train.shape[0] * primary_tuned.ridge_lambda
    )
    channel_coefficients = vt.T @ (shrinkage[:, np.newaxis] * projected)
    predicted_channels = x_lockbox @ channel_coefficients
    before_channel = pedestal.channel_q[lockbox]
    after_channel = before_channel - predicted_channels
    channel_rows = []
    for channel in range(CLUSTER_CHANNELS):
        before = rms(before_channel[:, channel])
        after = rms(after_channel[:, channel])
        channel_rows.append(
            {
                "cluster_index": channel,
                "crystal": int(channels["crystal"][channel]),
                "sipm": int(channels["sipm"][channel]),
                "hardware_channel": int(channels["hardware_channel"][channel]),
                "rms_before_adc": before,
                "rms_after_adc": after,
                "rms_reduction_percent": 100.0 * (1.0 - after / before),
            }
        )
    write_rows(
        options.output / "run430_channel_lockbox_validation.csv",
        channel_rows[0].keys(),
        channel_rows,
    )

    # Pedestal validation summary plot.
    metric_by_name = {str(row["variant"]): row for row in metrics}
    plot_order = [
        "strict_block_mean",
        "strict_half_time",
        "strict_block_time",
        "strict_block_direct_alternate",
        "strict_channel_presamples",
        "experimental_unused_integrals",
        "experimental_unused_waveform",
        "experimental_strict_plus_unused",
        "experimental_outer_same_time",
    ]
    labels = [metric_by_name[name]["label"] for name in plot_order]
    before = np.asarray(
        [metric_by_name[name]["lockbox_rms_before"] for name in plot_order]
    )
    after = np.asarray(
        [metric_by_name[name]["lockbox_rms_after"] for name in plot_order]
    )
    colors = [
        "tab:blue" if metric_by_name[name]["signal_safe"] else "tab:orange"
        for name in plot_order
    ]
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 6.3))
    positions = np.arange(len(plot_order))
    axes[0].axhline(before[0], color="black", linestyle="--", label="No correction")
    axes[0].bar(positions, after, color=colors)
    axes[0].set_xticks(positions, labels, rotation=48, ha="right")
    axes[0].set_ylabel("Run 430 lockbox cluster RMS [calibrated signal]")
    axes[0].set_title("Frozen dual-window 3x3 electronics noise")
    axes[0].legend()
    reduction = 100.0 * (1.0 - after / before)
    axes[1].bar(positions, reduction, color=colors)
    axes[1].set_xticks(positions, labels, rotation=48, ha="right")
    axes[1].set_ylabel("Held-out RMS reduction [%]")
    axes[1].set_title("Blue = pulse-safe; orange = diagnostic")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(
            plot_directory / f"run430_common_mode_validation.{extension}",
            dpi=180,
        )
    plt.close(figure)

    # Channel-by-channel validation plot.
    reductions = np.asarray(
        [row["rms_reduction_percent"] for row in channel_rows]
    )
    figure, axis = plt.subplots(figsize=(13.0, 5.2))
    for crystal_index, crystal in enumerate(CLUSTER_CRYSTALS):
        selection = channels["crystal"] == crystal
        x_values = np.flatnonzero(selection)
        axis.scatter(
            x_values,
            reductions[selection],
            s=24,
            label=f"C{crystal}",
        )
        if crystal_index:
            axis.axvline(x_values[0] - 0.5, color="0.75", linewidth=0.8)
        axis.text(
            np.mean(x_values),
            axis.get_ylim()[1] if axis.get_ylim()[1] > 0 else 1.0,
            f"C{crystal}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("3x3 channel index (16 channels per crystal)")
    axis.set_ylabel("Run 430 lockbox integrated-noise RMS reduction [%]")
    axis.set_title("Channel-level effect of the strict block pre-sample model")
    axis.legend(ncol=9, fontsize=7, loc="lower center")
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(
            plot_directory / f"run430_channel_noise_reduction.{extension}",
            dpi=180,
        )
    plt.close(figure)

    # Run-411 transfer and signal-coupling controls.
    x_cog, y_cog, central_fraction = cog_and_central_fraction(beam, channels)
    correction = primary_correction
    figure, axes = plt.subplots(2, 3, figsize=(14.5, 8.5))
    axes[0, 0].hist(correction, bins=120, histtype="step", color="tab:blue")
    axes[0, 0].set_xlabel("Predicted cluster-noise correction [signal]")
    axes[0, 0].set_ylabel("Events")
    axes[0, 0].set_title(
        f"mean={np.mean(correction):.1f}, RMS={np.std(correction):.1f}"
    )
    sample = np.linspace(0, beam.events.size - 1, min(12000, beam.events.size)).astype(
        int
    )
    axes[0, 1].scatter(
        beam.events[sample], correction[sample], s=1.0, alpha=0.25
    )
    axes[0, 1].set_xlabel("Aligned event number")
    axes[0, 1].set_ylabel("Correction [signal]")
    axes[0, 2].hexbin(
        beam.baseline,
        correction,
        gridsize=75,
        bins="log",
        mincnt=1,
        cmap="viridis",
    )
    axes[0, 2].set_xlabel("Baseline cluster signal")
    axes[0, 2].set_ylabel("Correction [signal]")
    finite_fraction = np.isfinite(central_fraction)
    fraction_low, fraction_high = np.quantile(
        central_fraction[finite_fraction], (0.005, 0.995)
    )
    displayed_fraction = (
        finite_fraction
        & (central_fraction >= fraction_low)
        & (central_fraction <= fraction_high)
    )
    axes[1, 0].hexbin(
        central_fraction[displayed_fraction],
        correction[displayed_fraction],
        gridsize=65,
        bins="log",
        mincnt=1,
        cmap="viridis",
    )
    axes[1, 0].set_xlim(fraction_low, fraction_high)
    axes[1, 0].set_xlabel("Central-crystal fraction")
    axes[1, 0].set_ylabel("Correction [signal]")
    axes[1, 1].hexbin(
        x_cog,
        correction,
        gridsize=60,
        bins="log",
        mincnt=1,
        cmap="viridis",
    )
    axes[1, 1].set_xlabel("3x3 CoG x")
    axes[1, 1].set_ylabel("Correction [signal]")
    axes[1, 2].hexbin(
        y_cog,
        correction,
        gridsize=60,
        bins="log",
        mincnt=1,
        cmap="viridis",
    )
    axes[1, 2].set_xlabel("3x3 CoG y")
    axes[1, 2].set_ylabel("Correction [signal]")
    figure.suptitle(
        "Run 411 transfer controls: strict block pre-sample correction"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    for extension in ("png", "pdf"):
        figure.savefig(
            plot_directory / f"run411_primary_correction_controls.{extension}",
            dpi=180,
        )
    plt.close(figure)

    # Feature support for the nine pre-sample means, the dominant basis.
    block_ped, block_names = block_time_basis(pedestal, channels)
    block_beam, _ = block_time_basis(beam, channels)
    figure, axes = plt.subplots(3, 3, figsize=(13.0, 10.0))
    for index_crystal, (axis, crystal) in enumerate(
        zip(axes.flat, CLUSTER_CRYSTALS)
    ):
        train_values = block_ped[:, index_crystal]
        beam_values = block_beam[:, index_crystal]
        low = min(np.quantile(train_values, 0.005), np.quantile(beam_values, 0.005))
        high = max(
            np.quantile(train_values, 0.995), np.quantile(beam_values, 0.995)
        )
        bins = np.linspace(low, high, 80)
        axis.hist(
            train_values,
            bins=bins,
            density=True,
            histtype="step",
            label="Run 430",
            color="tab:blue",
        )
        axis.hist(
            beam_values,
            bins=bins,
            density=True,
            histtype="step",
            label="Run 411",
            color="tab:red",
        )
        axis.set_title(f"Crystal {crystal}: block premean")
        axis.set_xlabel("ADC")
        if index_crystal == 0:
            axis.legend(fontsize=8)
    figure.suptitle("Transfer support of the dominant strict features")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    for extension in ("png", "pdf"):
        figure.savefig(
            plot_directory / f"run430_run411_feature_support.{extension}",
            dpi=180,
        )
    plt.close(figure)

    # Unused-input diagnostic, with central half H9 highlighted.
    relevant_halves = sorted(set(int(value) for value in channels["half_asic"]))
    ped_unused = residual_waveform(pedestal.unmapped_median[:, relevant_halves, :])
    beam_unused = residual_waveform(beam.unmapped_median[:, relevant_halves, :])
    ped_rms = np.std(ped_unused.reshape(ped_unused.shape[0], len(relevant_halves), -1), axis=(0, 2))
    beam_rms = np.std(beam_unused.reshape(beam_unused.shape[0], len(relevant_halves), -1), axis=(0, 2))
    figure, axis = plt.subplots(figsize=(9.0, 5.2))
    positions = np.arange(len(relevant_halves))
    width = 0.38
    axis.bar(positions - width / 2, ped_rms, width, label="Run 430")
    axis.bar(positions + width / 2, beam_rms, width, label="Run 411")
    axis.set_xticks(positions, [f"H{half}" for half in relevant_halves])
    axis.set_ylabel("Unused-input residual waveform RMS [ADC]")
    axis.set_title(
        "Signal-coupling diagnostic (H9 contains central C12 and C11)"
    )
    axis.legend()
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(
            plot_directory / f"unused_input_transfer_diagnostic.{extension}",
            dpi=180,
        )
    plt.close(figure)

    primary_metric = metric_by_name[primary_name]
    primary_support = [
        row for row in support_rows if row["variant"] == primary_name
    ]
    channel_reductions = np.asarray(
        [row["rms_reduction_percent"] for row in channel_rows]
    )
    with (options.output / "analysis_summary.txt").open(
        "w", encoding="utf-8"
    ) as stream:
        stream.write(
            "Run 411 common-mode correction study\n"
            "=====================================\n\n"
            "Training run: aligned pedestal Run 430 only\n"
            "Beam evaluation: aligned Run 411, unchanged frozen quality selection\n"
            f"Run 430 selected events: {pedestal.events.size}\n"
            f"Run 411 selected events: {beam.events.size}\n"
            f"Baseline channel-sum closure max |delta|: {beam_difference:.6g}\n\n"
            "Headline correction\n"
            "-------------------\n"
            "strict_block_time: 27 pre-pulse features, formed from the mean\n"
            "ADC of the 16 channels in each of the nine 3x3 crystal blocks at\n"
            "samples 0, 1 and 2 (expressed as mean, slope and curvature).\n"
            "No signal-window sample is used, so an injected pulse at sample >=3\n"
            "cannot change the predicted correction.\n"
            f"Frozen ridge lambda: {primary_model.ridge_lambda:.8g}\n"
            f"Run 430 lockbox RMS: {primary_metric['lockbox_rms_before']:.6f}"
            f" -> {primary_metric['lockbox_rms_after']:.6f}\n"
            "Run 430 lockbox RMS reduction: "
            f"{primary_metric['lockbox_rms_reduction_percent']:.4f}%\n"
            "Run 430 lockbox variance reduction: "
            f"{100.0 * (1.0 - (float(primary_metric['lockbox_rms_after']) / float(primary_metric['lockbox_rms_before'])) ** 2):.4f}%\n"
            "Channel integrated-noise RMS reduction (lockbox): median "
            f"{np.median(channel_reductions):.4f}%, 16-84% "
            f"{np.quantile(channel_reductions, 0.16):.4f}-"
            f"{np.quantile(channel_reductions, 0.84):.4f}%\n\n"
            "Run 411 transfer diagnostics\n"
            "----------------------------\n"
            f"Correction mean: {np.mean(primary_correction):.6f}\n"
            f"Correction RMS: {np.std(primary_correction, ddof=1):.6f}\n"
            f"Correction vs baseline correlation: "
            f"{np.corrcoef(primary_correction, beam.baseline)[0, 1]:.6f}\n"
            f"Correction vs central-fraction correlation: "
            f"{np.corrcoef(primary_correction[np.isfinite(central_fraction)], central_fraction[np.isfinite(central_fraction)])[0, 1]:.6f}\n"
            f"Run411 feature |mean z| median/max: "
            f"{np.median([abs(float(row['run411_mean_z'])) for row in primary_support]):.4f}/"
            f"{max(abs(float(row['run411_mean_z'])) for row in primary_support):.4f}\n\n"
            "The exact ROOT Gaussian fits are produced in the next pipeline step.\n"
            "Same-time unused-input and outer-channel variants are diagnostics,\n"
            "not candidates for the headline result, because signal-correlated\n"
            "pickup or shower leakage could make them subtract physical energy.\n"
        )


if __name__ == "__main__":
    run()
