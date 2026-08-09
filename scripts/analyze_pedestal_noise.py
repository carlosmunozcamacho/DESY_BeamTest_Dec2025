#!/usr/bin/env python3
"""Analyze aligned pedestal ADC noise in physical and hardware order."""

from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap


SAMPLES = 20
CHANNELS = 400
PHYSICAL_COLORS = ("#2166ac", "#b2182b")
FPGA_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
PAIR_CATEGORIES = (
    "Same 18-channel block",
    "Same half-ASIC",
    "Same ASIC",
    "Same FPGA",
    "Different FPGA",
)


@dataclass(frozen=True)
class Channel:
    physical_index: int
    crystal: int
    sipm: int
    hardware_channel: int
    fpga: int
    asic: int
    half_asic: int
    block18: int
    connector: int
    valid_events: int
    total_events: int
    valid_fraction: float
    reject_good: int = 0
    reject_tot: int = 0
    reject_hamming: int = 0
    reject_saturation: int = 0

    @property
    def block_key(self) -> Tuple[int, int, int]:
        return (self.fpga, self.asic, self.block18)

    @property
    def half_key(self) -> Tuple[int, int, int]:
        return (self.fpga, self.asic, self.half_asic)

    @property
    def asic_key(self) -> Tuple[int, int]:
        return (self.fpga, self.asic)


@dataclass(frozen=True)
class GroupNoise:
    group_type: str
    label: str
    indices: Tuple[int, ...]
    n_channels: int
    direct_rms: float
    alternate_rms: float
    coherent_rms: float
    incoherent_rms: float
    coherent_fraction: float
    signed_coherent_variance: float
    mean_pair_correlation: float
    leading_eigen_fraction: float
    uniform_overlap: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", type=int, default=430)
    return parser.parse_args()


def load_key_value_csv(path: Path) -> Dict[str, int]:
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        return {str(row["key"]): int(row["value"]) for row in rows}


def load_channels(path: Path) -> List[Channel]:
    channels: List[Channel] = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            channels.append(
                Channel(
                    physical_index=int(row["physical_index"]),
                    crystal=int(row["crystal"]),
                    sipm=int(row["sipm"]),
                    hardware_channel=int(row["hardware_channel"]),
                    fpga=int(row["fpga"]),
                    asic=int(row["asic"]),
                    half_asic=int(row["half_asic"]),
                    block18=int(row["block18"]),
                    connector=int(row["connector"]),
                    valid_events=int(row["valid"]),
                    total_events=int(row["events"]),
                    valid_fraction=float(row["valid_fraction"]),
                    reject_good=int(row["reject_good"]),
                    reject_tot=int(row["reject_tot"]),
                    reject_hamming=int(row["reject_hamming"]),
                    reject_saturation=int(row["reject_saturation"]),
                )
            )
    channels.sort(key=lambda channel: channel.physical_index)
    if len(channels) != CHANNELS or any(
        channel.physical_index != index for index, channel in enumerate(channels)
    ):
        raise RuntimeError("channel-quality CSV is not complete physical order")
    return channels


def correlation_from_covariance(covariance: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    denominator = np.outer(sigma, sigma)
    correlation = np.divide(
        covariance,
        denominator,
        out=np.zeros_like(covariance),
        where=denominator > 0.0,
    )
    np.fill_diagonal(correlation, 1.0)
    return np.clip(correlation, -1.0, 1.0)


def robust_width(values: np.ndarray, axis: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    quantiles = np.percentile(values, (16.0, 50.0, 84.0), axis=axis)
    return quantiles[1], 0.5 * (quantiles[2] - quantiles[0])


def channel_statistics(
    adc: np.memmap, valid: np.memmap
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = np.full((CHANNELS, SAMPLES), np.nan, dtype=np.float64)
    rms = np.full_like(means, np.nan)
    medians = np.full_like(means, np.nan)
    robust = np.full_like(means, np.nan)
    for channel in range(CHANNELS):
        selected = np.asarray(adc[np.asarray(valid[:, channel], dtype=bool), :, channel])
        if selected.shape[0] < 2:
            continue
        selected = selected.astype(np.float64)
        means[channel] = selected.mean(axis=0)
        rms[channel] = selected.std(axis=0, ddof=1)
        medians[channel], robust[channel] = robust_width(selected, axis=0)
    return means, rms, medians, robust


def strict_covariances(
    adc: np.memmap, strict: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = int(strict.sum())
    if count < 2:
        raise RuntimeError("fewer than two strict-clean events")
    cross = np.zeros((CHANNELS, CHANNELS), dtype=np.float64)
    cross_winsor = np.zeros_like(cross)
    baseline = np.zeros((count, CHANNELS), dtype=np.float64)
    strict_sample_means = np.zeros((CHANNELS, SAMPLES), dtype=np.float64)
    for sample in range(SAMPLES):
        values = np.asarray(adc[strict, sample, :], dtype=np.float64)
        sample_mean = values.mean(axis=0)
        strict_sample_means[:, sample] = sample_mean
        centered = values - sample_mean
        cross += centered.T @ centered
        baseline += centered / float(SAMPLES)

        median, width = robust_width(values, axis=0)
        safe_width = np.maximum(width, 0.5)
        clipped = np.clip(values, median - 6.0 * safe_width, median + 6.0 * safe_width)
        clipped -= clipped.mean(axis=0)
        cross_winsor += clipped.T @ clipped
    covariance = cross / float(SAMPLES * (count - 1))
    winsor_covariance = cross_winsor / float(SAMPLES * (count - 1))
    baseline_covariance = baseline.T @ baseline / float(count - 1)
    return covariance, winsor_covariance, baseline_covariance, strict_sample_means


def temporal_correlation(adc: np.memmap, strict: np.ndarray) -> np.ndarray:
    count = int(strict.sum())
    correlation = np.zeros((SAMPLES, SAMPLES), dtype=np.float64)
    for channel in range(CHANNELS):
        values = np.asarray(adc[strict, :, channel], dtype=np.float64)
        values -= values.mean(axis=0)
        covariance = values.T @ values / float(count - 1)
        correlation += correlation_from_covariance(covariance)
    return correlation / float(CHANNELS)


def integrated_window_noise(
    adc: np.memmap, valid: np.memmap
) -> Tuple[np.ndarray, np.ndarray]:
    short_rms = np.full(CHANNELS, np.nan)
    long_rms = np.full(CHANNELS, np.nan)
    for channel in range(CHANNELS):
        selection = np.asarray(valid[:, channel], dtype=bool)
        values = np.asarray(adc[selection, :, channel], dtype=np.float64)
        if values.shape[0] < 2:
            continue
        pedestal = values[:, 0:3].mean(axis=1)
        short = values[:, 6:10].sum(axis=1) - 4.0 * pedestal
        long = values[:, 5:15].sum(axis=1) - 10.0 * pedestal
        short_rms[channel] = short.std(ddof=1)
        long_rms[channel] = long.std(ddof=1)
    return short_rms, long_rms


def build_groups(channels: Sequence[Channel]) -> List[Tuple[str, str, Tuple[int, ...]]]:
    definitions: List[Tuple[str, str, Tuple[int, ...]]] = []
    group_specs = (
        ("block18", lambda channel: channel.block_key, "F{} A{} B{}"),
        ("half_asic", lambda channel: channel.half_key, "F{} A{} H{}"),
        ("asic", lambda channel: channel.asic_key, "F{} A{}"),
        ("fpga", lambda channel: (channel.fpga,), "FPGA {}"),
    )
    for group_type, key_function, label_pattern in group_specs:
        grouped: Dict[Tuple[int, ...], List[int]] = {}
        for channel in channels:
            key = tuple(int(value) for value in key_function(channel))
            grouped.setdefault(key, []).append(channel.physical_index)
        for key in sorted(grouped):
            definitions.append(
                (
                    group_type,
                    label_pattern.format(*key),
                    tuple(grouped[key]),
                )
            )
    definitions.append(("detector", "All mapped channels", tuple(range(CHANNELS))))
    return definitions


def decompose_group(
    covariance: np.ndarray,
    correlation: np.ndarray,
    channels: Sequence[Channel],
    group_type: str,
    label: str,
    indices: Tuple[int, ...],
) -> GroupNoise:
    selected = np.asarray(indices, dtype=int)
    sub_covariance = covariance[np.ix_(selected, selected)]
    sub_correlation = correlation[np.ix_(selected, selected)]
    count = len(indices)
    ones = np.ones(count, dtype=np.float64)
    signs = np.asarray(
        [1.0 if channels[index].hardware_channel % 2 == 0 else -1.0 for index in indices],
        dtype=np.float64,
    )
    if not math.isclose(float(signs.sum()), 0.0, abs_tol=1.0e-12):
        raise RuntimeError(f"hardware parity is not balanced for {label}")
    direct_variance = float(ones @ sub_covariance @ ones / count)
    alternate_variance = float(signs @ sub_covariance @ signs / count)
    direct_rms = math.sqrt(max(direct_variance, 0.0))
    alternate_rms = math.sqrt(max(alternate_variance, 0.0))
    coherent_variance = max((direct_variance - alternate_variance) / count, 0.0)
    coherent_rms = math.sqrt(coherent_variance)
    incoherent_rms = alternate_rms
    denominator = coherent_variance + alternate_variance
    coherent_fraction = coherent_variance / denominator if denominator > 0.0 else 0.0

    trace = float(np.trace(sub_covariance))
    signed_coherent_variance = (
        (float(sub_covariance.sum()) - trace) / float(count * (count - 1))
        if count > 1
        else 0.0
    )
    off_diagonal = sub_correlation[~np.eye(count, dtype=bool)]
    mean_pair_correlation = float(off_diagonal.mean()) if off_diagonal.size else 0.0
    eigenvalues, eigenvectors = np.linalg.eigh(sub_covariance)
    leading_index = int(np.argmax(eigenvalues))
    total_variance = float(np.maximum(eigenvalues, 0.0).sum())
    leading_eigen_fraction = (
        float(max(eigenvalues[leading_index], 0.0) / total_variance)
        if total_variance > 0.0
        else 0.0
    )
    uniform = ones / math.sqrt(float(count))
    uniform_overlap = float((eigenvectors[:, leading_index] @ uniform) ** 2)
    return GroupNoise(
        group_type=group_type,
        label=label,
        indices=indices,
        n_channels=count,
        direct_rms=direct_rms,
        alternate_rms=alternate_rms,
        coherent_rms=coherent_rms,
        incoherent_rms=incoherent_rms,
        coherent_fraction=coherent_fraction,
        signed_coherent_variance=signed_coherent_variance,
        mean_pair_correlation=mean_pair_correlation,
        leading_eigen_fraction=leading_eigen_fraction,
        uniform_overlap=uniform_overlap,
    )


def pair_category(first: Channel, second: Channel) -> str:
    if first.block_key == second.block_key:
        return PAIR_CATEGORIES[0]
    if first.half_key == second.half_key:
        return PAIR_CATEGORIES[1]
    if first.asic_key == second.asic_key:
        return PAIR_CATEGORIES[2]
    if first.fpga == second.fpga:
        return PAIR_CATEGORIES[3]
    return PAIR_CATEGORIES[4]


def pair_correlations(
    correlation: np.ndarray, channels: Sequence[Channel]
) -> Dict[str, np.ndarray]:
    values: Dict[str, List[float]] = {category: [] for category in PAIR_CATEGORIES}
    for first in range(CHANNELS):
        for second in range(first + 1, CHANNELS):
            values[pair_category(channels[first], channels[second])].append(
                float(correlation[first, second])
            )
    return {
        category: np.asarray(category_values, dtype=np.float64)
        for category, category_values in values.items()
    }


def cross_validated_common_mode(
    adc: np.memmap,
    strict: np.ndarray,
    channels: Sequence[Channel],
    half_groups: Sequence[GroupNoise],
) -> List[Dict[str, float]]:
    strict_values = np.asarray(adc[strict, :, :])
    event_indices = np.arange(strict_values.shape[0])
    results: List[Dict[str, float]] = []
    for group in half_groups:
        indices = np.asarray(group.indices, dtype=int)
        for local_index, physical_index in enumerate(indices):
            before_squares = 0.0
            after_squares = 0.0
            observations = 0
            beta_values: List[float] = []
            for train_parity in (0, 1):
                train = event_indices % 2 == train_parity
                test = ~train
                training = np.asarray(
                    strict_values[train][:, :, indices], dtype=np.float64
                )
                testing = np.asarray(
                    strict_values[test][:, :, indices], dtype=np.float64
                )
                training_mean = training.mean(axis=0, keepdims=True)
                training -= training_mean
                testing -= training_mean
                train_sum = training.sum(axis=2)
                test_sum = testing.sum(axis=2)
                train_channel = training[:, :, local_index]
                test_channel = testing[:, :, local_index]
                train_predictor = (
                    train_sum - train_channel
                ) / float(len(indices) - 1)
                test_predictor = (test_sum - test_channel) / float(len(indices) - 1)
                predictor_variance = float(np.sum(train_predictor**2))
                beta = (
                    float(np.sum(train_channel * train_predictor))
                    / predictor_variance
                    if predictor_variance > 0.0
                    else 0.0
                )
                corrected = test_channel - beta * test_predictor
                before_squares += float(np.sum(test_channel**2))
                after_squares += float(np.sum(corrected**2))
                observations += int(test_channel.size)
                beta_values.append(beta)
            before = math.sqrt(before_squares / float(observations))
            after = math.sqrt(after_squares / float(observations))
            results.append(
                {
                    "physical_index": float(physical_index),
                    "hardware_channel": float(
                        channels[physical_index].hardware_channel
                    ),
                    "fpga": float(channels[physical_index].fpga),
                    "asic": float(channels[physical_index].asic),
                    "half_asic": float(channels[physical_index].half_asic),
                    "group_size": float(len(indices)),
                    "beta": float(np.mean(beta_values)),
                    "rms_before": before,
                    "rms_after": after,
                    "fractional_reduction": 1.0 - after / before,
                }
            )
    return results


def save_matrix_csv(path: Path, matrix: np.ndarray, labels: Sequence[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["channel"] + list(labels))
        for label, row in zip(labels, matrix):
            writer.writerow([label] + [f"{value:.10g}" for value in row])


def save_figure(
    figure: plt.Figure, output: Path, name: str, report: PdfPages
) -> None:
    figure.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    report.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def draw_group_boundaries(
    axis: plt.Axes,
    ordered_channels: Sequence[Channel],
    *,
    matrix: bool = False,
) -> None:
    previous_block = ordered_channels[0].block_key
    previous_half = ordered_channels[0].half_key
    previous_asic = ordered_channels[0].asic_key
    previous_fpga = ordered_channels[0].fpga
    for position, channel in enumerate(ordered_channels[1:], start=1):
        if channel.fpga != previous_fpga:
            width, color = 1.8, "black"
        elif channel.asic_key != previous_asic:
            width, color = 1.3, "#303030"
        elif channel.half_key != previous_half:
            width, color = 1.0, "#666666"
        elif channel.block_key != previous_block:
            width, color = 0.5, "#999999"
        else:
            previous_block = channel.block_key
            previous_half = channel.half_key
            previous_asic = channel.asic_key
            previous_fpga = channel.fpga
            continue
        coordinate = position - 0.5 if matrix else position
        axis.axvline(coordinate, color=color, linewidth=width, alpha=0.75)
        if matrix:
            axis.axhline(coordinate, color=color, linewidth=width, alpha=0.75)
        previous_block = channel.block_key
        previous_half = channel.half_key
        previous_asic = channel.asic_key
        previous_fpga = channel.fpga


def correlation_scale(correlation: np.ndarray) -> float:
    off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]
    scale = float(np.percentile(np.abs(off_diagonal), 99.5))
    return min(1.0, max(0.05, math.ceil(scale * 20.0) / 20.0))


def plot_correlation_matrix(
    correlation: np.ndarray,
    order: np.ndarray,
    channels: Sequence[Channel],
    title: str,
    physical: bool,
) -> plt.Figure:
    ordered = [channels[int(index)] for index in order]
    shown = correlation[np.ix_(order, order)].copy()
    np.fill_diagonal(shown, np.nan)
    scale = correlation_scale(correlation)
    color_map = LinearSegmentedColormap.from_list(
        "noise_diverging", ("#053061", "#4393c3", "#f7f7f7", "#d6604d", "#67001f")
    )
    color_map.set_bad("#d9d9d9")
    figure, axis = plt.subplots(figsize=(11.0, 9.5))
    image = axis.imshow(
        shown,
        origin="lower",
        interpolation="nearest",
        cmap=color_map,
        vmin=-scale,
        vmax=scale,
        rasterized=True,
    )
    if physical:
        centers = np.arange(25) * 16 + 7.5
        axis.set_xticks(centers)
        axis.set_yticks(centers)
        axis.set_xticklabels([str(index) for index in range(25)], rotation=90)
        axis.set_yticklabels([str(index) for index in range(25)])
        for boundary in np.arange(1, 25) * 16 - 0.5:
            axis.axvline(boundary, color="black", linewidth=0.45, alpha=0.65)
            axis.axhline(boundary, color="black", linewidth=0.45, alpha=0.65)
        axis.set_xlabel("Crystal number (SiPM 0--15 within each block)")
        axis.set_ylabel("Crystal number (SiPM 0--15 within each block)")
    else:
        draw_group_boundaries(axis, ordered, matrix=True)
        tick_positions = np.arange(0, CHANNELS, 32)
        axis.set_xticks(tick_positions)
        axis.set_yticks(tick_positions)
        axis.set_xticklabels(
            [str(ordered[position].hardware_channel) for position in tick_positions],
            rotation=90,
        )
        axis.set_yticklabels(
            [str(ordered[position].hardware_channel) for position in tick_positions]
        )
        axis.set_xlabel("Mapped channels sorted by absolute hardware channel")
        axis.set_ylabel("Mapped channels sorted by absolute hardware channel")
    axis.set_title(title)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    colorbar.set_label("Pearson correlation (diagonal omitted)")
    figure.tight_layout()
    return figure


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plots = args.output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    metadata = load_key_value_csv(args.cache / "extraction_summary.csv")
    channels = load_channels(args.cache / "channel_quality.csv")
    events = metadata["events_written"]
    adc = np.memmap(
        args.cache / "adc_u16.bin",
        dtype=np.uint16,
        mode="r",
        shape=(events, SAMPLES, CHANNELS),
    )
    valid = np.memmap(
        args.cache / "valid_u8.bin",
        dtype=np.uint8,
        mode="r",
        shape=(events, CHANNELS),
    )
    event_numbers = np.memmap(
        args.cache / "event_u32.bin", dtype=np.uint32, mode="r", shape=(events,)
    )
    strict = np.asarray(valid, dtype=bool).all(axis=1)
    if int(strict.sum()) != metadata["strict_clean_events"]:
        raise RuntimeError("strict-event count disagrees with extractor summary")

    means, sample_rms, medians, robust_sigma = channel_statistics(adc, valid)
    average_rms = np.nanmean(sample_rms, axis=1)
    pooled_rms = np.sqrt(np.nanmean(sample_rms**2, axis=1))
    average_robust = np.nanmean(robust_sigma, axis=1)
    tail_ratio = np.divide(
        pooled_rms,
        average_robust,
        out=np.full(CHANNELS, np.nan),
        where=average_robust > 0.0,
    )
    short_rms, long_rms = integrated_window_noise(adc, valid)
    covariance, winsor_covariance, baseline_covariance, strict_sample_means = (
        strict_covariances(adc, strict)
    )
    correlation = correlation_from_covariance(covariance)
    winsor_correlation = correlation_from_covariance(winsor_covariance)
    baseline_correlation = correlation_from_covariance(baseline_covariance)
    time_correlation = temporal_correlation(adc, strict)

    groups = [
        decompose_group(covariance, correlation, channels, *definition)
        for definition in build_groups(channels)
    ]
    half_groups = [group for group in groups if group.group_type == "half_asic"]
    pair_values = pair_correlations(correlation, channels)
    common_mode_results = cross_validated_common_mode(
        adc, strict, channels, half_groups
    )

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigen_order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[eigen_order], 0.0)
    eigenvectors = eigenvectors[:, eigen_order]
    eigen_fraction = eigenvalues / eigenvalues.sum()
    correlation_eigenvalues, correlation_eigenvectors = np.linalg.eigh(correlation)
    correlation_eigen_order = np.argsort(correlation_eigenvalues)[::-1]
    correlation_eigenvalues = np.maximum(
        correlation_eigenvalues[correlation_eigen_order], 0.0
    )
    correlation_eigenvectors = correlation_eigenvectors[
        :, correlation_eigen_order
    ]
    correlation_eigen_fraction = (
        correlation_eigenvalues / correlation_eigenvalues.sum()
    )
    physical_order = np.arange(CHANNELS, dtype=int)
    hardware_order = np.asarray(
        sorted(range(CHANNELS), key=lambda index: channels[index].hardware_channel),
        dtype=int,
    )

    with (args.output / "channel_noise.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "physical_index",
                "crystal",
                "sipm",
                "hardware_channel",
                "fpga",
                "asic",
                "half_asic",
                "block18",
                "connector",
                "valid_events",
                "valid_fraction",
                "average_sample_rms_adc",
                "pooled_sample_rms_adc",
                "average_robust_sigma_adc",
                "rms_to_robust_ratio",
                "short_box_6_9_rms_adc",
                "long_box_5_14_rms_adc",
            ]
        )
        for index, channel in enumerate(channels):
            writer.writerow(
                [
                    index,
                    channel.crystal,
                    channel.sipm,
                    channel.hardware_channel,
                    channel.fpga,
                    channel.asic,
                    channel.half_asic,
                    channel.block18,
                    channel.connector,
                    channel.valid_events,
                    f"{channel.valid_fraction:.10g}",
                    f"{average_rms[index]:.10g}",
                    f"{pooled_rms[index]:.10g}",
                    f"{average_robust[index]:.10g}",
                    f"{tail_ratio[index]:.10g}",
                    f"{short_rms[index]:.10g}",
                    f"{long_rms[index]:.10g}",
                ]
            )

    with (args.output / "sample_noise.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "physical_index",
                "crystal",
                "sipm",
                "hardware_channel",
                "sample",
                "mean_adc",
                "rms_adc",
                "median_adc",
                "robust_sigma_adc",
            ]
        )
        for index, channel in enumerate(channels):
            for sample in range(SAMPLES):
                writer.writerow(
                    [
                        index,
                        channel.crystal,
                        channel.sipm,
                        channel.hardware_channel,
                        sample,
                        f"{means[index, sample]:.10g}",
                        f"{sample_rms[index, sample]:.10g}",
                        f"{medians[index, sample]:.10g}",
                        f"{robust_sigma[index, sample]:.10g}",
                    ]
                )

    with (args.output / "group_noise_decomposition.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "group_type",
                "label",
                "n_channels",
                "direct_normalized_sum_rms_adc",
                "alternate_normalized_sum_rms_adc",
                "inferred_coherent_rms_per_channel_adc",
                "inferred_incoherent_rms_per_channel_adc",
                "coherent_variance_fraction",
                "signed_compound_coherent_variance_adc2",
                "mean_pair_correlation",
                "leading_eigenvalue_fraction",
                "leading_mode_uniform_overlap",
                "physical_indices",
            ]
        )
        for group in groups:
            writer.writerow(
                [
                    group.group_type,
                    group.label,
                    group.n_channels,
                    f"{group.direct_rms:.10g}",
                    f"{group.alternate_rms:.10g}",
                    f"{group.coherent_rms:.10g}",
                    f"{group.incoherent_rms:.10g}",
                    f"{group.coherent_fraction:.10g}",
                    f"{group.signed_coherent_variance:.10g}",
                    f"{group.mean_pair_correlation:.10g}",
                    f"{group.leading_eigen_fraction:.10g}",
                    f"{group.uniform_overlap:.10g}",
                    ";".join(str(index) for index in group.indices),
                ]
            )

    with (args.output / "pair_correlation_summary.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["category", "pairs", "mean", "median", "q16", "q84"])
        for category in PAIR_CATEGORIES:
            values = pair_values[category]
            writer.writerow(
                [
                    category,
                    values.size,
                    f"{values.mean():.10g}",
                    f"{np.median(values):.10g}",
                    f"{np.percentile(values, 16):.10g}",
                    f"{np.percentile(values, 84):.10g}",
                ]
            )

    with (args.output / "common_mode_subtraction.csv").open(
        "w", newline=""
    ) as stream:
        fieldnames = list(common_mode_results[0].keys())
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(common_mode_results)

    with (args.output / "pca.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "component",
                "covariance_eigenvalue_adc2",
                "covariance_variance_fraction",
                "correlation_eigenvalue",
                "correlation_variance_fraction",
            ]
        )
        for component, (value, fraction, correlation_value, correlation_fraction) in enumerate(
            zip(
                eigenvalues,
                eigen_fraction,
                correlation_eigenvalues,
                correlation_eigen_fraction,
            ),
            start=1,
        ):
            writer.writerow(
                [
                    component,
                    f"{value:.10g}",
                    f"{fraction:.10g}",
                    f"{correlation_value:.10g}",
                    f"{correlation_fraction:.10g}",
                ]
            )

    physical_labels = [f"C{channel.crystal}_S{channel.sipm}" for channel in channels]
    hardware_labels = [
        f"HW{channels[index].hardware_channel}" for index in hardware_order
    ]
    save_matrix_csv(
        args.output / "correlation_physical.csv", correlation, physical_labels
    )
    save_matrix_csv(
        args.output / "correlation_hardware.csv",
        correlation[np.ix_(hardware_order, hardware_order)],
        hardware_labels,
    )
    np.save(args.output / "covariance_physical.npy", covariance)
    np.save(args.output / "correlation_physical.npy", correlation)
    np.save(args.output / "correlation_winsorized_physical.npy", winsor_correlation)

    report_path = args.output / "pedestal_noise_report.pdf"
    with PdfPages(report_path) as report:
        figure, axes = plt.subplots(
            3,
            1,
            figsize=(15.0, 11.0),
            gridspec_kw={"height_ratios": (1.2, 1.0, 1.0)},
        )
        x_values = np.arange(CHANNELS)
        for crystal in range(25):
            selection = slice(crystal * 16, (crystal + 1) * 16)
            axes[0].plot(
                x_values[selection],
                average_rms[selection],
                linestyle="none",
                marker="o",
                markersize=3.5,
                color=PHYSICAL_COLORS[crystal % 2],
            )
        for boundary in np.arange(1, 25) * 16 - 0.5:
            axes[0].axvline(boundary, color="#999999", linewidth=0.45)
        axes[0].set_xticks(np.arange(25) * 16 + 7.5)
        axes[0].set_xticklabels([str(index) for index in range(25)])
        axes[0].set_ylabel("Mean of 20 sample RMS values [ADC counts]")
        axes[0].set_xlabel("Crystal (SiPM 0--15 within each block)")
        axes[0].grid(axis="y", alpha=0.25)
        axes[0].set_title(
            f"Run {args.run} aligned pedestal noise: all 400 mapped channels"
        )
        for crystal in range(25):
            selection = slice(crystal * 16, (crystal + 1) * 16)
            axes[1].plot(
                x_values[selection],
                average_rms[selection],
                linestyle="none",
                marker="o",
                markersize=3.5,
                color=PHYSICAL_COLORS[crystal % 2],
            )
        for boundary in np.arange(1, 25) * 16 - 0.5:
            axes[1].axvline(boundary, color="#999999", linewidth=0.45)
        zoom_limit = max(6.0, 1.2 * float(np.percentile(average_rms, 90.0)))
        axes[1].set_ylim(0.0, zoom_limit)
        axes[1].set_xticks(np.arange(25) * 16 + 7.5)
        axes[1].set_xticklabels([str(index) for index in range(25)])
        axes[1].set_ylabel("Mean sample RMS [ADC counts]")
        axes[1].set_xlabel("Crystal (zoomed ordinary-channel scale)")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].set_title(
            f"Zoom below {zoom_limit:.1f} ADC counts; higher-noise channels are clipped"
        )
        heatmap = axes[2].imshow(
            average_rms.reshape(25, 16),
            aspect="auto",
            origin="lower",
            cmap="viridis",
        )
        axes[2].set_xlabel("SiPM number")
        axes[2].set_ylabel("Crystal number")
        axes[2].set_xticks(range(16))
        axes[2].set_yticks(range(25))
        figure.colorbar(heatmap, ax=axes[2], label="Mean sample RMS [ADC counts]")
        figure.tight_layout()
        save_figure(figure, plots, "pedestal_rms_all_channels", report)

        figure, axis = plt.subplots(figsize=(15.0, 5.8))
        ordered_channels = [channels[int(index)] for index in hardware_order]
        for fpga in range(4):
            positions = [
                rank
                for rank, channel in enumerate(ordered_channels)
                if channel.fpga == fpga
            ]
            axis.scatter(
                positions,
                average_rms[hardware_order[positions]],
                s=13,
                color=FPGA_COLORS[fpga],
                label=f"FPGA {fpga}",
            )
        draw_group_boundaries(axis, ordered_channels)
        ticks = np.arange(0, CHANNELS, 24)
        axis.set_xticks(ticks)
        axis.set_xticklabels(
            [ordered_channels[position].hardware_channel for position in ticks],
            rotation=90,
        )
        axis.set_xlabel("Mapped channels sorted by absolute hardware channel")
        axis.set_ylabel("Mean sample RMS [ADC counts]")
        axis.set_title("Pedestal RMS in hardware order")
        axis.legend(ncol=4)
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        save_figure(figure, plots, "pedestal_rms_hardware", report)

        top_noisy = np.argsort(average_rms)[::-1][:8]
        figure, axes = plt.subplots(2, 4, figsize=(15.0, 7.5))
        histogram_edges = np.arange(-0.5, 256.5, 2.0)
        for axis, index in zip(axes.flat, top_noisy):
            channel = channels[int(index)]
            selection = np.asarray(valid[:, index], dtype=bool)
            sample_zero = np.asarray(adc[selection, 0, index], dtype=np.float64)
            axis.hist(
                sample_zero,
                bins=histogram_edges,
                histtype="stepfilled",
                color="#56B4E9",
                edgecolor="#0072B2",
                alpha=0.75,
            )
            axis.set_yscale("log")
            axis.set_xlim(-0.5, min(255.5, float(np.percentile(sample_zero, 99.9) + 15.0)))
            axis.set_title(
                f"C{channel.crystal}/S{channel.sipm}, HW {channel.hardware_channel}\n"
                f"mean RMS = {average_rms[index]:.1f} ADC",
                fontsize=9,
            )
            axis.set_xlabel("ADC sample 0")
            axis.set_ylabel("Events")
            axis.grid(alpha=0.2)
        figure.suptitle(
            "Sample-0 distributions of the eight largest-RMS channels\n"
            "Discrete or bimodal pedestal states, rather than Gaussian broadening, dominate several channels"
        )
        figure.tight_layout()
        save_figure(figure, plots, "top_noisy_channel_distributions", report)

        figure, axes = plt.subplots(1, 2, figsize=(15.0, 8.0), sharey=True)
        first = axes[0].imshow(
            sample_rms,
            origin="lower",
            aspect="auto",
            cmap="viridis",
        )
        axes[0].set_title("Physical crystal/SiPM order")
        axes[0].set_xlabel("ADC sample")
        axes[0].set_ylabel("Physical channel index (16 x crystal + SiPM)")
        axes[0].set_xticks(range(SAMPLES))
        second = axes[1].imshow(
            sample_rms[hardware_order],
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=float(np.nanmin(sample_rms)),
            vmax=float(np.nanpercentile(sample_rms, 99.5)),
        )
        axes[1].set_title("Hardware-channel order")
        axes[1].set_xlabel("ADC sample")
        axes[1].set_xticks(range(SAMPLES))
        figure.colorbar(second, ax=axes, label="Per-sample RMS [ADC counts]")
        figure.suptitle("Sample dependence of channel noise")
        save_figure(figure, plots, "sample_rms_heatmaps", report)

        figure = plot_correlation_matrix(
            correlation,
            hardware_order,
            channels,
            (
                f"Instantaneous pedestal-noise correlation in hardware order\n"
                f"{int(strict.sum())} common clean events, all 20 samples"
            ),
            physical=False,
        )
        save_figure(figure, plots, "noise_correlation_hardware", report)

        figure = plot_correlation_matrix(
            correlation,
            physical_order,
            channels,
            (
                f"Instantaneous pedestal-noise correlation in physical order\n"
                f"{int(strict.sum())} common clean events, all 20 samples"
            ),
            physical=True,
        )
        save_figure(figure, plots, "noise_correlation_physical", report)

        figure = plot_correlation_matrix(
            winsor_correlation,
            hardware_order,
            channels,
            "Winsorized (6 robust-sigma) correlation in hardware order",
            physical=False,
        )
        save_figure(
            figure, plots, "noise_correlation_hardware_winsorized", report
        )

        figure = plot_correlation_matrix(
            baseline_correlation,
            hardware_order,
            channels,
            "Correlation of each event's 20-sample channel baseline",
            physical=False,
        )
        save_figure(figure, plots, "event_baseline_correlation_hardware", report)

        figure, axis = plt.subplots(figsize=(12.0, 6.5))
        violin_values = [pair_values[category] for category in PAIR_CATEGORIES]
        violin = axis.violinplot(
            violin_values,
            positions=np.arange(len(PAIR_CATEGORIES)),
            showmeans=False,
            showmedians=True,
            showextrema=False,
            widths=0.8,
        )
        for body in violin["bodies"]:
            body.set_facecolor("#56B4E9")
            body.set_edgecolor("#0072B2")
            body.set_alpha(0.65)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(PAIR_CATEGORIES)))
        axis.set_xticklabels(PAIR_CATEGORIES, rotation=18, ha="right")
        axis.set_ylabel("Off-diagonal Pearson correlation")
        axis.set_title("Pair correlations grouped by shared hardware")
        axis.grid(axis="y", alpha=0.25)
        for position, category in enumerate(PAIR_CATEGORIES):
            median = float(np.median(pair_values[category]))
            axis.text(
                position,
                axis.get_ylim()[1] * 0.92,
                f"median {median:+.3f}",
                ha="center",
                va="top",
                fontsize=8,
                rotation=90,
            )
        figure.tight_layout()
        save_figure(figure, plots, "pair_correlation_by_hardware", report)

        half_labels = [group.label for group in half_groups]
        half_x = np.arange(len(half_groups))
        figure, axes = plt.subplots(2, 1, figsize=(14.0, 8.5), sharex=True)
        width = 0.38
        axes[0].bar(
            half_x - width / 2.0,
            [group.direct_rms for group in half_groups],
            width,
            color="#D55E00",
            label=r"Direct $D=\Sigma r_i/\sqrt{N}$",
        )
        axes[0].bar(
            half_x + width / 2.0,
            [group.alternate_rms for group in half_groups],
            width,
            color="#0072B2",
            label=r"Alternating $A=\Sigma(-1)^{HW_i}r_i/\sqrt{N}$",
        )
        axes[0].set_ylabel("Normalized-sum RMS [ADC counts]")
        axes[0].legend(ncol=2)
        axes[0].grid(axis="y", alpha=0.25)
        axes[1].bar(
            half_x - width / 2.0,
            [group.incoherent_rms for group in half_groups],
            width,
            color="#0072B2",
            label="Incoherent estimate",
        )
        axes[1].bar(
            half_x + width / 2.0,
            [group.coherent_rms for group in half_groups],
            width,
            color="#E69F00",
            label="Coherent amplitude per channel",
        )
        axes[1].set_ylabel("Inferred RMS [ADC counts]")
        axes[1].set_xticks(half_x)
        axes[1].set_xticklabels(half_labels, rotation=45, ha="right")
        axes[1].legend(ncol=2)
        axes[1].grid(axis="y", alpha=0.25)
        figure.suptitle("Direct/alternating half-ASIC noise decomposition")
        figure.tight_layout()
        save_figure(figure, plots, "coherent_incoherent_half_asic", report)

        hierarchy_types = ("block18", "half_asic", "asic", "fpga")
        hierarchy_labels = ("18-channel\nblock", "Half-ASIC", "ASIC", "FPGA")
        figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.3))
        coherent_medians = []
        coherent_q16 = []
        coherent_q84 = []
        fraction_medians = []
        fraction_q16 = []
        fraction_q84 = []
        for group_type in hierarchy_types:
            selected = [group for group in groups if group.group_type == group_type]
            coherent = np.asarray([group.coherent_rms for group in selected])
            fraction = np.asarray([group.coherent_fraction for group in selected])
            coherent_medians.append(float(np.median(coherent)))
            coherent_q16.append(float(np.percentile(coherent, 16)))
            coherent_q84.append(float(np.percentile(coherent, 84)))
            fraction_medians.append(float(np.median(fraction)))
            fraction_q16.append(float(np.percentile(fraction, 16)))
            fraction_q84.append(float(np.percentile(fraction, 84)))
        positions = np.arange(len(hierarchy_types))
        axes[0].errorbar(
            positions,
            coherent_medians,
            yerr=(
                np.asarray(coherent_medians) - np.asarray(coherent_q16),
                np.asarray(coherent_q84) - np.asarray(coherent_medians),
            ),
            fmt="o",
            color="#D55E00",
            capsize=4,
        )
        axes[0].set_ylabel("Coherent RMS per channel [ADC counts]")
        axes[0].set_xticks(positions)
        axes[0].set_xticklabels(hierarchy_labels)
        axes[0].grid(axis="y", alpha=0.25)
        axes[1].errorbar(
            positions,
            100.0 * np.asarray(fraction_medians),
            yerr=(
                100.0
                * (np.asarray(fraction_medians) - np.asarray(fraction_q16)),
                100.0
                * (np.asarray(fraction_q84) - np.asarray(fraction_medians)),
            ),
            fmt="o",
            color="#009E73",
            capsize=4,
        )
        axes[1].set_ylabel("Inferred coherent variance fraction [%]")
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(hierarchy_labels)
        axes[1].grid(axis="y", alpha=0.25)
        figure.suptitle("Coherent-noise scale versus hardware grouping")
        figure.tight_layout()
        save_figure(figure, plots, "coherent_noise_hierarchy", report)

        figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.3))
        temporal = axes[0].imshow(
            time_correlation,
            origin="lower",
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
        )
        axes[0].set_xlabel("ADC sample")
        axes[0].set_ylabel("ADC sample")
        axes[0].set_xticks(range(SAMPLES))
        axes[0].set_yticks(range(SAMPLES))
        axes[0].set_title("Mean 20x20 temporal correlation")
        figure.colorbar(temporal, ax=axes[0], label="Correlation")
        lags = np.arange(SAMPLES)
        autocorrelation = np.asarray(
            [
                np.mean(np.diag(time_correlation, k=int(lag)))
                for lag in lags
            ]
        )
        axes[1].plot(lags, autocorrelation, "o-", color="#0072B2")
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_xlabel("Sample lag")
        axes[1].set_ylabel("Mean temporal correlation")
        axes[1].set_xticks(lags)
        axes[1].grid(alpha=0.25)
        axes[1].set_title("Average temporal autocorrelation")
        figure.tight_layout()
        save_figure(figure, plots, "temporal_noise_correlation", report)

        figure, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
        components = np.arange(1, 21)
        axes[0, 0].bar(
            components, 100.0 * eigen_fraction[:20], color="#0072B2"
        )
        axes[0, 0].set_xlabel("Principal component")
        axes[0, 0].set_ylabel("Covariance fraction [%]")
        axes[0, 0].set_xticks(components)
        axes[0, 0].grid(axis="y", alpha=0.25)
        axes[0, 0].set_title("Raw covariance PCA")
        covariance_pc1 = eigenvectors[:, 0]
        if float(covariance_pc1.sum()) < 0.0:
            covariance_pc1 = -covariance_pc1
        axes[0, 1].plot(
            np.arange(CHANNELS),
            covariance_pc1[hardware_order],
            linestyle="none",
            marker=".",
            markersize=4,
            color="#D55E00",
        )
        draw_group_boundaries(
            axes[0, 1], [channels[int(index)] for index in hardware_order]
        )
        axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
        axes[0, 1].set_xlabel("Mapped hardware-channel rank")
        axes[0, 1].set_ylabel("Covariance PC1 loading")
        axes[0, 1].grid(axis="y", alpha=0.25)
        axes[0, 1].set_title("Raw covariance PC1 (noise-amplitude weighted)")

        axes[1, 0].bar(
            components,
            100.0 * correlation_eigen_fraction[:20],
            color="#009E73",
        )
        axes[1, 0].set_xlabel("Principal component")
        axes[1, 0].set_ylabel("Correlation-matrix fraction [%]")
        axes[1, 0].set_xticks(components)
        axes[1, 0].grid(axis="y", alpha=0.25)
        axes[1, 0].set_title("Standardized correlation PCA")
        correlation_pc1 = correlation_eigenvectors[:, 0]
        if float(correlation_pc1.sum()) < 0.0:
            correlation_pc1 = -correlation_pc1
        axes[1, 1].plot(
            np.arange(CHANNELS),
            correlation_pc1[hardware_order],
            linestyle="none",
            marker=".",
            markersize=4,
            color="#CC79A7",
        )
        draw_group_boundaries(
            axes[1, 1], [channels[int(index)] for index in hardware_order]
        )
        axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
        axes[1, 1].set_xlabel("Mapped hardware-channel rank")
        axes[1, 1].set_ylabel("Correlation PC1 loading")
        axes[1, 1].grid(axis="y", alpha=0.25)
        axes[1, 1].set_title("Correlation PC1 (each channel unit variance)")
        figure.suptitle("Principal components of instantaneous pedestal noise")
        figure.tight_layout()
        save_figure(figure, plots, "noise_pca", report)

        figure, axis = plt.subplots(figsize=(15.0, 5.5))
        axis.plot(
            np.arange(CHANNELS),
            short_rms,
            "o",
            markersize=3.2,
            color="#0072B2",
            label="Short box [6,9]",
        )
        axis.plot(
            np.arange(CHANNELS),
            long_rms,
            "o",
            markersize=3.2,
            color="#D55E00",
            label="Long box [5,14]",
        )
        for boundary in np.arange(1, 25) * 16 - 0.5:
            axis.axvline(boundary, color="#aaaaaa", linewidth=0.45)
        axis.set_xticks(np.arange(25) * 16 + 7.5)
        axis.set_xticklabels(range(25))
        axis.set_xlabel("Crystal (SiPM 0--15 within each block)")
        axis.set_ylabel("Integrated pedestal RMS [ADC counts]")
        axis.set_title(
            "Reconstruction-relevant noise after event pedestal subtraction (samples 0--2)"
        )
        axis.legend()
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        save_figure(figure, plots, "integration_window_noise", report)

        reductions = np.asarray(
            [row["fractional_reduction"] for row in common_mode_results]
        )
        reduction_physical = np.full(CHANNELS, np.nan)
        for row in common_mode_results:
            reduction_physical[int(row["physical_index"])] = row[
                "fractional_reduction"
            ]
        figure, axes = plt.subplots(2, 1, figsize=(15.0, 8.0))
        axes[0].scatter(
            np.arange(CHANNELS),
            100.0 * reduction_physical,
            s=12,
            color="#009E73",
        )
        axes[0].axhline(0.0, color="black", linewidth=0.8)
        for boundary in np.arange(1, 25) * 16 - 0.5:
            axes[0].axvline(boundary, color="#aaaaaa", linewidth=0.4)
        axes[0].set_xticks(np.arange(25) * 16 + 7.5)
        axes[0].set_xticklabels(range(25))
        axes[0].set_ylabel("Validation RMS reduction [%]")
        axes[0].set_xlabel("Crystal (SiPM 0--15 within each block)")
        axes[0].grid(axis="y", alpha=0.25)
        axes[1].hist(
            100.0 * reductions,
            bins=40,
            color="#56B4E9",
            edgecolor="#0072B2",
        )
        axes[1].axvline(
            100.0 * float(np.median(reductions)),
            color="#D55E00",
            linewidth=2,
            label=f"Median {100.0 * np.median(reductions):.2f}%",
        )
        axes[1].set_xlabel("Cross-validated RMS reduction [%]")
        axes[1].set_ylabel("Channels")
        axes[1].legend()
        axes[1].grid(axis="y", alpha=0.25)
        figure.suptitle(
            "Leave-one-channel-out half-ASIC common-mode subtraction\n"
            "Beta trained on alternating events and evaluated on held-out events"
        )
        figure.tight_layout()
        save_figure(figure, plots, "common_mode_subtraction_validation", report)

        strict_indices = np.flatnonzero(strict)
        group_common = np.zeros((strict_indices.size, 4), dtype=np.float64)
        for sample in range(SAMPLES):
            values = np.asarray(adc[strict, sample, :], dtype=np.float64)
            values -= strict_sample_means[:, sample]
            for fpga in range(4):
                indices = np.asarray(
                    [
                        channel.physical_index
                        for channel in channels
                        if channel.fpga == fpga
                    ],
                    dtype=int,
                )
                group_common[:, fpga] += values[:, indices].mean(axis=1) / SAMPLES
        figure, axis = plt.subplots(figsize=(14.0, 5.4))
        block = 100
        for fpga in range(4):
            axis.plot(
                event_numbers[strict],
                group_common[:, fpga],
                linestyle="none",
                marker=".",
                markersize=1.5,
                alpha=0.18,
                color=FPGA_COLORS[fpga],
            )
            if strict_indices.size >= block:
                kernel = np.ones(block) / block
                rolling = np.convolve(group_common[:, fpga], kernel, mode="valid")
                axis.plot(
                    event_numbers[strict][block - 1 :],
                    rolling,
                    linewidth=1.4,
                    color=FPGA_COLORS[fpga],
                    label=f"FPGA {fpga}, {block}-event mean",
                )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xlabel("Aligned event number")
        axis.set_ylabel("Mean 20-sample FPGA common mode [ADC counts]")
        axis.set_title("Pedestal common-mode stability through the run")
        axis.legend(ncol=4)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        save_figure(figure, plots, "common_mode_vs_event", report)

    detector_group = next(group for group in groups if group.group_type == "detector")
    half_coherent = np.asarray([group.coherent_rms for group in half_groups])
    half_incoherent = np.asarray([group.incoherent_rms for group in half_groups])
    half_fraction = np.asarray([group.coherent_fraction for group in half_groups])
    noisiest_half = max(
        half_groups,
        key=lambda group: float(np.median(average_rms[np.asarray(group.indices)])),
    )
    noisiest_half_median = float(
        np.median(average_rms[np.asarray(noisiest_half.indices)])
    )
    noisiest_half_crystals = sorted(
        {channels[index].crystal for index in noisiest_half.indices}
    )
    quality_valid_fraction = np.asarray(
        [channel.valid_fraction for channel in channels], dtype=np.float64
    )
    reject_good = sum(channel.reject_good for channel in channels)
    reject_tot = sum(channel.reject_tot for channel in channels)
    reject_hamming = sum(channel.reject_hamming for channel in channels)
    reject_saturation = sum(channel.reject_saturation for channel in channels)
    top_indices = np.argsort(average_rms)[::-1][:10]
    with (args.output / "summary.txt").open("w") as stream:
        stream.write(f"Aligned pedestal-noise analysis: Run {args.run}\n")
        stream.write("=" * 57 + "\n\n")
        stream.write(f"Aligned events in cache: {events}\n")
        stream.write(
            f"Common 400-channel clean events: {int(strict.sum())} "
            f"({100.0 * strict.mean():.2f}%)\n"
        )
        stream.write(
            "Clean means good mapped channel, 20 samples, no ToT, no Hamming "
            "word, and no ADC code >=1023 for that channel/event.\n\n"
        )
        stream.write("Channel-local quality selection (reason counts can overlap)\n")
        stream.write(
            f"  median valid fraction: {100.0 * np.median(quality_valid_fraction):.3f}%\n"
            f"  valid-fraction range: {100.0 * np.min(quality_valid_fraction):.3f}% -- "
            f"{100.0 * np.max(quality_valid_fraction):.3f}%\n"
            f"  bad-good-flag channel-events: {reject_good}\n"
            f"  ToT-contaminated channel-events: {reject_tot}\n"
            f"  Hamming-contaminated channel-events: {reject_hamming}\n"
            f"  saturated channel-events: {reject_saturation}\n\n"
        )
        stream.write("Per-channel mean-of-20 sample RMS [ADC counts]\n")
        stream.write(
            f"  median: {np.median(average_rms):.4f}\n"
            f"  16--84%: {np.percentile(average_rms, 16):.4f} -- "
            f"{np.percentile(average_rms, 84):.4f}\n"
            f"  minimum--maximum: {np.min(average_rms):.4f} -- "
            f"{np.max(average_rms):.4f}\n"
            f"  median RMS/robust-width ratio: {np.median(tail_ratio):.4f}\n\n"
        )
        stream.write(
            f"  channels above 5 ADC: {int(np.sum(average_rms > 5.0))}/{CHANNELS}\n"
            f"  channels above 10 ADC: {int(np.sum(average_rms > 10.0))}/{CHANNELS}\n"
            f"  channels above 20 ADC: {int(np.sum(average_rms > 20.0))}/{CHANNELS}\n"
            f"  noisiest half-ASIC: {noisiest_half.label}, median "
            f"{noisiest_half_median:.4f} ADC; it contains the mapped channels "
            f"of crystals {','.join(str(value) for value in noisiest_half_crystals)}.\n"
            "  The highest-RMS sample-0 distributions contain discrete/bimodal "
            "pedestal populations rather than a single broad Gaussian.\n\n"
        )
        stream.write("Ten largest average-RMS channels\n")
        for index in top_indices:
            channel = channels[int(index)]
            stream.write(
                f"  C{channel.crystal:02d}/S{channel.sipm:02d}, "
                f"HW {channel.hardware_channel:3d}, F{channel.fpga} "
                f"A{channel.asic} H{channel.half_asic}: "
                f"{average_rms[index]:.4f} ADC\n"
            )
        stream.write("\nOff-diagonal correlation by hardware relation\n")
        for category in PAIR_CATEGORIES:
            values = pair_values[category]
            stream.write(
                f"  {category:24s}: median {np.median(values):+.5f}, "
                f"mean {np.mean(values):+.5f}, "
                f"16--84% {np.percentile(values, 16):+.5f} to "
                f"{np.percentile(values, 84):+.5f}\n"
            )
        stream.write("\nDirect/alternating coherent-noise estimates\n")
        stream.write(
            f"  Detector direct RMS: {detector_group.direct_rms:.4f} ADC\n"
            f"  Detector alternating RMS: {detector_group.alternate_rms:.4f} ADC\n"
            f"  Detector inferred coherent amplitude/channel: "
            f"{detector_group.coherent_rms:.4f} ADC\n"
            f"  Detector inferred coherent variance fraction: "
            f"{100.0 * detector_group.coherent_fraction:.3f}%\n"
            f"  Half-ASIC incoherent RMS median (16--84%): "
            f"{np.median(half_incoherent):.4f} "
            f"({np.percentile(half_incoherent, 16):.4f}--"
            f"{np.percentile(half_incoherent, 84):.4f}) ADC\n"
            f"  Half-ASIC coherent amplitude median (16--84%): "
            f"{np.median(half_coherent):.4f} "
            f"({np.percentile(half_coherent, 16):.4f}--"
            f"{np.percentile(half_coherent, 84):.4f}) ADC\n"
            f"  Half-ASIC coherent variance fraction median (16--84%): "
            f"{100.0 * np.median(half_fraction):.3f}% "
            f"({100.0 * np.percentile(half_fraction, 16):.3f}--"
            f"{100.0 * np.percentile(half_fraction, 84):.3f}%)\n\n"
        )
        stream.write("Temporal and reconstruction-window noise\n")
        stream.write(
            f"  mean lag-1 sample correlation: "
            f"{np.mean(np.diag(time_correlation, k=1)):.4f}\n"
            f"  mean lag-2 sample correlation: "
            f"{np.mean(np.diag(time_correlation, k=2)):.4f}\n"
            f"  median short-box [6,9] RMS: {np.median(short_rms):.4f} ADC\n"
            f"  median long-box [5,14] RMS: {np.median(long_rms):.4f} ADC\n"
            f"  median channelwise long/short RMS ratio: "
            f"{np.median(long_rms / short_rms):.4f}\n\n"
        )
        stream.write("PCA of instantaneous sample covariance\n")
        stream.write(
            f"  PC1 fraction: {100.0 * eigen_fraction[0]:.4f}%\n"
            f"  first 4 PCs: {100.0 * eigen_fraction[:4].sum():.4f}%\n"
            f"  first 16 PCs: {100.0 * eigen_fraction[:16].sum():.4f}%\n"
            "  The raw covariance PCA is dominated by the few very noisy "
            "F2/A0/H0 channels.\n"
            f"  Standardized-correlation PC1: "
            f"{100.0 * correlation_eigen_fraction[0]:.4f}%\n"
            f"  standardized first 4 PCs: "
            f"{100.0 * correlation_eigen_fraction[:4].sum():.4f}%\n"
            f"  standardized first 16 PCs: "
            f"{100.0 * correlation_eigen_fraction[:16].sum():.4f}%\n\n"
        )
        stream.write("Cross-validated half-ASIC common-mode subtraction\n")
        stream.write(
            f"  median channel RMS reduction: "
            f"{100.0 * np.median(reductions):.4f}%\n"
            f"  16--84%: {100.0 * np.percentile(reductions, 16):.4f}% -- "
            f"{100.0 * np.percentile(reductions, 84):.4f}%\n"
            f"  channels improved: {int(np.sum(reductions > 0.0))}/{CHANNELS}\n\n"
        )
        stream.write("Interpretation notes\n")
        stream.write(
            "  The main covariance uses raw ADC counts and subtracts only each "
            "channel/sample's static mean; no event common mode is removed.\n"
            "  The direct/alternating inference assumes equal additive common "
            "mode plus independent noise. Alternating coherent modes can bias "
            "the incoherent estimate, so signed covariance and PCA columns are "
            "also retained in group_noise_decomposition.csv.\n"
            "  The 20 ADC samples are temporally correlated and are not treated "
            "as independent events when defining the clean selection.\n"
        )

    print(f"Pedestal-noise outputs written to {args.output}")
    print(f"Strict clean events: {int(strict.sum())}/{events}")
    print(f"Median per-channel sample RMS: {np.median(average_rms):.4f} ADC")
    print(f"Combined report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
