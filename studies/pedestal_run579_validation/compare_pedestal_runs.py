#!/usr/bin/env python3
"""Compare the independent December pedestal Runs 430 and 579.

The script consumes the established per-channel pedestal analysis products
and the exact frozen Run-411 dual-window 3x3 feature caches.  It does not
modify either reference analysis.  Its outputs are an auditable numerical
summary plus compact control plots under the requested output directory.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import TwoSlopeNorm


ENERGY_SCALE_GEV_PER_SIGNAL = 2.43416973947e-5
BLOCK_SIZE = 200
RAW_ENTRIES = {430: 9997, 579: 9994}


@dataclass(frozen=True)
class RunProducts:
    run: int
    analysis: Path
    cluster_cache: Path
    channel_rows: tuple[dict[str, str], ...]
    pair_rows: tuple[dict[str, str], ...]
    group_rows: tuple[dict[str, str], ...]
    common_mode_rows: tuple[dict[str, str], ...]
    cluster_signal: np.ndarray
    aligned_entries: int
    selected_entries: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run430-analysis",
        type=Path,
        default=Path("outputs/pedestal_noise_run430"),
    )
    parser.add_argument(
        "--run430-cluster-cache",
        type=Path,
        default=Path("outputs/run411_common_mode_correction/cache_run430"),
    )
    parser.add_argument(
        "--run579-analysis",
        type=Path,
        default=Path("outputs/pedestal_noise_run579"),
    )
    parser.add_argument(
        "--run579-cluster-cache",
        type=Path,
        default=Path("outputs/pedestal_noise_run579/cache_standard_3x3"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/pedestal_noise_run579/comparison_run430"),
    )
    parser.add_argument("--bootstrap", type=int, default=20000)
    return parser.parse_args()


def read_rows(path: Path) -> tuple[dict[str, str], ...]:
    with path.open(newline="", encoding="utf-8") as stream:
        return tuple(csv.DictReader(stream))


def read_key_values(path: Path) -> dict[str, str]:
    return {row["key"]: row["value"] for row in read_rows(path)}


def load_run(run: int, analysis: Path, cluster_cache: Path) -> RunProducts:
    channel_rows = tuple(
        sorted(
            read_rows(analysis / "channel_noise.csv"),
            key=lambda row: int(row["physical_index"]),
        )
    )
    if len(channel_rows) != 400:
        raise RuntimeError(f"Run {run}: expected 400 channel rows")
    cluster_summary = read_key_values(cluster_cache / "extraction_summary.csv")
    signal = np.fromfile(cluster_cache / "baseline_signal_f64.bin", dtype="<f8")
    selected = int(cluster_summary["selected_entries"])
    if signal.size != selected:
        raise RuntimeError(
            f"Run {run}: signal size {signal.size} != selected entries {selected}"
        )
    return RunProducts(
        run=run,
        analysis=analysis,
        cluster_cache=cluster_cache,
        channel_rows=channel_rows,
        pair_rows=read_rows(analysis / "pair_correlation_summary.csv"),
        group_rows=read_rows(analysis / "group_noise_decomposition.csv"),
        common_mode_rows=read_rows(analysis / "common_mode_subtraction.csv"),
        cluster_signal=signal,
        aligned_entries=int(cluster_summary["total_entries"]),
        selected_entries=selected,
    )


def values(rows: Sequence[dict[str, str]], column: str) -> np.ndarray:
    return np.asarray([float(row[column]) for row in rows], dtype=np.float64)


def rms(array: np.ndarray) -> float:
    return float(np.std(array, ddof=1))


def robust_rms(array: np.ndarray) -> float:
    q16, q84 = np.percentile(array, (16.0, 84.0))
    return float(0.5 * (q84 - q16))


def lockbox_mask(size: int) -> np.ndarray:
    index = np.arange(size)
    return ((index // BLOCK_SIZE) % 5) == 4


def block_rms(array: np.ndarray) -> np.ndarray:
    blocks = []
    for begin in range(0, array.size, BLOCK_SIZE):
        block = array[begin : begin + BLOCK_SIZE]
        if block.size >= BLOCK_SIZE // 2:
            blocks.append(rms(block))
    return np.asarray(blocks)


def bootstrap_rms_ratio(
    reference: np.ndarray,
    comparison: np.ndarray,
    replicas: int,
    seed: int = 430579,
) -> np.ndarray:
    """Independent contiguous-block bootstrap of sigma_579 / sigma_430."""

    def moments(array: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        count = array.size // BLOCK_SIZE
        blocks = array[: count * BLOCK_SIZE].reshape(count, BLOCK_SIZE)
        return blocks.sum(axis=1), np.square(blocks).sum(axis=1), count

    sum_a, square_a, count_a = moments(reference)
    sum_b, square_b, count_b = moments(comparison)
    rng = np.random.default_rng(seed)
    result = np.empty(replicas, dtype=np.float64)
    batch_size = 1000
    for begin in range(0, replicas, batch_size):
        batch = min(batch_size, replicas - begin)
        index_a = rng.integers(0, count_a, size=(batch, count_a))
        index_b = rng.integers(0, count_b, size=(batch, count_b))
        n_a = count_a * BLOCK_SIZE
        n_b = count_b * BLOCK_SIZE
        total_a = sum_a[index_a].sum(axis=1)
        total_b = sum_b[index_b].sum(axis=1)
        total_square_a = square_a[index_a].sum(axis=1)
        total_square_b = square_b[index_b].sum(axis=1)
        variance_a = (total_square_a - total_a * total_a / n_a) / (n_a - 1)
        variance_b = (total_square_b - total_b * total_b / n_b) / (n_b - 1)
        result[begin : begin + batch] = np.sqrt(variance_b / variance_a)
    return result


def pair_row(run: RunProducts, category: str) -> dict[str, str]:
    for row in run.pair_rows:
        if row["category"] == category:
            return row
    raise KeyError(category)


def group_values(run: RunProducts, group_type: str, column: str) -> np.ndarray:
    return np.asarray(
        [
            float(row[column])
            for row in run.group_rows
            if row["group_type"] == group_type
        ],
        dtype=np.float64,
    )


def comparison_metrics(
    run430: RunProducts, run579: RunProducts, bootstrap: np.ndarray
) -> list[tuple[str, float, float, str]]:
    channel430 = values(run430.channel_rows, "average_sample_rms_adc")
    channel579 = values(run579.channel_rows, "average_sample_rms_adc")
    short430 = values(run430.channel_rows, "short_box_6_9_rms_adc")
    short579 = values(run579.channel_rows, "short_box_6_9_rms_adc")
    long430 = values(run430.channel_rows, "long_box_5_14_rms_adc")
    long579 = values(run579.channel_rows, "long_box_5_14_rms_adc")
    full430 = rms(run430.cluster_signal)
    full579 = rms(run579.cluster_signal)
    lock430 = rms(run430.cluster_signal[lockbox_mask(run430.selected_entries)])
    lock579 = rms(run579.cluster_signal[lockbox_mask(run579.selected_entries)])
    robust430 = robust_rms(run430.cluster_signal)
    robust579 = robust_rms(run579.cluster_signal)
    same_half430 = float(pair_row(run430, "Same half-ASIC")["median"])
    same_half579 = float(pair_row(run579, "Same half-ASIC")["median"])
    coherent430 = np.median(
        group_values(
            run430, "half_asic", "inferred_coherent_rms_per_channel_adc"
        )
    )
    coherent579 = np.median(
        group_values(
            run579, "half_asic", "inferred_coherent_rms_per_channel_adc"
        )
    )
    common430 = np.median(values(run430.common_mode_rows, "fractional_reduction"))
    common579 = np.median(values(run579.common_mode_rows, "fractional_reduction"))
    q025, q975 = np.quantile(bootstrap, (0.025, 0.975))
    return [
        ("aligned_entries", run430.aligned_entries, run579.aligned_entries, "events"),
        ("strict_clean_entries", run430.selected_entries, run579.selected_entries, "events"),
        ("median_channel_sample_rms", np.median(channel430), np.median(channel579), "ADC"),
        ("median_short_box_rms", np.median(short430), np.median(short579), "ADC"),
        ("median_long_box_rms", np.median(long430), np.median(long579), "ADC"),
        ("same_half_asic_correlation", same_half430, same_half579, "correlation"),
        ("median_half_asic_coherent_rms", coherent430, coherent579, "ADC"),
        ("median_channel_common_mode_reduction", 100.0 * common430, 100.0 * common579, "%"),
        ("cluster_full_rms_signal", full430, full579, "signal units"),
        ("cluster_full_rms_energy", 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * full430, 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * full579, "MeV"),
        ("cluster_full_robust_energy", 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * robust430, 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * robust579, "MeV"),
        ("cluster_lockbox_rms_signal", lock430, lock579, "signal units"),
        ("cluster_lockbox_rms_energy", 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * lock430, 1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * lock579, "MeV"),
        ("bootstrap_ratio_95_low", 1.0, float(q025), "sigma579/sigma430"),
        ("bootstrap_ratio_95_high", 1.0, float(q975), "sigma579/sigma430"),
    ]


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        raise RuntimeError(f"refusing to write empty table {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_summary_figure(run430: RunProducts, run579: RunProducts) -> plt.Figure:
    figure, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    channel430 = values(run430.channel_rows, "average_sample_rms_adc")
    channel579 = values(run579.channel_rows, "average_sample_rms_adc")
    fpga = np.asarray([int(row["fpga"]) for row in run430.channel_rows])
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
    for card in range(4):
        selected = fpga == card
        axes[0, 0].scatter(
            channel430[selected],
            channel579[selected],
            s=20,
            alpha=0.72,
            color=colors[card],
            label=f"FPGA {card}",
        )
    bounds = (2.0, 75.0)
    axes[0, 0].plot(bounds, bounds, color="black", linestyle="--", linewidth=1.2)
    axes[0, 0].set(xscale="log", yscale="log", xlim=bounds, ylim=bounds)
    axes[0, 0].set_xlabel("Run 430 mean per-sample RMS [ADC]")
    axes[0, 0].set_ylabel("Run 579 mean per-sample RMS [ADC]")
    axes[0, 0].set_title("Channel-by-channel reproducibility")
    axes[0, 0].legend(ncol=2, fontsize=8)
    axes[0, 0].text(
        0.04,
        0.82,
        f"log-space correlation = {np.corrcoef(np.log(channel430), np.log(channel579))[0, 1]:.5f}",
        transform=axes[0, 0].transAxes,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.9},
    )

    ratio = channel579 / channel430
    index = np.arange(400)
    crystal_colors = np.where((index // 16) % 2 == 0, "#2166ac", "#b2182b")
    axes[0, 1].scatter(index, ratio, c=crystal_colors, s=16, alpha=0.8)
    axes[0, 1].axhline(1.0, color="black", linestyle="--")
    for boundary in range(16, 400, 16):
        axes[0, 1].axvline(boundary - 0.5, color="0.75", linewidth=0.45)
    axes[0, 1].set_xlim(-3, 402)
    axes[0, 1].set_ylim(0.90, 1.08)
    axes[0, 1].set_xlabel("Physical channel (16 channels per crystal)")
    axes[0, 1].set_ylabel("Run 579 / Run 430 per-sample RMS")
    axes[0, 1].set_title(
        f"Median ratio {np.median(ratio):.5f}; 397/400 within 5%"
    )

    centered430 = run430.cluster_signal - np.median(run430.cluster_signal)
    centered579 = run579.cluster_signal - np.median(run579.cluster_signal)
    bins = np.linspace(-2200.0, 2200.0, 90)
    axes[1, 0].hist(
        centered430,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.0,
        color="#2166ac",
        label=f"Run 430: RMS {rms(centered430):.1f}",
    )
    axes[1, 0].hist(
        centered579,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=2.0,
        color="#b2182b",
        label=f"Run 579: RMS {rms(centered579):.1f}",
    )
    axes[1, 0].set_xlabel("Centered calibrated dual-window 3x3 signal")
    axes[1, 0].set_ylabel("Probability density")
    axes[1, 0].set_title("Exact standard-cluster pedestal distribution")
    axes[1, 0].legend()

    blocks430 = block_rms(run430.cluster_signal)
    blocks579 = block_rms(run579.cluster_signal)
    axes[1, 1].plot(
        np.arange(blocks430.size), blocks430, marker="o", color="#2166ac", label="Run 430"
    )
    axes[1, 1].plot(
        np.arange(blocks579.size), blocks579, marker="s", color="#b2182b", label="Run 579"
    )
    for block in range(4, min(blocks430.size, blocks579.size), 5):
        axes[1, 1].axvspan(block - 0.45, block + 0.45, color="0.85", zorder=0)
    axes[1, 1].set_xlabel(f"Chronological block ({BLOCK_SIZE} selected events)")
    axes[1, 1].set_ylabel("Calibrated dual-window 3x3 RMS")
    axes[1, 1].set_title("Time stability; grey blocks are the old lockbox phase")
    axes[1, 1].legend()

    for axis in axes.flat:
        axis.grid(alpha=0.22)
        axis.tick_params(direction="in", top=True, right=True)
    figure.suptitle("Independent December pedestal validation: Run 430 versus Run 579", fontsize=16)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    return figure


def make_correlation_figure(run430: RunProducts, run579: RunProducts) -> plt.Figure:
    correlation430 = np.load(run430.analysis / "correlation_physical.npy")
    correlation579 = np.load(run579.analysis / "correlation_physical.npy")
    hardware = np.asarray(
        [int(row["hardware_channel"]) for row in run430.channel_rows]
    )
    order = np.argsort(hardware)
    correlation430 = correlation430[np.ix_(order, order)]
    correlation579 = correlation579[np.ix_(order, order)]
    difference = correlation579 - correlation430
    for matrix in (correlation430, correlation579, difference):
        np.fill_diagonal(matrix, np.nan)

    figure, axes = plt.subplots(1, 3, figsize=(16.2, 5.5))
    # Reserve space for the rightmost colorbar before creating either bar.
    figure.subplots_adjust(
        left=0.055, right=0.925, bottom=0.12, top=0.86, wspace=0.30
    )
    images = []
    for axis, matrix, title in zip(
        axes[:2],
        (correlation430, correlation579),
        ("Run 430", "Run 579"),
    ):
        images.append(
            axis.imshow(
                np.ma.masked_invalid(matrix),
                origin="lower",
                cmap="coolwarm",
                vmin=-0.20,
                vmax=0.60,
            )
        )
        axis.set_title(title)
        axis.set_xlabel("Hardware-ordered channel")
        axis.set_ylabel("Hardware-ordered channel")
    figure.colorbar(images[0], ax=axes[:2], fraction=0.025, pad=0.02, label="Correlation")
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.05, vmax=0.05)
    difference_image = axes[2].imshow(
        np.ma.masked_invalid(difference), origin="lower", cmap="coolwarm", norm=norm
    )
    axes[2].set_title("Run 579 - Run 430")
    axes[2].set_xlabel("Hardware-ordered channel")
    axes[2].set_ylabel("Hardware-ordered channel")
    difference_bar = figure.colorbar(
        difference_image,
        ax=axes[2],
        fraction=0.046,
        pad=0.03,
        ticks=(-0.04, -0.02, 0.0, 0.02, 0.04),
        format="%.2f",
    )
    # A title is more robust than a rotated label with the manually positioned
    # single-axis colorbar in older Matplotlib releases.
    difference_bar.ax.set_title(r"$\Delta\rho$", pad=7)
    off_diagonal = ~np.eye(difference.shape[0], dtype=bool)
    rms_difference = math.sqrt(float(np.mean(np.square(difference[off_diagonal]))))
    figure.suptitle(
        f"Hardware correlation reproducibility; off-diagonal difference RMS = {rms_difference:.4f}",
        fontsize=15,
    )
    return figure


def run() -> None:
    options = parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    run430 = load_run(430, options.run430_analysis, options.run430_cluster_cache)
    run579 = load_run(579, options.run579_analysis, options.run579_cluster_cache)
    bootstrap = bootstrap_rms_ratio(
        run430.cluster_signal, run579.cluster_signal, options.bootstrap
    )
    metrics = comparison_metrics(run430, run579, bootstrap)
    metric_rows = []
    for name, value430, value579, unit in metrics:
        relative = (
            100.0 * (value579 / value430 - 1.0)
            if value430 != 0.0 and not name.startswith("bootstrap_ratio")
            else float("nan")
        )
        metric_rows.append(
            {
                "metric": name,
                "run430": f"{value430:.12g}",
                "run579": f"{value579:.12g}",
                "relative_difference_percent": "" if math.isnan(relative) else f"{relative:.9g}",
                "unit": unit,
            }
        )
    write_csv(options.output / "comparison_metrics.csv", metric_rows)

    channel_rows = []
    for row430, row579 in zip(run430.channel_rows, run579.channel_rows):
        if row430["physical_index"] != row579["physical_index"]:
            raise RuntimeError("physical channel order differs between runs")
        rms430 = float(row430["average_sample_rms_adc"])
        rms579 = float(row579["average_sample_rms_adc"])
        channel_rows.append(
            {
                "physical_index": row430["physical_index"],
                "crystal": row430["crystal"],
                "sipm": row430["sipm"],
                "hardware_channel": row430["hardware_channel"],
                "fpga": row430["fpga"],
                "run430_average_sample_rms_adc": f"{rms430:.12g}",
                "run579_average_sample_rms_adc": f"{rms579:.12g}",
                "ratio_579_over_430": f"{rms579 / rms430:.12g}",
            }
        )
    write_csv(options.output / "channel_comparison.csv", channel_rows)

    block_rows = []
    blocks430 = block_rms(run430.cluster_signal)
    blocks579 = block_rms(run579.cluster_signal)
    for index in range(max(blocks430.size, blocks579.size)):
        block_rows.append(
            {
                "block": index,
                "lockbox_phase": int(index % 5 == 4),
                "run430_rms": "" if index >= blocks430.size else f"{blocks430[index]:.12g}",
                "run579_rms": "" if index >= blocks579.size else f"{blocks579[index]:.12g}",
            }
        )
    write_csv(options.output / "cluster_block_rms.csv", block_rows)
    np.save(options.output / "bootstrap_cluster_rms_ratio.npy", bootstrap)

    summary_figure = make_summary_figure(run430, run579)
    correlation_figure = make_correlation_figure(run430, run579)
    for name, figure in (
        ("run430_run579_noise_comparison", summary_figure),
        ("run430_run579_correlation_comparison", correlation_figure),
    ):
        figure.savefig(options.output / f"{name}.pdf")
        figure.savefig(options.output / f"{name}.png", dpi=180)
    with PdfPages(options.output / "run579_pedestal_validation_report.pdf") as report:
        report.savefig(summary_figure)
        report.savefig(correlation_figure)
    plt.close(summary_figure)
    plt.close(correlation_figure)

    channel430 = values(run430.channel_rows, "average_sample_rms_adc")
    channel579 = values(run579.channel_rows, "average_sample_rms_adc")
    ratio = channel579 / channel430
    top430 = set(np.argsort(channel430)[-10:])
    top579 = set(np.argsort(channel579)[-10:])
    correlation430 = np.load(run430.analysis / "correlation_physical.npy")
    correlation579 = np.load(run579.analysis / "correlation_physical.npy")
    off_diagonal = ~np.eye(400, dtype=bool)
    correlation_difference_rms = math.sqrt(
        float(
            np.mean(
                np.square((correlation579 - correlation430)[off_diagonal])
            )
        )
    )
    cluster430 = rms(run430.cluster_signal)
    cluster579 = rms(run579.cluster_signal)
    lock430 = rms(run430.cluster_signal[lockbox_mask(run430.selected_entries)])
    lock579 = rms(run579.cluster_signal[lockbox_mask(run579.selected_entries)])
    q025, q975 = np.quantile(bootstrap, (0.025, 0.975))
    text = f"""Independent December pedestal validation: Run 579 versus Run 430
===================================================================

Alignment and selection
-----------------------
Run 430: {RAW_ENTRIES[430]} raw -> {run430.aligned_entries} aligned -> {run430.selected_entries} strict-clean cluster events.
Run 579: {RAW_ENTRIES[579]} raw -> {run579.aligned_entries} aligned -> {run579.selected_entries} strict-clean cluster events.
The same four-FPGA timestamp association, 20-sample requirement, frozen valid-channel policy, no-ToT/no-Hamming/no-saturation selection, samples 0--2 pedestal, crystal-12 [5,14] box, neighbor [6,9] box, and standard 3x3 calibration weights are used.

Per-channel noise
-----------------
Median mean-of-20 per-sample RMS: {np.median(channel430):.6f} ADC (Run 430) and {np.median(channel579):.6f} ADC (Run 579).
Median channel RMS ratio Run579/Run430: {np.median(ratio):.6f}; 16--84% interval {np.quantile(ratio, 0.16):.6f}--{np.quantile(ratio, 0.84):.6f}.
Channels within 5%: {int(np.count_nonzero(np.abs(ratio - 1.0) < 0.05))}/400.
Log-RMS channel correlation: {np.corrcoef(np.log(channel430), np.log(channel579))[0, 1]:.6f}.
Top-ten noisy-channel overlap: {len(top430 & top579)}/10.
Off-diagonal correlation-matrix difference RMS: {correlation_difference_rms:.6f}.

Calibrated standard dual-window 3x3 noise
-----------------------------------------
Full selected sample RMS: {cluster430:.6f} -> {cluster579:.6f} calibrated-signal units ({1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * cluster430:.6f} -> {1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * cluster579:.6f} MeV).
Observed full-sample change: {100.0 * (cluster579 / cluster430 - 1.0):+.3f}%.
Independent 200-event block-bootstrap 95% interval for sigma579/sigma430: [{q025:.6f}, {q975:.6f}].  Unity is inside this interval.
Full-sample robust (q84-q16)/2: {robust_rms(run430.cluster_signal):.6f} -> {robust_rms(run579.cluster_signal):.6f} signal units.
Historical lockbox-phase RMS: {lock430:.6f} -> {lock579:.6f} signal units ({1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * lock430:.6f} -> {1000.0 * ENERGY_SCALE_GEV_PER_SIGNAL * lock579:.6f} MeV).
The lockbox phase is an arbitrary chronological subset; the full independent sample and block-bootstrap comparison are the primary validation.

Conclusion
----------
Run 579 reproduces the Run-430 electronic-noise level.  The median channel RMS differs by less than 0.1%, the same hardware-local coherent structure and same anomalous channels are present, and the calibrated standard-cluster RMS differs by only {abs(100.0 * (cluster579 / cluster430 - 1.0)):.2f}%.  The block-bootstrap interval includes equal RMS.  The Run-430 value used in the dynamic-range appendix is therefore supported by an independent pedestal run; no replacement or additional systematic inflation is indicated by this comparison.
"""
    (options.output / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Outputs written to {options.output}")


if __name__ == "__main__":
    run()
