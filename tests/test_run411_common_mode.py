#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "studies"
    / "run411_common_mode"
    / "analyze_common_mode.py"
)
SPEC = importlib.util.spec_from_file_location("run411_common_mode", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CommonModeFeatureTest(unittest.TestCase):
    def cache(self) -> object:
        rows = 6
        rng = np.random.default_rng(4)
        return MODULE.Cache(
            events=np.arange(rows, dtype=np.uint32),
            baseline=np.zeros(rows),
            channel_q=np.zeros((rows, MODULE.CLUSTER_CHANNELS)),
            channel_ped=rng.normal(
                size=(rows, MODULE.CLUSTER_CHANNELS, MODULE.PED_SAMPLES)
            ),
            unmapped_median=rng.normal(
                size=(rows, MODULE.GROUPS, MODULE.SAMPLES)
            ),
            unmapped_mean=rng.normal(
                size=(rows, MODULE.GROUPS, MODULE.SAMPLES)
            ),
            mapped_median=rng.normal(
                size=(rows, MODULE.GROUPS, MODULE.SAMPLES)
            ),
            outer_median=rng.normal(
                size=(rows, MODULE.GROUPS, MODULE.SAMPLES)
            ),
            monitor_count=np.full((rows, MODULE.GROUPS), 4),
        )

    def channels(self) -> dict[str, np.ndarray]:
        crystals = np.repeat(np.asarray(MODULE.CLUSTER_CRYSTALS), 16)
        hardware = np.arange(MODULE.CLUSTER_CHANNELS)
        return {
            "crystal": crystals,
            "half_asic": hardware // 36,
            "hardware_channel": hardware,
        }

    def test_strict_features_ignore_signal_integrals(self) -> None:
        cache = self.cache()
        before, _ = MODULE.block_time_basis(cache, self.channels())
        cache.channel_q[:, :] += 1000.0
        cache.baseline[:] += 50000.0
        after, _ = MODULE.block_time_basis(cache, self.channels())
        np.testing.assert_array_equal(before, after)

    def test_residual_waveform_has_zero_presample_mean(self) -> None:
        cache = self.cache()
        residual = MODULE.residual_waveform(cache.unmapped_median)
        np.testing.assert_allclose(
            np.mean(residual[:, :, : MODULE.PED_SAMPLES], axis=2),
            0.0,
            atol=1.0e-12,
        )

    def test_block_feature_shape(self) -> None:
        features, names = MODULE.block_time_basis(
            self.cache(), self.channels()
        )
        self.assertEqual(features.shape, (6, 27))
        self.assertEqual(len(names), 27)


if __name__ == "__main__":
    unittest.main()
