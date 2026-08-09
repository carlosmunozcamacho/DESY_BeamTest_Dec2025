#!/usr/bin/env python3
"""Small deterministic tests for pedestal-noise matrix helpers."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_pedestal_noise.py"
SPEC = importlib.util.spec_from_file_location("analyze_pedestal_noise", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load pedestal-noise analysis module")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PedestalNoiseTest(unittest.TestCase):
    def test_correlation_from_covariance(self) -> None:
        covariance = np.asarray([[4.0, 1.0], [1.0, 9.0]])
        correlation = MODULE.correlation_from_covariance(covariance)
        np.testing.assert_allclose(
            correlation, np.asarray([[1.0, 1.0 / 6.0], [1.0 / 6.0, 1.0]])
        )

    def test_pair_category_hierarchy(self) -> None:
        channel = MODULE.Channel(0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 1.0)
        same_block = MODULE.Channel(1, 0, 1, 2, 0, 0, 0, 0, 0, 10, 10, 1.0)
        same_half = MODULE.Channel(2, 1, 0, 18, 0, 0, 0, 1, 1, 10, 10, 1.0)
        same_asic = MODULE.Channel(3, 2, 0, 40, 0, 0, 1, 2, 3, 10, 10, 1.0)
        same_fpga = MODULE.Channel(4, 3, 0, 80, 0, 1, 0, 0, 0, 10, 10, 1.0)
        other_fpga = MODULE.Channel(5, 4, 0, 144, 1, 0, 0, 0, 0, 10, 10, 1.0)
        self.assertEqual(
            MODULE.pair_category(channel, same_block), "Same 18-channel block"
        )
        self.assertEqual(MODULE.pair_category(channel, same_half), "Same half-ASIC")
        self.assertEqual(MODULE.pair_category(channel, same_asic), "Same ASIC")
        self.assertEqual(MODULE.pair_category(channel, same_fpga), "Same FPGA")
        self.assertEqual(
            MODULE.pair_category(channel, other_fpga), "Different FPGA"
        )


if __name__ == "__main__":
    unittest.main()
