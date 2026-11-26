"""Unit tests for healthsense_core PPG signal processing and 16 HRV features."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from healthsense_core import config, hrv_features, signal_processing

REPO_ROOT = Path(__file__).resolve().parents[1]
MIMIC_SAMPLE = (
    REPO_ROOT
    / "1_prepare_data"
    / "data"
    / "raw"
    / "mimic_perform"
    / "non-af"
    / "mimic_perform_non_af_002_data.csv"
)


class SignalAndHrvTests(unittest.TestCase):
    def test_synthetic_ppg_extracts_valid_nn_and_16_finite_hrv_features(self):
        fs = 125.0
        t = np.arange(int(35 * fs)) / fs
        ppg = np.sin(2 * np.pi * 1.2 * t) + 0.2 * np.sin(2 * np.pi * 2.4 * t)

        nn_ms, nn_times = signal_processing.extract_nn_series(ppg, fs=fs)
        self.assertGreaterEqual(len(nn_ms), 30)
        self.assertTrue(np.all((nn_ms >= config.NN_MIN_MS) & (nn_ms <= config.NN_MAX_MS)))

        feats = hrv_features.compute_hrv_features(nn_ms, nn_times)
        self.assertEqual(set(feats.keys()), set(config.ALL_FEATURES))
        for name, val in feats.items():
            self.assertTrue(np.isfinite(val), f"Feature {name} is not finite: {val}")
        self.assertAlmostEqual(feats["HR_mean"], 72.0, delta=3.0)

    def test_flat_signal_returns_empty_beats_and_nn(self):
        beats = signal_processing.detect_beats(np.zeros(500), fs=125.0)
        self.assertEqual(len(beats), 0)
        nn, nn_t = signal_processing.beats_to_nn(beats)
        self.assertEqual(len(nn), 0)
        self.assertEqual(len(nn_t), 0)

    def test_real_mimic_recording_extracts_physiological_hrv(self):
        if not MIMIC_SAMPLE.is_file():
            self.skipTest("MIMIC sample CSV not present")
        ppg = pd.read_csv(MIMIC_SAMPLE, usecols=["PPG"])["PPG"].to_numpy(dtype=float)
        seg = ppg[60 * 125 : 90 * 125]
        nn_ms, nn_times = signal_processing.extract_nn_series(seg, fs=125.0)
        self.assertGreaterEqual(len(nn_ms), config.MIN_BEATS_PER_WINDOW)
        feats = hrv_features.compute_hrv_features(nn_ms, nn_times)
        self.assertGreater(feats["HR_mean"], 30.0)
        self.assertLess(feats["HR_mean"], 220.0)


if __name__ == "__main__":
    unittest.main()
