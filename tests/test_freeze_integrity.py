"""Scientific integrity checks for V6_RESEARCH_FREEZE artifacts and Global Rule V2."""

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "2_model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import v6  # noqa: E402


class V6ResearchFreezeIntegrityTests(unittest.TestCase):
    def test_model_card_matches_v6_config_and_freeze_status(self):
        card_path = REPO_ROOT / "2_model" / "models" / "healthsense_af_v6c_stacking.json"
        status_path = REPO_ROOT / "3_evaluation" / "results" / "V6_RESEARCH_FREEZE_STATUS.json"

        card = v6.verify_model_card(card_path)
        status = json.loads(status_path.read_text(encoding="utf-8"))

        self.assertEqual(card["freeze_version"], status["freeze_version"])
        self.assertEqual(card["features"], status["feature_schema"]["features"])
        self.assertEqual(len(card["features"]), 14)

    def test_frozen_global_rule_v2_matches_v6_config(self):
        rule_path = REPO_ROOT / "3_evaluation" / "results" / "FROZEN_GLOBAL_RULE_V2.json"
        frozen = json.loads(rule_path.read_text(encoding="utf-8"))

        base = v6.TEMPORAL_RULE_V2["five_window_persistence"]
        rescue = v6.TEMPORAL_RULE_V2["two_window_high_confidence"]

        self.assertEqual(base["p_min"], frozen["base"]["probability_threshold"])
        self.assertEqual(base["sigma_max"], frozen["base"]["uncertainty_threshold"])
        self.assertEqual(base["consecutive_windows"], frozen["base"]["min_consecutive"])
        self.assertEqual(rescue["p_min"], frozen["rescue"]["probability_threshold"])
        self.assertEqual(rescue["sigma_max"], frozen["rescue"]["uncertainty_threshold"])
        self.assertEqual(rescue["consecutive_windows"], frozen["rescue"]["min_consecutive"])

    def test_temporal_rule_v2_filters_single_spike_and_triggers_both_branches(self):
        # Single high spike -> NO alert
        spike = [
            {"accepted": True, "pMeta": 0.12, "sigmaDis": 0.02, "endS": 30.0},
            {"accepted": True, "pMeta": 0.944, "sigmaDis": 0.02, "endS": 40.0},
            {"accepted": True, "pMeta": 0.18, "sigmaDis": 0.02, "endS": 50.0},
        ]
        self.assertFalse(v6.evaluate_temporal_rule_v2(spike)["alert"])

        # Two consecutive high-confidence windows -> rescue branch at 40s
        rescue = [
            {"accepted": True, "pMeta": 0.92, "sigmaDis": 0.02, "endS": 30.0},
            {"accepted": True, "pMeta": 0.95, "sigmaDis": 0.01, "endS": 40.0},
        ]
        res_rescue = v6.evaluate_temporal_rule_v2(rescue)
        self.assertTrue(res_rescue["alert"])
        self.assertEqual(res_rescue["alertBranch"], "two_window_high_confidence")
        self.assertEqual(res_rescue["alertTimeS"], 40.0)

        # Five consecutive persistent windows -> base branch at 70s
        base = [
            {"accepted": True, "pMeta": 0.84, "sigmaDis": 0.03, "endS": 30.0 + 10.0 * i}
            for i in range(5)
        ]
        res_base = v6.evaluate_temporal_rule_v2(base)
        self.assertTrue(res_base["alert"])
        self.assertEqual(res_base["alertBranch"], "five_window_persistence")
        self.assertEqual(res_base["alertTimeS"], 70.0)

        # SQI gap resets persistence counter
        with_gap = [
            {"accepted": True, "pMeta": 0.95, "sigmaDis": 0.01, "endS": 30.0},
            {"accepted": False, "pMeta": 0.0, "sigmaDis": None, "endS": 40.0},
            {"accepted": True, "pMeta": 0.95, "sigmaDis": 0.01, "endS": 50.0},
        ]
        self.assertFalse(v6.evaluate_temporal_rule_v2(with_gap)["alert"])


if __name__ == "__main__":
    unittest.main()
