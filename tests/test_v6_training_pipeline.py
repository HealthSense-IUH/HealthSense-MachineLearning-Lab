"""Unit tests for the modular 2_model/v6 V6C Stacking training pipeline."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from xgboost import XGBClassifier

MODEL_DIR = Path(__file__).resolve().parents[1] / "2_model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

import v6  # noqa: E402
from v6 import trainer as v6_trainer  # noqa: E402


def _fast_base_models():
    """Lightweight equivalents of the 3 V6 base learners for fast unit testing."""
    return {
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=10, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=10, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
        ),
    }


def _synthetic_training_csv(path: Path) -> None:
    rng = np.random.default_rng(123)
    rows = []
    domains = ["MIMIC", "DEEPBEAT", "PULSEWATCH", "LIU"]
    for dom in domains:
        # Intentionally reuse subject_id=1..5 across domains to verify domain:subject_id separation
        for subj in range(1, 6):
            label = int((subj + len(dom)) % 2)
            for _ in range(4):
                row = {f: float(rng.normal(label * 2.0, 0.5)) for f in v6.V6_FEATURES}
                row["label_v7"] = label
                row["domain"] = dom
                row["subject_id"] = subj
                rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


class V6TrainingPipelineTests(unittest.TestCase):
    def test_load_training_dataset_prevents_cross_domain_subject_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "train.csv"
            _synthetic_training_csv(csv_path)
            X, y, groups = v6.load_training_dataset(csv_path)

            self.assertEqual(list(X.columns), v6.V6_FEATURES)
            self.assertEqual(len(X), 80)
            self.assertEqual(set(y.unique()), {0, 1})
            # 4 domains x 5 subject_ids = 20 distinct domain:subject_id groups (NOT 5!)
            self.assertEqual(groups.nunique(), 20)

    def test_load_training_dataset_rejects_missing_feature_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_csv = Path(tmp) / "bad.csv"
            pd.DataFrame({"HR_mean": [70.0], "label_v7": [0]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                v6.load_training_dataset(bad_csv)

    def test_load_training_dataset_rejects_inf_nan_and_invalid_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "train.csv"
            _synthetic_training_csv(csv_path)
            df = pd.read_csv(csv_path)

            df_inf = df.copy()
            df_inf.loc[0, "PPG_AC"] = np.inf
            inf_path = Path(tmp) / "inf.csv"
            df_inf.to_csv(inf_path, index=False)
            with self.assertRaises(ValueError):
                v6.load_training_dataset(inf_path)

            df_nan = df.copy()
            df_nan.loc[0, v6.V6_FEATURES] = np.nan
            nan_path = Path(tmp) / "nan.csv"
            df_nan.to_csv(nan_path, index=False)
            with self.assertRaises(ValueError):
                v6.load_training_dataset(nan_path, reject_nan=True)
            cleaned_x, _, _ = v6.load_training_dataset(nan_path, drop_all_nan=True)
            self.assertEqual(len(cleaned_x), len(df) - 1)

            df_bad_label = df.copy()
            df_bad_label.loc[0, "label_v7"] = 2
            bad_label_path = Path(tmp) / "bad_label.csv"
            df_bad_label.to_csv(bad_label_path, index=False)
            with self.assertRaises(ValueError):
                v6.load_training_dataset(bad_label_path)

    def test_check_subject_leakage_detects_cross_split_overlap(self):
        train_groups = pd.Series(["MIMIC:1", "MIMIC:2", "LIU:1"])
        clean_eval = pd.Series(["MIMIC:3", "LIU:2"])
        leaky_eval = pd.Series(["MIMIC:2", "LIU:9"])
        self.assertEqual(v6.check_subject_leakage(train_groups, clean_eval), set())
        self.assertEqual(v6.check_subject_leakage(train_groups, leaky_eval), {"MIMIC:2"})

    def test_end_to_end_oof_stacking_and_bundle_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "train.csv"
            _synthetic_training_csv(csv_path)
            X, y, groups = v6.load_training_dataset(csv_path)

            with patch.object(v6_trainer, "build_base_models", _fast_base_models):
                oof = v6.generate_oof_predictions(X, y, groups, n_splits=5)
                self.assertEqual(oof.shape, (len(X), 3))
                self.assertTrue(np.all((oof >= 0.0) & (oof <= 1.0)))

                meta = v6.fit_meta_learner(oof, y)
                final_bases = v6.fit_final_base_models(X, y)
                out_path = v6.save_stacking_bundle(
                    final_bases, meta, output_dir=Path(tmp), filename="test_v6.pkl"
                )

            loaded = joblib.load(out_path)
            self.assertEqual(loaded["features"], v6.V6_FEATURES)
            self.assertEqual(
                list(loaded["base_models"].keys()), ["ExtraTrees", "RandomForest", "XGBoost"]
            )
            base_probs = np.column_stack(
                [m.predict_proba(X.iloc[:3])[:, 1] for m in loaded["base_models"].values()]
            )
            meta_probs = loaded["meta"].predict_proba(base_probs)[:, 1]
            self.assertEqual(len(meta_probs), 3)
            self.assertTrue(np.all(np.isfinite(meta_probs)))


if __name__ == "__main__":
    unittest.main()
