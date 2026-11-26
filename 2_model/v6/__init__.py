"""Gói huấn luyện mô hình HealthSense AFib V6C Stacking (tách gọn để dễ đọc & trình bày)."""

from .config import (
    MODEL_FILENAME,
    MODEL_OUTPUT_DIR,
    N_OOF_FOLDS,
    TEMPORAL_RULE_V2,
    V6_FEATURES,
)
from .dataset import check_subject_leakage, load_training_dataset
from .models import build_base_models, build_meta_model
from .trainer import (
    fit_final_base_models,
    fit_meta_learner,
    generate_oof_predictions,
    save_stacking_bundle,
)
from .verification import (
    compute_sha256,
    evaluate_temporal_rule_v2,
    verify_model_card,
    verify_sha256_manifest,
    verify_split_disjointness,
)

__all__ = [
    "MODEL_FILENAME",
    "MODEL_OUTPUT_DIR",
    "N_OOF_FOLDS",
    "TEMPORAL_RULE_V2",
    "V6_FEATURES",
    "build_base_models",
    "build_meta_model",
    "check_subject_leakage",
    "compute_sha256",
    "evaluate_temporal_rule_v2",
    "fit_final_base_models",
    "fit_meta_learner",
    "generate_oof_predictions",
    "load_training_dataset",
    "save_stacking_bundle",
    "verify_model_card",
    "verify_sha256_manifest",
    "verify_split_disjointness",
]
