"""Quy trình huấn luyện Stacking V6C theo 3 giai đoạn chuẩn không rò rỉ dữ liệu.

Giai đoạn 1 (OOF): Dùng GroupKFold(5) theo bệnh nhân để sinh ma trận xác suất out-of-fold (N x 3).
Giai đoạn 2 (Meta): Huấn luyện LogisticRegression trên ma trận xác suất OOF để học trọng số gộp.
Giai đoạn 3 (Final): Huấn luyện lại 3 base learners trên 100% tập train và đóng gói bundle `.pkl`.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from .config import MODEL_FILENAME, MODEL_OUTPUT_DIR, N_OOF_FOLDS, V6_FEATURES
from .models import build_base_models, build_meta_model


def generate_oof_predictions(
    features: pd.DataFrame,
    labels: pd.Series,
    subject_groups: pd.Series,
    n_splits: int = N_OOF_FOLDS,
) -> np.ndarray:
    """Sinh ma trận xác suất out-of-fold (shape: n_samples x 3) bằng GroupKFold theo bệnh nhân."""
    if n_splits < 2:
        raise ValueError(f"n_splits phải >= 2 để tạo dự đoán OOF, nhận được: {n_splits}")
    n_unique_groups = int(subject_groups.nunique())
    if n_unique_groups < n_splits:
        raise ValueError(f"Số nhóm bệnh nhân ({n_unique_groups}) nhỏ hơn n_splits ({n_splits}).")

    base_names = list(build_base_models().keys())
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros((len(features), len(base_names)), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(features, labels, subject_groups)):
        # Bảo đảm tuyệt đối không có bệnh nhân nào xuất hiện ở cả train lẫn validation trong cùng fold
        overlap = set(subject_groups.iloc[train_idx]) & set(subject_groups.iloc[val_idx])
        if overlap:
            raise RuntimeError(f"Phát hiện rò rỉ bệnh nhân ở fold {fold + 1}: {overlap}")

        print(f"FOLD {fold + 1}/{n_splits}")
        fold_models = build_base_models()
        for col_idx, name in enumerate(base_names):
            print(f"  - Training {name}")
            model = fold_models[name]
            model.fit(features.iloc[train_idx], labels.iloc[train_idx])
            oof[val_idx, col_idx] = model.predict_proba(features.iloc[val_idx])[:, 1]

    return oof


def fit_meta_learner(oof_probabilities: np.ndarray, labels: pd.Series) -> Pipeline:
    """Huấn luyện meta-learner (StandardScaler + LogisticRegression) trên xác suất OOF."""
    meta = build_meta_model()
    meta.fit(oof_probabilities, labels)
    return meta


def fit_final_base_models(features: pd.DataFrame, labels: pd.Series) -> dict[str, object]:
    """Huấn luyện lại 3 base learners trên toàn bộ tập train để phục vụ suy luận thực tế."""
    models = build_base_models()
    for name, model in models.items():
        print(f"FINAL TRAIN: {name}")
        model.fit(features, labels)
    return models


def save_stacking_bundle(
    base_models: dict[str, object],
    meta_model: Pipeline,
    output_dir: Path = MODEL_OUTPUT_DIR,
    filename: str = MODEL_FILENAME,
) -> Path:
    """Đóng gói bundle V6C gồm 3 base models, meta-learner và đúng thứ tự 14 tên đặc trưng."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    bundle = {
        "base_models": base_models,
        "meta": meta_model,
        "features": V6_FEATURES,
    }
    joblib.dump(bundle, output_path)
    print(f"Saved V6C stacking bundle to {output_path}")
    return output_path
