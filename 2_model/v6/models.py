"""Kiến trúc mô hình V6C Stacking: 3 bộ phân loại gốc (Base Learners) + 1 Meta-Learner."""

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE


def build_base_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Khởi tạo 3 base learners cùng học trên 14 đặc trưng PPG/HRV.

    - ExtraTrees & RandomForest: mô hình bagging cây quyết định, cân bằng lớp `balanced`.
    - XGBoost: mô hình gradient boosting (tree_method='hist') bắt tương tác phi tuyến tinh hơn.
    Sự khác biệt giữa 3 mô hình còn cung cấp độ bất đồng `sigma_dis` cho quy tắc thời gian.
    """
    return {
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=600,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
        ),
    }


def build_meta_model() -> Pipeline:
    """Meta-learner ghép 3 xác suất đầu ra của base learners thành xác suất cuối P_meta.

    Gồm StandardScaler + LogisticRegression tuyến tính để tránh overfitting ở tầng gộp.
    """
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000)),
        ]
    )
