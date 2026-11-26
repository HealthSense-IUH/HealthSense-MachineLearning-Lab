"""Nạp bảng dữ liệu huấn luyện V6C (4 domain) và tạo khóa nhóm bệnh nhân chống data leakage."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DOMAIN_COLUMN,
    LABEL_COLUMN,
    SUBJECT_COLUMN,
    TRAIN_DATA_PATH,
    V6_FEATURES,
)


def check_subject_leakage(train_groups: pd.Series, eval_groups: pd.Series) -> set[str]:
    """Kiểm tra giao giữa khóa bệnh nhân (`domain:subject_id`) của tập train và tập đánh giá."""
    return set(train_groups.astype(str)) & set(eval_groups.astype(str))


def load_training_dataset(
    data_path: Path = TRAIN_DATA_PATH,
    *,
    reject_nan: bool = False,
    drop_all_nan: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Đọc bảng đặc trưng 14 cột, nhãn AF/non-AF và khóa nhóm theo từng bệnh nhân.

    Khóa nhóm ghép `domain:subject_id` vì các tập dữ liệu độc lập (MIMIC, DeepBeat,
    PulseWatch, Liu) có thể trùng mã bệnh nhân (ví dụ cùng có subject_id = 1).
    Nhờ GroupKFold theo khóa này, cửa sổ của cùng một bệnh nhân không bao giờ nằm
    đồng thời ở tập train và tập validation khi sinh xác suất OOF.

    Mặc định giữ tương thích 100% với bảng V6C đã đóng băng (chỉ cấm tuyệt đối `Inf`).
    Đặt `reject_nan=True` hoặc `drop_all_nan=True` khi cần làm sạch nghiêm ngặt cho huấn luyện mới.
    """
    df = pd.read_csv(data_path, low_memory=False)

    required = [*V6_FEATURES, LABEL_COLUMN, DOMAIN_COLUMN, SUBJECT_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong tập huấn luyện V6: {missing}")

    if df.empty:
        raise ValueError("Bảng dữ liệu huấn luyện V6 trống, không có dòng nào.")

    features = df[V6_FEATURES].astype(float)
    if drop_all_nan:
        keep_mask = ~features.isna().all(axis=1)
        df = df.loc[keep_mask].reset_index(drop=True)
        features = features.loc[keep_mask].reset_index(drop=True)

    feat_array = features.to_numpy()
    if np.isinf(feat_array).any():
        bad_cols = [c for c in V6_FEATURES if np.isinf(features[c].to_numpy()).any()]
        raise ValueError(f"Tập huấn luyện V6 chứa giá trị Inf ở các cột: {bad_cols}")
    if reject_nan and np.isnan(feat_array).any():
        bad_cols = [c for c in V6_FEATURES if np.isnan(features[c].to_numpy()).any()]
        raise ValueError(f"Tập huấn luyện V6 chứa giá trị NaN ở các cột: {bad_cols}")

    if df[LABEL_COLUMN].isna().any():
        raise ValueError(f"Cột nhãn '{LABEL_COLUMN}' chứa giá trị thiếu (NaN).")
    labels = df[LABEL_COLUMN].astype(int)
    invalid_labels = set(labels.unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(
            f"Nhãn huấn luyện V6 phải là nhị phân {{0, 1}}, phát hiện: {invalid_labels}"
        )

    if df[DOMAIN_COLUMN].isna().any() or df[SUBJECT_COLUMN].isna().any():
        raise ValueError("Cột 'domain' hoặc 'subject_id' chứa giá trị thiếu (NaN).")

    domain_str = df[DOMAIN_COLUMN].astype(str).str.strip()
    subject_str = df[SUBJECT_COLUMN].astype(str).str.strip()
    if (domain_str == "").any() or (subject_str == "").any():
        raise ValueError("Cột 'domain' hoặc 'subject_id' chứa chuỗi rỗng.")

    subject_groups = domain_str + ":" + subject_str
    return features, labels, subject_groups
