"""Nạp bảng dữ liệu huấn luyện V6C (4 domain) và tạo khóa nhóm bệnh nhân chống data leakage."""

from pathlib import Path

import pandas as pd

from .config import (
    DOMAIN_COLUMN,
    LABEL_COLUMN,
    SUBJECT_COLUMN,
    TRAIN_DATA_PATH,
    V6_FEATURES,
)


def load_training_dataset(
    data_path: Path = TRAIN_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Đọc bảng đặc trưng 14 cột, nhãn AF/non-AF và khóa nhóm theo từng bệnh nhân.

    Khóa nhóm ghép `domain:subject_id` vì các tập dữ liệu độc lập (MIMIC, DeepBeat,
    PulseWatch, Liu) có thể trùng mã bệnh nhân (ví dụ cùng có subject_id = 1).
    Nhờ GroupKFold theo khóa này, cửa sổ của cùng một bệnh nhân không bao giờ nằm
    đồng thời ở tập train và tập validation khi sinh xác suất OOF.
    """
    df = pd.read_csv(data_path, low_memory=False)

    required = [*V6_FEATURES, LABEL_COLUMN, DOMAIN_COLUMN, SUBJECT_COLUMN]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong tập huấn luyện V6: {missing}")

    features = df[V6_FEATURES]
    labels = df[LABEL_COLUMN].astype(int)
    subject_groups = (
        df[DOMAIN_COLUMN].astype(str) + ":" + df[SUBJECT_COLUMN].astype(str)
    )
    return features, labels, subject_groups
