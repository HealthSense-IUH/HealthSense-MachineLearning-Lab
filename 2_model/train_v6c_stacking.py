"""Điểm chạy huấn luyện mô hình HealthSense AFib V6C Stacking.

Luồng huấn luyện đầy đủ gồm 4 bước (chi tiết được tách gọn trong gói `2_model/v6/`):
1. `v6/dataset.py`: Nạp bảng 14 đặc trưng (4 domain) và khóa nhóm theo bệnh nhân (`domain:subject_id`).
2. `v6/trainer.py`: Sinh xác suất out-of-fold bằng GroupKFold(5) để tránh rò rỉ dữ liệu.
3. `v6/models.py` + `v6/trainer.py`: Huấn luyện Meta-Learner (LogisticRegression) trên OOF và
   huấn luyện lại 3 Base Learners (ExtraTrees, RandomForest, XGBoost) trên toàn tập train.
4. Đóng gói `2_model/models/healthsense_af_v6c_stacking.pkl`.

Chạy từ gốc repo:
    python 2_model/train_v6c_stacking.py
"""

import sys
from pathlib import Path

# Đảm bảo import được gói `v6` dù chạy trực tiếp `python 2_model/train_v6c_stacking.py`
MODEL_DIR = Path(__file__).resolve().parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from v6 import (  # noqa: E402
    fit_final_base_models,
    fit_meta_learner,
    generate_oof_predictions,
    load_training_dataset,
    save_stacking_bundle,
)


def main() -> Path:
    # Bước 1: Đọc dữ liệu train 14 đặc trưng và tạo nhóm bệnh nhân chống data leakage
    features, labels, subject_groups = load_training_dataset()

    # Bước 2: Sinh xác suất Out-Of-Fold bằng GroupKFold(5) theo bệnh nhân
    oof_probabilities = generate_oof_predictions(features, labels, subject_groups)

    # Bước 3: Huấn luyện Meta-Learner trên OOF & refit 3 Base Learners trên toàn tập train
    meta_model = fit_meta_learner(oof_probabilities, labels)
    final_base_models = fit_final_base_models(features, labels)

    # Bước 4: Đóng gói bundle {base_models, meta, features}
    return save_stacking_bundle(final_base_models, meta_model)


if __name__ == "__main__":
    main()
