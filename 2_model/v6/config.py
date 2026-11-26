"""Cấu hình đóng băng (Frozen Config) cho mô hình HealthSense AFib V6C Stacking.

Tất cả danh sách 14 đặc trưng đầu vào, đường dẫn dữ liệu huấn luyện đa miền (4 domain),
siêu tham số huấn luyện và ngưỡng quy tắc bền vững thời gian (Global Rule V2) đều tập trung tại đây
để dễ đối chiếu với bài báo và model card `2_model/models/healthsense_af_v6c_stacking.json`.
"""

from pathlib import Path

# Đường dẫn tương đối tính từ gốc repo HealthSense-MachineLearning-Lab
TRAIN_DATA_PATH = Path(
    "1_prepare_data/data/features/v7/healthsense_af_v6c_pacaware_train.csv"
)
MODEL_OUTPUT_DIR = Path("2_model/models")
MODEL_FILENAME = "healthsense_af_v6c_stacking.pkl"

LABEL_COLUMN = "label_v7"
DOMAIN_COLUMN = "domain"
SUBJECT_COLUMN = "subject_id"

# 14 đặc trưng đầu vào của V6C (trích trên mỗi cửa sổ PPG 30 giây):
# - Miền thời gian (7): HR_mean, Mean_NN, SDNN, RMSSD, NN50, pNN50, CV
# - Miền tần số Welch (3): HF, Total_Power, HF_norm (bỏ nhóm LF vì cửa sổ 30s quá ngắn cho dải LF)
# - Phi tuyến (3): Poincaré SD1, SD2 và Sample Entropy (SampEn)
# - Hình thái sóng PPG (1): PPG_AC (tự tương quan chuẩn hóa của sóng PPG sau bandpass 0.5-8 Hz)
V6_FEATURES: list[str] = [
    "HR_mean",
    "Mean_NN",
    "SDNN",
    "RMSSD",
    "NN50",
    "pNN50",
    "CV",
    "HF",
    "Total_Power",
    "HF_norm",
    "SD1",
    "SD2",
    "SampEn",
    "PPG_AC",
]

# Cross-validation theo bệnh nhân (GroupKFold) để sinh xác suất Out-Of-Fold (OOF) không rò rỉ dữ liệu
N_OOF_FOLDS = 5
RANDOM_STATE = 42

# Tham số đã khóa của quy tắc bền vững thời gian (3_evaluation/results/FROZEN_GLOBAL_RULE_V2.json)
TEMPORAL_RULE_V2 = {
    "window_seconds": 30.0,
    "step_seconds": 10.0,
    "five_window_persistence": {
        "p_min": 0.80,
        "sigma_max": 0.05,
        "consecutive_windows": 5,
    },
    "two_window_high_confidence": {
        "p_min": 0.90,
        "sigma_max": 0.05,
        "consecutive_windows": 2,
    },
}
