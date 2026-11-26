# 2. Model (V6C Stacking)

- `train_v6c_stacking.py`: điểm chạy huấn luyện chính (4 bước ngắn gọn, gọi gói `v6/`).
- `v6/`: mã nguồn huấn luyện V6C tách theo từng vai trò để dễ đọc và trình bày hội đồng:
  - `v6/config.py`: 14 đặc trưng đầu vào, đường dẫn dữ liệu, siêu tham số và ngưỡng Temporal Rule V2.
  - `v6/dataset.py`: nạp bảng đặc trưng 4 domain và tạo khóa nhóm bệnh nhân `domain:subject_id` chống data leakage.
  - `v6/models.py`: định nghĩa 3 base learners (`ExtraTrees`, `RandomForest`, `XGBoost`) và meta-learner (`StandardScaler + LogisticRegression`).
  - `v6/trainer.py`: GroupKFold(5) sinh xác suất OOF → train meta-learner → refit 3 base learners → đóng gói bundle `.pkl`.
- `02_train_stacking.ipynb`: bản notebook trực quan kèm kết quả chạy của bước huấn luyện.
- `models/`: model cards (JSON) chứa danh sách đặc trưng, kiến trúc và mã băm SHA-256 (`healthsense_af_v6c_stacking.json`). File `.pkl` (~1.9 GB) không lưu trong git.
- Xem thêm bản đồ chỉ code cho giám khảo tại [`../docs/GUIDE_V6_DEFENSE.md`](../docs/GUIDE_V6_DEFENSE.md).
