"""Phân tích bổ sung: độ nhạy và độ đặc hiệu ở mức cửa sổ của bộ phân loại cố định trên TEST dùng lại.

Bản thảo báo cáo AUROC, AP và Brier (không phụ thuộc ngưỡng) cho ba tập TEST. Script này bổ sung các
chỉ số phụ thuộc ngưỡng ở ba ngưỡng xác suất mà hệ thống dùng: 0.5 (ngưỡng mặc định), 0.80 và 0.90
(hai ngưỡng của quy tắc temporal persistence). KHÔNG chọn ngưỡng trên TEST: ba ngưỡng đã cố định từ trước.

Đầu vào: dự đoán khoá 3_evaluation/results/<dataset>_test_locked_predictions.csv (protocol 01; gitignore vì
dẫn xuất từ dữ liệu Synapse). Nhãn 1 = AF, 0 = không AF (gồm cả PAC/PVC).

Khoảng tin cậy 95%: bootstrap theo cụm người tham gia (lấy mẫu lại người tham gia, không lấy mẫu lại cửa sổ),
5.000 lần, phân vị 2.5-97.5, như 3_evaluation/protocol/09_subject_cluster_bootstrap.py; lần lấy mẫu chỉ có
một lớp bị loại.

Kiểm tra: DeepBeat ở ngưỡng 0.5 phải cho độ nhạy 0.98 và độ đặc hiệu 0.86 như đã báo cáo ở phần so sánh với CNN.

Chạy từ gốc repo:  PYTHONPATH=. python 4_paper/analyses/supp_window_threshold_metrics_test.py
Đầu ra (chỉ số tổng hợp, không có dòng theo cửa sổ hay theo người):
4_paper/results/window_threshold_metrics_test_summary.csv và window_threshold_metrics_test_run_info.json
"""
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["pulsewatch", "deepbeat", "liu"]
THRESHOLDS = [0.5, 0.8, 0.9]
N_BOOT = 5000
SEED = 20261202


def rates(tp, fn, tn, fp):
    """Bốn chỉ số từ bảng nhầm lẫn; trả NaN khi mẫu số bằng 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "Sensitivity": np.where(tp + fn > 0, tp / (tp + fn), np.nan),
            "Specificity": np.where(tn + fp > 0, tn / (tn + fp), np.nan),
            "PPV": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
            "NPV": np.where(tn + fn > 0, tn / (tn + fn), np.nan),
        }


rng = np.random.default_rng(SEED)
rows = []
for dataset in DATASETS:
    d = pd.read_csv(ART / f"{dataset}_test_locked_predictions.csv", low_memory=False)
    d["subject_id"] = d["subject_id"].astype(str)
    y = d["label"].astype(int).to_numpy()
    p = d["meta_probability"].astype(float).to_numpy()
    subjects, codes = np.unique(d["subject_id"].to_numpy(), return_inverse=True)
    n_subj = len(subjects)
    # Mỗi lần bootstrap lấy lại n_subj người tham gia (có hoàn lại); đếm số lần mỗi người được chọn.
    draws = rng.integers(0, n_subj, size=(N_BOOT, n_subj))
    weight = np.stack([np.bincount(r, minlength=n_subj) for r in draws]).astype(float)
    pos = np.bincount(codes, weights=(y == 1), minlength=n_subj)
    neg = np.bincount(codes, weights=(y == 0), minlength=n_subj)
    both = ((weight @ pos) > 0) & ((weight @ neg) > 0)  # loại lần lấy mẫu chỉ có một lớp
    for thr in THRESHOLDS:
        pred = p >= thr
        per = {
            "tp": np.bincount(codes, weights=(pred & (y == 1)), minlength=n_subj),
            "fn": np.bincount(codes, weights=(~pred & (y == 1)), minlength=n_subj),
            "tn": np.bincount(codes, weights=(~pred & (y == 0)), minlength=n_subj),
            "fp": np.bincount(codes, weights=(pred & (y == 0)), minlength=n_subj),
        }
        tot = {k: float(v.sum()) for k, v in per.items()}
        point = rates(tot["tp"], tot["fn"], tot["tn"], tot["fp"])
        boot = rates(*(weight[both] @ per[k] for k in ("tp", "fn", "tn", "fp")))
        for metric in ("Sensitivity", "Specificity", "PPV", "NPV"):
            b = boot[metric]
            b = b[np.isfinite(b)]
            rows.append({
                "dataset": dataset, "split": "REUSED_TEST", "threshold": thr, "metric": metric,
                "point_estimate": float(point[metric]),
                "CI95_low": float(np.quantile(b, 0.025)), "CI95_high": float(np.quantile(b, 0.975)),
                "TP": int(tot["tp"]), "FN": int(tot["fn"]), "TN": int(tot["tn"]), "FP": int(tot["fp"]),
                "n_windows": int(len(y)), "n_af_windows": int((y == 1).sum()), "n_participants": int(n_subj),
                "valid_bootstrap_samples": int(len(b)), "requested_bootstrap_samples": N_BOOT,
                "bootstrap_unit": "subject_id",
            })

out = pd.DataFrame(rows)
out.to_csv(OUT / "window_threshold_metrics_test_summary.csv", index=False, lineterminator="\n")
info = {"script": "4_paper/analyses/supp_window_threshold_metrics_test.py", "seed": SEED, "n_boot": N_BOOT,
        "thresholds": THRESHOLDS, "probability": "meta_probability (RAW)", "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__}
(OUT / "window_threshold_metrics_test_run_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")

show = out.pivot_table(index=["dataset", "threshold"], columns="metric", values="point_estimate", sort=False)
print(show.round(4).to_string())
print(out[out["threshold"] == 0.5][["dataset", "metric", "point_estimate", "CI95_low", "CI95_high", "TP", "FN",
                                    "TN", "FP", "valid_bootstrap_samples"]].round(4).to_string(index=False))
