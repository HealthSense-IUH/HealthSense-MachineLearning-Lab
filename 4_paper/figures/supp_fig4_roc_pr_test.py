"""Hình 4 của bản thảo: đường ROC và precision-recall của bộ phân loại cố định trên các tập TEST dùng lại.

Vẽ theo quy định hình của tạp chí Computing (template một cột sn-jnl, bề rộng chữ 31pc = 131 mm):
ROC và PR đặt cạnh nhau, chèn ở toàn bề rộng chữ (linewidth) với tỉ lệ 1:1, mọi chữ không chân đúng 8 pt khi in. Ba dataset
phân biệt bằng kiểu nét ngoài màu (chú giải chung ở dưới), chú giải trong từng ô chỉ ghi giá trị và
khoảng tin cậy; không đặt tiêu đề trong hình; diện tích dưới đường PR gọi là "AP" như bản thảo.

Đầu vào: dự đoán khoá 3_evaluation/results/<dataset>_test_locked_predictions.csv (protocol 03; gitignore vì dẫn xuất
từ dữ liệu Synapse) và khoảng tin cậy 3_evaluation/results/window_metrics_subject_cluster_bootstrap.csv (protocol 09).
AUROC/AP tính lại phải trùng bảng bootstrap: PulseWatch 0.9985/0.9890, DeepBeat 0.9904/0.9890,
Liu 0.9866/0.9780.

Chạy từ gốc repo:  PYTHONPATH=. python 4_paper/figures/supp_fig4_roc_pr_test.py
Đầu ra: 4_paper/results/fig4_roc_pr_test.pdf
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "3_evaluation/results"
OUT = ROOT / "4_paper/results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
TEXTWIDTH_IN = 372 / 72.27  # 31pc, bề rộng chữ của sn-jnl một cột

DATASETS = [  # màu Okabe-Ito (an toàn cho người mù màu) và kiểu nét riêng
    ("pulsewatch", "PulseWatch", "#0072B2", "-"),
    ("deepbeat", "DeepBeat", "#D55E00", "--"),
    ("liu", "Liu 2022", "#009E73", "-."),
]

ci = pd.read_csv(ART / "window_metrics_subject_cluster_bootstrap.csv")
ci = ci[(ci["split"] == "REUSED_TEST") & (ci["method"] == "RAW")]


def interval(dataset, metric):
    row = ci[(ci["dataset"] == dataset) & (ci["metric"] == metric)].iloc[0]
    return row["CI95_low"], row["CI95_high"]


fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(TEXTWIDTH_IN, 2.75))
ax_roc.plot([0, 1], [0, 1], color="0.6", linewidth=0.7, linestyle=":")

for key, name, colour, style in DATASETS:
    d = pd.read_csv(ART / f"{key}_test_locked_predictions.csv")
    y, p = d["label"].to_numpy(), d["meta_probability"].to_numpy()

    fpr, tpr, _ = roc_curve(y, p)
    auroc = roc_auc_score(y, p)
    lo, hi = interval(key, "AUROC")
    ax_roc.plot(fpr, tpr, color=colour, linestyle=style, linewidth=1.1,
                label=f"{auroc:.4f} [{lo:.4f}, {hi:.4f}]")

    precision, recall, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    lo, hi = interval(key, "PR_AUC")
    ax_pr.step(recall, precision, where="post", color=colour, linestyle=style, linewidth=1.1,
               label=f"{ap:.4f} [{lo:.4f}, {hi:.4f}]")
    ax_pr.axhline(y.mean(), color=colour, linestyle=":", linewidth=0.8)  # tỉ lệ AF (mốc của AP)
    print(name, "AUROC", round(auroc, 4), "AP", round(ap, 4))

ax_roc.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="Sensitivity")
ax_pr.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
# Chú giải PR đặt giữa 0.52 và 0.85 để không cắt các đường tỉ lệ AF (0.115, 0.448, 0.478)
for ax, letter, title, loc, anchor in ((ax_roc, "a", "AUROC [95% CI]", "lower right", (1.0, 0.0)),
                                       (ax_pr, "b", "AP [95% CI]", "lower left", (0.0, 0.52))):
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.text(-0.2, 1.08, f"({letter})", transform=ax.transAxes, fontweight="bold", va="top")
    ax.legend(loc=loc, frameon=False, handlelength=2.2, title=title, title_fontsize=8,
              borderaxespad=0.2, alignment="left", bbox_to_anchor=anchor)
    ax.spines[["top", "right"]].set_visible(False)
handles = [Line2D([], [], color=c, linestyle=s, linewidth=1.1) for _, _, c, s in DATASETS]
fig.legend(handles, [n for _, n, _, _ in DATASETS], loc="lower center", ncol=3, frameon=False,
           handlelength=2.6)

fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.2, pad=0.3)
fig.savefig(OUT / "fig4_roc_pr_test.pdf")
print("Đã lưu", OUT / "fig4_roc_pr_test.pdf")
