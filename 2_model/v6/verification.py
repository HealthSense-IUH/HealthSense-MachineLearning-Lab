"""Kiểm định tính toàn vẹn bản đóng băng V6C (SHA-256, model card) và quy tắc thời gian V2.

Module này cung cấp hàm tái lập gọn sạch cho hội đồng & CI tự động kiểm tra:
1. File model card JSON khớp đúng 14 đặc trưng & 3 base models đã đóng băng.
2. File `.pkl` (nếu có trên đĩa) khớp chính xác mã băm SHA-256.
3. Quy tắc bền vững thời gian 2 nhánh (`evaluate_temporal_rule_v2`) khớp `FROZEN_GLOBAL_RULE_V2.json`.
"""

import hashlib
import json
from pathlib import Path

from .config import TEMPORAL_RULE_V2, V6_FEATURES


def compute_sha256(file_path: Path) -> str:
    """Tính mã băm SHA-256 theo luồng (không nạp toàn bộ file 1.9 GB vào RAM)."""
    with open(file_path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_model_card(card_path: Path, artifact_path: Path | None = None) -> dict:
    """Kiểm tra model card V6C có đúng 14 đặc trưng, kiến trúc 3 base + meta và SHA-256 hợp lệ."""
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card.get("features") != V6_FEATURES:
        raise ValueError(
            f"Danh sách đặc trưng trong model card không khớp V6_FEATURES: {card.get('features')}"
        )
    arch = card.get("architecture") or {}
    if arch.get("base_models") != ["ExtraTrees", "RandomForest", "XGBoost"]:
        raise ValueError(f"Kiến trúc base_models không khớp bản đóng băng: {arch}")
    expected_sha = str(card.get("sha256") or "").strip().lower()
    if len(expected_sha) != 64:
        raise ValueError("Model card thiếu mã băm SHA-256 hợp lệ (64 ký tự hex).")
    if artifact_path is not None:
        actual_sha = compute_sha256(artifact_path)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 không khớp: expected={expected_sha}, actual={actual_sha}")
    return card


def evaluate_temporal_rule_v2(windows: list[dict]) -> dict:
    """Đánh giá quy tắc bền vững thời gian Global Rule V2 trên chuỗi cửa sổ 30s/10s.

    Mỗi phần tử trong `windows` có dạng:
        {"accepted": bool, "pMeta": float, "sigmaDis": float | None, "endS": float}
    Một cửa sổ trượt cổng SQI (`accepted=False`) sẽ reset cả 2 bộ đếm về 0.
    """
    base = TEMPORAL_RULE_V2["five_window_persistence"]
    rescue = TEMPORAL_RULE_V2["two_window_high_confidence"]
    runs = {"two_window_high_confidence": 0, "five_window_persistence": 0}

    for window in windows:
        sigma = window.get("sigmaDis")
        if not window.get("accepted") or sigma is None:
            runs["two_window_high_confidence"] = 0
            runs["five_window_persistence"] = 0
            continue

        p_meta = float(window["pMeta"])
        if p_meta >= rescue["p_min"] and sigma <= rescue["sigma_max"]:
            runs["two_window_high_confidence"] += 1
        else:
            runs["two_window_high_confidence"] = 0
        if runs["two_window_high_confidence"] >= rescue["consecutive_windows"]:
            return {
                "alert": True,
                "alertBranch": "two_window_high_confidence",
                "alertTimeS": window.get("endS"),
            }

        if p_meta >= base["p_min"] and sigma <= base["sigma_max"]:
            runs["five_window_persistence"] += 1
        else:
            runs["five_window_persistence"] = 0
        if runs["five_window_persistence"] >= base["consecutive_windows"]:
            return {
                "alert": True,
                "alertBranch": "five_window_persistence",
                "alertTimeS": window.get("endS"),
            }

    return {"alert": False, "alertBranch": None, "alertTimeS": None}
