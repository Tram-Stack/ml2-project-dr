"""Cắt điểm hồi quy thành độ DR 0-4 bằng 4 ngưỡng, chọn ngưỡng bằng Nelder-Mead để tối đa QWK.

Cùng cách làm với OptimizedRounder của B7 (khởi tạo 0.5 / 1.5 / 2.5 / 3.5), viết lại dạng vector cho nhanh.
Quy tắc: ngưỡng CHỈ fit trên tập val (hoặc dự đoán out-of-fold trên train), rồi áp một lần lên test.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

INIT_THRESHOLDS = (0.5, 1.5, 2.5, 3.5)


def apply_thresholds(scores, thresholds) -> np.ndarray:
    """score < t0 -> 0, t0 <= score < t1 -> 1, ..., score >= t3 -> 4."""
    return np.searchsorted(np.sort(np.asarray(thresholds)), np.asarray(scores), side="right")


def qwk(y_true, y_pred) -> float:
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def fit_thresholds(scores, y_true, init=INIT_THRESHOLDS) -> np.ndarray:
    """Tìm 4 ngưỡng tối đa QWK trên (scores, y_true). Trả về ngưỡng đã sắp xếp."""
    scores, y_true = np.asarray(scores, float), np.asarray(y_true)
    res = minimize(lambda t: -qwk(y_true, apply_thresholds(scores, t)),
                   x0=np.asarray(init, float), method="Nelder-Mead")
    return np.sort(res.x)
