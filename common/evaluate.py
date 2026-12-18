"""T-07: khung đánh giá chung cho SVM, RF và B7 fine-tune (bản nháp, Nhóm 1 duyệt).

Mọi model được chấm từ file preds/<model>.csv (common.io), trên cùng các ảnh:
  - metrics: QWK (chính), accuracy, macro-F1, balanced accuracy
  - confusion: ma trận nhầm lẫn 5 x 5
  - bootstrap_ci: khoảng tin cậy 95% của một chỉ số (lấy mẫu lại ảnh test có hoàn lại)
  - paired_bootstrap: hiệu chỉ số giữa hai model trên CÙNG các mẫu bootstrap (model ghép cặp vì cùng ảnh)
  - mcnemar: kiểm định McNemar chính xác trên đúng / sai của hai model (tham khảo thêm)

Tập test chỉ được chấm sau gate T-16: results_table(split="test") báo lỗi nếu không có allow_test=True.
"""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score)

from .io import MODELS, load_preds

GRADES = [0, 1, 2, 3, 4]
SEED = 42


def _qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic", labels=GRADES)


METRICS = {
    "qwk": _qwk,
    "accuracy": accuracy_score,
    "macro_f1": lambda y, p: f1_score(y, p, average="macro", labels=GRADES, zero_division=0),
    "balanced_accuracy": balanced_accuracy_score,
}


def metrics(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    return {name: float(f(y, pred)) for name, f in METRICS.items()}


def confusion(y, pred) -> pd.DataFrame:
    m = confusion_matrix(y, pred, labels=GRADES)
    return pd.DataFrame(m, index=[f"true {g}" for g in GRADES], columns=[f"pred {g}" for g in GRADES])


def _boot_indices(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(y, pred, metric="qwk", n_boot=2000, seed=SEED, level=0.95) -> dict:
    """Khoảng tin cậy percentile của một chỉ số."""
    y, pred, f = np.asarray(y), np.asarray(pred), METRICS[metric]
    vals = np.array([f(y[i], pred[i]) for i in _boot_indices(len(y), n_boot, seed)])
    a = (1 - level) / 2
    return {"value": float(f(y, pred)), "ci_low": float(np.quantile(vals, a)), "ci_high": float(np.quantile(vals, 1 - a))}


def paired_bootstrap(y, pred_a, pred_b, metric="qwk", n_boot=2000, seed=SEED, level=0.95) -> dict:
    """Hiệu f(a) - f(b) trên cùng các mẫu bootstrap. p hai phía = 2 * tỉ lệ mẫu có hiệu đổi dấu (giới hạn 1)."""
    y, a_, b_, f = np.asarray(y), np.asarray(pred_a), np.asarray(pred_b), METRICS[metric]
    diffs = np.array([f(y[i], a_[i]) - f(y[i], b_[i]) for i in _boot_indices(len(y), n_boot, seed)])
    d = f(y, a_) - f(y, b_)
    a = (1 - level) / 2
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"difference": float(d), "ci_low": float(np.quantile(diffs, a)), "ci_high": float(np.quantile(diffs, 1 - a)),
            "p_two_sided": float(p)}


def mcnemar(y, pred_a, pred_b) -> dict:
    """b = ảnh A đúng / B sai, c = A sai / B đúng; kiểm định nhị thức chính xác trên b + c ảnh lệch nhau."""
    y = np.asarray(y)
    ok_a, ok_b = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def results_table(models=MODELS, split="val", allow_test=False, n_boot=2000):
    """Bảng chính (mỗi model một dòng, kèm khoảng tin cậy) và bảng so sánh từng cặp model."""
    if split == "test" and not allow_test:
        raise PermissionError("Tập test chỉ mở sau gate T-16: gọi results_table(split='test', allow_test=True).")
    preds = {m: load_preds(m).query("split == @split").sort_values("image_id").reset_index(drop=True) for m in models}
    ref = preds[models[0]]
    for m, d in preds.items():
        assert (d.image_id.to_numpy() == ref.image_id.to_numpy()).all(), f"{m}: không cùng danh sách ảnh"
        assert (d.true_grade.to_numpy() == ref.true_grade.to_numpy()).all(), f"{m}: nhãn không khớp"
    y = ref.true_grade.to_numpy()

    rows = []
    for m, d in preds.items():
        row = {"model": m, "images": len(d), **metrics(y, d.pred_grade)}
        for metric in ["qwk", "macro_f1"]:
            ci = bootstrap_ci(y, d.pred_grade, metric, n_boot)
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = ci["ci_low"], ci["ci_high"]
        rows.append(row)
    pairs = []
    for a, b in combinations(models, 2):
        pb = paired_bootstrap(y, preds[a].pred_grade, preds[b].pred_grade, "qwk", n_boot)
        mc = mcnemar(y, preds[a].pred_grade, preds[b].pred_grade)
        pairs.append({"model_a": a, "model_b": b, "qwk_difference": pb["difference"], "ci_low": pb["ci_low"],
                      "ci_high": pb["ci_high"], "p_bootstrap": pb["p_two_sided"], **{f"mcnemar_{k}": v for k, v in mc.items()}})
    return pd.DataFrame(rows).set_index("model"), pd.DataFrame(pairs)
