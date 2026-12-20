"""Metrics: QWK, accuracy, macro-F1, confusion matrix, RMSE of the continuous score.

Conventions
  * grades are 0..4; QWK and the confusion matrix always use the fixed label set 0..4
    (equals sklearn cohen_kappa_score(weights="quadratic", labels=[0,1,2,3,4])).
  * macro-F1 averages over labels present in y_true or y_pred (sklearn f1_score(average="macro")
    default); undefined precision/recall count as 0.
  * RMSE uses the continuous score (before thresholds) against the true grade.

CLI (val only before the gate):
    python -m eval.metrics preds/<method>.csv --split val [--json out.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

K = 5


def _as_int(a):
    a = np.asarray(a)
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ValueError("grades must be integers")
    return a.astype(int)


def confusion(y_true, y_pred, k: int = K) -> np.ndarray:
    t, p = _as_int(y_true), _as_int(y_pred)
    if t.shape != p.shape:
        raise ValueError("shape mismatch")
    if t.size and (t.min() < 0 or p.min() < 0 or t.max() >= k or p.max() >= k):
        raise ValueError(f"grades must be in 0..{k - 1}")
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (t, p), 1)
    return m


def qwk(y_true, y_pred, k: int = K) -> float:
    o = confusion(y_true, y_pred, k).astype(float)
    n = o.sum()
    if n == 0:
        return float("nan")
    i = np.arange(k)
    w = (i[:, None] - i[None, :]) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / n
    den = (w * e).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - (w * o).sum() / den)


def accuracy(y_true, y_pred) -> float:
    t, p = _as_int(y_true), _as_int(y_pred)
    return float(np.mean(t == p)) if t.size else float("nan")


def macro_f1(y_true, y_pred) -> float:
    t, p = _as_int(y_true), _as_int(y_pred)
    labels = np.union1d(t, p)
    if labels.size == 0:
        return float("nan")
    f1 = []
    for c in labels:
        tp = np.sum((t == c) & (p == c))
        fp = np.sum((t != c) & (p == c))
        fn = np.sum((t == c) & (p != c))
        den = 2 * tp + fp + fn
        f1.append(0.0 if den == 0 else 2 * tp / den)
    return float(np.mean(f1))


def rmse(y_true, score) -> float:
    t = np.asarray(y_true, dtype=float)
    s = np.asarray(score, dtype=float)
    return float(np.sqrt(np.mean((s - t) ** 2))) if t.size else float("nan")


METRICS = {
    "qwk": lambda y, p, s: qwk(y, p),
    "accuracy": lambda y, p, s: accuracy(y, p),
    "macro_f1": lambda y, p, s: macro_f1(y, p),
    "rmse": lambda y, p, s: rmse(y, s),
}


def all_metrics(y_true, y_pred, score) -> dict:
    out = {name: f(y_true, y_pred, score) for name, f in METRICS.items()}
    out["n"] = int(len(y_true))
    return out


def load_split(preds, split: str) -> pd.DataFrame:
    """Rows of one split from a preds CSV/DataFrame, after the gate check."""
    from eval.gate import assert_can_score, assert_preds_locked

    assert_can_score(split)
    df = pd.read_csv(preds, dtype={"image_id": str}) if not isinstance(preds, pd.DataFrame) else preds
    if split == "test" and not isinstance(preds, pd.DataFrame):
        assert_preds_locked(preds)
    d = df[df["split"] == split]
    if d.empty:
        raise ValueError(f"no rows for split {split}")
    return d.reset_index(drop=True)


def evaluate_preds(preds, split: str) -> dict:
    d = load_split(preds, split)
    out = all_metrics(d.true_grade.values, d.pred_grade.values, d.score.values)
    out["confusion"] = confusion(d.true_grade.values, d.pred_grade.values).tolist()
    out["split"] = split
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = evaluate_preds(a.preds, a.split)
    print(json.dumps(res, indent=2))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
