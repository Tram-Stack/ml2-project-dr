"""Nelder–Mead QWK thresholds, fitted on val only.

    grade = number of thresholds t_k with t_k <= score   (score < t1 -> 0, t1 <= score < t2 -> 1, ...)

fit_thresholds: scipy.optimize.minimize(-QWK, x0=[0.5, 1.5, 2.5, 3.5], method="Nelder-Mead")
with scipy default options; the objective sorts the candidate vector before cutting, and the
returned thresholds are sorted, so they are always monotonic (non-decreasing).

CLI:
    python -m eval.thresholds preds/<method>.csv            # fit on val rows, print
    python -m eval.thresholds preds/<method>.csv --write    # also write preds/<method>.thresholds.json
    python -m eval.thresholds preds/<method>.csv --write --apply
          # and rewrite pred_grade for val and test rows from the val-fitted thresholds
Fitting never uses test rows; --apply only cuts test scores (no test metric is computed).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from eval.metrics import qwk

INIT = (0.5, 1.5, 2.5, 3.5)


def apply_thresholds(score, thresholds) -> np.ndarray:
    t = np.sort(np.asarray(thresholds, dtype=float))
    return np.searchsorted(t, np.asarray(score, dtype=float), side="right").astype(int)


def fit_thresholds(score, y_true, init=INIT) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    y_true = np.asarray(y_true).astype(int)
    if not np.all(np.isfinite(score)):
        raise ValueError("non-finite scores")

    def loss(t):
        return -qwk(y_true, apply_thresholds(score, t))

    res = minimize(loss, np.asarray(init, dtype=float), method="Nelder-Mead")
    t = np.sort(res.x)
    # never worse than the initial thresholds (Nelder-Mead keeps x0 in the first simplex)
    if loss(t) > loss(np.asarray(init)):
        t = np.asarray(init, dtype=float)
    return t


def sidecar_path(preds_path) -> Path:
    p = Path(preds_path)
    return p.with_name(p.stem + ".thresholds.json")


def fit_from_preds(preds_path) -> dict:
    df = pd.read_csv(preds_path, dtype={"image_id": str})
    val = df[df["split"] == "val"]
    if val.empty:
        raise ValueError("no val rows")
    t = fit_thresholds(val.score.values, val.true_grade.values)
    return {"thresholds": [float(x) for x in t], "fitted_on": "val", "n_val": int(len(val)),
            "init": list(INIT), "method": "scipy Nelder-Mead, default options, maximise QWK",
            "val_qwk": qwk(val.true_grade.values, apply_thresholds(val.score.values, t))}


def load_thresholds(path) -> np.ndarray:
    return np.asarray(json.loads(Path(path).read_text())["thresholds"], dtype=float)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    res = fit_from_preds(a.preds)
    print(json.dumps(res, indent=2))
    if a.write:
        sidecar_path(a.preds).write_text(json.dumps(res, indent=2) + "\n")
    if a.apply:
        df = pd.read_csv(a.preds, dtype={"image_id": str})
        df["pred_grade"] = apply_thresholds(df.score.values, res["thresholds"])
        df.to_csv(a.preds, index=False)


if __name__ == "__main__":
    main()
