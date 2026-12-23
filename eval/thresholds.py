"""Nelder–Mead QWK thresholds, fitted on val only.

    grade = number of thresholds t_k with t_k <= score   (score < t1 -> 0, t1 <= score < t2 -> 1, ...)

fit_thresholds: Nelder–Mead on -QWK from x0 = [0.5, 1.5, 2.5, 3.5], with scipy's default
parameters (reflection 1, expansion 2, contraction 0.5, shrink 0.5, initial steps 5 %,
xatol = fatol = 1e-4, at most 200 * 4 iterations and function calls). The objective sorts the
candidate vector before cutting, and the returned thresholds are sorted, so they are always
monotonic (non-decreasing).

Reproducibility: QWK is a step function of the thresholds, so Nelder–Mead stops on plateaus and
any tiny difference between library versions or CPUs (summation order, argsort tie order) can
end on another plateau. Fitting with scipy.optimize.minimize gave different thresholds on the
DGX and on a laptop for the same scores (20/12/2026). The search below is therefore written in
plain Python floats with the scipy algorithm, a stable sort, and a QWK computed exactly from
integer counts, so the same scores give bit-identical thresholds on any machine.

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
from eval.metrics import qwk

INIT = (0.5, 1.5, 2.5, 3.5)
K = 5
_W = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2      # quadratic weights (int)

# scipy Nelder–Mead defaults (non-adaptive)
RHO, CHI, PSI, SIGMA = 1.0, 2.0, 0.5, 0.5
NONZDELT, ZDELT = 0.05, 0.00025
XATOL = FATOL = 1e-4


def apply_thresholds(score, thresholds) -> np.ndarray:
    t = np.sort(np.asarray(thresholds, dtype=float))
    return np.searchsorted(t, np.asarray(score, dtype=float), side="right").astype(int)


def qwk_exact(y_true, y_pred) -> float:
    """QWK from integer counts: 1 - n * sum(w * O) / sum(w * r c^T), one final division.

    Equal to eval.metrics.qwk up to rounding, but independent of summation order."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    o = np.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K).astype(np.int64)
    n = int(o.sum())
    num = int((_W * o).sum())
    den = int((_W * np.outer(o.sum(1), o.sum(0))).sum())
    if n == 0 or den == 0:
        return float("nan")
    return 1.0 - (n * num) / den


def _nelder_mead(f, x0):
    """scipy.optimize Nelder–Mead (default options) on plain Python floats; stable sort."""
    n = len(x0)
    maxiter = maxfun = 200 * n
    calls = [0]

    def F(x):
        calls[0] += 1
        return f(x)

    sim = [list(map(float, x0))]
    for k in range(n):
        y = list(map(float, x0))
        y[k] = (1 + NONZDELT) * y[k] if y[k] != 0 else ZDELT
        sim.append(y)
    fsim = [F(x) for x in sim]

    def order():
        idx = sorted(range(n + 1), key=lambda i: (fsim[i], i))
        return [sim[i] for i in idx], [fsim[i] for i in idx]

    sim, fsim = order()
    iterations = 1
    while calls[0] < maxfun and iterations < maxiter:
        if (max(abs(sim[j][i] - sim[0][i]) for j in range(1, n + 1) for i in range(n)) <= XATOL
                and max(abs(fsim[0] - fsim[j]) for j in range(1, n + 1)) <= FATOL):
            break
        # left-to-right sum like scipy (np.add.reduce over rows); builtin sum() is compensated
        # from Python 3.12 on and would change the last bit
        xbar = [0.0] * n
        for j in range(n):
            for i in range(n):
                xbar[i] += sim[j][i]
        xbar = [v / n for v in xbar]
        worst = sim[-1]
        xr = [(1 + RHO) * xbar[i] - RHO * worst[i] for i in range(n)]
        fxr = F(xr)
        shrink = False
        if fxr < fsim[0]:
            xe = [(1 + RHO * CHI) * xbar[i] - RHO * CHI * worst[i] for i in range(n)]
            fxe = F(xe)
            sim[-1], fsim[-1] = (xe, fxe) if fxe < fxr else (xr, fxr)
        elif fxr < fsim[-2]:
            sim[-1], fsim[-1] = xr, fxr
        elif fxr < fsim[-1]:                                    # outside contraction
            xc = [(1 + PSI * RHO) * xbar[i] - PSI * RHO * worst[i] for i in range(n)]
            fxc = F(xc)
            if fxc <= fxr:
                sim[-1], fsim[-1] = xc, fxc
            else:
                shrink = True
        else:                                                   # inside contraction
            xcc = [(1 - PSI) * xbar[i] + PSI * worst[i] for i in range(n)]
            fxcc = F(xcc)
            if fxcc < fsim[-1]:
                sim[-1], fsim[-1] = xcc, fxcc
            else:
                shrink = True
        if shrink:
            for j in range(1, n + 1):
                sim[j] = [sim[0][i] + SIGMA * (sim[j][i] - sim[0][i]) for i in range(n)]
                fsim[j] = F(sim[j])
        iterations += 1
        sim, fsim = order()
    return np.array(sim[0], dtype=float)


def fit_thresholds(score, y_true, init=INIT) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    y_true = np.asarray(y_true).astype(int)
    if not np.all(np.isfinite(score)):
        raise ValueError("non-finite scores")

    def loss(t):
        return -qwk_exact(y_true, apply_thresholds(score, t))

    t = np.sort(_nelder_mead(loss, init))
    # never worse than the initial thresholds (Nelder–Mead keeps x0 in the first simplex)
    if loss(t) > loss(np.asarray(init, dtype=float)):
        t = np.asarray(init, dtype=float)
    return t


METHOD = "Nelder-Mead (scipy default parameters, deterministic implementation in eval/thresholds.py), maximise QWK"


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
            "init": list(INIT), "method": METHOD,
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
