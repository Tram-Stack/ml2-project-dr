"""Bootstrap confidence intervals and paired bootstrap tests.

* 95% percentile CI, B = 2000 resamples, seed 42 (numpy default_rng(42)); thresholds are fixed
  (fitted once on val), never refitted inside the bootstrap.
* resampling unit: image (default) or near-duplicate group (``by_group=True``: draw as many
  groups as there are, with replacement, and take all their images).
* paired bootstrap: both methods are evaluated on the same resampled images in every draw;
  diff = metric(A) - metric(B); CI = percentiles of the draws; two-sided p-value
  p = min(1, 2 * min((#{d* <= 0} + 1) / (B + 1), (#{d* >= 0} + 1) / (B + 1))).

CLI (val only before the gate):
    python -m eval.bootstrap preds/a.csv --split val [--by-group]
    python -m eval.bootstrap preds/a.csv --vs preds/b.csv --split val [--metric qwk]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from eval.metrics import METRICS, load_split

B_DEFAULT = 2000
SEED = 42
ALPHA = 0.05


def resample_indices(n: int, B: int = B_DEFAULT, seed: int = SEED, groups=None):
    """List of B index arrays (image-level, or group-level when ``groups`` is given)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        return [rng.integers(0, n, n) for _ in range(B)]
    groups = np.asarray(groups)
    if len(groups) != n:
        raise ValueError("groups length mismatch")
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def _ci(draws, alpha=ALPHA):
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), int(d.size)


def bootstrap_ci(y_true, y_pred, score, metrics=None, B=B_DEFAULT, seed=SEED, groups=None, alpha=ALPHA) -> dict:
    y_true, y_pred, score = map(np.asarray, (y_true, y_pred, score))
    metrics = metrics or list(METRICS)
    idx = resample_indices(len(y_true), B, seed, groups)
    out = {}
    for m in metrics:
        f = METRICS[m]
        draws = [f(y_true[i], y_pred[i], score[i]) for i in idx]
        lo, hi, nv = _ci(draws, alpha)
        out[m] = {"point": f(y_true, y_pred, score), "ci_low": lo, "ci_high": hi, "n_valid_draws": nv}
    out["_meta"] = {"B": B, "seed": seed, "alpha": alpha, "unit": "group" if groups is not None else "image",
                    "n": int(len(y_true))}
    return out


def paired_bootstrap(y_true, pred_a, score_a, pred_b, score_b, metric="qwk", B=B_DEFAULT, seed=SEED,
                     groups=None, alpha=ALPHA) -> dict:
    y_true, pred_a, score_a, pred_b, score_b = map(np.asarray, (y_true, pred_a, score_a, pred_b, score_b))
    f = METRICS[metric]
    idx = resample_indices(len(y_true), B, seed, groups)
    d = np.array([f(y_true[i], pred_a[i], score_a[i]) - f(y_true[i], pred_b[i], score_b[i]) for i in idx])
    d = d[np.isfinite(d)]
    lo, hi, nv = _ci(d, alpha)
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (nv + 1), (np.sum(d >= 0) + 1) / (nv + 1)))
    return {"metric": metric, "a": f(y_true, pred_a, score_a), "b": f(y_true, pred_b, score_b),
            "diff": f(y_true, pred_a, score_a) - f(y_true, pred_b, score_b),
            "ci_low": lo, "ci_high": hi, "p_two_sided": float(p), "n_valid_draws": nv,
            "B": B, "seed": seed, "unit": "group" if groups is not None else "image", "n": int(len(y_true))}


def _groups_for(ids):
    from common.io import load_ids

    g = load_ids().set_index("image_id")["group"]
    return g.loc[list(ids)].values


def bootstrap_preds(preds, split="val", by_group=False, B=B_DEFAULT, seed=SEED) -> dict:
    d = load_split(preds, split)
    groups = _groups_for(d.image_id) if by_group else None
    res = bootstrap_ci(d.true_grade.values, d.pred_grade.values, d.score.values, B=B, seed=seed, groups=groups)
    res["_meta"]["split"] = split
    return res


def paired_preds(preds_a, preds_b, split="val", metric="qwk", by_group=False, B=B_DEFAULT, seed=SEED) -> dict:
    a = load_split(preds_a, split)
    b = load_split(preds_b, split)
    if not (a.image_id.tolist() == b.image_id.tolist()):
        raise ValueError("paired bootstrap needs the same images in the same order")
    if not (a.true_grade.values == b.true_grade.values).all():
        raise ValueError("true_grade differs between files")
    groups = _groups_for(a.image_id) if by_group else None
    res = paired_bootstrap(a.true_grade.values, a.pred_grade.values, a.score.values,
                           b.pred_grade.values, b.score.values, metric=metric, B=B, seed=seed, groups=groups)
    res["split"] = split
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds")
    ap.add_argument("--vs")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--metric", default="qwk", choices=list(METRICS))
    ap.add_argument("--by-group", action="store_true")
    ap.add_argument("--B", type=int, default=B_DEFAULT)
    a = ap.parse_args(argv)
    if a.vs:
        res = paired_preds(a.preds, a.vs, a.split, a.metric, a.by_group, a.B)
    else:
        res = bootstrap_preds(a.preds, a.split, a.by_group, a.B)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
