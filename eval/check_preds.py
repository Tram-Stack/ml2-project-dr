"""Validate a preds CSV (no metric is computed, so it is allowed before the gate).

Checks
  1. columns are exactly: image_id, split, true_grade, score, pred_grade
  2. rows = every val and test image of splits/all_ids.csv exactly once, in all_ids order;
     split column equals the assigned split; no train rows
  3. true_grade equals the competition label (integer 0..4)
  4. score is finite
  5. pred_grade is an integer 0..4 and equals apply_thresholds(score, t) on every row, with t from
     the sidecar <stem>.thresholds.json if present, otherwise refitted on the val rows
  6. (sidecar present) its thresholds equal a refit on val; mismatch = warning, error with --strict

    python -m eval.check_preds preds/*.csv [--strict]      exit 1 if any file fails
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.io import load_ids
from eval.thresholds import apply_thresholds, fit_thresholds, load_thresholds, sidecar_path

COLUMNS = ["image_id", "split", "true_grade", "score", "pred_grade"]


def check_preds(path, thresholds=None, strict=False, ids=None) -> dict:
    errors, warnings = [], []
    path = Path(path)
    try:
        df = pd.read_csv(path, dtype={"image_id": str, "split": str})
    except Exception as e:  # noqa: BLE001
        return {"file": path.name, "ok": False, "errors": [f"unreadable: {e}"], "warnings": []}
    if list(df.columns) != COLUMNS:
        errors.append(f"columns {list(df.columns)} != {COLUMNS}")
        return {"file": path.name, "ok": False, "errors": errors, "warnings": warnings}
    ids = load_ids() if ids is None else ids
    exp = ids[ids.split.isin(["val", "test"])].reset_index(drop=True)
    if df.image_id.duplicated().any():
        errors.append(f"{int(df.image_id.duplicated().sum())} duplicated image_id")
    if len(df) != len(exp) or df.image_id.tolist() != exp.image_id.tolist():
        missing = set(exp.image_id) - set(df.image_id)
        extra = set(df.image_id) - set(exp.image_id)
        errors.append(f"ids/order differ from all_ids val+test (rows {len(df)} vs {len(exp)}, "
                      f"missing {len(missing)}, extra {len(extra)})")
    else:
        if not (df.split.values == exp.split.values).all():
            errors.append(f"{int((df.split.values != exp.split.values).sum())} rows with wrong split")
        tg = pd.to_numeric(df.true_grade, errors="coerce")
        if tg.isna().any() or not (tg == tg.round()).all():
            errors.append("true_grade not integer")
        elif not (tg.astype(int).values == exp.grade.values).all():
            errors.append(f"{int((tg.astype(int).values != exp.grade.values).sum())} true_grade mismatches")
    score = pd.to_numeric(df.score, errors="coerce").values.astype(float)
    if not np.all(np.isfinite(score)):
        errors.append(f"{int((~np.isfinite(score)).sum())} non-finite scores")
    pg = pd.to_numeric(df.pred_grade, errors="coerce")
    if pg.isna().any() or not (pg == pg.round()).all() or not pg.between(0, 4).all():
        errors.append("pred_grade must be integers in 0..4")
    info = {}
    if not errors:
        val = df[df.split == "val"]
        refit = fit_thresholds(val.score.values, val.true_grade.values)
        sc = sidecar_path(path)
        if thresholds is not None:
            t, src = np.asarray(thresholds, dtype=float), "given"
        elif sc.is_file():
            t, src = load_thresholds(sc), "sidecar"
        else:
            t, src = refit, "refit_on_val"
        if np.any(np.diff(t) < 0):
            errors.append("thresholds not monotonic")
        bad = int((apply_thresholds(score, t) != pg.astype(int).values).sum())
        if bad:
            errors.append(f"{bad} pred_grade values inconsistent with thresholds ({src})")
        if src != "refit_on_val" and not np.allclose(t, refit, atol=1e-6):
            msg = f"thresholds ({src}) {np.round(t, 4).tolist()} differ from val refit {np.round(refit, 4).tolist()}"
            (errors if strict else warnings).append(msg)
        info = {"thresholds": [float(x) for x in t], "thresholds_source": src,
                "n_val": int((df.split == "val").sum()), "n_test": int((df.split == "test").sum())}
    return {"file": path.name, "ok": not errors, "errors": errors, "warnings": warnings, **info}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ids = load_ids()
    res = [check_preds(p, strict=a.strict, ids=ids) for p in a.preds]
    for r in res:
        print(("PASS " if r["ok"] else "FAIL ") + r["file"])
        for e in r["errors"]:
            print("   error:", e)
        for w in r["warnings"]:
            print("   warning:", w)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n")
    sys.exit(0 if all(r["ok"] for r in res) else 1)


if __name__ == "__main__":
    main()
