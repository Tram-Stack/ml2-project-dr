"""T-13 cross-review checks for a classical run (SVR / RandomForest on frozen B7 features).

    python -m review.check_classical --method svm --preds preds/svm.csv \
        [--features features/cnn_eyepacs.npy] [--scaler path.joblib] [--grid grid.csv] \
        [--source train_svm.py ...] [--json review/out.json]

Runtime checks (FAIL = protocol violation):
  R1 preds file passes eval.check_preds --strict (ids/order, finite scores, val-fitted thresholds)
  R2 scaler statistics (mean_, scale_) equal those of the TRAIN rows of the feature matrix,
     and differ from train+val and from all rows                       (needs --features --scaler)
  R3 grid log: no column mentions test; the selected config is argmin of val RMSE;
     the grid covers the board grid (SVR C x epsilon, RF max_features x min_samples_leaf)
  R4 val RMSE of the selected grid row reproduces the RMSE of the val rows in the preds file
  R5 features: 3662 rows (all_ids order), finite values
Static checks on --source files (FAIL / WARN, heuristic, line numbers printed for the reviewer):
  S1 scaler .fit/.fit_transform argument mentions val/test/all  -> FAIL; does not mention train -> WARN
  S2 GridSearchCV / cross_val_* / KFold used for selection        -> WARN (selection must use the fixed val split)
  S3 a metric call or label access combined with 'test' on the same line -> FAIL
     (test metrics or test labels before the gate)
Grid log format expected: one row per config with the hyper-parameter columns
(C, epsilon | max_features, min_samples_leaf), a 'val_rmse' column and a boolean 'selected'.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common.io import load_ids
from eval.check_preds import check_preds
from eval.metrics import rmse

BOARD_GRID = {
    "svm": {"C": [0.1, 1, 10, 100], "epsilon": [0.1, 0.5]},
    "rf": {"max_features": ["sqrt", 0.1, 0.3], "min_samples_leaf": [1, 5, 10]},
}
METRIC_RE = re.compile(r"\b(qwk|cohen_kappa\w*|accuracy\w*|f1_score|macro_f1|mean_squared_error|rmse|r2_score|"
                       r"evaluate_preds|all_metrics|confusion\w*)\s*\(", re.I)
LABEL_RE = re.compile(r"(true_grade|grade|diagnosis|y_test|label)", re.I)


def _load_obj(path):
    path = Path(path)
    if path.suffix in (".joblib", ".jl"):
        import joblib

        return joblib.load(path)
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def check_scaler(features, scaler, ids, tol=1e-5):
    out = []
    X = np.load(features, mmap_mode="r")
    if X.shape[0] != len(ids):
        return [("FAIL", "R5", f"features have {X.shape[0]} rows, all_ids has {len(ids)}")]
    if not np.all(np.isfinite(X)):
        out.append(("FAIL", "R5", "non-finite feature values"))
    else:
        out.append(("PASS", "R5", f"features {X.shape}, finite"))
    sc = _load_obj(scaler)
    if hasattr(sc, "named_steps"):
        sc = next((s for s in sc.named_steps.values() if hasattr(s, "mean_")), sc)
    tr = ids.split.eq("train").values
    trv = ids.split.isin(["train", "val"]).values

    def stats(mask):
        Z = np.asarray(X[mask], dtype=np.float64)
        return Z.mean(0), Z.std(0)

    m_tr, s_tr = stats(tr)
    ok_mean = np.allclose(sc.mean_, m_tr, atol=tol, rtol=1e-4)
    ok_scale = np.allclose(sc.scale_, np.where(s_tr == 0, 1, s_tr), atol=tol, rtol=1e-4)
    m_trv, _ = stats(trv)
    m_all, _ = stats(np.ones(len(ids), bool))
    leaks = [n for n, m in (("train+val", m_trv), ("all rows", m_all)) if np.allclose(sc.mean_, m, atol=tol, rtol=1e-4)]
    if ok_mean and ok_scale and not leaks:
        out.append(("PASS", "R2", f"scaler fitted on the {int(tr.sum())} train rows only"))
    else:
        out.append(("FAIL", "R2", f"scaler mean match train={ok_mean}, scale match train={ok_scale}, "
                                  f"matches {leaks or 'none of train+val/all'}"))
    return out


def check_grid(grid, method, preds):
    out = []
    g = pd.read_csv(grid)
    tcols = [c for c in g.columns if "test" in c.lower()]
    out.append(("FAIL" if tcols else "PASS", "R3", f"test columns in grid log: {tcols}" if tcols else "no test columns in grid log"))
    if "val_rmse" not in g or "selected" not in g:
        return out + [("FAIL", "R3", "grid log needs 'val_rmse' and 'selected' columns")]
    sel = g[g.selected.astype(str).str.lower().isin(["true", "1"])]
    if len(sel) != 1:
        return out + [("FAIL", "R3", f"{len(sel)} rows marked selected (need exactly 1)")]
    best = g.val_rmse.min()
    out.append(("PASS" if np.isclose(sel.val_rmse.iloc[0], best) else "FAIL", "R3",
                f"selected val_rmse {sel.val_rmse.iloc[0]:.6f}, grid minimum {best:.6f}"))
    want = BOARD_GRID.get(method)
    if want:
        missing = []
        for k, vals in want.items():
            if k not in g:
                missing.append(k)
                continue
            have = set(map(str, g[k].astype(str)))
            missing += [f"{k}={v}" for v in vals if str(v) not in have and str(float(v) if not isinstance(v, str) else v) not in have]
        out.append(("FAIL" if missing else "PASS", "R3", f"board grid missing {missing}" if missing else "board grid covered"))
    p = pd.read_csv(preds)
    v = p[p.split == "val"]
    r = rmse(v.true_grade.values, v.score.values)
    out.append(("PASS" if np.isclose(r, sel.val_rmse.iloc[0], atol=1e-4) else "FAIL", "R4",
                f"val RMSE from preds {r:.6f} vs grid {sel.val_rmse.iloc[0]:.6f}"))
    return out


def static_scan(src):
    out = []
    text = Path(src).read_text()
    name = Path(src).name
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [("FAIL", "S0", f"{name}: syntax error {e}")]
    scaler_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = ast.unparse(node.value.func)
            if "Scaler" in fn or "make_pipeline" in fn or "Pipeline" in fn:
                for t in node.targets:
                    scaler_names.add(ast.unparse(t))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("fit", "fit_transform"):
            recv = ast.unparse(node.func.value)
            is_scaler = recv in scaler_names or "scal" in recv.lower() or "Scaler" in recv
            if not is_scaler or not node.args:
                continue
            arg = ast.unparse(node.args[0])
            low = arg.lower()
            if re.search(r"(?<![a-z])(val|valid|test|all|full)(?![a-z])", low) or "trainval" in low:
                out.append(("FAIL", "S1", f"{name}:{node.lineno} {recv}.{node.func.attr}({arg}) not train-only"))
            elif "train" not in low and "tr" not in re.split(r"\W+", low):
                out.append(("WARN", "S1", f"{name}:{node.lineno} {recv}.{node.func.attr}({arg}): verify train-only"))
            else:
                out.append(("PASS", "S1", f"{name}:{node.lineno} {recv}.{node.func.attr}({arg})"))
    for i, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0]
        if re.search(r"GridSearchCV|RandomizedSearchCV|cross_val_\w+|\bKFold\b|StratifiedKFold", code):
            out.append(("WARN", "S2", f"{name}:{i} {code.strip()}"))
        if "test" in code.lower() and (METRIC_RE.search(code) or (LABEL_RE.search(code) and re.search(r"[=!<>]=|\.loc|\[", code))):
            out.append(("FAIL", "S3", f"{name}:{i} {code.strip()}"))
    if not any(c == "S1" for _, c, _ in out):
        out.append(("WARN", "S1", f"{name}: no scaler fit found; check where StandardScaler is fitted"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["svm", "rf"], required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--features")
    ap.add_argument("--scaler")
    ap.add_argument("--grid")
    ap.add_argument("--source", nargs="*", default=[])
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ids = load_ids()
    res = []
    r = check_preds(a.preds, strict=True, ids=ids)
    res.append(("PASS" if r["ok"] else "FAIL", "R1", "check_preds strict " + ("ok" if r["ok"] else str(r["errors"]))))
    if a.features and a.scaler:
        res += check_scaler(a.features, a.scaler, ids)
    elif a.method == "svm":
        res.append(("WARN", "R2", "no --features/--scaler given: scaler fit not verified"))
    if a.grid:
        res += check_grid(a.grid, a.method, a.preds)
    else:
        res.append(("WARN", "R3", "no --grid given: val-only config selection not verified"))
    for s in a.source:
        res += static_scan(s)
    for lvl, code, msg in res:
        print(f"{lvl:4s} {code} {msg}")
    n_fail = sum(lvl == "FAIL" for lvl, _, _ in res)
    print(f"\n{a.method}: {'FAIL' if n_fail else 'PASS'} ({n_fail} fail, {sum(l == 'WARN' for l, _, _ in res)} warn)")
    if a.json:
        Path(a.json).write_text(json.dumps([{"level": l, "check": c, "message": m} for l, c, m in res], indent=2) + "\n")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
