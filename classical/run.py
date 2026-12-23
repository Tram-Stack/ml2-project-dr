"""T-10: shared runner for SVM and Random Forest (see docs/comparison.md).

Usage (from repo root, labels path in ML2G_APTOS_LABELS_CSV or local_paths.json):
    python classical/run.py svm --random                 # dry run with random features
    python classical/run.py svm --features features/cnn_eyepacs.npy --out .
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # for common/ and eval/

from common.io import load_ids
from eval.check_preds import check_preds
from eval.thresholds import main as fit_and_apply_thresholds

SEED = 42

PARAM_GRIDS = {
    "svm": {"C": [0.1, 1, 10, 100], "epsilon": [0.1, 0.5]},                        # 8 configs
    "rf": {"max_features": ["sqrt", 0.1, 0.3], "min_samples_leaf": [1, 5, 10]},  # 9 configs
}


def make_model(model_name, params):
    # The only part that differs between SVM and RF.
    if model_name == "svm":
        return SVR(kernel="rbf", gamma="scale", C=params["C"], epsilon=params["epsilon"])
    if model_name == "rf":
        return RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1,
                                     max_features=params["max_features"],
                                     min_samples_leaf=params["min_samples_leaf"])
    raise ValueError("model_name must be 'svm' or 'rf'")


def rmse(y_true, y_pred):
    errors = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(errors ** 2)))


def load_data(features_path=None, use_random_features=False):
    ids = load_ids()  # split order of splits/split_ids.csv, grades joined from train.csv

    if use_random_features:
        X = np.random.default_rng(SEED).normal(size=(len(ids), 2560)).astype("float32")
    else:
        features_path = Path(features_path)
        X = np.load(features_path)
        order = pd.read_csv(features_path.with_name(features_path.stem + "_ids.csv"))
        assert (order["image_id"].to_numpy() == ids["image_id"].to_numpy()).all(), \
            "feature rows are not in split order"
    assert X.ndim == 2 and len(X) == len(ids) and np.isfinite(X).all()

    y = ids["grade"].to_numpy(dtype=float)
    is_train = (ids["split"] == "train").to_numpy()
    is_val = (ids["split"] == "val").to_numpy()
    is_eval = ids["split"].isin(["val", "test"]).to_numpy()  # rows we write predictions for
    return ids, X, y, is_train, is_val, is_eval


def run(model_name, features_path=None, out_dir=".", use_random_features=False, name=None):
    name = name or model_name  # output file name, e.g. svm_hc
    out_dir = Path(out_dir)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    (out_dir / "results").mkdir(parents=True, exist_ok=True)

    # Step 1: load data, scale with statistics of the train rows only
    ids, X, y, is_train, is_val, is_eval = load_data(features_path, use_random_features)
    scaler = StandardScaler().fit(X[is_train])
    X_train = scaler.transform(X[is_train])
    X_val = scaler.transform(X[is_val])
    y_train, y_val = y[is_train], y[is_val]
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, predicting {is_eval.sum()} val+test rows")

    # Step 2: fit each config on train, score RMSE on val
    configs = list(ParameterGrid(PARAM_GRIDS[model_name]))
    rows = []
    for params in configs:
        model = make_model(model_name, params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        val_rmse = rmse(y_val, model.predict(X_val))
        print(f"{params} -> val RMSE = {val_rmse:.4f} ({fit_seconds:.1f}s)")
        rows.append({**params, "val_rmse": val_rmse, "fit_seconds": round(fit_seconds, 2)})

    grid = pd.DataFrame(rows)
    best_index = int(grid["val_rmse"].idxmin())
    grid["selected"] = grid.index == best_index
    best_params = configs[best_index]
    print("Best config:", best_params)

    # Step 3: refit the best config on train, predict val + test (scores only)
    model = make_model(model_name, best_params)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    scores = model.predict(scaler.transform(X[is_eval]))
    predict_ms_per_image = 1000 * (time.perf_counter() - start) / is_eval.sum()

    preds = ids.loc[is_eval, ["image_id", "split", "grade"]].rename(columns={"grade": "true_grade"})
    preds["score"] = np.round(scores, 6)
    preds["pred_grade"] = 0  # filled by eval.thresholds below

    if use_random_features:
        print("Random features: nothing saved.")
        return grid, best_params, preds

    # Step 4: save, fit thresholds on val only (shared eval/thresholds.py), check the file
    preds_path = out_dir / "preds" / f"{name}.csv"
    preds.to_csv(preds_path, index=False)
    fit_and_apply_thresholds([str(preds_path), "--write", "--apply"])

    report = check_preds(preds_path, strict=True, ids=ids)
    print("check_preds --strict:", "OK" if report["ok"] else report["errors"])

    grid.to_csv(out_dir / "results" / f"{name}_grid.csv", index=False)
    joblib.dump(scaler, out_dir / "results" / f"{name}_scaler.joblib")
    pd.DataFrame([{"method": name, "train_seconds": round(train_seconds, 2),
                   "predict_ms_per_image": round(predict_ms_per_image, 4)}]).to_csv(
        out_dir / "results" / f"{name}_cost.csv", index=False)
    print("Saved preds/ and results/ in", out_dir.resolve())
    return grid, best_params, pd.read_csv(preds_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["svm", "rf"])
    parser.add_argument("--features", default=str(REPO / "features" / "cnn_eyepacs.npy"))
    parser.add_argument("--out", default=".")
    parser.add_argument("--name", help="output name, default = model")
    parser.add_argument("--random", action="store_true")
    args = parser.parse_args()
    run(args.model, args.features, args.out, args.random, args.name)
