"""T-10: shared runner for SVM and Random Forest (see docs/comparison.md).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for common/

from common.io import load_features, load_ids, save_preds
from common.paths import WORK_DIR
from common.rounder import apply_thresholds, fit_thresholds, qwk

SEED = 42

PARAM_GRIDS = {
    "svm": {"C": [0.1, 1, 10, 100], "epsilon": [0.1, 0.5]},                        # 8 configs
    "rf": {"max_features": ["sqrt", 0.1, 0.3], "min_samples_leaf": [1, 5, 10]},  # 9 configs
}


def make_model(model_name, params):
    # The only part that differs between SVM and RF.
    # Scaler is inside the pipeline, so it is fit on train only.
    if model_name == "svm":
        model = SVR(kernel="rbf", gamma="scale", C=params["C"], epsilon=params["epsilon"])
    elif model_name == "rf":
        model = RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1,
                                      max_features=params["max_features"],
                                      min_samples_leaf=params["min_samples_leaf"])
    else:
        raise ValueError("model_name must be 'svm' or 'rf'")
    return make_pipeline(StandardScaler(), model)


def rmse(y_true, y_pred):
    errors = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(errors ** 2)))


def load_data(use_random_features=False):
    ids = load_ids()

    if use_random_features:
        rng = np.random.default_rng(SEED)
        X = rng.normal(size=(len(ids), 2560)).astype("float32")
    else:
        X, _ = load_features("cnn_eyepacs")

    y = ids["grade"].to_numpy(dtype=float)

    is_train = (ids["split"] == "train").to_numpy()
    is_val = (ids["split"] == "val").to_numpy()
    is_test = (ids["split"] == "test").to_numpy()

    return ids, X, y, is_train, is_val, is_test


def run(model_name, use_random_features=False):
    # Step 1: load data and split
    ids, X, y, is_train, is_val, is_test = load_data(use_random_features)
    X_train, y_train = X[is_train], y[is_train]
    X_val, y_val = X[is_val], y[is_val]
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {is_test.sum()}")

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

        row = dict(params)
        row["val_rmse"] = val_rmse
        row["fit_seconds"] = round(fit_seconds, 2)
        rows.append(row)

    val_table = pd.DataFrame(rows)

    # Step 3: refit best config, fit thresholds on val only
    best_params = configs[int(val_table["val_rmse"].idxmin())]
    model = make_model(model_name, best_params)

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    val_scores = model.predict(X_val)
    predict_seconds_per_image = (time.perf_counter() - start) / len(X_val)

    thresholds = fit_thresholds(val_scores, y_val)
    val_qwk = qwk(y_val, apply_thresholds(val_scores, thresholds))
    print("Best config:", best_params)
    print("Thresholds:", np.round(thresholds, 3), "| val QWK:", round(val_qwk, 4))

    # Step 4: predict val + test (no test scoring here, wait for gate T-16)
    keep = is_val | is_test
    preds = ids.loc[keep, ["image_id", "split", "grade"]].rename(columns={"grade": "true_grade"})
    preds["score"] = model.predict(X[keep])
    preds["pred_grade"] = apply_thresholds(preds["score"], thresholds)

    if use_random_features:
        print("Random features: nothing saved.")
    else:
        save_preds(model_name, preds)  # also checks the format

        results_dir = WORK_DIR / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        val_table.to_csv(results_dir / f"{model_name}_val_configs.csv", index=False)

        summary = {
            "best_params": {k: (v if isinstance(v, (int, float)) else str(v))
                            for k, v in best_params.items()},
            "thresholds": thresholds.tolist(),
            "train_seconds": train_seconds,
            "predict_seconds_per_image": predict_seconds_per_image,
        }
        with open(results_dir / f"{model_name}_best.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("Saved preds/ and results/ for", model_name)

    return val_table, best_params, thresholds, preds


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "svm"
    run(model_name, use_random_features="--random" in sys.argv)
