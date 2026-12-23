"""DGX batch-1 cost benchmark for the classical branch; uses train and val only."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.io import cached_path, load_ids
from classical.run import PARAM_GRIDS, make_model
from sklearn.model_selection import ParameterGrid
from deep import cost as C
from deep import models as M
from deep import data as D


def selected_params(path, method):
    grid = pd.read_csv(path)
    selected = grid.loc[grid.selected.astype(str).str.lower().isin(["true", "1"])]
    if len(selected) != 1 or selected.val_rmse.iloc[0] != grid.val_rmse.min():
        raise ValueError("Expected one minimum-validation-RMSE configuration.")
    row = selected.iloc[0]
    if method == "rf":
        value = row.max_features
        params = {"max_features": "sqrt" if value == "sqrt" else float(value),
                  "min_samples_leaf": int(row.min_samples_leaf)}
    else:
        params = {"C": float(row.C), "epsilon": float(row.epsilon)}
    if params not in list(ParameterGrid(PARAM_GRIDS[method])):
        raise ValueError("Selected parameters outside the board grid.")
    return params


@torch.no_grad()
def measure_pipeline(backbone, regressor, scaler, vids):
    tf = D.eval_transforms()
    times = {key: [] for key in (
        "cnn_forward_ms", "feature_end_to_end_ms", "scaler_regressor_ms",
        "end_to_end_ms")}
    for k, iid in enumerate(vids[:220]):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        x = tf(image=D.read_rgb600(iid))["image"].unsqueeze(0)
        x = x.cuda().contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            f = M.pooled_features(backbone, x)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        features = f.float().cpu().numpy()
        t3 = time.perf_counter()
        regressor.predict(scaler.transform(features))
        t4 = time.perf_counter()
        if k >= 20:
            for key, elapsed in zip(times, (t2-t1, t3-t0, t4-t3, t4-t0)):
                times[key].append(1000 * elapsed)
    return {key: C.summ(values) for key, values in times.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True,
                        help="Extracted group data directory (Version 5)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mem-cap-gb", type=float, default=10)
    parser.add_argument("--b7-run", type=Path, required=True,
                        help="DGX T-08 run containing best.pt; remeasure B7 in same session")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if not torch.cuda.is_available():
        raise RuntimeError("The common-machine benchmark requires CUDA on DGX.")
    if not (args.b7_run / "best.pt").is_file():
        raise FileNotFoundError(args.b7_run / "best.pt")
    if not M.STAGE1.is_file() or M.sha256(M.STAGE1) != M.STAGE1_SHA256:
        raise ValueError("Missing or incorrect frozen Stage-1 checkpoint.")
    ids = load_ids()
    vid = ids.loc[ids.split.eq("val"), "image_id"].tolist()[:220]
    if len(vid) != 220 or not all(cached_path(i).is_file() for i in vid):
        raise ValueError("Require the same first 220 validation IDs with existing pre600 cache.")
    feature_path = args.shared / "features/cnn_eyepacs.npy"
    meta = json.loads(feature_path.with_name("cnn_eyepacs_meta.json").read_text())
    order = pd.read_csv(feature_path.with_name("cnn_eyepacs_ids.csv"), dtype={"image_id": str})
    if order.image_id.tolist() != ids.image_id.tolist() or M.sha256(feature_path) != meta["sha256"]:
        raise ValueError("Feature alignment or SHA-256 mismatch.")
    if meta["checkpoint_sha256"] != M.STAGE1_SHA256:
        raise ValueError("Feature checkpoint differs from expected Stage-1.")
    train = ids.split.eq("train").to_numpy()
    X = np.load(feature_path, mmap_mode="r", allow_pickle=False)
    if X.shape != (len(ids), 2560):
        raise ValueError("Unexpected feature shape.")
    Xtr = np.asarray(X[train])
    ytr = ids.loc[train, "grade"].to_numpy()
    start = time.perf_counter()
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    scale_s = time.perf_counter() - start
    models, results = {}, {}
    for method in ("rf", "svm"):
        print(f"Fitting selected {method} on training features", flush=True)
        params = selected_params(args.shared / f"results/{method}_grid.csv", method)
        model = make_model(method, params)
        start = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - start
        models[method] = model
        results[method] = {"selected_params": params, "fit_seconds": fit_s,
                           "scaler_fit_transform_seconds": scale_s,
                           "training_from_cached_features_seconds": scale_s + fit_s}
    M.set_mem_cap(args.mem_cap_gb)
    torch.backends.cudnn.benchmark = True
    b7 = M.build(args.b7_run / "best.pt", check_sha=False).cuda().eval().to(memory_format=torch.channels_last)
    before = C.n_gpu_procs()
    print("Measuring B7 on 200 validation images", flush=True)
    results["b7"] = C.time_batch1(b7, vid, amp=True)
    results["b7"]["gpu_procs_before_after"] = [before, C.n_gpu_procs()]
    del b7
    torch.cuda.empty_cache()
    frozen = M.build(M.STAGE1).cuda().eval().to(memory_format=torch.channels_last)
    for method, model in models.items():
        print(f"Measuring {method} plus CNN on 200 validation images", flush=True)
        before = C.n_gpu_procs()
        results[method]["infer_batch1"] = measure_pipeline(frozen, model, scaler, vid)
        results[method]["gpu_procs_before_after"] = [before, C.n_gpu_procs()]
    report = {
        "protocol": "same first 220 val IDs, first 20 warm-up, 200 measured, batch 1, pre600 cache, fp16 autocast; continuous score only",
        "machine": torch.cuda.get_device_name(0),
        "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
        "python": platform.python_version(), "sklearn": sklearn.__version__, "torch": torch.__version__,
        "t09_original_batch_extraction": {
            "batch": meta["batch"], "images": meta["n_extracted_this_session"],
            "wall_seconds": meta["wall_s_this_session"],
            "wall_ms_per_image": meta["ms_per_image_batch16_wall"],
            "note": "Historical shared feature extraction; separate from newly measured batch-1 latency. Do not add it twice."},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
