"""Old-board T-15 exploratory regression grid; only validation is scored."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

SEED=42
GRIDS={
    "ridge": {"alpha":[0.01,0.1,1,10,100]},
    "svr": {"C":[0.1,1,10,100],"epsilon":[0.1,0.5]},
    "rf": {"max_features":["sqrt",0.1,0.3],"min_samples_leaf":[1,5,10]},
    "knn": {"n_neighbors":[3,5,9],"weights":["uniform","distance"]},
    "dt": {"max_depth":[3,5,None],"min_samples_leaf":[1,5]},
}


def model_for(method,params):
    if method=="ridge":
        return Ridge(solver="lsqr",tol=1e-6,max_iter=10000,**params)
    if method=="svr":
        return SVR(kernel="rbf",gamma="scale",**params)
    if method=="rf":
        return RandomForestRegressor(n_estimators=500,random_state=SEED,n_jobs=-1,**params)
    if method=="knn":
        return KNeighborsRegressor(n_jobs=-1,**params)
    if method=="dt":
        return DecisionTreeRegressor(random_state=SEED,**params)
    raise ValueError(method)


def feature_matrix(path,id_path,ids):
    index=pd.read_csv(id_path,dtype={"image_id":str})
    if index.image_id.tolist()!=ids.image_id.tolist():
        raise ValueError(f"Feature ID order differs: {id_path}")
    if "row" in index and not np.array_equal(index.row,np.arange(len(ids))):
        raise ValueError(f"Incorrect row numbers: {id_path}")
    X=np.load(path,allow_pickle=False)
    if X.ndim!=2 or len(X)!=len(ids) or not np.isfinite(X).all():
        raise ValueError(f"Expected finite 2D aligned features: {path}")
    return X


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--feature",nargs=3,action="append",metavar=("SET","NPY","IDS"),required=True)
    ap.add_argument("--sets",nargs="+",choices=["A","B","C","D","M","A+B"])
    ap.add_argument("--methods",nargs="+",choices=list(GRIDS),default=list(GRIDS))
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0,str(args.repo.resolve()))
    from common.io import load_ids
    from eval.metrics import all_metrics
    from eval.thresholds import fit_thresholds, apply_thresholds
    ids=load_ids()
    matrices={}
    for name,path,id_path in args.feature:
        if name not in {"A","B","C","D","M"} or name in matrices:
            raise ValueError(f"Unexpected or duplicate feature set: {name}")
        matrices[name]=feature_matrix(path,id_path,ids)
    if "A" in matrices and "B" in matrices:
        matrices["A+B"]=np.concatenate([matrices["A"],matrices["B"]],axis=1)
    sets=args.sets or list(matrices)
    if not set(sets)<=matrices.keys():
        raise ValueError(f"Missing feature sets: {set(sets)-matrices.keys()}")
    train=ids.split.eq("train")
    val=ids.split.eq("val")
    held=ids.split.isin(["val","test"])
    ytrain=ids.loc[train,"grade"].to_numpy()
    yval=ids.loc[val,"grade"].to_numpy()
    args.out.mkdir(parents=True)
    summary=[]
    for name in sets:
        X=matrices[name]
        scaler=StandardScaler().fit(X[train])
        xt=scaler.transform(X[train])
        xv=scaler.transform(X[val])
        for method in args.methods:
            print(name,method,flush=True)
            best=None
            grid=[]
            for params in ParameterGrid(GRIDS[method]):
                model=model_for(method,params)
                model.fit(xt,ytrain)
                score=model.predict(xv)
                rmse=float(np.sqrt(np.mean((score-yval)**2)))
                grid.append({**params,"val_rmse":rmse})
                if best is None or rmse<best[0]:
                    best=(rmse,params,model)
            best_rmse,params,model=best
            frame=pd.DataFrame(grid)
            frame["selected"]=frame.index==frame.val_rmse.idxmin()
            stem=f"{name.replace('+','_plus_')}_{method}"
            frame.to_csv(args.out/f"{stem}_grid.csv",index=False)
            preds=ids.loc[held,["image_id","split","grade"]].rename(columns={"grade":"true_grade"}).copy()
            preds["score"]=np.round(model.predict(scaler.transform(X[held])),6)
            v=preds.loc[preds.split.eq("val")]
            thresholds=fit_thresholds(v.score.to_numpy(),yval)
            preds["pred_grade"]=apply_thresholds(preds.score.to_numpy(),thresholds)
            preds.to_csv(args.out/f"{stem}.csv",index=False)
            (args.out/f"{stem}.thresholds.json").write_text(json.dumps({
                "thresholds":thresholds.tolist(),"fitted_on":"val","n_val":len(v)
            },indent=2)+"\n")
            v=preds.loc[preds.split.eq("val")]
            metrics=all_metrics(v.true_grade.to_numpy(),v.pred_grade.to_numpy(),v.score.to_numpy())
            summary.append({"feature_set":name,"model":method,"selected":json.dumps(params),
                            **{f"val_{k}":value for k,value in metrics.items()}})
            pd.DataFrame(summary).to_csv(args.out/"val_comparison.csv",index=False)
    print("Completed",len(summary),"feature/model combinations; validation metrics only",flush=True)


if __name__=="__main__":
    main()
