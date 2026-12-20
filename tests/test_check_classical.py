import json
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from review.check_classical import check_grid, check_scaler, static_scan


def _ids(n=120):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"image_id": [f"{i:012x}" for i in range(n)],
                         "grade": rng.integers(0, 5, n),
                         "split": np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20)})


def test_scaler_train_only(tmp_path):
    ids = _ids()
    X = np.random.default_rng(1).normal(size=(len(ids), 6)).astype(np.float32)
    X[ids.split == "test"] += 3.0
    np.save(tmp_path / "f.npy", X)
    good = StandardScaler().fit(X[ids.split == "train"])
    bad = StandardScaler().fit(X)
    pickle.dump(good, open(tmp_path / "good.pkl", "wb"))
    pickle.dump(bad, open(tmp_path / "bad.pkl", "wb"))
    r = dict((c, l) for l, c, _ in check_scaler(tmp_path / "f.npy", tmp_path / "good.pkl", ids))
    assert r["R2"] == "PASS" and r["R5"] == "PASS"
    r = dict((c, l) for l, c, _ in check_scaler(tmp_path / "f.npy", tmp_path / "bad.pkl", ids))
    assert r["R2"] == "FAIL"


def test_grid_selection(tmp_path):
    rows = [{"C": c, "epsilon": e, "val_rmse": 1.0 + 0.01 * k, "selected": k == 0}
            for k, (c, e) in enumerate([(c, e) for c in (0.1, 1, 10, 100) for e in (0.1, 0.5)])]
    pd.DataFrame(rows).to_csv(tmp_path / "g.csv", index=False)
    preds = pd.DataFrame({"image_id": ["a", "b"], "split": ["val", "val"], "true_grade": [0, 2],
                          "score": [1.0, 1.0], "pred_grade": [1, 1]})
    preds.to_csv(tmp_path / "p.csv", index=False)
    res = check_grid(tmp_path / "g.csv", "svm", tmp_path / "p.csv")
    lv = [l for l, c, _ in res if c == "R3"]
    assert all(l == "PASS" for l in lv)
    assert [l for l, c, _ in res if c == "R4"] == ["PASS"]  # rmse([0,2],[1,1]) = 1.0
    rows[3]["selected"] = True
    rows[0]["selected"] = False
    pd.DataFrame(rows).assign(test_rmse=0.5).to_csv(tmp_path / "g2.csv", index=False)
    res = check_grid(tmp_path / "g2.csv", "svm", tmp_path / "p.csv")
    assert sum(l == "FAIL" for l, c, _ in res) >= 2


def test_static_scan(tmp_path):
    src = tmp_path / "train_svm.py"
    src.write_text(
        "from sklearn.preprocessing import StandardScaler\n"
        "scaler = StandardScaler()\n"
        "Xtr = scaler.fit_transform(X_train)\n"
        "s2 = StandardScaler().fit(X_all)\n"
        "print(qwk(y_test, p_test))\n"
        "from sklearn.model_selection import GridSearchCV\n"
    )
    res = static_scan(src)
    codes = {(l, c) for l, c, _ in res}
    assert ("PASS", "S1") in codes and ("FAIL", "S1") in codes
    assert ("FAIL", "S3") in codes and ("WARN", "S2") in codes
