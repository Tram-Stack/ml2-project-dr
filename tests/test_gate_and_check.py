import json

import numpy as np
import pandas as pd
import pytest

from eval import gate
from eval.bootstrap import bootstrap_preds
from eval.check_preds import check_preds
from eval.metrics import evaluate_preds
from eval.thresholds import apply_thresholds, fit_thresholds


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("ML2G_GATE_DIR", str(tmp_path / "gate"))
    (tmp_path / "gate").mkdir()
    rng = np.random.default_rng(3)
    n = 300
    ids = pd.DataFrame({
        "image_id": [f"{i:012x}" for i in range(n)],
        "grade": rng.integers(0, 5, n),
        "group": [f"g{i // 2}" for i in range(n)],
        "split": rng.choice(["train", "val", "test"], n, p=[0.6, 0.2, 0.2]),
        "touches_eyepacs": False,
    })
    ev = ids[ids.split != "train"].reset_index(drop=True)
    score = ev.grade + rng.normal(0, 0.5, len(ev))
    v = ev.split == "val"
    t = fit_thresholds(score[v], ev.grade[v])
    preds = pd.DataFrame({"image_id": ev.image_id, "split": ev.split, "true_grade": ev.grade,
                          "score": score, "pred_grade": apply_thresholds(score, t)})
    p = tmp_path / "m.csv"
    preds.to_csv(p, index=False)
    return ids, preds, p, tmp_path


def test_check_preds_pass_and_failures(setup):
    ids, preds, p, tmp = setup
    assert check_preds(p, ids=ids)["ok"]
    bad = preds.copy()
    bad.loc[0, "score"] = np.nan
    bad.to_csv(tmp / "a.csv", index=False)
    assert not check_preds(tmp / "a.csv", ids=ids)["ok"]
    preds.iloc[::-1].to_csv(tmp / "b.csv", index=False)
    assert not check_preds(tmp / "b.csv", ids=ids)["ok"]
    preds.iloc[1:].to_csv(tmp / "c.csv", index=False)
    assert not check_preds(tmp / "c.csv", ids=ids)["ok"]
    bad = preds.copy()
    bad["pred_grade"] = np.clip(bad.pred_grade + 1, 0, 4)
    bad.to_csv(tmp / "d.csv", index=False)
    assert not check_preds(tmp / "d.csv", ids=ids)["ok"]
    preds.rename(columns={"score": "s"}).to_csv(tmp / "e.csv", index=False)
    assert not check_preds(tmp / "e.csv", ids=ids)["ok"]
    bad = preds.copy()
    bad.loc[0, "true_grade"] = (bad.loc[0, "true_grade"] + 1) % 5
    bad.to_csv(tmp / "f.csv", index=False)
    assert not check_preds(tmp / "f.csv", ids=ids)["ok"]


def test_sidecar_thresholds(setup):
    ids, preds, p, tmp = setup
    (tmp / "m.thresholds.json").write_text(json.dumps({"thresholds": [0.5, 1.5, 2.5, 3.5]}))
    r = check_preds(p, ids=ids)
    assert not r["ok"] or r["warnings"]  # pred_grade made with the val fit, sidecar says init
    r = check_preds(p, ids=ids, strict=True)
    assert not r["ok"]


def test_test_split_sealed_before_gate(setup):
    ids, preds, p, tmp = setup
    assert not gate.gate_opened()
    evaluate_preds(p, "val")
    bootstrap_preds(p, "val", B=50)
    with pytest.raises(gate.SealedTestError):
        bootstrap_preds(p, "test", B=50)
    with pytest.raises(gate.SealedTestError):
        evaluate_preds(p, "test")
    with pytest.raises(gate.SealedTestError):
        gate.assert_can_score(["val", "test"])
    with pytest.raises(gate.SealedTestError):
        evaluate_preds(preds, "test")


def test_test_split_after_gate(setup):
    ids, preds, p, tmp = setup
    receipt = {"opened_at_vn": "x", "protocol_sha256": "y", "preds_sha256": {gate.rel(p): gate.sha256_file(p)}}
    gate.receipt_path().write_text(json.dumps(receipt))
    assert gate.gate_opened()
    r = evaluate_preds(p, "test")
    assert r["split"] == "test" and r["n"] == (preds.split == "test").sum()
    preds.assign(score=preds.score + 0.01).to_csv(p, index=False)
    with pytest.raises(gate.SealedTestError):
        evaluate_preds(p, "test")


def test_invalid_receipt_keeps_seal(setup):
    ids, preds, p, tmp = setup
    gate.receipt_path().write_text("{}")
    with pytest.raises(gate.SealedTestError):
        evaluate_preds(p, "test")
