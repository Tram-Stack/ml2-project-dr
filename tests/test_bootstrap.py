import numpy as np
import pytest

from eval.bootstrap import bootstrap_ci, paired_bootstrap, resample_indices


def _data(n=400, noise=0.6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    s = y + rng.normal(0, noise, n)
    return y, np.clip(np.rint(s), 0, 4).astype(int), s


def test_deterministic_and_contains_point():
    y, p, s = _data()
    a = bootstrap_ci(y, p, s, B=300)
    b = bootstrap_ci(y, p, s, B=300)
    assert a == b
    for m in ("qwk", "accuracy", "macro_f1", "rmse"):
        assert a[m]["ci_low"] <= a[m]["point"] <= a[m]["ci_high"]
    assert a["_meta"]["B"] == 300 and a["_meta"]["seed"] == 42


def test_group_resampling_keeps_groups_whole():
    groups = np.repeat(np.arange(50), 3)
    for idx in resample_indices(len(groups), B=20, groups=groups):
        g, c = np.unique(groups[idx], return_counts=True)
        assert np.all(c % 3 == 0)


def test_group_ci_wider_with_duplicates():
    y, p, s = _data(150)
    y3, p3, s3 = (np.repeat(v, 3) for v in (y, p, s))
    groups = np.repeat(np.arange(150), 3)
    img = bootstrap_ci(y3, p3, s3, metrics=["qwk"], B=500)["qwk"]
    grp = bootstrap_ci(y3, p3, s3, metrics=["qwk"], B=500, groups=groups)["qwk"]
    assert (grp["ci_high"] - grp["ci_low"]) > (img["ci_high"] - img["ci_low"])


def test_paired_identical_and_better():
    y, p, s = _data()
    r = paired_bootstrap(y, p, s, p, s, B=300)
    assert r["diff"] == 0 and r["p_two_sided"] == 1.0
    y2, pb, sb = _data(noise=1.5, seed=0)
    r = paired_bootstrap(y, p, s, pb, sb, B=500)
    assert r["diff"] > 0 and r["ci_low"] > 0 and r["p_two_sided"] < 0.01
    r_rev = paired_bootstrap(y, pb, sb, p, s, B=500)
    assert r_rev["diff"] == pytest.approx(-r["diff"]) and r_rev["p_two_sided"] == pytest.approx(r["p_two_sided"])
