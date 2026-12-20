import numpy as np
import pytest

from eval.metrics import qwk
from eval.thresholds import INIT, apply_thresholds, fit_thresholds


def test_apply_edges():
    t = [0.5, 1.5, 2.5, 3.5]
    s = np.array([-1, 0.5, 0.49, 1.5, 2.4999, 3.5, 10])
    assert apply_thresholds(s, t).tolist() == [0, 1, 0, 2, 2, 4, 4]
    # unsorted input is sorted (monotonic cut)
    assert apply_thresholds(s, t[::-1]).tolist() == apply_thresholds(s, t).tolist()


def test_fit_improves_and_monotonic():
    rng = np.random.default_rng(42)
    y = rng.choice(5, 600, p=[0.49, 0.1, 0.27, 0.05, 0.09])
    s = 0.8 * y + 0.4 + rng.normal(0, 0.45, y.size)  # biased scores: default cuts are poor
    t = fit_thresholds(s, y)
    assert np.all(np.diff(t) >= 0)
    assert qwk(y, apply_thresholds(s, t)) >= qwk(y, apply_thresholds(s, INIT))
    assert qwk(y, apply_thresholds(s, t)) > qwk(y, apply_thresholds(s, INIT)) + 0.005
    # deterministic
    assert np.array_equal(t, fit_thresholds(s, y))


def test_rejects_nonfinite():
    with pytest.raises(ValueError):
        fit_thresholds([0.0, np.nan], [0, 1])
