import numpy as np
import pytest
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, mean_squared_error

from eval import metrics as M


def _cases():
    rng = np.random.default_rng(0)
    for n in (5, 30, 200, 1000):
        for _ in range(25):
            y = rng.integers(0, 5, n)
            p = np.clip(y + rng.integers(-2, 3, n), 0, 4)
            yield y, p
    yield np.array([0, 0, 1, 1, 4]), np.array([0, 1, 1, 4, 4])  # missing classes 2, 3
    yield np.array([0, 2, 2, 4]), np.array([1, 2, 3, 3])
    yield rng.integers(0, 5, 100), rng.integers(0, 5, 100)       # random rater


@pytest.mark.parametrize("y,p", list(_cases()))
def test_against_sklearn(y, p):
    assert M.qwk(y, p) == pytest.approx(cohen_kappa_score(y, p, weights="quadratic", labels=list(range(5))), abs=1e-12)
    assert M.accuracy(y, p) == pytest.approx(accuracy_score(y, p))
    assert M.macro_f1(y, p) == pytest.approx(f1_score(y, p, average="macro", zero_division=0), abs=1e-12)
    assert (M.confusion(y, p) == confusion_matrix(y, p, labels=list(range(5)))).all()


def test_rmse_against_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 300)
    s = y + rng.normal(0, 0.7, 300)
    assert M.rmse(y, s) == pytest.approx(np.sqrt(mean_squared_error(y, s)))


def test_synthetic_qwk():
    y = np.array([0, 1, 2, 3, 4] * 10)
    assert M.qwk(y, y) == pytest.approx(1.0)
    assert M.qwk(y, 4 - y) == pytest.approx(-1.0)
    assert M.qwk(y, np.full_like(y, 2)) == pytest.approx(0.0)
    assert np.isnan(M.qwk(np.zeros(5, int), np.zeros(5, int)))


def test_rejects_bad_grades():
    with pytest.raises(ValueError):
        M.confusion([0, 5], [0, 1])
    with pytest.raises(ValueError):
        M.qwk([0.5, 1.0], [0, 1])


def test_all_metrics_keys():
    r = M.all_metrics([0, 1, 2], [0, 1, 1], [0.1, 1.2, 1.4])
    assert set(r) == {"qwk", "accuracy", "macro_f1", "rmse", "n"} and r["n"] == 3
