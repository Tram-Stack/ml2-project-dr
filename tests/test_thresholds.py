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


def test_qwk_exact_matches_qwk():
    from eval.thresholds import qwk_exact
    rng = np.random.default_rng(7)
    for _ in range(300):
        y = rng.integers(0, 5, rng.integers(10, 300))
        p = np.clip(y + rng.integers(-2, 3, y.size), 0, 4)
        assert abs(qwk(y, p) - qwk_exact(y, p)) < 1e-12


def test_nelder_mead_matches_scipy_on_smooth_function():
    from scipy.optimize import minimize
    from eval.thresholds import _nelder_mead

    def f(x):
        return sum((xi - 1.3 * i) ** 2 for i, xi in enumerate(x)) + 0.1 * x[0] * x[1]

    ours = _nelder_mead(f, INIT)
    ref = minimize(lambda x: f(list(x)), np.array(INIT), method="Nelder-Mead").x
    assert np.allclose(ours, ref, atol=1e-9)


def test_fit_is_machine_independent_regression():
    # pure-Python search + exact QWK: these numbers must not change across scipy/numpy versions or CPUs
    rng = np.random.default_rng(42)
    y = rng.choice(5, 600, p=[0.49, 0.1, 0.27, 0.05, 0.09])
    s = np.round(0.8 * y + 0.4 + rng.normal(0, 0.45, y.size), 6)
    expected = [0.6223812985505548, 1.3269665447592385, 2.751072501060525, 2.848335669247362]
    t = fit_thresholds(s, y)
    assert np.allclose(t, expected, rtol=0, atol=1e-12)
    assert (apply_thresholds(s, t) == apply_thresholds(s, expected)).all()
