"""best_threshold = centre of the F1 plateau (P1)."""
import numpy as np
from sklearn.metrics import f1_score

from src.modeling import best_threshold


def _f1(y, s, thr):
    return f1_score(y, (s >= thr).astype(int))


def _bimodal(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.26).astype(int)
    s = np.where(y == 1, rng.beta(8, 2, n), rng.beta(2, 8, n))
    return y, s


def test_separable_scores_give_mid_gap():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert abs(best_threshold(y, s) - 0.5) < 1e-9


def test_threshold_is_on_the_plateau():
    y, s = _bimodal()
    thr = best_threshold(y, s)
    grid = np.unique(s)
    best = max(_f1(y, s, t) for t in grid)
    assert _f1(y, s, thr) >= best - 0.002 - 1e-12


def test_tol_zero_never_worse_than_argmax_and_wider_tol_never_narrower_f1_floor():
    y, s = _bimodal(1)
    best = max(_f1(y, s, t) for t in np.unique(s))
    assert _f1(y, s, best_threshold(y, s, tol=0.0)) >= best - 1e-12
    assert _f1(y, s, best_threshold(y, s, tol=0.01)) >= best - 0.01 - 1e-12


def _two_maxima(pos_mid):
    """Two F1 maxima far apart (cut at 0.95 or at 0.6, F1 within 0.002) with a flat stretch between."""
    s = np.array([0.02] * 700 + [0.60] * 2 + [0.95] * 250 + [0.60] * pos_mid)
    y = np.array([0] * 702 + [1] * 250 + [1] * pos_mid)
    return y, s


def test_plateau_centre_does_not_jump_when_one_row_changes():
    """One extra positive moved the old argmax threshold from 0.95 to 0.6 (the Docker-vs-local jump)."""
    (y1, s1), (y2, s2) = _two_maxima(1), _two_maxima(2)
    assert abs(_f1(y1, s1, 0.95) - _f1(y1, s1, 0.60)) < 0.002          # genuinely a plateau
    a, b = best_threshold(y1, s1), best_threshold(y2, s2)
    assert abs(a - b) < 1e-9 and 0.02 < a < 0.95


def test_stable_under_tiny_score_noise():
    y, s = _bimodal(2)
    noisy = s + np.random.default_rng(5).normal(0, 1e-4, len(s))
    a, b = best_threshold(y, s), best_threshold(y, noisy)
    assert abs(a - b) < 0.02 and abs(_f1(y, s, a) - _f1(y, noisy, b)) < 0.005


def test_deterministic_and_plain_float():
    y, s = _bimodal(3)
    a, b = best_threshold(y, s), best_threshold(y, s)
    assert a == b and type(a) is float and 0.0 < a < 1.0
