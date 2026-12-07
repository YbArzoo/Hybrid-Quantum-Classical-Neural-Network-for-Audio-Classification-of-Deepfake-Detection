import numpy as np

from hqcnn.metrics import eer, summary


def test_perfect_reversed_and_random_scores():
    y = np.array([0] * 100 + [1] * 900)
    s = y + 0.0
    assert eer(y, s) == 0.0 and summary(y, s)["auc"] == 1.0
    assert summary(y, -s)["auc"] == 0.0 and eer(y, -s) == 1.0
    r = np.random.default_rng(0).random(len(y))
    assert abs(eer(y, r) - 0.5) < 0.08 and abs(summary(y, r)["auc"] - 0.5) < 0.08


def test_known_eer():
    # bonafide 0..9, spoof 5..14: at threshold 7 or 8, 2-3 of 10 errors on each side
    y = np.array([0] * 10 + [1] * 10)
    s = np.r_[np.arange(10), np.arange(5, 15)].astype(float)
    assert 0.2 <= eer(y, s) <= 0.3
    assert summary(y, s, pred=(s >= 7).astype(int))["acc"] == 0.75


def test_bootstrap_ci_brackets_the_estimate():
    from hqcnn.metrics import bootstrap_eer_ci
    rng = np.random.default_rng(1)
    y = np.array([0] * 300 + [1] * 700)
    S = np.stack([y + rng.normal(0, 0.8, len(y)) for _ in range(3)])
    lo, hi = bootstrap_eer_ci(y, S, n_boot=200)
    point = np.mean([eer(y, s) for s in S])
    assert lo < point < hi and hi - lo < 0.1
