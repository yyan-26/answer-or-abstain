import numpy as np
from abstain.stats import bootstrap_mean, cohen_kappa, paired_diff, seed_sd


def test_bootstrap_ci_contains_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = (rng.random((1, 50)) < 0.6).astype(float)
    big = (rng.random((1, 2000)) < 0.6).astype(float)
    m1, lo1, hi1 = bootstrap_mean(small)
    m2, lo2, hi2 = bootstrap_mean(big)
    assert lo1 <= m1 <= hi1 and lo2 <= m2 <= hi2
    assert (hi2 - lo2) < (hi1 - lo1)


def test_paired_diff_detects_shift_and_broadcasts_base():
    base = np.zeros((1, 200))
    pol = np.ones((3, 200))
    d, lo, hi = paired_diff(pol, base)
    assert d == 1.0 and lo == 1.0 and hi == 1.0


def test_seed_sd():
    X = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])  # seed means 1, 0, .5
    assert abs(seed_sd(X) - 0.5) < 1e-9
    assert np.isnan(seed_sd(X[:1]))


def test_kappa_perfect_and_chance():
    a = ["ask", "answer", "ask", "answer"]
    assert cohen_kappa(a, a) == 1.0
    assert abs(cohen_kappa(["ask", "ask", "answer", "answer"], ["ask", "answer", "ask", "answer"])) < 1e-9



def test_bootstrap_ratio():
    from abstain.stats import bootstrap_ratio
    num = np.array([[1, 1, 0, 0, 1, 0]], float)
    den = np.array([[1, 1, 1, 0, 1, 1]], float)   # 5 answered, 3 correct
    m, lo, hi = bootstrap_ratio(num, den)
    assert abs(m - 0.6) < 1e-9 and lo <= m <= hi
    assert np.isnan(bootstrap_ratio(num, den * 0)[0])
