"""Small statistics helpers: bootstrap CIs, paired differences, Cohen's kappa."""

from __future__ import annotations

import numpy as np


def _per_prompt(X) -> np.ndarray:
    """(S seeds, N prompts) 0/1 matrix -> length-N vector (mean over seeds)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return X.mean(axis=0)


def bootstrap_mean(X, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Mean and percentile CI, resampling *prompts* (seeds are averaged per prompt first).

    The CI reflects uncertainty from the finite number of eval prompts. Variation between
    training seeds is reported separately (see seed_sd), not folded into this interval.
    """
    v = _per_prompt(X)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = v[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_diff(XA, XB, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Mean difference A - B on the same prompts, with a paired bootstrap CI.

    XB may have a single row (e.g. the untrained base model) and is broadcast.
    """
    a, b = _per_prompt(XA), _per_prompt(XB)
    if len(a) != len(b):
        raise ValueError("A and B must be scored on the same prompts")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)


def seed_sd(X) -> float:
    """Standard deviation across seeds of each seed's overall mean (nan if one seed)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] < 2:
        return float("nan")
    return float(X.mean(axis=1).std(ddof=1))


def confusion(a: list[str], b: list[str], labels: list[str]) -> np.ndarray:
    ix = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for x, y in zip(a, b):
        m[ix[x], ix[y]] += 1
    return m


def cohen_kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(set(a) | set(b))
    m = confusion(a, b, labels).astype(float)
    n = m.sum()
    if n == 0:
        return float("nan")
    po = np.trace(m) / n
    pe = float((m.sum(axis=0) * m.sum(axis=1)).sum() / n**2)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def bootstrap_ratio(Xnum, Xden, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Ratio of sums (e.g. correct answers / answered questions) with a prompt-resampling CI.

    Returns (nan, nan, nan) if nothing was answered.
    """
    num, den = _per_prompt(Xnum), _per_prompt(Xden)
    if den.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(axis=1)
    r = np.where(d > 0, num[idx].sum(axis=1) / np.maximum(d, 1e-12), np.nan)
    lo, hi = np.nanquantile(r, [alpha / 2, 1 - alpha / 2])
    return float(num.sum() / den.sum()), float(lo), float(hi)
