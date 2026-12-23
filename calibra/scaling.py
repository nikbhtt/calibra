"""Temperature scaling (Guo et al., 2017) fitted by minimising negative log-likelihood."""
from __future__ import annotations

import math

import numpy as np

from .metrics import EPS, nll


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(p, EPS, 1)) / t
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray, lo: float = 0.05, hi: float = 20.0, iters: int = 80) -> float:
    """Golden-section search on log T; NLL is unimodal in T for temperature scaling."""
    a, b = math.log(lo), math.log(hi)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    f = lambda x: nll(apply_temperature(p, math.exp(x)), y)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return round(math.exp((a + b) / 2), 4)


def split(n: int, frac: float, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    k = int(round(n * frac))
    return np.sort(idx[:k]), np.sort(idx[k:])
