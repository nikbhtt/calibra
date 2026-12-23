"""Calibration metrics on an (n, k) probability matrix and integer labels."""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def normalise(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0, None)
    s = p.sum(axis=1, keepdims=True)
    if np.any(s == 0):
        raise ValueError("a row of probabilities sums to 0")
    return p / s


def confidence(p: np.ndarray):
    pred = p.argmax(axis=1)
    return pred, p[np.arange(len(p)), pred]


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 15, adaptive: bool = False) -> list[dict]:
    """Per-bin count, mean confidence, accuracy and gap (top-label calibration)."""
    pred, conf = confidence(p)
    correct = (pred == y).astype(float)
    if adaptive:
        order = np.argsort(conf, kind="stable")
        groups = [g for g in np.array_split(order, bins) if len(g)]
        edges = [(float(conf[g].min()), float(conf[g].max())) for g in groups]
    else:
        cuts = np.linspace(0, 1, bins + 1)
        idx = np.clip(np.digitize(conf, cuts[1:-1], right=True), 0, bins - 1)
        groups = [np.where(idx == b)[0] for b in range(bins)]
        edges = [(float(cuts[b]), float(cuts[b + 1])) for b in range(bins)]
    out = []
    for (lo, hi), g in zip(edges, groups):
        if len(g) == 0:
            continue
        c, a = float(conf[g].mean()), float(correct[g].mean())
        out.append({"lo": round(lo, 4), "hi": round(hi, 4), "count": int(len(g)), "confidence": round(c, 4),
                    "accuracy": round(a, 4), "gap": round(c - a, 4)})
    return out


def ece(p, y, bins: int = 15, adaptive: bool = False) -> float:
    rows = reliability(p, y, bins, adaptive)
    n = sum(r["count"] for r in rows)
    return float(sum(r["count"] * abs(r["confidence"] - r["accuracy"]) for r in rows) / n)


def mce(p, y, bins: int = 15) -> float:
    return float(max((abs(r["gap"]) for r in reliability(p, y, bins)), default=0.0))


def brier(p, y) -> float:
    onehot = np.eye(p.shape[1])[y]
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def nll(p, y) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def accuracy(p, y) -> float:
    return float((p.argmax(axis=1) == y).mean())


def summary(p, y, bins: int = 15) -> dict:
    return {"n": int(len(y)), "accuracy": round(accuracy(p, y), 4), "ece": round(ece(p, y, bins), 4),
            "adaptive_ece": round(ece(p, y, bins, adaptive=True), 4), "mce": round(mce(p, y, bins), 4),
            "brier": round(brier(p, y), 4), "nll": round(nll(p, y), 4),
            "mean_confidence": round(float(confidence(p)[1].mean()), 4)}
