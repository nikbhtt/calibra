"""Abstain thresholds: answer only above a confidence threshold, send the rest to a human."""
from __future__ import annotations

import numpy as np

from .metrics import confidence


def coverage_curve(p: np.ndarray, y: np.ndarray, points: int = 20) -> list[dict]:
    pred, conf = confidence(p)
    correct = pred == y
    out = []
    for t in np.unique(np.quantile(conf, np.linspace(0, 0.95, points))):
        keep = conf >= t
        out.append({"threshold": round(float(t), 4), "coverage": round(float(keep.mean()), 4),
                    "accuracy": round(float(correct[keep].mean()), 4)})
    return out


def threshold_for(p: np.ndarray, y: np.ndarray, target: float, min_support: int = 30) -> dict | None:
    """Lowest confidence threshold whose answered set reaches the target accuracy (max coverage)."""
    pred, conf = confidence(p)
    correct = (pred == y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    best = None
    for k in range(min_support, len(order) + 1):
        if cum[k - 1] >= target:
            # never split ties: the threshold applies to every row with the same confidence
            t = conf[order[k - 1]]
            keep = conf >= t
            acc = float(correct[keep].mean())
            if acc >= target:
                best = {"threshold": round(float(t), 4), "coverage": round(float(keep.mean()), 4),
                        "accuracy": round(acc, 4), "answered": int(keep.sum())}
    return best
