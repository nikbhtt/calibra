"""Write examples/ticket_scores.csv: a synthetic, overconfident 4-class support-ticket classifier.

True class probabilities come from a known model. The "deployed" scores are those logits multiplied by
2.5 for email tickets (overconfident) but left as they are for chat tickets (already calibrated), so one
global temperature cannot fix both channels.
"""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(42)
classes = ["billing", "bug", "account", "feature"]
n = 4000
rows = []
for i in range(n):
    channel = "chat" if rng.random() < 0.35 else "email"
    true_logits = rng.normal(0, 1.1, size=4)
    true_logits[rng.integers(4)] += 3.0
    p_true = np.exp(true_logits) / np.exp(true_logits).sum()
    label = rng.choice(4, p=p_true)
    shown = true_logits * (1.0 if channel == "chat" else 2.5)
    p = np.exp(shown - shown.max())
    p /= p.sum()
    rows.append({"ticket_id": f"T{i:05d}", "channel": channel, "label": classes[label],
                 **{f"p_{c}": f"{v:.6f}" for c, v in zip(classes, p)}})
out = Path(__file__).parent / "ticket_scores.csv"
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {n} rows to {out}")
