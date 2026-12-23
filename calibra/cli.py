"""calibra: calibration report, temperature scaling and abstain thresholds for classifier scores."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .metrics import reliability, summary
from .scaling import apply_temperature, fit_temperature, split
from .selective import threshold_for


def load_csv(path, label_col, prob_prefix, score_col, group_col):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty file")
    cols = rows[0].keys()
    if label_col not in cols:
        raise ValueError(f"no label column {label_col!r}")
    if score_col:
        if score_col not in cols:
            raise ValueError(f"no score column {score_col!r}")
        classes = ["0", "1"]
        s = np.array([float(r[score_col]) for r in rows])
        if np.any((s < 0) | (s > 1)):
            raise ValueError("binary scores must be probabilities in [0, 1]")
        p = np.column_stack([1 - s, s])
        y = np.array([int(str(r[label_col]).strip() in ("1", "true", "True", "yes")) for r in rows])
    else:
        pcols = [c for c in cols if c.startswith(prob_prefix)]
        if len(pcols) < 2:
            raise ValueError(f"need at least two '{prob_prefix}<class>' columns (or --score for binary)")
        classes = [c[len(prob_prefix):] for c in pcols]
        p = np.array([[float(r[c]) for c in pcols] for r in rows])
        unknown = sorted({r[label_col] for r in rows} - set(classes))
        if unknown:
            raise ValueError(f"labels without a probability column: {', '.join(unknown[:5])}")
        y = np.array([classes.index(r[label_col]) for r in rows])
    p = p / p.sum(axis=1, keepdims=True)
    groups = np.array([r.get(group_col, "") for r in rows]) if group_col else None
    return rows, classes, p, y, groups


def bar(v: float, width: int = 20) -> str:
    n = int(round(max(0.0, min(1.0, v)) * width))
    return "█" * n + "·" * (width - n)


def report(p, y, classes, groups, a):
    fit_idx, test_idx = split(len(y), a.fit_frac, a.seed)
    t = fit_temperature(p[fit_idx], y[fit_idx])
    before, after = summary(p[test_idx], y[test_idx], a.bins), summary(apply_temperature(p[test_idx], t), y[test_idx], a.bins)
    cal = apply_temperature(p, t)
    out = {"classes": classes, "temperature": t, "fit_rows": int(len(fit_idx)), "test_rows": int(len(test_idx)),
           "before": before, "after": after, "reliability_before": reliability(p[test_idx], y[test_idx], a.bins),
           "reliability_after": reliability(cal[test_idx], y[test_idx], a.bins)}
    if groups is not None and a.per_group:
        temps = {}
        for g in sorted(set(groups)):
            fi = fit_idx[groups[fit_idx] == g]
            temps[g] = fit_temperature(p[fi], y[fi]) if len(fi) >= a.min_support else t
        cal = np.vstack([apply_temperature(p[i:i + 1], temps[groups[i]]) for i in range(len(y))])
        out["group_temperatures"] = temps
        out["after_per_group"] = summary(cal[test_idx], y[test_idx], a.bins)
    if groups is not None:  # measured on held-out rows only
        gt, ct, yt = groups[test_idx], cal[test_idx], y[test_idx]
        out["groups"] = {g: {"n": int((gt == g).sum()), **{k: v for k, v in summary(
            ct[gt == g], yt[gt == g], a.bins).items() if k in ("accuracy", "ece", "mean_confidence")}}
            for g in sorted(set(gt))}
    out["abstain"] = {str(tg): threshold_for(cal[test_idx], y[test_idx], tg, a.min_support) for tg in a.target}
    return out, cal


def to_markdown(r, a) -> str:
    b, f = r["before"], r["after"]
    verdict = ("overconfident" if b["mean_confidence"] > b["accuracy"] + 0.02 else
               "underconfident" if b["mean_confidence"] < b["accuracy"] - 0.02 else "about right")
    L = ["# Calibration report", "",
         f"{len(r['classes'])} classes, {r['fit_rows']} rows to fit the temperature, {r['test_rows']} held-out rows "
         f"to measure it. The model is **{verdict}** (mean confidence {b['mean_confidence']:.1%} vs accuracy "
         f"{b['accuracy']:.1%}).", "",
         f"Temperature scaling with **T = {r['temperature']}** "
         f"({'softens' if r['temperature'] > 1 else 'sharpens'} the scores; accuracy is unchanged):", "",
         "| Metric (held-out) | Before | After |", "|---|---:|---:|"]
    for k, name in [("ece", "ECE"), ("adaptive_ece", "Adaptive ECE"), ("mce", "Max calibration error"),
                    ("brier", "Brier score"), ("nll", "Log loss"), ("mean_confidence", "Mean confidence"),
                    ("accuracy", "Accuracy")]:
        L.append(f"| {name} | {b[k]:.4f} | {f[k]:.4f} |")
    L += ["", "## Reliability (held-out, before scaling)", "",
          "| Confidence bin | Rows | Mean confidence | Accuracy | Gap | |", "|---|---:|---:|---:|---:|---|"]
    for row in r["reliability_before"]:
        L.append(f"| {row['lo']:.2f}-{row['hi']:.2f} | {row['count']} | {row['confidence']:.3f} | {row['accuracy']:.3f}"
                 f" | {row['gap']:+.3f} | `{bar(row['accuracy'])}` |")
    L += ["", "## When to answer and when to hand off", "",
          "Thresholds on the calibrated top-class probability (the lowest threshold that meets each target):", "",
          "| Target accuracy | Threshold | Coverage (auto-answered) | Accuracy achieved |", "|---:|---:|---:|---:|"]
    for tg, v in r["abstain"].items():
        L.append(f"| {float(tg):.0%} | " + (f"{v['threshold']:.3f} | {v['coverage']:.1%} | {v['accuracy']:.1%} |" if v
                                            else "not reachable | - | - |"))
    if "groups" in r:
        L += ["", "## By group (held-out, after scaling)", "", "| Group | Rows | Accuracy | Mean confidence | ECE | |",
              "|---|---:|---:|---:|---:|---|"]
        overall = f["ece"]
        for g, v in r["groups"].items():
            flag = "**check**" if v["ece"] > max(2 * overall, overall + 0.03) else ""
            L.append(f"| {g or '(blank)'} | {v['n']} | {v['accuracy']:.3f} | {v['mean_confidence']:.3f} | "
                     f"{v['ece']:.4f} | {flag} |")
        if "group_temperatures" in r:
            temps = ", ".join(f"{g or '(blank)'} T = {v}" for g, v in r["group_temperatures"].items())
            L += ["", f"Per-group temperatures ({temps}) bring held-out ECE to **{r['after_per_group']['ece']:.4f}** "
                      f"(one global temperature: {f['ece']:.4f}). The table above uses the per-group scaling."]
        else:
            L += ["", "A group flagged **check** is miscalibrated even after the global temperature. Re-run with "
                      "`--per-group` to fit one temperature per group."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="calibra", description=__doc__)
    ap.add_argument("csv", help="one row per prediction: label column plus p_<class> columns (or --score)")
    ap.add_argument("--label", default="label")
    ap.add_argument("--prefix", default="p_", help="probability column prefix for multiclass")
    ap.add_argument("--score", help="binary: column with P(label=1)")
    ap.add_argument("--group", help="column to break calibration down by (e.g. channel, language, segment)")
    ap.add_argument("--per-group", action="store_true", help="fit one temperature per --group value")
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--fit-frac", type=float, default=0.5, help="share of rows used to fit the temperature")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--target", type=float, nargs="+", default=[0.9, 0.95, 0.98])
    ap.add_argument("--min-support", type=int, default=30)
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--apply", metavar="OUT_CSV", help="write the input with calibrated probabilities added")
    ap.add_argument("--max-ece", type=float, help="exit 1 if held-out ECE after scaling is above this")
    a = ap.parse_args(argv)
    try:
        rows, classes, p, y, groups = load_csv(a.csv, a.label, a.prefix, a.score, a.group)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    r, cal = report(p, y, classes, groups, a)
    md = to_markdown(r, a)
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    if a.apply:
        with open(a.apply, "w", newline="", encoding="utf-8") as f:
            names = [f"cal_{c}" for c in classes]
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + names)
            w.writeheader()
            for row, pr in zip(rows, cal):
                w.writerow({**row, **{n: f"{v:.6f}" for n, v in zip(names, pr)}})
    if not a.md and not a.json:
        print(md)
    final = r.get("after_per_group", r["after"])["ece"]
    return 1 if a.max_ece is not None and final > a.max_ece else 0


if __name__ == "__main__":
    raise SystemExit(main())
