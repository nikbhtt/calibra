import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from calibra.cli import main
from calibra.metrics import brier, ece, nll, reliability, summary
from calibra.scaling import apply_temperature, fit_temperature, split
from calibra.selective import threshold_for

EX = Path(__file__).parent.parent / "examples"


def synthetic(n=6000, k=3, sharpen=1.0, seed=0):
    """Labels drawn from softmax(z); scores are softmax(sharpen * z). sharpen=1 is perfectly calibrated."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.5, size=(n, k))
    pt = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=row) for row in pt])
    ps = np.exp(sharpen * z)
    return ps / ps.sum(1, keepdims=True), y


def test_ece_small_when_calibrated_large_when_overconfident():
    p, y = synthetic(sharpen=1.0)
    q, y2 = synthetic(sharpen=3.0)
    assert ece(p, y) < 0.03 and ece(q, y2) > 0.12
    assert ece(p, y, adaptive=True) < 0.03


def test_reliability_bins_count_everything():
    p, y = synthetic(n=1000)
    rows = reliability(p, y, bins=10)
    assert sum(r["count"] for r in rows) == 1000
    assert all(0 <= r["accuracy"] <= 1 and r["lo"] < r["hi"] for r in rows)
    assert sum(r["count"] for r in reliability(p, y, bins=10, adaptive=True)) == 1000


def test_temperature_recovers_the_sharpening_factor():
    p, y = synthetic(sharpen=2.5, n=8000)
    t = fit_temperature(p, y)
    assert 2.2 < t < 2.8
    q = apply_temperature(p, t)
    assert ece(q, y) < ece(p, y) / 3 and nll(q, y) < nll(p, y)
    assert np.array_equal(q.argmax(1), p.argmax(1))  # accuracy never changes
    assert np.allclose(q.sum(1), 1)


def test_underconfident_model_gets_t_below_one():
    p, y = synthetic(sharpen=0.5, n=8000)
    assert fit_temperature(p, y) < 0.7


def test_metric_values_on_a_tiny_case():
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    y = np.array([0, 0])
    assert brier(p, y) == pytest.approx(((0.1 ** 2 + 0.1 ** 2) + (0.8 ** 2 + 0.8 ** 2)) / 2)
    assert nll(p, y) == pytest.approx(-(np.log(0.9) + np.log(0.2)) / 2)
    assert summary(p, y)["accuracy"] == 0.5


def test_abstain_threshold_meets_target_without_splitting_ties():
    p = np.array([[0.99, 0.01]] * 50 + [[0.6, 0.4]] * 50)
    y = np.array([0] * 50 + [0] * 25 + [1] * 25)
    t = threshold_for(p, y, 0.95, min_support=10)
    assert t["threshold"] == 0.99 and t["coverage"] == 0.5 and t["accuracy"] == 1.0
    assert threshold_for(p, y, 0.999, min_support=200) is None


def test_split_is_reproducible_and_disjoint():
    a1, b1 = split(100, 0.3, 7)
    a2, b2 = split(100, 0.3, 7)
    assert np.array_equal(a1, a2) and len(a1) == 30 and not set(a1) & set(b1)


def test_cli_example_global_and_per_group(tmp_path):
    subprocess.run([sys.executable, str(EX / "make_scores.py")], check=True, capture_output=True)
    js, js2, out = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "cal.csv"
    assert main([str(EX / "ticket_scores.csv"), "--group", "channel", "--json", str(js)]) == 0
    r = json.loads(js.read_text())
    assert r["after"]["ece"] < r["before"]["ece"] and r["before"]["mean_confidence"] > r["before"]["accuracy"]
    assert r["groups"]["chat"]["ece"] > 2 * r["groups"]["email"]["ece"]   # one temperature can't fix both
    assert main([str(EX / "ticket_scores.csv"), "--group", "channel", "--per-group", "--json", str(js2),
                 "--apply", str(out), "--max-ece", "0.05"]) == 0
    r2 = json.loads(js2.read_text())
    assert 0.8 < r2["group_temperatures"]["chat"] < 1.5 and 2.0 < r2["group_temperatures"]["email"] < 3.0
    assert r2["after_per_group"]["ece"] < r["after"]["ece"]
    with out.open() as f:
        row = next(csv.DictReader(f))
    assert abs(sum(float(row[f"cal_{c}"]) for c in ("billing", "bug", "account", "feature")) - 1) < 1e-4
    assert main([str(EX / "ticket_scores.csv"), "--max-ece", "0.01", "--md", str(tmp_path / "r.md")]) == 1


def test_binary_input_and_bad_input(tmp_path):
    f = tmp_path / "b.csv"
    rng = np.random.default_rng(1)
    s = rng.random(500)
    y = (rng.random(500) < s ** 0.5).astype(int)   # scores are underconfident for positives
    f.write_text("label,score\n" + "".join(f"{a},{b:.4f}\n" for a, b in zip(y, s)))
    js = tmp_path / "r.json"
    assert main([str(f), "--score", "score", "--json", str(js)]) == 0
    assert json.loads(js.read_text())["classes"] == ["0", "1"]
    bad = tmp_path / "bad.csv"
    bad.write_text("label,p_a,p_b\nc,0.5,0.5\n")
    assert main([str(bad)]) == 2
    assert main([str(tmp_path / "missing.csv")]) == 2
