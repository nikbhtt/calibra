# calibra

[![CI](https://github.com/nikbhtt/calibra/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/calibra/actions/workflows/ci.yml)

**Can you trust your classifier's confidence?** Routing, auto-approval and "send to a human below X%" rules all assume that a score of 0.9 means right about 90% of the time. Most modern models are overconfident, so that assumption is usually wrong.

calibra takes a CSV of predictions with known labels and gives you:
- **calibration metrics**: ECE, adaptive ECE, max error, Brier score and log loss, before and after the fix;
- **a reliability table**: per confidence bin, how often the model is actually right;
- **temperature scaling**: one number, fitted on half the data and measured on the other half, that fixes the confidence without changing any prediction. You can also fit one temperature per segment;
- **hand-off thresholds**: the lowest confidence at which the model meets 90%, 95% or 98% accuracy, and the share of traffic it can then handle alone;
- **a per-group check**: a channel, language or customer segment whose calibration is still off after the global fix;
- `--apply`, which writes calibrated probabilities back to the CSV, and `--max-ece`, which acts as a CI gate.

## Input

One row per prediction:
- a `label` column;
- one `p_<class>` column per class, holding probabilities or any non-negative scores, which are normalised.

For a binary model, pass `--score <column>` with P(label = 1) instead.

```csv
ticket_id,channel,label,p_billing,p_bug,p_account,p_feature
T00000,email,account,0.000241,0.018337,0.981396,0.000027
```

## Use

```bash
pip install -e .
calibra scores.csv                                            # report to stdout
calibra scores.csv --group channel --md report.md --json report.json
calibra scores.csv --group channel --per-group --apply calibrated.csv
calibra scores.csv --max-ece 0.05                             # exit 1 if still miscalibrated
calibra fraud.csv --score p_fraud --label is_fraud --target 0.99
```

Rows are split with a fixed seed: `--fit-frac` (default 0.5) fits the temperature, and the rest measures it. The reported numbers are never measured on the data used to fit.

## Example

`python examples/make_scores.py` writes 4,000 **synthetic** support-ticket predictions over 4 classes.
- Labels are drawn from a known model.
- Email scores are that model's logits × 2.5, so email is overconfident.
- Chat scores are left calibrated.

That is a realistic case where one global fix can't be right for both channels.

[examples/report.md](examples/report.md), with one global temperature:
- The model is overconfident: mean confidence 87% against 79% accuracy.
- T ≈ 2.1 helps overall, but the per-group check flags **chat**, which is now *under*confident.

[examples/report_per_group.md](examples/report_per_group.md), with `--per-group`:
- It recovers T ≈ 1.15 for chat and T ≈ 2.5 for email, close to the true 1.0 and 2.5.
- Held-out ECE falls from 0.093 to about 0.03.
- It shows the confidence threshold for auto-answering at 90% or 95% accuracy, and how much traffic that covers.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

The tests use synthetic models with a known amount of overconfidence. They cover:
- ECE near zero for a calibrated model, and large for an overconfident one;
- the fitted temperature recovering the true sharpening factor;
- T < 1 for an underconfident model;
- accuracy never changing after scaling;
- exact metric values on a tiny case;
- tie-safe abstain thresholds;
- a reproducible split;
- the CLI on the example, globally and per group;
- binary input and bad input.

Temperature scaling follows Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017). MIT licensed. Its only dependency is numpy.
