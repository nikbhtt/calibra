# Calibration report

4 classes, 2000 rows to fit the temperature, 2000 held-out rows to measure it. The model is **overconfident** (mean confidence 87.4% vs accuracy 78.8%).

Temperature scaling with **T = 2.076** (softens the scores; accuracy is unchanged):

| Metric (held-out) | Before | After |
|---|---:|---:|
| ECE | 0.0931 | 0.0812 |
| Adaptive ECE | 0.0867 | 0.0838 |
| Max calibration error | 0.7086 | 0.1986 |
| Brier score | 0.3425 | 0.3437 |
| Log loss | 0.8026 | 0.6703 |
| Mean confidence | 0.8741 | 0.7286 |
| Accuracy | 0.7885 | 0.7885 |

## Reliability (held-out, before scaling)

| Confidence bin | Rows | Mean confidence | Accuracy | Gap | |
|---|---:|---:|---:|---:|---|
| 0.27-0.33 | 3 | 0.291 | 1.000 | -0.709 | `████████████████████` |
| 0.33-0.40 | 20 | 0.365 | 0.400 | -0.035 | `████████············` |
| 0.40-0.47 | 44 | 0.437 | 0.409 | +0.028 | `████████············` |
| 0.47-0.53 | 58 | 0.500 | 0.362 | +0.138 | `███████·············` |
| 0.53-0.60 | 80 | 0.567 | 0.613 | -0.045 | `████████████········` |
| 0.60-0.67 | 77 | 0.631 | 0.610 | +0.021 | `████████████········` |
| 0.67-0.73 | 97 | 0.701 | 0.711 | -0.011 | `██████████████······` |
| 0.73-0.80 | 113 | 0.769 | 0.699 | +0.070 | `██████████████······` |
| 0.80-0.87 | 149 | 0.835 | 0.765 | +0.070 | `███████████████·····` |
| 0.87-0.93 | 268 | 0.903 | 0.765 | +0.138 | `███████████████·····` |
| 0.93-1.00 | 1091 | 0.987 | 0.884 | +0.103 | `██████████████████··` |

## When to answer and when to hand off

Thresholds on the calibrated top-class probability (the lowest threshold that meets each target):

| Target accuracy | Threshold | Coverage (auto-answered) | Accuracy achieved |
|---:|---:|---:|---:|
| 90% | 0.754 | 60.1% | 90.0% |
| 95% | 0.872 | 35.2% | 95.0% |
| 98% | not reachable | - | - |

## By group (held-out, after scaling)

| Group | Rows | Accuracy | Mean confidence | ECE | |
|---|---:|---:|---:|---:|---|
| chat | 716 | 0.774 | 0.737 | 0.0503 |  |
| email | 1284 | 0.797 | 0.777 | 0.0430 |  |

Per-group temperatures (chat T = 1.152, email T = 2.4958) bring held-out ECE to **0.0301** (one global temperature: 0.0812). The table above uses the per-group scaling.
