# AML Alert Triage with Machine Learning

![CI](https://github.com/ara-avetisyan-git/aml-alert-triage-ml/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Author:** Ara Avetisyan — AML/CFT Compliance Officer

Rule-based transaction monitoring produces many alerts, and most of them are closed as false positives. This project trains a model on past analyst decisions (escalated to an STR, or closed) and uses it to **rank the alert queue**. Analysts then start with the alerts most likely to matter, and each score comes with plain-language reason codes.

The model does **not** close alerts on its own. It sets the order of the queue and suggests a low-priority bucket. The threshold for that bucket is chosen so that a fixed share of STR-worthy alerts (95% by default) stays in the main queue.

## Results on the synthetic data set (20,000 alerts, 4.8% escalated)

| Metric | Gradient boosting | Logistic baseline |
|---|---|---|
| ROC-AUC | **0.930** | 0.902 |
| PR-AUC | **0.506** | 0.440 |

At the 95% recall target, **72% of alerts can go to the low-priority queue**. 14 of the 286 escalations in the test set would land there, which is why that queue still needs sampling (see *Governance*).

![trade-off](reports/tradeoff.png)

Example reason codes for the top-ranked alerts:

| Priority | Score | Rule | Reasons |
|---|---|---|---|
| P1-high | 0.853 | rapid_movement | `customer_risk=high (+0.729)`; `prior_str=1 (+0.469)`; `cross_border=1 (+0.284)` |
| P1-high | 0.827 | high_risk_geo | `customer_risk=high (+0.396)`; `prior_alerts_90d=2 (+0.196)`; `rule_id=high_risk_geo (+0.188)` |

Full output: [`reports/report.md`](reports/report.md).

## How it works

1. **Data** (`alert_triage/data.py`): synthetic alerts from five rules (structuring, rapid movement, high-risk geography, large cash, unusual volume). Each alert has customer risk, tenure, PEP flag, prior alerts and STRs, cash share, channel and other fields. The analyst decision is driven by a hidden function that includes *interactions*, such as a new customer making a large payment, or an agent channel combined with a cross-border transfer, plus noise.
2. **Model** (`alert_triage/model.py`): a scikit-learn `Pipeline` with one-hot encoding and a `HistGradientBoostingClassifier`, compared against a class-balanced logistic regression.
3. **Threshold**: the highest score cut-off that still keeps the target recall, chosen on a held-out set.
4. **Explainability**: global permutation importance (measured by the drop in PR-AUC), plus per-alert *reason codes*. Each feature is reset to a "typical alert" value, and the codes show which changes lower the score most.
5. **Priority buckets**: `P1-high`, `P2-review` and `P3-low`.

## Quick start

```bash
pip install -r requirements.txt
python -m alert_triage demo --n 20000 --recall 0.95 --out reports      # train + report
python -m alert_triage score --model reports/model.joblib \
       --input new_alerts.csv --out scored_alerts.csv                  # score new alerts
python -m pytest -q
```

The input CSV for `score` needs the columns listed in `FEATURES` in `alert_triage/data.py`.

## Governance (how this would be used for real)

- Train on your own closed alerts. Labels come from analyst and MLRO decisions, so the model learns your institution's practice, including its mistakes.
- **Below-the-line testing**: review a random sample of the `P3-low` queue every month and track how many escalations are found there.
- Validate the model before go-live and after each retraining. Check performance by rule, channel and customer segment, and keep a model card.
- Recall, not accuracy, is the control metric. The regulator will ask what was *missed*.

## Project structure

```
alert_triage/
  data.py        synthetic alert generator
  model.py       training, threshold for recall, reason codes, buckets
  __main__.py    CLI: demo / score
tests/           pytest suite
reports/         generated report, metrics, charts
```

## Disclaimer

All data is synthetic. The figures show how the method works and are not a benchmark for any real institution.

## License

MIT © 2026 Ara Avetisyan
