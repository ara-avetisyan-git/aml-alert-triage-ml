# Alert triage — model report

Author: Ara Avetisyan

| Metric | Value |
|---|---|
| Test alerts | 6,000 |
| Escalation (STR) rate | 4.8% |
| ROC-AUC (gradient boosting) | 0.930 |
| PR-AUC (gradient boosting) | 0.506 |
| PR-AUC (logistic baseline) | 0.440 |
| Recall target | 95% |
| Achieved recall | 95.1% |
| Alerts that can go to the low-priority queue | **72.4%** |
| Escalations that would land in the low queue | 14 |

## Top drivers (permutation importance, PR-AUC drop)

| feature             |   importance |    std |
|:--------------------|-------------:|-------:|
| rule_id             |       0.2240 | 0.0122 |
| customer_risk       |       0.1797 | 0.0110 |
| amount_to_avg_ratio |       0.1762 | 0.0099 |
| cash_share          |       0.1484 | 0.0081 |
| high_risk_country   |       0.1396 | 0.0150 |
| prior_str           |       0.0969 | 0.0112 |
| channel             |       0.0829 | 0.0136 |
| prior_alerts_90d    |       0.0536 | 0.0087 |

## Top 5 alerts with reason codes

| priority   |   score | rule_id        | reasons                                                                                     |
|:-----------|--------:|:---------------|:--------------------------------------------------------------------------------------------|
| P1-high    |   0.853 | rapid_movement | customer_risk=high (+0.729); prior_str=1 (+0.469); cross_border=1 (+0.284)                  |
| P1-high    |   0.827 | high_risk_geo  | customer_risk=high (+0.396); prior_alerts_90d=2 (+0.196); rule_id=high_risk_geo (+0.188)    |
| P1-high    |   0.823 | high_risk_geo  | cross_border=1 (+0.295); amount_to_avg_ratio=10.193 (+0.261); customer_risk=medium (+0.183) |
| P1-high    |   0.807 | high_risk_geo  | high_risk_country=1 (+0.698); channel=agent (+0.354); customer_risk=high (+0.227)           |
| P1-high    |   0.792 | high_risk_geo  | customer_risk=high (+0.410); high_risk_country=1 (+0.217); rule_id=high_risk_geo (+0.199)   |

![trade-off](tradeoff.png)
