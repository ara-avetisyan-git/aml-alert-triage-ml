"""Synthetic AML alert generator.

Author: Ara Avetisyan

Produces alerts raised by rule-based transaction monitoring, together with the
analyst decision (escalated to an STR or closed as a false positive). The
label is driven by a hidden risk function plus noise, so a model has to learn
the signal rather than read it off a single column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULES = ["structuring", "rapid_movement", "high_risk_geo", "large_cash", "unusual_volume"]
CHANNELS = ["branch", "online", "agent"]
RISK_LEVELS = ["low", "medium", "high"]

CATEGORICAL = ["rule_id", "channel", "customer_risk"]
NUMERIC = [
    "amount",
    "amount_to_avg_ratio",
    "tx_count_30d",
    "cash_share",
    "customer_tenure_days",
    "prior_alerts_90d",
    "prior_str",
    "cross_border",
    "high_risk_country",
    "is_pep",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "escalated"


def generate_alerts(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of ``n`` synthetic alerts with an ``escalated`` label."""
    rng = np.random.default_rng(seed)

    rule = rng.choice(RULES, n, p=[0.25, 0.15, 0.15, 0.25, 0.20])
    channel = rng.choice(CHANNELS, n, p=[0.6, 0.3, 0.1])
    risk = rng.choice(RISK_LEVELS, n, p=[0.6, 0.3, 0.1])

    amount = np.round(rng.lognormal(mean=12.5, sigma=1.1, size=n), -2)  # AMD
    ratio = np.clip(rng.lognormal(mean=0.6, sigma=0.7, size=n), 0.1, 60)
    tx_count = rng.poisson(lam=np.where(rule == "unusual_volume", 25, 8))
    cash_share = np.clip(rng.beta(2, 3, n) + (rule == "large_cash") * 0.3, 0, 1)
    tenure = rng.integers(1, 3650, n)
    prior_alerts = rng.poisson(0.6, n)
    prior_str = (rng.random(n) < 0.03).astype(int)
    cross_border = (rng.random(n) < np.where(rule == "high_risk_geo", 0.9, 0.2)).astype(int)
    hr_country = ((cross_border == 1) & (rng.random(n) < 0.35)).astype(int)
    is_pep = (rng.random(n) < 0.015).astype(int)

    # hidden decision function used by the "analysts"
    risk_w = pd.Series(risk).map({"low": 0.0, "medium": 0.7, "high": 1.6}).to_numpy()
    rule_w = pd.Series(rule).map(
        {"structuring": 0.6, "rapid_movement": 0.8, "high_risk_geo": 0.3,
         "large_cash": -0.2, "unusual_volume": -0.4}
    ).to_numpy()
    new_customer = tenure < 120
    logit = (
        -3.9
        + risk_w
        + rule_w
        + 1.6 * (ratio > 5)                                   # threshold effect, not linear
        + 1.4 * hr_country
        + 1.2 * is_pep
        + 1.8 * prior_str
        + 0.35 * np.minimum(prior_alerts, 5)
        + 2.2 * (cash_share > 0.7) * (rule == "structuring")  # interaction
        + 1.8 * new_customer * (amount > 2_000_000)           # new customer, large amount
        + 1.5 * (channel == "agent") * cross_border           # agent + cross-border
        - 1.0 * (rule == "unusual_volume") * (tx_count < 15)  # volume rule noise
        + rng.normal(0, 0.4, n)
    )
    # analysts are fairly consistent: sharpen the decision boundary (temperature 0.5)
    escalated = (rng.random(n) < 1 / (1 + np.exp(-2.0 * logit))).astype(int)

    return pd.DataFrame(
        {
            "alert_id": [f"ALT{i:07d}" for i in range(n)],
            "rule_id": rule,
            "channel": channel,
            "customer_risk": risk,
            "amount": amount,
            "amount_to_avg_ratio": np.round(ratio, 3),
            "tx_count_30d": tx_count,
            "cash_share": np.round(cash_share, 3),
            "customer_tenure_days": tenure,
            "prior_alerts_90d": prior_alerts,
            "prior_str": prior_str,
            "cross_border": cross_border,
            "high_risk_country": hr_country,
            "is_pep": is_pep,
            TARGET: escalated,
        }
    )
