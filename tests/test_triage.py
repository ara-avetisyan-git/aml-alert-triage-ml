"""Tests for alert_triage. Author: Ara Avetisyan"""
import numpy as np

from alert_triage.data import FEATURES, TARGET, generate_alerts
from alert_triage.model import priority_bucket, reason_codes, reference_row, train


def test_generator_shape_and_rate():
    df = generate_alerts(5000, seed=1)
    assert len(df) == 5000
    assert set(FEATURES + [TARGET]).issubset(df.columns)
    assert 0.02 < df[TARGET].mean() < 0.25
    assert df.equals(generate_alerts(5000, seed=1))  # reproducible


def test_training_meets_recall_and_beats_random():
    df = generate_alerts(8000, seed=2)
    res = train(df, target_recall=0.9)
    m = res.metrics
    assert m["achieved_recall"] >= 0.9
    assert m["roc_auc"] > 0.75
    assert m["pr_auc"] > 2 * m["escalation_rate"]
    assert m["alerts_deprioritised_share"] > 0.2


def test_reason_codes_and_buckets():
    df = generate_alerts(4000, seed=3)
    res = train(df, target_recall=0.9)
    sample = res.test.head(10)
    codes = reason_codes(res.model, sample, reference_row(df))
    assert len(codes) == 10 and all(isinstance(c, str) for c in codes)
    b = priority_bucket(np.array([0.9, res.threshold, 0.0]), res.threshold)
    assert list(b) == ["P1-high", "P2-review", "P3-low"]
