"""Alert triage model: training, recall-constrained threshold and reason codes.

Author: Ara Avetisyan
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET


def _preprocessor(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ("num", num, NUMERIC),
        ]
    )


def build_model() -> Pipeline:
    return Pipeline(
        [
            ("prep", _preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                l2_regularization=1.0, early_stopping=True, random_state=0)),
        ]
    )


def build_baseline() -> Pipeline:
    return Pipeline(
        [("prep", _preprocessor(scale=True)),
         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]
    )


def threshold_for_recall(y_true, scores, target_recall: float) -> float:
    """Highest threshold that still captures ``target_recall`` of escalated alerts."""
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thresholds[ok[-1]]) if len(ok) else float(thresholds[0])


@dataclass
class TriageResult:
    model: Pipeline
    threshold: float
    metrics: dict
    importance: pd.DataFrame
    test: pd.DataFrame = field(repr=False)


def train(df: pd.DataFrame, target_recall: float = 0.95, seed: int = 0) -> TriageResult:
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

    model = build_model().fit(X_tr, y_tr)
    baseline = build_baseline().fit(X_tr, y_tr)

    s_te = model.predict_proba(X_te)[:, 1]
    s_base = baseline.predict_proba(X_te)[:, 1]
    thr = threshold_for_recall(y_te, s_te, target_recall)

    low = s_te < thr
    metrics = {
        "n_alerts_test": int(len(y_te)),
        "escalation_rate": round(float(y_te.mean()), 4),
        "roc_auc": round(roc_auc_score(y_te, s_te), 4),
        "pr_auc": round(average_precision_score(y_te, s_te), 4),
        "baseline_logreg_roc_auc": round(roc_auc_score(y_te, s_base), 4),
        "baseline_logreg_pr_auc": round(average_precision_score(y_te, s_base), 4),
        "target_recall": target_recall,
        "threshold": round(thr, 5),
        "achieved_recall": round(float(((~low) & (y_te == 1)).sum() / (y_te == 1).sum()), 4),
        "alerts_deprioritised_share": round(float(low.mean()), 4),
        "escalations_missed": int(((low) & (y_te == 1)).sum()),
    }

    pi = permutation_importance(model, X_te, y_te, scoring="average_precision",
                                n_repeats=5, random_state=seed)
    importance = (pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean,
                                "std": pi.importances_std})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    test = X_te.copy()
    test[TARGET] = y_te.values
    test["score"] = s_te
    return TriageResult(model, thr, metrics, importance, test)


def reference_row(df: pd.DataFrame) -> pd.Series:
    """Typical alert: median for numerics, mode for categoricals."""
    ref = {c: df[c].median() for c in NUMERIC}
    ref.update({c: df[c].mode().iloc[0] for c in CATEGORICAL})
    return pd.Series(ref)[FEATURES]


def reason_codes(model: Pipeline, X: pd.DataFrame, reference: pd.Series, top_k: int = 3) -> list[str]:
    """Explain each score by ablation: how much it drops when one feature is set to typical."""
    base = model.predict_proba(X[FEATURES])[:, 1]
    deltas = np.zeros((len(X), len(FEATURES)))
    for j, col in enumerate(FEATURES):
        Xm = X[FEATURES].copy()
        Xm[col] = reference[col]
        deltas[:, j] = base - model.predict_proba(Xm)[:, 1]
    out = []
    for i in range(len(X)):
        idx = np.argsort(-deltas[i])[:top_k]
        parts = [f"{FEATURES[j]}={X.iloc[i][FEATURES[j]]} (+{deltas[i, j]:.3f})"
                 for j in idx if deltas[i, j] > 0.001]
        out.append("; ".join(parts) if parts else "no dominant driver")
    return out


def priority_bucket(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.select([scores >= max(threshold * 4, 0.5), scores >= threshold],
                     ["P1-high", "P2-review"], default="P3-low")
