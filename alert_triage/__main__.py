"""Command line interface.

Author: Ara Avetisyan

    python -m alert_triage demo  --n 20000 --out reports
    python -m alert_triage score --model reports/model.joblib --input alerts.csv --out scored.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import FEATURES, generate_alerts
from .model import priority_bucket, reason_codes, reference_row, train


def plot_tradeoff(test: pd.DataFrame, threshold: float, path: Path) -> None:
    """Recall kept vs share of alerts moved to the low-priority queue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    y, s = test["escalated"].to_numpy(), test["score"].to_numpy()
    grid = np.quantile(s, np.linspace(0, 0.99, 200))
    share = [(s < t).mean() for t in grid]
    recall = [((s >= t) & (y == 1)).sum() / y.sum() for t in grid]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    ax.plot(share, recall, color="#1f77b4", lw=2)
    ax.axvline((s < threshold).mean(), color="#d62728", ls="--", lw=1,
               label=f"chosen threshold: {(s < threshold).mean():.0%} of alerts to low queue")
    ax.set_xlabel("Share of alerts moved to the low-priority queue")
    ax.set_ylabel("Share of STR-worthy alerts still in the main queue")
    ax.set_title("Workload vs recall trade-off")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cmd_demo(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = generate_alerts(args.n, seed=args.seed)
    df.to_csv(out / "synthetic_alerts.csv", index=False)

    res = train(df, target_recall=args.recall)
    ref = reference_row(df)
    joblib.dump({"model": res.model, "threshold": res.threshold, "reference": ref}, out / "model.joblib")

    top = res.test.sort_values("score", ascending=False).head(200).copy()
    top["priority"] = priority_bucket(top["score"].to_numpy(), res.threshold)
    top["reasons"] = reason_codes(res.model, top, ref)
    top.to_csv(out / "top_scored_alerts.csv", index=False)

    plot_tradeoff(res.test, res.threshold, out / "tradeoff.png")
    (out / "metrics.json").write_text(json.dumps(res.metrics, indent=2))
    res.importance.to_csv(out / "feature_importance.csv", index=False)
    m = res.metrics
    report = f"""# Alert triage — model report

Author: Ara Avetisyan

| Metric | Value |
|---|---|
| Test alerts | {m['n_alerts_test']:,} |
| Escalation (STR) rate | {m['escalation_rate']:.1%} |
| ROC-AUC (gradient boosting) | {m['roc_auc']:.3f} |
| PR-AUC (gradient boosting) | {m['pr_auc']:.3f} |
| PR-AUC (logistic baseline) | {m['baseline_logreg_pr_auc']:.3f} |
| Recall target | {m['target_recall']:.0%} |
| Achieved recall | {m['achieved_recall']:.1%} |
| Alerts that can go to the low-priority queue | **{m['alerts_deprioritised_share']:.1%}** |
| Escalations that would land in the low queue | {m['escalations_missed']} |

## Top drivers (permutation importance, PR-AUC drop)

{res.importance.head(8).to_markdown(index=False, floatfmt='.4f')}

## Top 5 alerts with reason codes

{top[['priority', 'score', 'rule_id', 'reasons']].head(5).to_markdown(index=False, floatfmt='.3f')}

![trade-off](tradeoff.png)
"""
    (out / "report.md").write_text(report)
    print(report)


def cmd_score(args) -> None:
    bundle = joblib.load(args.model)
    df = pd.read_csv(args.input)
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise SystemExit(f"Input is missing columns: {sorted(missing)}")
    s = bundle["model"].predict_proba(df[FEATURES])[:, 1]
    df["score"] = s.round(5)
    df["priority"] = priority_bucket(s, bundle["threshold"])
    df["reasons"] = reason_codes(bundle["model"], df, bundle["reference"])
    df.sort_values("score", ascending=False).to_csv(args.out, index=False)
    print(df["priority"].value_counts().to_string())


def main() -> None:
    p = argparse.ArgumentParser(prog="alert_triage", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="generate data, train, write reports")
    d.add_argument("--n", type=int, default=20_000)
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--recall", type=float, default=0.95)
    d.add_argument("--out", default="reports")
    d.set_defaults(func=cmd_demo)
    s = sub.add_parser("score", help="score a CSV of new alerts")
    s.add_argument("--model", required=True)
    s.add_argument("--input", required=True)
    s.add_argument("--out", default="scored_alerts.csv")
    s.set_defaults(func=cmd_score)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
