"""Build urgency-only and risk-aware retention queues and evaluate lift."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)

    ext = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    accepted = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)[
        ["ticket_id", "subscriber_id", "created_at"]
    ]
    scores = pd.read_csv("outputs/churn_scores.csv", dtype=str, keep_default_na=False)
    features = pd.read_csv("outputs/subscriber_features.csv", dtype=str, keep_default_na=False)[
        ["subscriber_id", "churned"]
    ]

    churn_map = dict(
        zip(
            features["subscriber_id"],
            pd.to_numeric(features["churned"], errors="coerce").fillna(0).astype(int),
        )
    )
    base_churn_rate = float(
        pd.to_numeric(features["churned"], errors="coerce").fillna(0).astype(int).mean()
    )

    scores["churn_probability_num"] = pd.to_numeric(scores["churn_probability"], errors="coerce")
    score_map = {
        r["subscriber_id"]: (r["risk_band"], float(r["churn_probability_num"]))
        for _, r in scores.iterrows()
    }
    created_map = dict(zip(tickets["ticket_id"], tickets["created_at"]))

    merged_rows = []
    for _, r in accepted.iterrows():
        tid = r["ticket_id"]
        sid = tickets.loc[tickets["ticket_id"] == tid, "subscriber_id"].iloc[0]
        band, prob = score_map[sid]
        merged_rows.append(
            {
                "ticket_id": tid,
                "subscriber_id": sid,
                "urgency": r["urgency"],
                "issue_type": r["issue_type"],
                "created_at": created_map[tid],
                "risk_band": band,
                "churn_probability": prob,
            }
        )

    queue_df = pd.DataFrame(merged_rows)

    urgency_only = queue_df.sort_values(
        by=["urgency", "created_at", "ticket_id"],
        key=lambda s: s.map(URGENCY_RANK) if s.name == "urgency" else s,
    ).head(25)

    risk_aware = queue_df.sort_values(
        by=["urgency", "risk_band", "created_at", "ticket_id"],
        key=lambda s: (
            s.map(URGENCY_RANK)
            if s.name == "urgency"
            else s.map(BAND_RANK)
            if s.name == "risk_band"
            else s
        ),
    ).head(25)

    out_cols = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    risk_aware[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    def _queue_metrics(df_q: pd.DataFrame) -> tuple[int, float]:
        distinct_subs = sorted(df_q["subscriber_id"].unique())
        rate = (
            sum(churn_map.get(s, 0) for s in distinct_subs) / len(distinct_subs)
            if distinct_subs
            else 0.0
        )
        return len(distinct_subs), rate

    u_dist, u_rate = _queue_metrics(urgency_only)
    r_dist, r_rate = _queue_metrics(risk_aware)
    lift = (r_rate / base_churn_rate) if base_churn_rate > 0 else 0.0
    u_low_tickets = int((urgency_only["risk_band"] == "Low").sum())

    eval_payload = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(u_dist),
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": int(r_dist),
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(lift, 2),
        "urgency_only_low_band_tickets": u_low_tickets,
    }
    Path("outputs/queue_evaluation.json").write_text(
        json.dumps(eval_payload, indent=2), encoding="utf-8"
    )
    print("Part E5 complete:", eval_payload)


if __name__ == "__main__":
    main()
