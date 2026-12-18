"""Audit, validate, clean, and run the imputation experiment for Part A."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, is_missing, safe_float, safe_int, validate_record

SUBSCRIBER_OUT_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_OUT_COLS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]


def _collapse_spaces(val: str) -> str:
    return re.sub(r"\s+", " ", val.strip())


def _normalize_contract(val: str) -> str:
    s = _collapse_spaces(val).lower().replace(" ", "-")
    s = re.sub(r"-+", "-", s)
    if s == "mnth-to-month":
        s = "month-to-month"
    return s


def _normalize_phone(val: str) -> str:
    digits = re.sub(r"\D+", "", val or "")
    return digits[-10:] if len(digits) >= 10 else digits


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_subscribers(raw_df: pd.DataFrame, plans_df: pd.DataFrame) -> list[tuple[str, int]]:
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())
    n_rows = len(raw_df)

    exact_dup_mask = raw_df.duplicated(keep="first")
    exact_dups = int(exact_dup_mask.sum())

    after_exact = raw_df[~exact_dup_mask]
    key_dups_after_exact = int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())

    missing_tenure = int(raw_df["tenure_months"].map(is_missing).sum())
    missing_charges = int(raw_df["monthly_charges_inr"].map(is_missing).sum())
    missing_calls = int(raw_df["support_calls_30d"].map(is_missing).sum())
    missing_plan = int(raw_df["plan_id"].map(is_missing).sum())

    contract_distinct_raw = int(raw_df["contract"].nunique(dropna=False))
    city_distinct_raw = int(raw_df["city"].nunique(dropna=False))

    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_mismatch = 0
    unparseable_dates = 0
    unknown_plan = 0

    parsed_dates = pd.to_datetime(raw_df["signup_date"], errors="coerce")
    unparseable_dates = int(parsed_dates.isna().sum())

    for _, row in raw_df.iterrows():
        plan_val = str(row["plan_id"]).strip()
        if plan_val != "" and plan_val not in valid_plans:
            unknown_plan += 1

        t_val = safe_int(row["tenure_months"])
        c_val = safe_float(row["monthly_charges_inr"])
        b_val = safe_float(row["total_billed_inr"])

        t_in_range = t_val is not None and 1 <= t_val <= 72
        if t_val is not None and not t_in_range:
            tenure_out_of_range += 1

        c_positive = c_val is not None and c_val > 0
        if c_val is not None and not c_positive:
            charges_not_positive += 1

        if t_in_range and c_positive and b_val is not None:
            if abs(b_val - (t_val * c_val)) > 1e-6:
                billing_mismatch += 1

    return [
        ("rows", n_rows),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups_after_exact),
        ("missing_tenure_months", missing_tenure),
        ("missing_monthly_charges_inr", missing_charges),
        ("missing_support_calls_30d", missing_calls),
        ("missing_plan_id", missing_plan),
        ("contract_distinct_raw", contract_distinct_raw),
        ("city_distinct_raw", city_distinct_raw),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plan),
    ]


def _validation_summary_rows(stage: str, records: list[dict]) -> tuple[list[dict], int]:
    counts: Counter[tuple[str, str]] = Counter()
    rows_with_violation = 0
    for rec in records:
        v = validate_record(rec, SCHEMA)
        if v:
            rows_with_violation += 1
            for field, rule in v:
                counts[(field, rule)] += 1

    out = [
        {"stage": stage, "field": field, "rule": rule, "violations": cnt}
        for (field, rule), cnt in sorted(counts.items())
    ]
    out.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violation,
        }
    )
    return out, rows_with_violation


def run_clean_pipeline(
    raw_subs_df: pd.DataFrame,
    plans_df: pd.DataFrame,
    usage_df: pd.DataFrame,
    tickets_raw: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict], dict]:
    df = raw_subs_df.copy(deep=True)
    valid_plans = set(plans_df["plan_id"].astype(str).str.strip())

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].astype(str).map(_collapse_spaces)

    # 2. Turn missing tokens into None in every column except cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].map(lambda v: None if is_missing(v) else v)

    # 3. Formatting normalizations
    df["name"] = df["name"].map(lambda v: v.title() if v is not None else "")
    df["phone"] = df["phone"].map(lambda v: _normalize_phone(v) if v is not None else "")
    df["contract"] = df["contract"].map(lambda v: _normalize_contract(v) if v is not None else "")
    df["city"] = df["city"].map(lambda v: v.title() if v is not None else "")

    # 4. Drop exact duplicates (keep first), then stale duplicates by latest last_updated (tie -> later row)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_orig_idx"] = range(len(df))
    df["_last_updated_dt"] = pd.to_datetime(df["last_updated"], errors="coerce")
    df = df.sort_values(
        by=["subscriber_id", "_last_updated_dt", "_orig_idx"],
        ascending=[True, True, True],
        na_position="first",
    )
    before_stale = len(df)
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").copy()
    stale_key_duplicates_dropped = before_stale - len(df)
    df = df.drop(columns=["_orig_idx", "_last_updated_dt"])

    # 5. Reject rows with missing or unknown plan_id
    rejected_rows: list[dict] = []
    keep_mask = []
    rejected_subs = 0
    for _, row in df.iterrows():
        sid = row["subscriber_id"]
        pid = row["plan_id"]
        if pid is None or str(pid).strip() == "":
            rejected_subs += 1
            rejected_rows.append(
                {"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"}
            )
            keep_mask.append(False)
        elif str(pid).strip() not in valid_plans:
            rejected_subs += 1
            rejected_rows.append(
                {"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"}
            )
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    df = df[pd.Series(keep_mask, index=df.index)].copy()

    # 6. Numeric conversion & range invalidation
    raw_charges_num = df["monthly_charges_inr"].map(safe_float)
    raw_tenure_num = df["tenure_months"].map(safe_int)
    raw_calls_num = df["support_calls_30d"].map(safe_int)
    raw_billed_num = df["total_billed_inr"].map(safe_float)

    tenure_invalid_mask = raw_tenure_num.map(
        lambda v: False if v is None else not (1 <= v <= 72)
    )
    charges_invalid_mask = raw_charges_num.map(
        lambda v: False if v is None else not (v > 0)
    )

    tenure_clean = raw_tenure_num.where(~tenure_invalid_mask, other=None)
    charges_clean = raw_charges_num.where(~charges_invalid_mask, other=None)
    calls_clean = raw_calls_num

    tenure_imputed_flag = tenure_clean.isna()
    charges_imputed_flag = charges_clean.isna()
    calls_imputed_flag = calls_clean.isna()

    # 7. Impute medians (charges within plan_id, fallback global median)
    tenure_median = float(tenure_clean.dropna().median())
    calls_median = float(calls_clean.dropna().median())
    global_charge_median = float(charges_clean.dropna().median())
    plan_charge_medians = (
        charges_clean.groupby(df["plan_id"]).median().to_dict()
    )

    tenure_final = [
        int(round(tenure_median)) if v is None or pd.isna(v) else int(v)
        for v in tenure_clean
    ]
    calls_final = [
        int(round(calls_median)) if v is None or pd.isna(v) else int(v)
        for v in calls_clean
    ]

    charges_final: list[float] = []
    for pid, v in zip(df["plan_id"], charges_clean):
        if v is None or pd.isna(v):
            med = plan_charge_medians.get(pid, global_charge_median)
            if med is None or pd.isna(med):
                med = global_charge_median
            charges_final.append(round(float(med), 2))
        else:
            charges_final.append(round(float(v), 2))

    # 8. signup_date parsing
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    signup_invalid_flag = parsed_signup.isna()
    signup_formatted = [
        "" if pd.isna(dt) else dt.strftime("%Y-%m-%d") for dt in parsed_signup
    ]

    # 9. billing_mismatch (only where neither tenure nor charges were imputed)
    billing_mismatch_flags: list[bool] = []
    for t_imp, c_imp, t_val, c_val, b_val in zip(
        tenure_imputed_flag,
        charges_imputed_flag,
        tenure_final,
        charges_final,
        raw_billed_num,
    ):
        if t_imp or c_imp or b_val is None or pd.isna(b_val):
            billing_mismatch_flags.append(False)
        else:
            billing_mismatch_flags.append(abs(float(b_val) - (t_val * c_val)) > 1e-6)

    clean_subs = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"].astype(str).tolist(),
            "name": df["name"].astype(str).tolist(),
            "phone": df["phone"].astype(str).tolist(),
            "city": df["city"].astype(str).tolist(),
            "plan_id": df["plan_id"].astype(str).tolist(),
            "contract": df["contract"].astype(str).tolist(),
            "tenure_months": pd.Series(tenure_final, dtype="int64"),
            "monthly_charges_inr": pd.Series(charges_final, dtype="float64"),
            "support_calls_30d": pd.Series(calls_final, dtype="int64"),
            "autopay": df["autopay"].astype(str).tolist(),
            "signup_date": signup_formatted,
            "cancellation_reason": df["cancellation_reason"].fillna("").astype(str).tolist(),
            "retention_offer_declined": df["retention_offer_declined"].astype(int).tolist(),
            "churned": df["churned"].astype(int).tolist(),
            "tenure_months_imputed": tenure_imputed_flag.astype(bool).tolist(),
            "monthly_charges_inr_imputed": charges_imputed_flag.astype(bool).tolist(),
            "support_calls_30d_imputed": calls_imputed_flag.astype(bool).tolist(),
            "billing_mismatch": billing_mismatch_flags,
            "signup_date_invalid": signup_invalid_flag.astype(bool).tolist(),
        }
    )[SUBSCRIBER_OUT_COLS]

    # 10. Sort by subscriber_id and reset index
    clean_subs = clean_subs.sort_values("subscriber_id").reset_index(drop=True)
    valid_sids = set(clean_subs["subscriber_id"])

    # Clean tickets
    clean_tickets_rows: list[dict] = []
    rejected_tickets = 0
    for t in tickets_raw:
        sid = str(t.get("subscriber_id", "")).strip()
        if sid not in valid_sids:
            rejected_tickets += 1
            rejected_rows.append(
                {
                    "entity": "ticket",
                    "record_id": str(t.get("ticket_id", "")),
                    "reason": "orphan_subscriber",
                }
            )
            continue
        row_copy = {col: t.get(col) for col in TICKET_OUT_COLS}
        if row_copy["resolution_hours"] is None:
            row_copy["resolution_hours"] = ""
        clean_tickets_rows.append(row_copy)

    clean_tickets = pd.DataFrame(clean_tickets_rows, columns=TICKET_OUT_COLS)
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)

    # Clean monthly_usage
    usage_copy = usage_df.copy()
    usage_mask = usage_copy["subscriber_id"].astype(str).isin(valid_sids)
    rejected_usage = usage_copy[~usage_mask]
    rejected_usage_rows = int(len(rejected_usage))
    for _, urow in rejected_usage.iterrows():
        rejected_rows.append(
            {
                "entity": "monthly_usage",
                "record_id": f"{urow['subscriber_id']}|{urow['month']}",
                "reason": "orphan_subscriber",
            }
        )
    clean_usage = usage_copy[usage_mask].copy().reset_index(drop=True)

    metrics = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(rejected_subs),
        "imputed_tenure_months": int(tenure_imputed_flag.sum()),
        "imputed_monthly_charges_inr": int(charges_imputed_flag.sum()),
        "imputed_support_calls_30d": int(calls_imputed_flag.sum()),
        "billing_mismatch_flagged": int(sum(billing_mismatch_flags)),
        "signup_date_invalid_flagged": int(signup_invalid_flag.sum()),
        "subscribers_out": int(len(clean_subs)),
        "tickets_out": int(len(clean_tickets)),
        "usage_rows_out": int(len(clean_usage)),
        "rejected_tickets": int(rejected_tickets),
        "rejected_usage_rows": int(rejected_usage_rows),
    }
    return clean_subs, clean_tickets, clean_usage, rejected_rows, metrics


def run_imputation_experiment(clean_subs: pd.DataFrame) -> pd.DataFrame:
    eligible = clean_subs[~clean_subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id")
    eligible = eligible.reset_index(drop=True)
    n = len(eligible)
    rng = random.Random(7)
    sample_idx = rng.sample(range(n), 200)
    sample_set = set(sample_idx)

    truth = eligible.loc[sample_idx, "monthly_charges_inr"].to_numpy(dtype=float)
    remaining = eligible.drop(index=sample_idx)

    global_mean = float(remaining["monthly_charges_inr"].mean())
    global_median = float(remaining["monthly_charges_inr"].median())
    plan_medians = remaining.groupby("plan_id")["monthly_charges_inr"].median().to_dict()

    pred_global_mean = np.full(200, global_mean, dtype=float)
    pred_global_median = np.full(200, global_median, dtype=float)
    pred_plan_median = np.array(
        [float(plan_medians.get(pid, global_median)) for pid in eligible.loc[sample_idx, "plan_id"]],
        dtype=float,
    )

    return pd.DataFrame(
        [
            {"strategy": "global_mean", "mae_inr": round(float(np.mean(np.abs(truth - pred_global_mean))), 2)},
            {"strategy": "global_median", "mae_inr": round(float(np.mean(np.abs(truth - pred_global_median))), 2)},
            {"strategy": "plan_median", "mae_inr": round(float(np.mean(np.abs(truth - pred_plan_median))), 2)},
        ]
    )


def main() -> None:
    Path("data/clean").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)

    raw_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)

    api = MockTicketAPI("data/ticket_store.json")
    tickets_unique, _ = fetch_all(api, per_page=50, sleep=lambda s: None)

    # 1. Audit report
    audit_rows = audit_subscribers(raw_subs, plans)
    pd.DataFrame(audit_rows, columns=["check", "value"]).to_csv(
        "outputs/audit_report.csv", index=False
    )

    # 2. Validation report (raw)
    raw_records = raw_subs.to_dict(orient="records")
    val_rows, _ = _validation_summary_rows("raw", raw_records)

    # 3. Run 1
    subs_1, tickets_1, usage_1, rejected_1, metrics_1 = run_clean_pipeline(
        raw_subs, plans, usage, tickets_unique
    )
    subs_path = Path("data/clean/subscribers.csv")
    subs_1.to_csv(subs_path, index=False)
    sha256_run1 = _sha256_file(subs_path)

    # 4. Run 2 (determinism check)
    subs_2, tickets_2, usage_2, rejected_2, metrics_2 = run_clean_pipeline(
        raw_subs, plans, usage, tickets_unique
    )
    subs_2.to_csv(subs_path, index=False)
    sha256_run2 = _sha256_file(subs_path)

    tickets_1.to_csv("data/clean/tickets.csv", index=False)
    usage_1.to_csv("data/clean/monthly_usage.csv", index=False)

    # Validation report (clean, as strings)
    clean_records = subs_1.astype(str).to_dict(orient="records")
    clean_val_rows, _ = _validation_summary_rows("clean", clean_records)
    pd.DataFrame(val_rows + clean_val_rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False
    )

    # Rejected rows
    with open("outputs/rejected_rows.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["entity", "record_id", "reason"])
        writer.writeheader()
        writer.writerows(rejected_1)

    # Clean log
    clean_log = {
        **metrics_1,
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    # Imputation experiment
    imp_df = run_imputation_experiment(subs_1)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)

    print("Part A complete. SHA-256 match:", sha256_run1 == sha256_run2)


if __name__ == "__main__":
    main()
