"""Reconcile SQLite queries against pandas and DuckDB, and benchmark q07/q08.

Note on rounding differences: SQLite's ROUND() rounds half away from zero while
pandas/Python rounding uses round-half-to-even (banker's rounding), so exact
halfway values can differ by 0.01 (for example, S1861 in q08).
"""

from __future__ import annotations

import csv
import shutil
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def _frames_match(sql_df: pd.DataFrame, other_df: pd.DataFrame) -> bool:
    if list(sql_df.columns) != list(other_df.columns):
        return False
    if len(sql_df) != len(other_df):
        return False

    for col in sql_df.columns:
        s_col = sql_df[col]
        o_col = other_df[col]
        if pd.api.types.is_numeric_dtype(s_col) or pd.api.types.is_numeric_dtype(o_col):
            s_num = pd.to_numeric(s_col, errors="coerce").to_numpy(dtype=float)
            o_num = pd.to_numeric(o_col, errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(s_num) & np.isnan(o_num)
            close = np.isclose(s_num, o_num, atol=TOL, rtol=0.0)
            if not np.all(both_nan | close):
                return False
        else:
            s_str = s_col.fillna("").astype(str).tolist()
            o_str = o_col.fillna("").astype(str).tolist()
            if s_str != o_str:
                return False
    return True


def _pandas_q02(plans: pd.DataFrame, subs: pd.DataFrame) -> pd.DataFrame:
    merged = subs.merge(plans, on="plan_id", how="inner")
    grp = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churned_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
    )
    grp["churn_rate_pct"] = 100.0 * grp["churned_sum"] / grp["subscribers"]
    return grp[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].reset_index(drop=True)


def _pandas_q03(plans: pd.DataFrame, subs: pd.DataFrame) -> pd.DataFrame:
    merged = plans.merge(subs, on="plan_id", how="left")
    grp = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
    )
    return grp[["plan_id", "plan_name", "subscribers"]].reset_index(drop=True)


def _pandas_q05(tickets: pd.DataFrame) -> pd.DataFrame:
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna().unique())
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna().unique())
    billing_rows = list(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna().unique())
    router_rows = list(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna().unique())
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing_rows) + len(router_rows),
                "n_union": len(billing | router),
                "n_intersect": len(billing & router),
                "n_billing_only": len(billing - router),
            }
        ]
    )


def _pandas_q07(subs: pd.DataFrame) -> pd.DataFrame:
    df = subs.copy()
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean")
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    out = df[df["row_num"] <= 3][
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ].sort_values(["city", "row_num"])
    return out.reset_index(drop=True)


def _pandas_q08(usage: pd.DataFrame) -> pd.DataFrame:
    df = usage.sort_values(["subscriber_id", "month"]).copy()
    df["prev_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["avg_3m"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    oct_df = df[df["month"] == "2026-10"].set_index("subscriber_id")["data_gb"]
    sep_df = df[df["month"] == "2026-09"].set_index("subscriber_id")["data_gb"]
    avg3_df = df[df["month"] == "2026-10"].set_index("subscriber_id")["avg_3m"]

    out = pd.DataFrame({"subscriber_id": sorted(df["subscriber_id"].unique())})
    out["usage_oct_gb"] = out["subscriber_id"].map(oct_df)
    out["usage_sep_gb"] = out["subscriber_id"].map(sep_df)
    pct = 100.0 * (out["usage_oct_gb"] - out["usage_sep_gb"]) / out["usage_sep_gb"]
    out["usage_change_pct"] = pct.round(2)
    out["usage_3m_avg_gb"] = out["subscriber_id"].map(avg3_df).round(2)
    return out.reset_index(drop=True)


def _duckdb_q07(subs_df: pd.DataFrame) -> pd.DataFrame:
    sql = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
        FROM subs_df
    )
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        row_num,
        rnk,
        dense_rnk,
        city_avg_charges_inr
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city ASC, row_num ASC
    """
    return duckdb.sql(sql).df()


def _duckdb_q08(usage_df: pd.DataFrame) -> pd.DataFrame:
    sql = """
    WITH calc AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS avg_3m
        FROM usage_df
    )
    SELECT
        subscriber_id,
        MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
        MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
        ROUND(
            100.0 * (
                MAX(CASE WHEN month = '2026-10' THEN data_gb END)
                - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
            ) / MAX(CASE WHEN month = '2026-09' THEN data_gb END),
            2
        ) AS usage_change_pct,
        ROUND(MAX(CASE WHEN month = '2026-10' THEN avg_3m END), 2) AS usage_3m_avg_gb
    FROM calc
    GROUP BY subscriber_id
    ORDER BY subscriber_id ASC
    """
    return duckdb.sql(sql).df()


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)

    # Copy q09 feature table to required output path
    q09_src = Path("outputs/sql_q09_features.csv")
    if q09_src.exists():
        shutil.copyfile(q09_src, "outputs/subscriber_features.csv")

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    plans_db = pd.read_sql_query("SELECT * FROM plans", con)
    subs_db = pd.read_sql_query("SELECT * FROM subscribers", con)
    tickets_db = pd.read_sql_query("SELECT * FROM tickets", con)
    usage_db = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    # Unpaged q01 count
    unpaged_q01 = pd.read_sql_query(
        """
        SELECT subscriber_id, name, city, monthly_charges_inr
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
        """,
        con,
    )
    Path("outputs/q01_unpaged_rows.txt").write_text(f"{len(unpaged_q01)}\n", encoding="utf-8")

    # SQL outputs
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    pd_q02 = _pandas_q02(plans_db, subs_db)
    pd_q03 = _pandas_q03(plans_db, subs_db)
    pd_q05 = _pandas_q05(tickets_db)
    pd_q07 = _pandas_q07(subs_db)
    pd_q08 = _pandas_q08(usage_db)
    ddb_q07 = _duckdb_q07(subs_db)

    reconciliation_rows = [
        {
            "query": "q02",
            "engine": "pandas",
            "rows_sql": len(sql_q02),
            "rows_other": len(pd_q02),
            "match": _frames_match(sql_q02, pd_q02),
        },
        {
            "query": "q03",
            "engine": "pandas",
            "rows_sql": len(sql_q03),
            "rows_other": len(pd_q03),
            "match": _frames_match(sql_q03, pd_q03),
        },
        {
            "query": "q05",
            "engine": "pandas",
            "rows_sql": len(sql_q05),
            "rows_other": len(pd_q05),
            "match": _frames_match(sql_q05, pd_q05),
        },
        {
            "query": "q07",
            "engine": "pandas",
            "rows_sql": len(sql_q07),
            "rows_other": len(pd_q07),
            "match": _frames_match(sql_q07, pd_q07),
        },
        {
            "query": "q08",
            "engine": "pandas",
            "rows_sql": len(sql_q08),
            "rows_other": len(pd_q08),
            "match": _frames_match(sql_q08, pd_q08),
        },
        {
            "query": "q07",
            "engine": "duckdb",
            "rows_sql": len(sql_q07),
            "rows_other": len(ddb_q07),
            "match": _frames_match(sql_q07, ddb_q07),
        },
    ]

    with open("outputs/sql_pandas_reconciliation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["query", "engine", "rows_sql", "rows_other", "match"]
        )
        writer.writeheader()
        writer.writerows(reconciliation_rows)

    # Engine timings for q07 and q08
    q07_sql = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
            RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
            DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
            AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
    FROM ranked WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
    """
    q08_sql = """
    WITH monthly_calc AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id ORDER BY month ASC
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS avg_3m
        FROM monthly_usage
    )
    SELECT
        subscriber_id,
        MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
        MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
        ROUND(
            100.0 * (
                MAX(CASE WHEN month = '2026-10' THEN data_gb END)
                - MAX(CASE WHEN month = '2026-09' THEN data_gb END)
            ) / MAX(CASE WHEN month = '2026-09' THEN data_gb END),
            2
        ) AS usage_change_pct,
        ROUND(MAX(CASE WHEN month = '2026-10' THEN avg_3m END), 2) AS usage_3m_avg_gb
    FROM monthly_calc
    GROUP BY subscriber_id
    ORDER BY subscriber_id ASC
    """

    timings = []
    for query_name, sql_stmt, pd_fn, ddb_fn in [
        ("q07", q07_sql, lambda: _pandas_q07(subs_db), lambda: _duckdb_q07(subs_db)),
        ("q08", q08_sql, lambda: _pandas_q08(usage_db), lambda: _duckdb_q08(usage_db)),
    ]:
        t0 = time.perf_counter()
        con.execute(sql_stmt).fetchall()
        timings.append({"engine": "sqlite", "query": query_name, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        pd_fn()
        timings.append({"engine": "pandas", "query": query_name, "seconds": round(time.perf_counter() - t0, 6)})

        t0 = time.perf_counter()
        ddb_fn()
        timings.append({"engine": "duckdb", "query": query_name, "seconds": round(time.perf_counter() - t0, 6)})

    with open("outputs/engine_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["engine", "query", "seconds"])
        writer.writeheader()
        writer.writerows(timings)

    con.close()
    print("Reconciliation matches:", [r["match"] for r in reconciliation_rows])


if __name__ == "__main__":
    main()
