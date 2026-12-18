"""Build data/care.db from Part A's clean CSVs, verify constraints, and write counts."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/care.db")
SCHEMA_PATH = Path("schema.sql")


def connect_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _clean_nullable_str(val) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    return None if s == "" else s


def _clean_nullable_float(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if s == "":
        return None
    return float(s)


def load_tables(con: sqlite3.Connection) -> None:
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    subs_df = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    agents_df = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
    tickets_df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    usage_df = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)

    with con:
        con.executemany(
            "INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    r["plan_id"].strip(),
                    r["plan_name"].strip(),
                    r["line"].strip(),
                    float(r["monthly_price_inr"]),
                    int(r["data_cap_gb"]),
                )
                for _, r in plans_df.iterrows()
            ],
        )

        con.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["subscriber_id"].strip(),
                    r["name"].strip(),
                    r["phone"].strip(),
                    r["city"].strip(),
                    r["plan_id"].strip(),
                    r["contract"].strip(),
                    int(r["tenure_months"]),
                    float(r["monthly_charges_inr"]),
                    int(r["support_calls_30d"]),
                    1 if r["autopay"].strip() == "Yes" else 0,
                    _clean_nullable_str(r["signup_date"]),
                    _clean_nullable_str(r["cancellation_reason"]),
                    int(r["retention_offer_declined"]),
                    int(r["churned"]),
                )
                for _, r in subs_df.iterrows()
            ],
        )

        con.executemany(
            "INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    r["agent_id"].strip(),
                    r["agent_name"].strip(),
                    r["city"].strip(),
                    float(r["hours_before"]),
                    float(r["hours_after"]),
                )
                for _, r in agents_df.iterrows()
            ],
        )

        con.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["ticket_id"].strip(),
                    r["subscriber_id"].strip(),
                    r["created_at"].strip(),
                    r["category"].strip(),
                    r["channel"].strip(),
                    r["priority"].strip(),
                    r["city"].strip(),
                    r["agent_id"].strip(),
                    _clean_nullable_float(r["resolution_hours"]),
                    r["text"],
                )
                for _, r in tickets_df.iterrows()
            ],
        )

        con.executemany(
            "INSERT INTO monthly_usage (subscriber_id, month, data_gb) VALUES (?, ?, ?)",
            [
                (
                    r["subscriber_id"].strip(),
                    r["month"].strip(),
                    float(r["data_gb"]),
                )
                for _, r in usage_df.iterrows()
            ],
        )


def run_constraint_tests(con: sqlite3.Connection) -> list[dict]:
    existing_phone = con.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
    ).fetchone()[0]
    existing_agent = con.execute(
        "SELECT agent_id FROM agents ORDER BY agent_id LIMIT 1"
    ).fetchone()[0]

    failing_cases = [
        (
            "fk_unknown_plan",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES ('S9990', 'Test User', '9000000001', 'Delhi', 'P99', 'month-to-month',
                      12, 500.0, 0, 0, '2026-01-01', NULL, 0, 0)
            """,
            (),
        ),
        (
            "pk_duplicate",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES ('S0001', 'Dup User', '9000000002', 'Delhi', 'P01', 'month-to-month',
                      12, 500.0, 0, 0, '2026-01-01', NULL, 0, 0)
            """,
            (),
        ),
        (
            "unique_phone",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES ('S9991', 'Phone Dup', ?, 'Delhi', 'P01', 'month-to-month',
                      12, 500.0, 0, 0, '2026-01-01', NULL, 0, 0)
            """,
            (existing_phone,),
        ),
        (
            "not_null_name",
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d,
                autopay, signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES ('S9992', NULL, '9000000003', 'Delhi', 'P01', 'month-to-month',
                      12, 500.0, 0, 0, '2026-01-01', NULL, 0, 0)
            """,
            (),
        ),
        (
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES ('T9999', 'S9999', '2026-09-01T10:00:00', 'billing', 'app',
                      'Low', 'Delhi', ?, 5.0, 'Test ticket')
            """,
            (existing_agent,),
        ),
    ]

    results: list[dict] = []
    for name, sql, params in failing_cases:
        con.execute("SAVEPOINT sp_test")
        raised = False
        message = ""
        try:
            con.execute(sql, params)
        except sqlite3.IntegrityError as exc:
            raised = True
            message = str(exc)
        finally:
            con.execute("ROLLBACK TO sp_test")
            con.execute("RELEASE sp_test")
        results.append({"test": name, "raised": raised, "message": message})

    con.execute("SAVEPOINT sp_defaults")
    try:
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES ('S9993', 'Default User', '9000000009', 'Delhi', 'P01', 'month-to-month',
                      12, 500.0, 0, '2026-01-01', NULL, 0, 0)
            """
        )
        row = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9993'"
        ).fetchone()
        msg = f"country={row[0]};support_calls_30d={row[1]}"
        results.append({"test": "defaults", "raised": False, "message": msg})
    finally:
        con.execute("ROLLBACK TO sp_defaults")
        con.execute("RELEASE sp_defaults")

    return results


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    con = connect_db(DB_PATH)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    con.executescript(schema_sql)
    con.execute("PRAGMA foreign_keys = ON")

    load_tables(con)

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for tbl in tables:
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": int(cnt)})

    with open("outputs/db_counts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["table", "rows"])
        writer.writeheader()
        writer.writerows(counts)

    constraint_results = run_constraint_tests(con)
    with open("outputs/constraint_tests.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test", "raised", "message"])
        writer.writeheader()
        writer.writerows(constraint_results)

    con.commit()
    con.close()
    print(json.dumps({"counts": counts, "constraint_tests": constraint_results}, indent=2))


if __name__ == "__main__":
    main()
