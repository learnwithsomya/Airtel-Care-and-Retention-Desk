"""Validated ticket extraction with retry feedback and trade-off measurements."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    feedback = ""
    total_chars = 0
    last_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if problems:
            last_reason = "validation"
            feedback = f"Your previous response was invalid: {', '.join(problems)}"
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": obj["issue_type"],
            "urgency": obj["urgency"],
            "prompt_chars": total_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_chars,
    }


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    sample = tickets.sort_values("ticket_id").iloc[:300].reset_index(drop=True)

    # Prompt cleaning stats over the 300 tickets
    chars_before = int(sample["text"].map(len).sum())
    cleaned_texts = sample["text"].map(clean_for_prompt)
    chars_after = int(cleaned_texts.map(len).sum())
    reduction_pct = round(100.0 * (chars_before - chars_after) / chars_before, 2) if chars_before else 0.0
    Path("outputs/prompt_cleaning.json").write_text(
        json.dumps(
            {
                "chars_before": chars_before,
                "chars_after": chars_after,
                "reduction_pct": reduction_pct,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tradeoff_rows = []
    results_at_2: list[dict] = []

    for max_attempts in (1, 2, 3):
        accepted = 0
        rejected = 0
        total_calls = 0
        total_prompt_chars = 0
        run_results = []

        for _, row in sample.iterrows():
            res = extract(row["ticket_id"], row["text"], max_attempts=max_attempts)
            run_results.append(res)
            total_calls += res["attempts"]
            total_prompt_chars += res["prompt_chars"]
            if res["status"] == "accepted":
                accepted += 1
            else:
                rejected += 1

        tradeoff_rows.append(
            {
                "max_attempts": max_attempts,
                "accepted": accepted,
                "rejected": rejected,
                "mean_attempts": f"{total_calls / len(sample):.4f}",
                "prompt_chars": total_prompt_chars,
            }
        )
        if max_attempts == 2:
            results_at_2 = run_results

    with open("outputs/extraction_tradeoff.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        )
        writer.writeheader()
        writer.writerows(tradeoff_rows)

    result_cols = ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    with open("outputs/extraction_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=result_cols)
        writer.writeheader()
        for r in results_at_2:
            writer.writerow({k: r[k] for k in result_cols})

    cat_map = dict(zip(sample["ticket_id"], sample["category"]))
    accepted_rows = [r for r in results_at_2 if r["status"] == "accepted"]
    agreements = sum(
        1
        for r in accepted_rows
        if r["issue_type"] == CATEGORY_TO_ISSUE.get(cat_map[r["ticket_id"]], "other")
    )
    agreement_rate = round(agreements / len(accepted_rows), 4) if accepted_rows else 0.0
    Path("outputs/extraction_quality.json").write_text(
        json.dumps(
            {
                "accepted": len(accepted_rows),
                "issue_type_agreement": agreement_rate,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Part E1 complete. Accepted at max_attempts=2:", len(accepted_rows))


if __name__ == "__main__":
    main()
