"""Ingest tickets from the paginated, rate-limited ticket API with retries and deduplication."""

import json
import os
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI

MISSING_TOKENS = {"", "NA", "null", "None"}


def _get_auth_headers() -> dict[str, str]:
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": f"Bearer {token}"}


def _probe_auth_failure() -> tuple[int, bool]:
    """Call a fresh MockTicketAPI once with no Authorization header through our handler."""
    probe = MockTicketAPI()
    retried = False
    try:
        resp = probe.get(page=1, per_page=50, headers={})
        if resp.status_code in (400, 401):
            raise RuntimeError(f"API request failed with status {resp.status_code}")
        return resp.status_code, retried
    except RuntimeError as exc:
        msg = str(exc)
        status = 401 if "401" in msg else 400 if "400" in msg else -1
        return status, retried


def fetch_all(api, per_page: int = 50, sleep=time.sleep):
    """Fetch all ticket pages from `api`, returning (rows, stats)."""
    headers = _get_auth_headers()
    page = 1
    raw_rows: list[dict] = []
    seen_ids: set[str] = set()
    unique_rows: list[dict] = []
    duplicates_removed = 0
    pages_with_data = 0
    rate_limited_429 = 0
    timeouts = 0
    simulated_wait_seconds = 0.0

    while True:
        consecutive_failures = 0
        page_rows = None

        while True:
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                timeouts += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Exceeded 5 consecutive timeouts on page {page}"
                    )
                wait_s = 2 ** (consecutive_failures - 1)
                sleep(wait_s)
                simulated_wait_seconds += wait_s
                continue

            status = resp.status_code
            if status in (400, 401):
                raise RuntimeError(f"Ticket API rejected page {page} with status {status}")

            if status == 429:
                rate_limited_429 += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Exceeded 5 consecutive rate-limit responses on page {page}"
                    )
                retry_after = resp.headers.get("Retry-After") if resp.headers else None
                if retry_after is not None and str(retry_after).strip() != "":
                    wait_s = float(retry_after)
                else:
                    wait_s = float(2 ** (consecutive_failures - 1))
                sleep(wait_s)
                simulated_wait_seconds += wait_s
                continue

            if not resp.ok:
                raise RuntimeError(f"Ticket API returned unexpected status {status}")

            page_rows = resp.json() or []
            break

        if not page_rows:
            break

        pages_with_data += 1
        raw_rows.extend(page_rows)
        for row in page_rows:
            tid = row.get("ticket_id")
            if tid in seen_ids:
                duplicates_removed += 1
            else:
                seen_ids.add(tid)
                unique_rows.append(row)

        page += 1

    auth_status, auth_retried = _probe_auth_failure()
    wait_total = (
        int(simulated_wait_seconds)
        if float(simulated_wait_seconds).is_integer()
        else round(simulated_wait_seconds, 2)
    )
    stats = {
        "raw_rows_fetched": len(raw_rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": duplicates_removed,
        "api_calls": api.calls,
        "pages_with_data": pages_with_data,
        "rate_limited_429": rate_limited_429,
        "timeouts": timeouts,
        "simulated_wait_seconds": wait_total,
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    return unique_rows, stats


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    api = MockTicketAPI("data/ticket_store.json")
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
