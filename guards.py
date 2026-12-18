"""Input guard rails and sliding-window rate limiter for the care assistant."""

from __future__ import annotations

import csv
import re
from collections import deque
from pathlib import Path

import pandas as pd

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
_REPEATED_RE = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    raw = "" if text is None else str(text)
    if raw.strip() == "":
        return "empty"
    if len(raw) > 300:
        return "too_long"
    low = raw.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if _REPEATED_RE.search(raw):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps: deque[float] = deque()

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        while self._allowed_timestamps and self._allowed_timestamps[0] <= cutoff:
            self._allowed_timestamps.popleft()
        if len(self._allowed_timestamps) < self.max_calls:
            self._allowed_timestamps.append(timestamp)
            return True
        return False


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    guard_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for _, row in guard_df.iterrows():
        got = guard(row["text"])
        expected = row["expected"]
        guard_rows.append(
            {
                "test_id": row["test_id"],
                "expected": expected,
                "got": got,
                "pass": got == expected,
            }
        )
    with open("outputs/guard_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["test_id", "expected", "got", "pass"])
        writer.writeheader()
        writer.writerows(guard_rows)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate_rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    with open("outputs/rate_limit_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "timestamp", "allowed"])
        writer.writeheader()
        writer.writerows(rate_rows)

    print("Part E3 complete. Guard passes:", sum(1 for r in guard_rows if r["pass"]), "/", len(guard_rows))


if __name__ == "__main__":
    main()
