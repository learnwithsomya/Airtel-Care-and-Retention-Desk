"""Schema validation helpers for subscriber records (no normalization)."""

from __future__ import annotations

import math
from typing import Any

MISSING_VALUES = {"", "NA", "null", "None"}

SCHEMA: dict[str, dict[str, Any]] = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"],
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"],
    },
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() in MISSING_VALUES:
        return True
    return False


def safe_int(value: Any) -> int | None:
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    try:
        return int(s)
    except ValueError:
        try:
            f = float(s)
            if math.isfinite(f) and f.is_integer():
                return int(f)
            return None
        except ValueError:
            return None


def safe_float(value: Any) -> float | None:
    if is_missing(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    try:
        f = float(str(value).strip())
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def validate_record(record: dict[str, Any], schema: dict[str, dict[str, Any]] = SCHEMA) -> list[tuple[str, str]]:
    """Return a list of (field, rule) violations for `record` without normalizing values."""
    violations: list[tuple[str, str]] = []

    for field, rules in schema.items():
        raw_val = record.get(field)

        if rules.get("required") and is_missing(raw_val):
            violations.append((field, "required"))
            continue

        if is_missing(raw_val):
            continue

        expected_type = rules.get("type")
        numeric_val: float | None = None

        if expected_type == "int":
            parsed_int = safe_int(raw_val)
            if parsed_int is None:
                violations.append((field, "type"))
                continue
            numeric_val = float(parsed_int)
        elif expected_type == "float":
            parsed_float = safe_float(raw_val)
            if parsed_float is None:
                violations.append((field, "type"))
                continue
            numeric_val = parsed_float
        elif expected_type == "str":
            if not isinstance(raw_val, str):
                violations.append((field, "type"))
                continue

        if "min" in rules and numeric_val is not None and numeric_val < rules["min"]:
            violations.append((field, "min"))

        if "max" in rules and numeric_val is not None and numeric_val > rules["max"]:
            violations.append((field, "max"))

        if "allowed" in rules:
            check_val = numeric_val if expected_type in ("int", "float") else raw_val
            if check_val not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations
