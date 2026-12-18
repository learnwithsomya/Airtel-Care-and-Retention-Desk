"""Single-source extraction contract, prompt builder, strict parser, and checker."""

from __future__ import annotations

import json
from typing import Any

CONTRACT: dict[str, dict[str, Any]] = {
    "reasoning": {"type": "string", "required": True, "rule": "one sentence"},
    "customer_name": {"type": "string_or_null", "required": True, "rule": "string or null"},
    "product": {"type": "string_or_null", "required": True, "rule": "string or null"},
    "issue_type": {
        "type": "enum",
        "required": True,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "enum",
        "required": True,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {"type": "boolean", "required": True},
    "amount_inr": {"type": "number_or_null", "required": True, "rule": "number or null (not bool)"},
}


def clean_for_prompt(text: str) -> str:
    return " ".join((text or "").replace("!", "").split())


def build_prompt(text: str, feedback: str = "") -> str:
    cleaned = clean_for_prompt(text)
    schema_text = json.dumps(CONTRACT, indent=2)
    parts = [
        "Write only valid JSON following this contract",
        schema_text,
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {cleaned}")
    return "\n".join(parts)


def parse(raw: str) -> dict[str, Any]:
    """Strict JSON object parser; no code-fence stripping or repair."""
    if not isinstance(raw, str):
        raise ValueError("Response is not a string")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON value must be an object")
    return obj


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def check(result: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for field, spec in CONTRACT.items():
        if field not in result:
            problems.append(f"missing_key:{field}")
            continue
        val = result[field]
        ftype = spec["type"]
        if ftype == "string":
            if not isinstance(val, str):
                problems.append(f"type:{field}")
        elif ftype == "string_or_null":
            if val is not None and not isinstance(val, str):
                problems.append(f"type:{field}")
        elif ftype == "boolean":
            if not isinstance(val, bool):
                problems.append(f"type:{field}")
        elif ftype == "number_or_null":
            if val is not None and not _is_number(val):
                problems.append(f"type:{field}")
        elif ftype == "enum":
            allowed = spec["allowed"]
            if not isinstance(val, str) or val not in allowed:
                problems.append(f"allowed:{field}")
    return problems
