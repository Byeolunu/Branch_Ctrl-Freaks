"""Explainable, deterministic claim integrity signals.

The score is a review-priority heuristic, not a probability or fraud finding.
"""
from __future__ import annotations

from datetime import date
from typing import Any


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number >= 0 else None
    except (TypeError, ValueError):
        return None


def aggregate_fraud(evidences: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate only explicit cross-source discrepancies; never infer intent."""
    by_attr: dict[str, list[tuple[dict, Any]]] = {}
    for item in evidences:
        for key, value in (item.get("attributes") or {}).items():
            by_attr.setdefault(key, []).append((item, value))

    signals: list[tuple[float, str]] = []
    declared = [_number(v) for _, v in by_attr.get("declared-amount", [])]
    estimates = [_number(v) for _, v in by_attr.get("total_amount_eur", [])]
    declared = [v for v in declared if v is not None]
    estimates = [v for v in estimates if v is not None]
    if declared and estimates:
        a, b = declared[0], estimates[0]
        relative_gap = abs(a - b) / max(a, b, 1.0)
        if relative_gap >= 0.5:
            signals.append((0.25, f"AMOUNT_REVIEW: declared amount ({a:g} EUR) and repair estimate ({b:g} EUR) differ by {relative_gap:.0%}; verify source documents."))

    incident_dates = [str(v) for _, v in by_attr.get("incident-date", []) if v]
    starts = [str(v) for _, v in by_attr.get("effective_from", []) if v]
    ends = [str(v) for _, v in by_attr.get("effective_to", []) if v]
    if incident_dates and starts and ends:
        try:
            incident, start, end = map(date.fromisoformat, (incident_dates[0], starts[0], ends[0]))
            if incident < start or incident > end:
                signals.append((0.3, f"POLICY_PERIOD_REVIEW: incident date {incident} is outside the recorded policy period {start} to {end}; verify dates and policy record."))
        except ValueError:
            pass

    # Max rule weight avoids stacking correlated evidence into an inflated score.
    score = max((weight for weight, _ in signals), default=0.0)
    return {
        "score": round(score, 3),
        "signals": [message for _, message in signals] or [
            "NO_RULE_TRIGGERED: no configured discrepancy rule fired; this does not establish that a claim is fraud-free."
        ],
        "score_type": "deterministic_review_priority_heuristic",
        "is_probability": False,
    }
