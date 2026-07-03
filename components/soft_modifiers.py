"""
Soft Modifiers Component (HERALD).
Order: location boost -> notice penalty -> willing-to-relocate -> temporal decay.
"""

import math
from datetime import date
from typing import Dict, Any

TODAY = date(2026, 6, 16)

PREFERRED_CITIES = [
    "noida", "pune", "delhi", "gurgaon", "hyderabad", "mumbai",
    "bangalore", "bengaluru",
]


def _days_since_active(signals: Dict[str, Any]) -> int:
    last = signals.get("last_active_date")
    if not last:
        return 999
    try:
        return (TODAY - date.fromisoformat(last)).days
    except (TypeError, ValueError):
        return 999


def apply_soft_modifiers(raw_score: float, candidate: Dict[str, Any]) -> float:
    if not candidate:
        return raw_score

    score = float(raw_score)
    profile = candidate.get("profile", {}) or {}
    signals = candidate.get("redrob_signals", {}) or {}

    # Location boost.
    country = (profile.get("country", "") or "").lower()
    location = (profile.get("location", "") or "").lower()
    if "india" in country or country == "in":
        score += 0.015
        if any(city in location for city in PREFERRED_CITIES):
            score += 0.020

    # Notice period penalty.
    notice = signals.get("notice_period_days", 0) or 0
    if notice > 60:
        score *= 0.87
    elif notice > 30:
        score *= 0.93

    # Willing to relocate.
    if signals.get("willing_to_relocate", False):
        score += 0.010

    # Temporal decay (last, multiplicative).
    days = _days_since_active(signals)
    decay = 0.70 + 0.30 * math.exp(-days / 60.0)
    score *= decay

    # Do NOT clip to 1.0 — we need full float precision for tie-breaking
    # (spec defect #8). Rounding to 4dp happens only in CSV output.
    return max(0.0, score)
