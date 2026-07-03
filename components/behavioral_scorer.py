"""
Behavioral Intent Component (HERALD).
Weight: 0.15. All 23 Redrob signals grouped into 7 sub-components.
"""

import math
from datetime import date
from typing import Dict, Any

TODAY = date(2026, 6, 16)


def _days_since_active(signals: Dict[str, Any]) -> int:
    last = signals.get("last_active_date")
    if not last:
        return 999
    try:
        return (TODAY - date.fromisoformat(last)).days
    except (TypeError, ValueError):
        return 999


def compute_behavioral_intent(signals: Dict[str, Any]) -> float:
    if not signals:
        return 0.0

    days = _days_since_active(signals)
    recency = math.exp(-days / 60.0)                                # 0.25

    otw = 1.0 if signals.get("open_to_work_flag", False) else 0.20  # 0.20

    apps = min(signals.get("applications_submitted_30d", 0) / 5.0, 1.0)  # 0.15

    rr = signals.get("recruiter_response_rate", 0.0) or 0.0        # 0.15

    resp_time = math.exp(-(signals.get("avg_response_time_hours", 48) or 48) / 48.0)  # 0.10

    icr = signals.get("interview_completion_rate", 0.0) or 0.0
    oar = max(signals.get("offer_acceptance_rate", 0.0) or 0.0, 0.0)
    saved = signals.get("saved_by_recruiters_30d", 0) or 0
    engagement = 0.35 * icr + 0.35 * oar + 0.30 * min(saved / 10.0, 1.0)  # 0.10

    completeness = (signals.get("profile_completeness_score", 0) or 0) / 100.0
    verified = (
        (1.0 if signals.get("verified_email") else 0.0)
        + (1.0 if signals.get("verified_phone") else 0.0)
        + (1.0 if signals.get("linkedin_connected") else 0.0)
    ) / 3.0
    presence = 0.6 * completeness + 0.4 * verified                   # 0.05

    behavioral = (
        0.25 * recency
        + 0.20 * otw
        + 0.15 * apps
        + 0.15 * rr
        + 0.10 * resp_time
        + 0.10 * engagement
        + 0.05 * presence
    )
    return min(behavioral, 1.0)


def temporal_decay_multiplier(signals: Dict[str, Any]) -> float:
    """
    0.70 (totally inactive) -> 1.00 (active today). Multiplicative.
    """
    days = _days_since_active(signals)
    return 0.70 + 0.30 * math.exp(-days / 60.0)
