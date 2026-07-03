"""
Profile Quality Component (HERALD).
Weight: 0.03. Tie-breaker only.
"""

from typing import Dict, Any


def compute_profile_quality(candidate: Dict[str, Any]) -> float:
    if not candidate:
        return 0.0

    signals = candidate.get("redrob_signals", {}) or {}
    if not signals:
        return 0.0

    completeness = (signals.get("profile_completeness_score", 0) or 0) / 100.0

    gh_raw = signals.get("github_activity_score", -1)
    gh = gh_raw / 100.0 if gh_raw is not None and gh_raw >= 0 else 0.0

    verified = (
        (1.0 if signals.get("verified_email") else 0.0)
        + (1.0 if signals.get("verified_phone") else 0.0)
        + (1.0 if signals.get("linkedin_connected") else 0.0)
    ) / 3.0

    certs = candidate.get("certifications", []) or []
    cert_score = min(len(certs) / 3.0, 1.0)

    return 0.40 * completeness + 0.30 * gh + 0.20 * verified + 0.10 * cert_score
