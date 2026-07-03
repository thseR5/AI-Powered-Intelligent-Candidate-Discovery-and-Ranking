"""
Hidden Gem detection (HERALD).
Underexposed but high-signal candidates - bonus output, separate CSV.
"""

from typing import List, Dict, Any


def detect_hidden_gems(
    candidates_with_scores: List[tuple],
    top_100_ids: set,
) -> List[Dict[str, Any]]:
    """
    Args:
        candidates_with_scores: iterable of (candidate_dict, scores_dict)
        top_100_ids: set of candidate_ids already in the main submission

    Returns: list of gem dicts sorted by hidden_gem_score desc, max 50.
    """
    gems: List[Dict[str, Any]] = []

    for cand, scores in candidates_with_scores:
        cid = cand.get("candidate_id")
        if cid in top_100_ids:
            continue

        skill = scores.get("skill_alignment", 0.0)
        career = scores.get("career_authenticity", 0.0)
        beh = scores.get("behavioral_intent", 0.0)

        signals = cand.get("redrob_signals", {}) or {}
        views = signals.get("profile_views_received_30d", 0) or 0

        if not (skill > 0.60 and career > 0.55 and beh > 0.50 and views < 10):
            continue

        invisibility = 1.0 - min(views / 10.0, 1.0)
        gem_score = 0.35 * skill + 0.30 * career + 0.20 * beh + 0.15 * invisibility

        title = (cand.get("profile", {}) or {}).get("current_title", "Unknown")
        yoe = (cand.get("profile", {}) or {}).get("years_of_experience", 0.0) or 0.0
        company = (cand.get("profile", {}) or {}).get("current_company", "Unknown")

        gems.append({
            "candidate_id": cid,
            "hidden_gem_score": round(gem_score, 4),
            "current_title": title,
            "yoe": round(yoe, 1),
            "skill_alignment": round(skill, 4),
            "career_authenticity": round(career, 4),
            "views_30d": views,
            "reason": (
                f"{title} at {company}, {yoe:.1f}yr XP; "
                f"strong skills ({skill:.2f}) & career ({career:.2f}) "
                f"but only {views} views/30d"
            ),
        })

    gems.sort(key=lambda g: g["hidden_gem_score"], reverse=True)
    return gems[:50]
