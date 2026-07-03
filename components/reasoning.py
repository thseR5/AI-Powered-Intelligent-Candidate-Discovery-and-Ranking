"""
Reasoning Engine (HERALD).
Generates per-candidate human-readable justification.

Spec defect #7: 7 distinct templates selected by condition.
Every template references only fields that exist on the candidate and contains
at least one concrete number.
"""

from datetime import date
from typing import Dict, Any, List

from components.career_scorer import is_consulting_only
from components.skill_scorer import get_matched_groups

TODAY = date(2026, 6, 16)

ALL_GROUPS = ["embeddings/retrieval", "llm/nlp", "ranking/eval", "python"]


def _days_active(signals: Dict[str, Any]) -> int:
    last = signals.get("last_active_date")
    if not last:
        return 999
    try:
        return (TODAY - date.fromisoformat(last)).days
    except (TypeError, ValueError):
        return 999


def _activity_phrase(days: int, otw: bool) -> str:
    if days <= 14:
        s = f"very active ({days}d ago)"
    elif days <= 30:
        s = f"active ({days}d ago)"
    elif days <= 60:
        s = f"moderately active ({days}d ago)"
    elif days <= 90:
        s = f"somewhat active ({days}d ago)"
    else:
        s = f"less active ({days}d ago)"
    if otw:
        s += ", OTW flagged"
    return s


def _rr_phrase(rr: float) -> str:
    if rr >= 0.7:
        return f"excellent response rate ({rr:.0%})"
    if rr >= 0.4:
        return f"good response rate ({rr:.0%})"
    if rr >= 0.2:
        return f"fair response rate ({rr:.0%})"
    if rr >= 0.0:
        return f"low response rate ({rr:.0%}) - reachability concern"
    return "response rate data unavailable"


def _top_ai_skill_names(skills: List[Dict[str, Any]], limit: int = 3) -> List[str]:
    out = []
    for s in skills:
        prof = (s.get("proficiency", "") or "").lower()
        name = s.get("name")
        if prof in ("advanced", "expert") and name:
            out.append(str(name))
    return out[:limit]


def _clean(text: str) -> str:
    text = " ".join(text.split())
    text = text.replace("..", ".")
    text = text.replace(" ,", ",")
    text = text.replace(" ;", ";")
    return text.strip()


def generate_reasoning(
    candidate: dict,
    scores: Dict[str, float],
    rank: int,
    honeypot_flags: List = None,
) -> str:
    """Return one of 7 structurally-distinct templates selected by condition."""
    profile = candidate.get("profile", {}) or {}
    signals = candidate.get("redrob_signals", {}) or {}
    skills = candidate.get("skills", []) or []
    career = candidate.get("career_history", []) or []

    title = profile.get("current_title", "Unknown Title") or "Unknown Title"
    company = profile.get("current_company", "Unknown Company") or "Unknown Company"
    yoe = profile.get("years_of_experience", 0.0) or 0.0

    days = _days_active(signals)
    activity = _activity_phrase(days, bool(signals.get("open_to_work_flag", False)))
    rr_phrase = _rr_phrase(signals.get("recruiter_response_rate", -1.0))

    notice = signals.get("notice_period_days", 0) or 0
    notice_phrase = ""
    if notice > 60:
        notice_phrase = f"; notice {notice}d (significant delay risk)"
    elif notice > 30:
        notice_phrase = f"; notice {notice}d (delayed start possible)"
    elif notice > 0:
        notice_phrase = f"; notice {notice}d"

    matched = get_matched_groups(skills)
    missing = [g for g in ALL_GROUPS if g not in matched]
    top_skill_names = _top_ai_skill_names(skills, limit=3)
    consulting_only = is_consulting_only(career)

    # --- Template selection --------------------------------------------------
    # 1. Honeypot override
    if honeypot_flags and len(honeypot_flags) >= 2:
        reasons = ", ".join(name for name, _ in honeypot_flags)
        return _clean(
            f"Rank {rank}: FLAGGED HONEYPOT ({reasons}); "
            f"final score forced to 0.15 regardless of surface profile."
        )

    # 2. Weak career leading
    if scores.get("career_authenticity", 1.0) < 0.40:
        title_match = "matches JD" if "engineer" in title.lower() or "scientist" in title.lower() else "does not match JD stack"
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP. Title/background {title_match}; "
            f"career authenticity {scores.get('career_authenticity', 0):.2f} "
            f"(<0.40 threshold) is the limiting factor despite "
            f"skill alignment {scores.get('skill_alignment', 0):.2f}."
        )

    # 3. Notice period leading
    if notice > 60:
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP; notice {notice}d flagged as a "
            f"start-date risk (JD asks sub-30d, willing to buy out 30d); "
            f"{len(matched)}/4 JD skill groups matched; {rr_phrase}; {activity}."
        )

    # 4. Inactive leading
    if days > 120:
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP; availability risk: "
            f"last active {days}d ago (>120d) so ranking them above candidates who "
            f"can actually respond; "
            f"{len(matched)}/4 JD skill groups matched; {rr_phrase}."
        )

    # 5. Consulting direct
    if consulting_only:
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP; consulting-only background "
            f"penalised per JD disqualifier (TCS/Infosys/Wipro tier); "
            f"rank {rank} reflects reduced confidence in production-AI judgment "
            f"despite {len(matched)}/4 JD skill groups matched."
        )

    # 6. Top with gaps
    if rank <= 10 and len(matched) <= 2:
        gap_text = ", ".join(missing) if missing else "no missing groups"
        top_str = ", ".join(top_skill_names) if top_skill_names else "no advanced AI skills listed"
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP, ranked #{rank}; "
            f"strong surface match but explicit caveat: {len(matched)}/4 JD groups "
            f"matched, missing {gap_text}; top advanced skills: {top_str}; "
            f"{activity}, {rr_phrase}{notice_phrase}."
        )

    # 7. Top strong match
    if rank <= 10 and len(matched) >= 3:
        top_str = ", ".join(top_skill_names) if top_skill_names else "all 4 ontology groups"
        return _clean(
            f"{title} at {company}, {yoe:.1f}yr XP, ranked #{rank}; "
            f"{len(matched)}/4 JD skill groups matched; top advanced skills: {top_str}; "
            f"{activity}, {rr_phrase}{notice_phrase}."
        )

    # 8. Balanced (default fallback for the rest of the top 100)
    gap_text = "all 4 JD skill groups matched" if not missing else f"gaps: {', '.join(missing)}"
    top_str = ""
    if top_skill_names:
        top_str = f"top AI skills: {', '.join(top_skill_names)}"
        if len(_top_ai_skill_names(skills, limit=99)) > 3:
            top_str += f" and more"
    else:
        top_str = "limited advanced AI skills listed"

    return _clean(
        f"{title} at {company}, {yoe:.1f}yr XP; {gap_text}; "
        f"{activity}, {rr_phrase}{notice_phrase}; {top_str}."
    )
