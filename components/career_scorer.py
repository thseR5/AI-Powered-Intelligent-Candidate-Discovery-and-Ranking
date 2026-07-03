"""
Career Authenticity Score Component for HERALD.
Weight: 0.30 (Primary signal against keyword-stuffing trap)

Sub-scores:
    - Title score (30%)
    - Production score (35%)
    - Company score (35%)

Hard penalties (multiplicative):
    - Disqualifier title (with ML/AI carve-out) -> x 0.20
    - Consulting-only career -> x 0.45
"""

from typing import List, Dict, Any


# --- Constants ---------------------------------------------------------------

# Disqualifier titles (raw, will be checked after the ML carve-out so we don't
# false-positive on titles like "MLOps Operations Manager").
DISQUALIFIER_TITLES = {
    "hr manager", "accountant", "civil engineer", "mechanical engineer",
    "content writer", "graphic designer", "sales executive", "marketing manager",
    "customer support", "business analyst", "operations manager", "project manager",
}

# Strong ML/AI signals that rescue a title from a disqualifier substring match.
# Deliberate precision fix (see spec defect #6) - documented so reviewers
# understand this is intentional, not a loophole.
ML_AI_TITLE_SIGNALS = (
    "ml", "machine learning", "ai ", "artificial intelligence",
    "nlp", "data scientist", "mlops", "deep learning",
)

# Consulting firms (no product-company history) -> hard penalty.
CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "mindtree", "mphasis", "tech mahindra", "hexaware",
    "zensar", "l&t infotech", "ltimindtree", "niit technologies",
    "igate", "patni", "syntel", "mastech",
}

# AI product companies
AI_PRODUCT_COMPANIES = {
    "google", "meta", "microsoft", "amazon", "apple", "openai",
    "anthropic", "deepmind", "nvidia", "databricks", "hugging face",
    "scale ai", "cohere", "stability ai", "mistral",
}

# India product companies
INDIA_PRODUCT_COMPANIES = {
    "swiggy", "zomato", "flipkart", "paytm", "phonepe", "razorpay",
    "zepto", "blinkit", "meesho", "myntra", "nykaa", "cred", "sharechat",
    "moj", "dailyhunt", "glance", "inmobi", "clevertap", "freshworks",
    "zoho", "browserstack", "postman", "chargebee", "setu", "slice",
}

# Production-signal lexicon. Weights are bounded so the role score stays
# interpretable.  NOTE: the v3 file had a malformed key that pasted the value
# into the key string - that bug is fixed here.
PRODUCTION_SIGNALS = {
    "deployed to production": 2.0,
    "shipped to": 2.0,
    "at scale": 2.0,
    "serving real users": 2.0,
    "latency": 1.8,
    "throughput": 1.8,
    "real-time inference": 1.8,        # fixed key
    "a/b test": 1.7,
    "production traffic": 1.7,
    "ranking system": 1.6,
    "retrieval system": 1.6,
    "embedding pipeline": 1.6,
    "vector search": 1.5,
    "recommendation engine": 1.5,
    "deployed": 1.0,
    "production": 1.0,
    "scaled": 1.0,
    "shipped": 1.0,
    "live system": 1.0,
    "end-to-end": 0.8,
    "feature store": 0.8,
    "model serving": 0.8,
}

# Title tier map (Tier 1 strong fit, Tier 2 adjacent, Tier 3 weak).
TITLE_TIERS = {
    # Tier 1
    "staff ml engineer": 1.00,
    "staff machine learning engineer": 1.00,
    "senior ai engineer": 1.00,
    "principal ml engineer": 1.00,
    "ml engineer": 0.95,
    "machine learning engineer": 0.95,
    "ai engineer": 0.95,
    "senior machine learning engineer": 0.95,
    "nlp engineer": 0.92,
    "recommendation systems engineer": 0.92,
    "applied scientist": 0.90,
    "research scientist": 0.80,
    # Tier 2
    "data scientist": 0.70,
    "senior data scientist": 0.72,
    "analytics engineer": 0.55,
    "data engineer": 0.50,
    "software engineer": 0.50,
    "backend engineer": 0.48,
    "full stack developer": 0.40,
    # Tier 3
    "devops engineer": 0.30,
    "cloud engineer": 0.28,
    "qa engineer": 0.20,
    "frontend engineer": 0.20,
    "java developer": 0.18,
    ".net developer": 0.15,
    "mobile developer": 0.15,
}


# --- Title ------------------------------------------------------------------

def _has_ml_signal(title_norm: str) -> bool:
    """Strong ML/AI signal that rescues a title from a disqualifier substring match."""
    return any(sig in title_norm for sig in ML_AI_TITLE_SIGNALS)


def compute_title_score(title: str) -> float:
    """
    Tiered title score. 0.0 for disqualifier titles; 0.35 default for unknown.

    The disqualifier collapse is the primary anti-keyword-stuffing defense -
    a Marketing Manager with a perfect skill list still scores 0.0 here.
    """
    if not title:
        return 0.35

    normalized = title.lower().strip()

    # Tier lookup (exact match first).
    if normalized in TITLE_TIERS:
        return TITLE_TIERS[normalized]

    # Disqualifier substring check - but with ML/AI carve-out.
    if any(disq in normalized for disq in DISQUALIFIER_TITLES):
        if not _has_ml_signal(normalized):
            return 0.0
        # Has strong ML/AI signal - fall through to partial match below so the
        # candidate is scored normally rather than nuked by substring match.

    # Partial-match fallback against the full tier map.
    for known_title, score in TITLE_TIERS.items():
        if known_title in normalized or normalized in known_title:
            return score * 0.8

    return 0.35


# --- Production -------------------------------------------------------------

def compute_production_score(career_history: List[Dict[str, Any]]) -> float:
    """Production experience score, duration-weighted across roles."""
    if not career_history:
        return 0.0

    total_weight = 0.0
    total_weighted_score = 0.0

    for role in career_history:
        description = (role.get("description", "") or "").lower()
        duration = max(role.get("duration_months", 0) or 0, 1)

        role_score = 0.0
        for signal, weight in PRODUCTION_SIGNALS.items():
            if signal in description:
                role_score += weight
        role_score = min(role_score / 8.0, 1.0)

        total_weight += duration                # <-- exactly once per iteration
        total_weighted_score += role_score * duration

    if total_weight == 0:
        return 0.0
    return min(total_weighted_score / total_weight, 1.0)


# --- Company ----------------------------------------------------------------

def _classify_company(company_name: str) -> str:
    n = (company_name or "").lower()
    if any(firm in n for firm in CONSULTING_FIRMS):
        return "consulting"
    if any(c in n for c in AI_PRODUCT_COMPANIES):
        return "ai_product"
    if any(c in n for c in INDIA_PRODUCT_COMPANIES):
        return "india_product"
    return "other"


def _is_ai_role(title: str) -> bool:
    t = (title or "").lower()
    return any(term in t for term in (
        "ml", "machine learning", "ai", "artificial intelligence",
        "nlp", "natural language", "deep learning", "data scientist",
        "research scientist", "applied scientist",
    ))


_COMPANY_ROLE_SCORE = {
    ("ai_product", "ai_title"): 1.00,
    ("india_product", "ai_title"): 0.95,
    ("other", "ai_title"): 0.85,
    ("india_product", "non_ai_title"): 0.70,
    ("other", "non_ai_title"): 0.65,
    ("consulting", "ai_title"): 0.45,
    ("consulting", "non_ai_title"): 0.15,
}


def compute_company_score(career_history: List[Dict[str, Any]]) -> float:
    """Company-trajectory score, duration-weighted across roles."""
    if not career_history:
        return 0.5

    total_weight = 0.0
    total_weighted_score = 0.0

    for role in career_history:
        company = role.get("company", "") or ""
        title = role.get("title", "") or ""
        duration = max(role.get("duration_months", 0) or 0, 1)

        company_type = _classify_company(company)
        role_type = "ai_title" if _is_ai_role(title) else "non_ai_title"
        base_score = _COMPANY_ROLE_SCORE.get((company_type, role_type), 0.5)

        total_weight += duration                # <-- exactly once per iteration
        total_weighted_score += base_score * duration

    if total_weight == 0:
        return 0.5
    return min(total_weighted_score / total_weight, 1.0)


# --- Consulting-only gate ---------------------------------------------------

def is_consulting_only(career_history: List[Dict[str, Any]]) -> bool:
    """
    True if every role with a non-empty company field is at a consulting firm.

    Defect fix (spec #4): the old code used `all(... for role in career_history
    if role.get('company'))`, which was vacuously True when no role had a
    company at all - incorrectly penalising candidates with missing company
    data.  The check below only applies the gate when at least one role
    actually has a company.
    """
    roles_with_company = [r for r in career_history if r.get("company")]
    if not roles_with_company:
        return False
    return all(
        any(firm in r["company"].lower() for firm in CONSULTING_FIRMS)
        for r in roles_with_company
    )


# --- Combined ---------------------------------------------------------------

def compute_career_authenticity(candidate: dict) -> float:
    """Career authenticity (0.30 weight in final score)."""
    profile = candidate.get("profile", {}) or {}
    career_history = candidate.get("career_history", []) or []
    current_title = profile.get("current_title", "") or ""

    title_score = compute_title_score(current_title)
    production_score = compute_production_score(career_history)
    company_score = compute_company_score(career_history)

    career_auth = (
        0.30 * title_score
        + 0.35 * production_score
        + 0.35 * company_score
    )

    # Hard penalties.
    if compute_title_score(current_title) == 0.0:
        career_auth *= 0.20
    if is_consulting_only(career_history):
        career_auth *= 0.45

    return min(career_auth, 1.0)
