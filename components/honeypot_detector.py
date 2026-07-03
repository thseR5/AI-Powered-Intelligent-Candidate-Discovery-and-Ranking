"""
Honeypot / fraud-pattern detector (HERALD).

Hard gate applied to the top-5000 retrieval pool BEFORE final scoring.
If >=2 flags fire, final_score is forced to 0.15 (no override by cross-encoder
or soft modifiers).
"""

from typing import Dict, Any, List, Set, Tuple

# Domain-bucket keywords used to decide whether a candidate's "expert" skills
# span 4+ unrelated areas (e.g. NLP + CV + speech + ML systems).
DOMAIN_KEYWORDS: Dict[str, Set[str]] = {
    "nlp": {"nlp", "llm", "bert", "gpt", "transformer", "rag", "text classification",
            "named entity", "summarization", "question answering", "huggingface",
            "hugging face", "langchain", "sentence-transformers"},
    "cv": {"computer vision", "image classification", "object detection", "segmentation",
           "yolo", "opencv", "cnn", "convolutional", "image segmentation"},
    "speech": {"speech recognition", "asr", "tts", "text-to-speech", "speech-to-text",
               "whisper", "audio", "speaker diarization"},
    "ml_systems": {"mlops", "kubeflow", "mlflow", "feature store", "model serving",
                   "vector database", "faiss", "pinecone", "weaviate", "qdrant",
                   "milvus", "embedding", "retrieval", "ranking", "recommendation"},
}


def _expert_skills(skills: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [s for s in (skills or [])
            if (s.get("proficiency", "") or "").lower() in ("advanced", "expert")]


def _domains_touched(skills: List[Dict[str, Any]]) -> Set[str]:
    """Return the set of domain-buckets touched by the given skills."""
    text = " ".join((s.get("name", "") or "").lower() for s in skills)
    touched = set()
    for domain, kws in DOMAIN_KEYWORDS.items():
        if any(kw in text for kw in kws):
            touched.add(domain)
    return touched


def detect_flags(candidate: Dict[str, Any]) -> List[Tuple[str, str]]:
    """
    Return a list of (flag_name, reason) tuples - empty if no flags fire.
    """
    flags: List[Tuple[str, str]] = []

    profile = candidate.get("profile", {}) or {}
    skills = candidate.get("skills", []) or []
    yoe = profile.get("years_of_experience", 0.0) or 0.0
    title = (profile.get("current_title", "") or "").lower()

    # Rule 1: too many "expert" skills for years of experience.
    expert = _expert_skills(skills)
    threshold = max(3, yoe / 2.5)
    if len(expert) > threshold:
        flags.append((
            "expert_overflow",
            f"{len(expert)} expert skills at {yoe:.1f}yr (cap {threshold:.1f})",
        ))

    # Rule 2: staff/principal title with <8yr.
    if any(t in title for t in ("staff", "principal")) and yoe < 8:
        flags.append(("inflated_title", f"'{title}' at {yoe:.1f}yr"))

    # Rule 3: expert skills span 4+ unrelated domains.
    domains = _domains_touched(expert)
    if len(domains) >= 4:
        flags.append((
            "domain_overreach",
            f"expert in {len(domains)} unrelated domains: {sorted(domains)}",
        ))

    return flags


def is_honeypot(candidate: Dict[str, Any]) -> Tuple[bool, List[Tuple[str, str]]]:
    """True if >=2 flags fire. Caller must force final_score = 0.15."""
    flags = detect_flags(candidate)
    return len(flags) >= 2, flags
