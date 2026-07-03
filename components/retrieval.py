"""
Retrieval Component (HERALD).
True BM25 + semantic embeddings with Reciprocal Rank Fusion.
JD-driven: the JD text is the only query.

Spec defect #2:
    score = 0.60 / (60 + rank_embed) + 0.40 / (60 + rank_bm25)
    then min-max normalize to [0, 1] across the candidate pool.

This is the ONLY contributor to the 0.20-weight retrieval signal in the
final score.  It is independent of skill_alignment.
"""

from typing import List, Tuple
import numpy as np

RRF_K = 60
W_EMBED = 0.60
W_BM25 = 0.40


def _rrf_score(rank_embed: int, rank_bm25: int) -> float:
    return W_EMBED / (RRF_K + rank_embed) + W_BM25 / (RRF_K + rank_bm25)


def reciprocal_rank_fusion(
    embed_scores: np.ndarray,
    bm25_scores: np.ndarray,
    candidate_ids: List[str],
) -> np.ndarray:
    """
    Returns a length-N array of retrieval_signal in [0, 1] after min-max
    normalization.  If the pool is empty or has only one candidate, returns
    zeros.
    """
    n = len(candidate_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    # Rank: 1 = best.  Ties broken by candidate_id ascending (stable, deterministic).
    order_embed = np.argsort(-embed_scores, kind="stable")
    order_bm25 = np.argsort(-bm25_scores, kind="stable")

    rank_embed = np.empty(n, dtype=np.int32)
    rank_bm25 = np.empty(n, dtype=np.int32)
    rank_embed[order_embed] = np.arange(1, n + 1)
    rank_bm25[order_bm25] = np.arange(1, n + 1)

    rrf = _rrf_score(rank_embed, rank_bm25).astype(np.float32)

    # Min-max normalize to [0, 1].
    lo, hi = float(rrf.min()), float(rrf.max())
    if hi - lo < 1e-9:
        return np.zeros_like(rrf)
    return (rrf - lo) / (hi - lo)


def build_candidate_text(candidate: dict) -> str:
    """
    Text representation used for both BM25 tokenization and embedding.
    Title + summary + career descriptions + skill names.
    """
    profile = candidate.get("profile", {}) or {}
    parts: List[str] = []

    title = profile.get("current_title") or profile.get("headline")
    if title:
        parts.append(str(title))

    summary = profile.get("summary")
    if summary:
        parts.append(str(summary))

    for role in (candidate.get("career_history") or []):
        if role.get("title"):
            parts.append(str(role["title"]))
        if role.get("description"):
            parts.append(str(role["description"]))

    for skill in (candidate.get("skills") or []):
        name = skill.get("name")
        if name:
            parts.append(str(name))

    return " ".join(parts)


def tokenize(text: str) -> List[str]:
    """Light-weight tokenizer for BM25. Lower-cased, alpha-numeric + hyphen."""
    import re
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if len(t) > 1]
