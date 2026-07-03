#!/usr/bin/env python3
"""
rank.py - HERALD Phase 2 (online, <=90s budget).

Loads a precomputed pickle, embeds the JD text once, computes cosine
similarity and BM25 scores against the full candidate pool, fuses them
with Reciprocal Rank Fusion (60% semantic, 40% BM25, k=60), min-max
normalises to [0, 1], narrows to the top-5000 by retrieval signal,
applies the honeypot gate, then scores with the full multi-signal
pipeline.  Outputs the top 100 to a CSV plus a hidden-gems CSV.

Usage:
    python rank.py --candidates path/to/candidates.jsonl \\
                   --precomputed path/to/precomputed.pkl \\
                   --jd         path/to/jd_text.txt \\
                   --output     path/to/team_xxx.csv \\
                   --gems       path/to/hidden_gems.csv
"""

import argparse
import csv
import json
import math
import pickle
import sys
import time
from datetime import date
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from components.retrieval import (
    build_candidate_text,
    tokenize,
    reciprocal_rank_fusion,
)
from components.career_scorer import compute_career_authenticity
from components.skill_scorer import compute_skill_alignment
from components.behavioral_scorer import compute_behavioral_intent, temporal_decay_multiplier
from components.experience_scorer import compute_experience_fit
from components.profile_scorer import compute_profile_quality
from components.soft_modifiers import apply_soft_modifiers
from components.honeypot_detector import is_honeypot
from components.reasoning import generate_reasoning
from components.hidden_gems import detect_hidden_gems


# ---- Configurable constants ------------------------------------------------

# Pre-modifier raw weights sum to exactly 1.00; soft modifiers applied after.
WEIGHTS = {
    "career_authenticity": 0.30,
    "skill_alignment":     0.25,
    "retrieval_signal":    0.20,
    "behavioral_intent":   0.15,
    "experience_fit":      0.07,
    "profile_quality":     0.03,
}
HONEYPOT_FORCED_SCORE = 0.15
RETRIEVAL_POOL = 5000     # spec: take top 5000 by RRF retrieval_signal
FINAL_TOP_N   = 100


# ---- IO --------------------------------------------------------------------

def load_candidates(path: Path) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                candidates.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[warn] skipping invalid JSON on line {line_num}", file=sys.stderr)
    return candidates


def load_precomputed(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def load_jd(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


# ---- Score assembly --------------------------------------------------------

def score_candidate(candidate: dict, retrieval_signal: float) -> Dict[str, float]:
    """Compute all 6 sub-scores and the final raw + decayed score."""
    profile = candidate.get("profile", {}) or {}
    signals = candidate.get("redrob_signals", {}) or {}

    career_auth = compute_career_authenticity(candidate)
    skill_align = compute_skill_alignment(candidate)
    behavioral = compute_behavioral_intent(signals)
    experience = compute_experience_fit(profile.get("years_of_experience", 0.0) or 0.0)
    profile_quality = compute_profile_quality(candidate)

    raw = (
        WEIGHTS["career_authenticity"] * career_auth
        + WEIGHTS["skill_alignment"]     * skill_align
        + WEIGHTS["retrieval_signal"]    * retrieval_signal
        + WEIGHTS["behavioral_intent"]   * behavioral
        + WEIGHTS["experience_fit"]      * experience
        + WEIGHTS["profile_quality"]     * profile_quality
    )

    # NOTE: do NOT pre-clip raw to 1.0 here - soft modifiers add up to ~+0.045
    # and we want the full float precision through sorting to avoid ties at the
    # top of the ranking (spec defect #8).  We use unrounded scores for sort
    # and round only for CSV display.
    final = apply_soft_modifiers(raw, candidate)

    return {
        "career_authenticity": career_auth,
        "skill_alignment":     skill_align,
        "retrieval_signal":    retrieval_signal,
        "behavioral_intent":   behavioral,
        "experience_fit":      experience,
        "profile_quality":     profile_quality,
        "raw":                 raw,
        "final":               final,
    }


# ---- Main ------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="HERALD Phase 2: rank candidates.")
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--precomputed", required=True, type=Path)
    parser.add_argument("--jd", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gems", required=False, type=Path, default=None)
    parser.add_argument("--pool-size", type=int, default=RETRIEVAL_POOL,
                        help=f"Retrieval pool size (default {RETRIEVAL_POOL})")
    args = parser.parse_args()

    t_start = time.perf_counter()

    for label, p in [("candidates", args.candidates),
                     ("precomputed", args.precomputed),
                     ("jd", args.jd)]:
        if not p.exists():
            print(f"[error] {label} file not found: {p}", file=sys.stderr)
            return 2

    # ---- Load data ---------------------------------------------------------
    t0 = time.perf_counter()
    candidates = load_candidates(args.candidates)
    pc = load_precomputed(args.precomputed)
    jd_text = load_jd(args.jd)
    print(f"[rank] loaded {len(candidates):,} candidates + precomputed in {time.perf_counter() - t0:.1f}s")

    # Sanity: candidate order must match precompute order.
    if pc["ids"] != [c.get("candidate_id") for c in candidates]:
        print("[rank] reindexing candidates to match precompute order ...")
        cand_by_id = {c["candidate_id"]: c for c in candidates}
        candidates = [cand_by_id[cid] for cid in pc["ids"]]

    embeddings: np.ndarray = pc["embeddings"]
    bm25 = pc["bm25"]
    ids: List[str] = pc["ids"]
    N = len(candidates)
    assert embeddings.shape[0] == N, f"embeddings count {embeddings.shape[0]} != candidates {N}"

    # ---- Retrieve ----------------------------------------------------------
    t0 = time.perf_counter()
    from sentence_transformers import SentenceTransformer
    model_name = pc.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name)
    jd_embed = model.encode([jd_text], normalize_embeddings=True, convert_to_numpy=True)[0]
    jd_embed = jd_embed.astype(np.float32)

    # Cosine similarity: embeddings are L2-normalised so dot = cos.
    cos = embeddings @ jd_embed
    bm25_scores = np.asarray(bm25.get_scores(tokenize(jd_text)), dtype=np.float32)
    retrieval_signal = reciprocal_rank_fusion(cos, bm25_scores, ids)
    print(f"[rank] RRF retrieval in {time.perf_counter() - t0:.1f}s "
          f"(pool={N:,}, jd_tokens={len(tokenize(jd_text))})")

    # ---- Narrow to top-POOL by retrieval ---------------------------------
    pool = int(min(args.pool_size, N))
    if pool < N:
        top_idx = np.argpartition(-retrieval_signal, pool - 1)[:pool]
        top_idx = top_idx[np.argsort(-retrieval_signal[top_idx], kind="stable")]
    else:
        top_idx = np.arange(N, dtype=np.int32)

    # ---- Score + honeypot gate over the pool -------------------------------
    t0 = time.perf_counter()
    scored: List[Tuple[Dict[str, Any], Dict[str, float], bool, list]] = []
    for idx in top_idx:
        cand = candidates[int(idx)]
        scores = score_candidate(cand, float(retrieval_signal[int(idx)]))
        flagged, flags = is_honeypot(cand)
        if flagged:
            scores["final"] = HONEYPOT_FORCED_SCORE
        scored.append((cand, scores, flagged, flags))
    print(f"[rank] scored pool of {len(scored):,} in {time.perf_counter() - t0:.1f}s")

    # ---- Sort (deterministic tie-break; full float precision) -------------
    # spec defect #8: use unrounded final, then retrieval_signal, then
    # career_authenticity, then candidate_id.
    def sort_key(item):
        cand, scores, flagged, _flags = item
        return (
            -scores["final"],
            -scores["retrieval_signal"],
            -scores["career_authenticity"],
            cand.get("candidate_id", ""),
        )

    scored.sort(key=sort_key)
    top_n = scored[:FINAL_TOP_N]

    # ---- Write main CSV ---------------------------------------------------
    # Round to 4dp for display. Enforce non-increasing by clamping rounding
    # artifacts. When rounded scores are equal, validator requires candidate_id
    # ascending — our sort_key already uses candidate_id as last tiebreaker.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        prev_display = 2.0  # sentinel above any real score
        for rank, (cand, scores, _flagged, flags) in enumerate(top_n, start=1):
            display_score = round(scores["final"], 4)
            display_score = min(display_score, prev_display)  # enforce non-increasing
            prev_display = display_score
            reasoning = generate_reasoning(cand, scores, rank, honeypot_flags=flags)
            writer.writerow([
                cand.get("candidate_id"),
                rank,
                f"{display_score:.4f}",
                reasoning,
            ])
    print(f"[rank] wrote {args.output} ({len(top_n)} rows)")

    # ---- Write hidden gems ------------------------------------------------
    if args.gems is not None:
        top_100_ids = {c.get("candidate_id") for c, _, _, _ in top_n}
        candidates_with_scores = [(c, s) for c, s, _, _ in scored]
        gems = detect_hidden_gems(candidates_with_scores, top_100_ids)
        args.gems.parent.mkdir(parents=True, exist_ok=True)
        with args.gems.open("w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "candidate_id", "hidden_gem_score", "current_title", "yoe",
                "skill_alignment", "career_authenticity", "views_30d", "reason",
            ])
            for g in gems:
                writer.writerow([
                    g["candidate_id"], f"{g['hidden_gem_score']:.4f}",
                    g["current_title"], f"{g['yoe']:.1f}",
                    f"{g['skill_alignment']:.4f}", f"{g['career_authenticity']:.4f}",
                    g["views_30d"], g["reason"],
                ])
        print(f"[rank] wrote {args.gems} ({len(gems)} gems)")

    elapsed = time.perf_counter() - t_start
    print(f"[rank] DONE in {elapsed:.1f}s (budget 90s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
