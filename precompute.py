#!/usr/bin/env python3
"""
precompute.py - HERALD Phase 1 (offline, one-time).

Loads all candidates, builds a per-candidate text representation
(title + summary + career descriptions + skill names), encodes with
all-MiniLM-L6-v2 (normalized), and builds a BM25Okapi index on the same
texts.  Saves everything to a single pickle that rank.py consumes.

Usage:
    python precompute.py --candidates path/to/candidates.jsonl \\
                         --output     path/to/precomputed.pkl
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Allow running both as `python precompute.py` and `python -m precompute`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from components.retrieval import build_candidate_text, tokenize


def load_candidates(path: Path) -> list:
    """JSONL -> list of candidate dicts. Bad lines are silently skipped with a warning."""
    candidates = []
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


def main() -> int:
    parser = argparse.ArgumentParser(description="HERALD Phase 1: build retrieval index.")
    parser.add_argument("--candidates", required=True, type=Path,
                        help="Path to candidates.jsonl")
    parser.add_argument("--output", required=True, type=Path,
                        help="Path to write precomputed.pkl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                        help="Sentence-transformers model id (default: MiniLM-L6-v2)")
    parser.add_argument("--device", default="auto",
                        help="Device to use for encoding (cpu, mps, cuda, auto) (default: auto)")
    args = parser.parse_args()

    if not args.candidates.exists():
        print(f"[error] candidates file not found: {args.candidates}", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    print(f"[precompute] loading candidates from {args.candidates} ...")
    candidates = load_candidates(args.candidates)
    print(f"[precompute] loaded {len(candidates):,} candidates in {time.perf_counter() - t0:.1f}s")

    # Build text per candidate.
    t0 = time.perf_counter()
    texts = [build_candidate_text(c) for c in candidates]
    tokenized = [tokenize(t) for t in texts]
    print(f"[precompute] tokenized {len(texts):,} docs in {time.perf_counter() - t0:.1f}s")

    # BM25.
    from rank_bm25 import BM25Okapi
    t0 = time.perf_counter()
    print("[precompute] building BM25 index ...")
    bm25 = BM25Okapi(tokenized)
    print(f"[precompute] BM25 built in {time.perf_counter() - t0:.1f}s")

    # Embeddings.  Use MPS (Apple Silicon) or CUDA when available.
    import torch
    from sentence_transformers import SentenceTransformer
    t0 = time.perf_counter()
    print(f"[precompute] loading sentence-transformers model {args.model!r} ...")
    model = SentenceTransformer(args.model)
    device = args.device
    if device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    elif device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    print(f"[precompute] device={device}")
    print(f"[precompute] encoding {len(texts):,} texts (batch=256) ...")
    embeddings = model.encode(
        texts,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
        device=device,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    print(f"[precompute] embeddings shape={embeddings.shape} in {time.perf_counter() - t0:.1f}s")

    # Save.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ids = [c.get("candidate_id") for c in candidates]
    payload = {
        "ids": ids,
        "embeddings": embeddings,   # (N, 384) float32, L2-normalised
        "bm25": bm25,
        "tokenized": tokenized,
        "model_name": args.model,
    }
    with args.output.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[precompute] wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
