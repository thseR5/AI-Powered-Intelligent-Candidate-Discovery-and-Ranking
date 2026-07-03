"""
Skill Alignment Component (HERALD).
Weight: 0.25. 4-group ontology match + advanced-skill / assessment / GitHub bonuses.
"""

from typing import List, Dict, Any, Set


# --- 4 skill groups derived from the JD -------------------------------------

GROUP_1_EMBEDDINGS_RETRIEVAL = {
    "faiss", "pinecone", "weaviate", "qdrant", "milvus", "chroma", "redis vector",
    "opensearch", "elasticsearch", "opensearch knn",
    "semantic search", "dense retrieval", "bi-encoder", "ann",
    "approximate nearest neighbor", "vector index", "hnsw", "ivf",
    "embedding search", "knn search",
    "sentence-transformers", "bge", "e5", "openai embeddings", "cohere embeddings",
    "embedding model", "text embedding", "dense embedding",
    "hybrid search", "bm25", "sparse retrieval", "late interaction", "colbert",
}

GROUP_2_LLM_NLP = {
    "llm", "large language model", "nlp", "bert", "roberta", "gpt", "t5",
    "transformers", "hugging face", "fine-tuning", "finetuning", "qlora", "lora",
    "peft", "rag", "retrieval augmented generation", "instruction tuning",
    "text classification", "named entity recognition", "ner",
    "question answering", "text generation", "summarization",
    "sentence-transformers", "semantic similarity", "zero-shot", "few-shot",
    "prompt engineering", "langchain", "llamaindex", "openai api",
}

GROUP_3_RANKING_EVALUATION = {
    "ranking", "learning to rank", "ltr", "lambdamart", "xgboost ranking",
    "ndcg", "mrr", "map", "mean average precision", "precision@k",
    "reranking", "cross-encoder", "pointwise", "pairwise", "listwise",
    "a/b testing", "a/b test", "evaluation framework", "offline evaluation",
    "online evaluation", "relevance judgement", "click-through rate", "ctr",
    "recommendation system", "collaborative filtering", "matrix factorization",
    "retrieval quality", "retrieval metrics",
}

GROUP_4_PYTHON = {
    "python", "pyspark", "pytorch", "tensorflow", "keras", "scikit-learn",
    "pandas", "numpy", "fastapi", "flask", "sqlalchemy", "asyncio",
}

SKILL_GROUPS = [
    GROUP_1_EMBEDDINGS_RETRIEVAL,
    GROUP_2_LLM_NLP,
    GROUP_3_RANKING_EVALUATION,
    GROUP_4_PYTHON,
]

GROUP_NAMES = [
    "embeddings/retrieval",
    "llm/nlp",
    "ranking/eval",
    "python",
]

ADVANCED_AI_KEYWORDS = {
    "embedding", "faiss", "llm", "bert", "transformer",
    "rag", "vector", "ranking", "retrieval", "nlp", "fine-tun",
}

ASSESSMENT_KEYWORDS = {"nlp", "ml", "ai", "python", "deep"}


def _skill_text(skills: List[Dict[str, Any]]) -> str:
    return " ".join(s.get("name", "").lower() for s in skills if s.get("name"))


def get_matched_groups(skills: List[Dict[str, Any]]) -> List[str]:
    text = _skill_text(skills)
    matched = []
    for i, group in enumerate(SKILL_GROUPS):
        if any(kw in text for kw in group):
            matched.append(GROUP_NAMES[i])
    return matched


def compute_skill_alignment(candidate: dict) -> float:
    """Skill alignment (0.25 weight in final score)."""
    skills = candidate.get("skills", []) or []
    if not skills:
        return 0.0

    text = _skill_text(skills)

    # 4-group required coverage.
    groups_matched = sum(1 for g in SKILL_GROUPS if any(kw in text for kw in g))
    required_score = groups_matched / 4.0

    # Advanced / expert AI skills bonus.
    advanced_ai = 0
    for s in skills:
        prof = (s.get("proficiency", "") or "").lower()
        name = (s.get("name", "") or "").lower()
        if prof in ("advanced", "expert") and any(k in name for k in ADVANCED_AI_KEYWORDS):
            advanced_ai += 1
    advanced_bonus = min(advanced_ai / 5.0, 1.0) * 0.15

    # Redrob skill-assessment bonus.
    assessments = (candidate.get("redrob_signals", {}) or {}).get("skill_assessment_scores", {}) or {}
    ai_assess = [
        v for k, v in assessments.items()
        if any(kw in k.lower() for kw in ASSESSMENT_KEYWORDS)
    ]
    assessment_bonus = (sum(ai_assess) / len(ai_assess) / 100.0) * 0.10 if ai_assess else 0.0

    # GitHub bonus.
    gh = (candidate.get("redrob_signals", {}) or {}).get("github_activity_score", -1)
    github_bonus = (gh / 100.0) * 0.05 if gh >= 0 else 0.0

    return min(required_score + advanced_bonus + assessment_bonus + github_bonus, 1.0)
