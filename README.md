# HERALD v6 — Intelligent Candidate Discovery & Ranking

> **Redrob AI × India Runs Hackathon — Track 01: Intelligent Candidate Discovery**
>
> Given a job description for a *Senior AI Engineer — Founding Team* at Redrob AI and a pool of ~100K candidates with rich profile data + 23 behavioral signals from the Redrob platform, rank the top 100 candidates that a recruiter should actually reach out to.

---

## Table of Contents

- [The Challenge](#the-challenge)
- [Our Key Insight](#our-key-insight)
- [Architecture](#architecture)
  - [Phase 1: Precompute (offline, one-time)](#phase-1-precompute-offline-one-time)
  - [Phase 2: Rank (online, ≤90s)](#phase-2-rank-online-90s)
  - [Scoring Pipeline](#scoring-pipeline)
  - [Honeypot Gate](#honeypot-gate)
  - [Soft Modifiers](#soft-modifiers)
  - [Hidden Gem Detection (Bonus)](#hidden-gem-detection-bonus)
  - [Explainable Reasoning (7 templates)](#explainable-reasoning-7-templates)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Output Format](#output-format)
- [Design Decisions & Trade-offs](#design-decisions--trade-offs)
- [Validation](#validation)

---

## The Challenge

The job description isn't a standard keyword-matching exercise. Redrob's JD explicitly warns:

> *"The right answer is not 'find candidates whose skills section contains the most AI keywords.' That's a trap we've explicitly built into the dataset."*

The JD asks for:
- **Deep technical depth** in embeddings, retrieval, ranking, LLMs — but specifically **production experience**, not just keyword lists
- A **"shipper" not a "researcher"** — someone who deployed to real users, not just published papers
- **Disqualifiers** that override all other signals: pure-research backgrounds, consulting-only careers, title-chasers, framework enthusiasts
- **Behavioral realism** — a perfect-on-paper candidate who hasn't logged in for 6 months is "not actually available"

This means a naive keyword-counting approach will rank Marketing Managers with stuffed skill lists above actual ML Engineers who shipped recommendation systems at scale. Our system is purpose-built to avoid this trap.

---

## Our Key Insight

**Career authenticity should be the primary signal, not skill keywords.**

A candidate's *title trajectory*, *production deployment history*, and *company pedigree* are far harder to fake than a skills list. Our system makes **Career Authenticity the single highest-weighted component (30%)** — functioning as the primary anti-keyword-stuffing defense.

We then layer on ontology-based skill matching, JD-aware hybrid retrieval (BM25 + semantic embeddings with Reciprocal Rank Fusion), all 23 Redrob behavioral signals, a honeypot detection gate, and apply temporal decay, notice-period penalties, and location adjustments as soft modifiers.

---

## Architecture

**HERALD** = **H**ybrid **E**mbedding, **R**anking, **A**nd **L**atent-signal **D**iscovery

The pipeline runs in two phases:

### Phase 1: Precompute (offline, one-time)

`precompute.py` loads all 100K candidates, builds a text representation per candidate (title + summary + career descriptions + skill names), encodes with `sentence-transformers/all-MiniLM-L6-v2` (384-dim, L2-normalized), and builds a `BM25Okapi` index on the same tokenized texts. Saves everything to a single pickle file (~2GB).

**Runtime:** ~8–15 minutes depending on hardware (uses MPS on Apple Silicon, CUDA if available).

### Phase 2: Rank (online, ≤90s)

`rank.py` loads the precomputed pickle, embeds the JD text once, and:

1. **Retrieval**: Computes cosine similarity (`embeddings @ jd_embed`) and BM25 scores against the JD. Fuses with Reciprocal Rank Fusion: `score = 0.60/(60+rank_embed) + 0.40/(60+rank_bm25)`. Min-max normalizes to [0,1].
2. **Pool narrowing**: Takes top 5,000 candidates by retrieval signal.
3. **Honeypot gate**: Flags fraudulent profiles (≥2 flags → forced score 0.15).
4. **Multi-signal scoring**: Computes 6 weighted sub-scores + soft modifiers for each candidate in the pool.
5. **Sort + output**: Deterministic sort with tie-breaking (full float precision → retrieval_signal → career_authenticity → candidate_id). Outputs top 100 to CSV.

**Runtime:** ~30–60 seconds.

### Scoring Pipeline

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        HERALD v6 SCORING PIPELINE                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  Career Authenticity ─────────────────────── weight: 0.30      │    │
│  │    ├── Title Score (30%)     → 3-tier mapping + disqualifiers   │    │
│  │    ├── Production Score (35%) → weighted signal detection       │    │
│  │    └── Company Score (35%)   → AI/India/Consulting matrix      │    │
│  │    └── HARD PENALTIES: disqualifier × 0.20, consulting × 0.45  │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  Skill Alignment ────────────────────────── weight: 0.25       │    │
│  │    ├── 4-Group Ontology Matching (required_score)               │    │
│  │    ├── Advanced AI Skills Bonus (+0.15 max)                     │    │
│  │    ├── Redrob Assessment Bonus (+0.10 max)                      │    │
│  │    └── GitHub Bonus (+0.05 max)                                 │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  Retrieval Signal ───────────────────────── weight: 0.20       │    │
│  │    └── BM25 + Semantic RRF (JD-driven, not keyword counting)   │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  Behavioral Intent ──────────────────────── weight: 0.15       │    │
│  │    ├── Recency decay (25%)   → exp(-days/60)                    │    │
│  │    ├── Open-to-work (20%)    → 1.0 if true, 0.2 if false       │    │
│  │    ├── Applications (15%)    → min(apps_30d / 5, 1.0)           │    │
│  │    ├── Response rate (15%)   → direct value                     │    │
│  │    ├── Response time (10%)   → exp(-hours/48)                   │    │
│  │    ├── Engagement (10%)      → ICR + OAR + saved_by_recruiters  │    │
│  │    └── Platform presence (5%) → completeness + verifications    │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  Experience Fit ─────────────────────────── weight: 0.07       │    │
│  │    └── Gaussian(μ=7yr, σ=2.5) + range bonus + junior/sr penalty │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  Profile Quality ───────────────────────── weight: 0.03        │    │
│  │    └── Completeness + GitHub + verifications + certifications    │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              │                                          │
│                     raw_score = Σ(weight × score)                       │
│                              │                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  SOFT MODIFIERS (applied sequentially)                          │    │
│  │    1. India location boost (+0.015) + preferred city (+0.020)    │    │
│  │    2. Notice penalty: >60d → ×0.87, >30d → ×0.93               │    │
│  │    3. Willing to relocate (+0.010)                               │    │
│  │    4. Temporal decay: × (0.70 + 0.30 × exp(-days/60))           │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│                              │                                          │
│                         final_score                                     │
│                              │                                          │
│           Sort (full float precision) → Top 100 → CSV                   │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  HONEYPOT GATE (applied before scoring, on retrieval pool)      │    │
│  │    3 fraud flags; ≥2 triggers → forced score 0.15               │    │
│  ├─────────────────────────────────────────────────────────────────┤    │
│  │  BONUS: Hidden Gem Detection                                    │    │
│  │    High skill + career but <10 views/30d = underexposed          │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Honeypot Gate

Applied to the top-5000 retrieval pool **before** final scoring. Three fraud-detection rules:

| Flag | Condition |
|------|-----------|
| **Expert overflow** | `expert_skills > max(3, yoe / 2.5)` — too many "expert" skills for years of experience |
| **Inflated title** | Title contains "staff" or "principal" with `yoe < 8` |
| **Domain overreach** | Expert skills span 4+ unrelated domains (NLP + CV + Speech + ML systems) |

If **≥2 flags trigger**, `final_score` is forced to `0.15` regardless of other signals. No override by soft modifiers.

### Soft Modifiers

Applied **sequentially after** the raw weighted sum. Additive first (subject to decay), multiplicative last:

| Modifier | Type | Details |
|----------|------|---------|
| India location | Additive | +0.015 for India-based candidates |
| Preferred city | Additive | +0.020 for Pune, Noida, Delhi, Gurgaon, Hyderabad, Mumbai, Bangalore |
| Notice period | Multiplicative | >60 days → ×0.87; >30d → ×0.93 |
| Willing to relocate | Additive | +0.010 |
| Temporal decay | Multiplicative | `score × (0.70 + 0.30 × exp(-days/60))` |

**Important**: Scores are NOT clipped to 1.0 after soft modifiers — full float precision is preserved through sorting to avoid artificial ties at the top of the ranking (where NDCG@10 is decided). Rounding to 4 decimal places happens only in CSV output.

### Hidden Gem Detection (Bonus)

Identifies **underexposed but highly qualified** candidates that recruiters might miss:

- `skill_alignment > 0.60` AND `career_authenticity > 0.55` AND `behavioral_intent > 0.50`
- `profile_views_30d < 10` (low visibility = hidden)
- NOT already in top 100

Gem score: `0.35 × skill + 0.30 × career + 0.20 × behavioral + 0.15 × invisibility`

### Explainable Reasoning (7 templates)

Every ranked candidate gets a human-readable reasoning string with **structurally different** templates selected by condition:

| Template | Trigger Condition | Lead Element |
|----------|-------------------|--------------|
| `honeypot` | ≥2 honeypot flags | Flag names, forced score |
| `weak_career_leading` | `career_authenticity < 0.40` | Title/background mismatch |
| `notice_leading` | `notice_period_days > 60` | Start-date risk |
| `inactive_leading` | `days_since_active > 120` | Availability risk |
| `consulting_direct` | Consulting-only background | JD disqualifier |
| `top_with_gaps` | Rank ≤10, ≤2 skill groups | Rank + missing groups caveat |
| `top_strong_match` | Rank ≤10, 3+ skill groups | Company + skills + activity |
| `balanced` | Default fallback | Balanced summary |

Every template references only fields that actually exist on the candidate and includes at least one concrete number (years, %, days).

---

## Project Structure

```
candidate_ranking_project/
├── precompute.py              # Phase 1: build embeddings + BM25 index (offline)
├── rank.py                     # Phase 2: full ranking pipeline (online, ≤90s)
├── components/
│   ├── __init__.py
│   ├── retrieval.py             # BM25 + semantic RRF fusion (JD-aware)
│   ├── career_scorer.py         # Career authenticity (30% weight)
│   ├── skill_scorer.py          # 4-group ontology skill alignment (25%)
│   ├── behavioral_scorer.py     # 23 Redrob behavioral signals (15%)
│   ├── experience_scorer.py     # Gaussian experience fit (7%)
│   ├── profile_scorer.py        # Profile quality tie-breaker (3%)
│   ├── honeypot_detector.py     # Fraud-pattern detection gate
│   ├── soft_modifiers.py        # Location/notice/relocate/temporal decay
│   ├── reasoning.py             # 7-template reasoning engine
│   └── hidden_gems.py           # Underexposed candidate detection (bonus)
├── data/
│   └── jd_text.txt              # Full job description (read by rank.py)
├── requirements.txt
├── README.md                    # This file
└── output/
    ├── team_xxx.csv             # Main submission (100 candidates)
    └── hidden_gems.csv          # Bonus: underexposed candidates
```

---

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

Dependencies: `sentence-transformers>=2.7.0`, `rank-bm25>=0.2.2`, `numpy>=1.26.0`, `tqdm>=4.66.0`, `scikit-learn>=1.4.0`, `pandas>=2.0.0`, `PyYAML>=6.0`.

### Step 1: Precompute embeddings & BM25 index (one-time, ~8–15 min)

```bash
python precompute.py \
    --candidates test_data/candidates.jsonl \
    --output output/precomputed.pkl
```

This encodes all 100K candidates with `all-MiniLM-L6-v2` (384-dim) and builds a BM25Okapi index. Produces a ~2GB pickle file. Only needs to run once.

### Step 2: Run the ranking pipeline (≤90s)

```bash
python rank.py \
    --candidates test_data/candidates.jsonl \
    --precomputed output/precomputed.pkl \
    --jd data/jd_text.txt \
    --output output/team_xxx.csv \
    --gems output/hidden_gems.csv
```

This loads the precomputed index, embeds the JD, retrieves the top 5000 by RRF fusion, applies the honeypot gate, scores all sub-signals, and outputs the top 100.

### All CLI Arguments

**`precompute.py`:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--candidates` | Yes | — | Path to `candidates.jsonl` |
| `--output` | Yes | — | Path to write `precomputed.pkl` |
| `--model` | No | `sentence-transformers/all-MiniLM-L6-v2` | Sentence-transformers model ID |

**`rank.py`:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--candidates` | Yes | — | Path to `candidates.jsonl` |
| `--precomputed` | Yes | — | Path to `precomputed.pkl` from Phase 1 |
| `--jd` | Yes | — | Path to `jd_text.txt` |
| `--output` | Yes | — | Path to write submission CSV |
| `--gems` | No | None | Path to write hidden gems CSV |
| `--pool-size` | No | 5000 | Retrieval pool size |

---

## Output Format

**Main submission (`team_xxx.csv`):**

```csv
candidate_id,rank,score,reasoning
CAND_XXXXXXX,1,0.7886,"Senior AI Engineer at Apple, 5.9yr XP; all 4 JD skill groups matched; ..."
CAND_XXXXXXX,2,0.7581,"Senior Machine Learning Engineer at Zomato, 7.2yr XP; ..."
```

| Column | Format | Description |
|--------|--------|-------------|
| `candidate_id` | `CAND_XXXXXXX` | Unique 7-digit candidate ID |
| `rank` | 1–100 | Unique ascending rank |
| `score` | 0.0000–1.0000+ | Final composite score (non-increasing order) |
| `reasoning` | Free text | Human-readable justification |

**Hidden gems (`hidden_gems.csv`):**

```csv
candidate_id,hidden_gem_score,current_title,yoe,skill_alignment,career_authenticity,views_30d,reason
```

---

## Design Decisions & Trade-offs

### Why Career Authenticity at 30%?

The JD explicitly lists disqualifiers: consulting-only, pure-research, title-chasers, framework enthusiasts. A system that doesn't encode these priors will fall into the keyword-stuffing trap. We made this the highest-weighted component because **it's the most fraud-resistant signal** — you can stuff your skills list, but you can't fake a career history at Swiggy shipping recommendation systems.

### Why Real Retrieval instead of Keyword Counting?

The original implementation used `min(ai_skills_count / 10, 1.0)` as the retrieval signal — which was JD-independent and redundant with skill_alignment, meaning keyword-stuffing controlled ~45% of the total score. Our BM25 + semantic retrieval is genuinely JD-aware: it embeds the actual JD text and measures semantic similarity, ensuring the retrieval signal is orthogonal to the ontology-based skill alignment.

### Why 4 Skill Groups instead of Keyword Counting?

The JD says candidates need: (1) embeddings/retrieval experience, (2) NLP/LLM depth, (3) ranking/evaluation skills, (4) strong Python. Counting total AI keywords conflates these dimensions. A candidate with 20 NLP keywords but zero retrieval experience shouldn't score the same as one with balanced coverage across all 4 areas.

### Why Multiplicative Temporal Decay?

Additive penalties treat a "slightly inactive excellent candidate" the same as a "slightly inactive mediocre candidate." Multiplicative decay preserves the relative ordering within quality tiers while compressing inactive candidates toward zero. The floor of 0.70 ensures we don't completely eliminate candidates who might still respond.

### Why No Score Clipping?

Soft modifiers can push scores slightly above 1.0 (up to ~1.045). We deliberately preserve this full precision for sorting so that multiple strong candidates don't collapse to identical `1.0000` scores and get arbitrarily ordered by candidate_id. Rounding to 4 decimal places happens only in the CSV output.

### Title Disqualifier with ML/AI Carve-out

Substring matching for disqualifier titles (e.g., "operations manager", "project manager") could false-positive on titles like "MLOps Operations Manager" or "Technical Project Manager — ML Platform". Before applying the disqualifier collapse, we check for strong ML/AI signals in the title. If present, the candidate is routed through normal tiered title scoring instead.

---

## Validation

The submission passes the official validation script (`validate_submission.py`):

```bash
python validate_submission.py output/team_xxx.csv
# → "Submission is valid."
```

Checks:
- Correct CSV format with header: `candidate_id,rank,score,reasoning`
- Exactly 100 data rows + 1 header
- Valid candidate IDs in `CAND_XXXXXXX` format
- Unique ranks 1–100
- Scores in non-increasing order
- Tie-breaking by `candidate_id` ascending when scores are equal to 4 decimal places

---

## Dependencies

| Dependency | Version | Purpose |
|------------|---------|---------|
| Python | ≥ 3.9 | Runtime |
| `sentence-transformers` | ≥ 2.7.0 | Semantic embeddings (all-MiniLM-L6-v2) |
| `rank-bm25` | ≥ 0.2.2 | BM25Okapi lexical retrieval |
| `numpy` | ≥ 1.26.0 | Numerical operations |
| `scikit-learn` | ≥ 1.4.0 | Dependency for sentence-transformers |
| `tqdm` | ≥ 4.66.0 | Progress bars during precompute |
| `pandas` | ≥ 2.0.0 | Data utilities |
| `PyYAML` | ≥ 6.0 | Configuration |
