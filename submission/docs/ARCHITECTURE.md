# System Architecture

## High-Level Overview

The StreamFlix Recommendation System follows a **two-stage retrieval-and-ranking** architecture, the industry standard used by Netflix, YouTube, Airbnb, and LinkedIn.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                        ONLINE SERVING PATH                        │
│                                                                    │
│  Request ──► Cache ──► Candidate Generation ──► Ranking ──► Output │
│              Check     (ALS + CB + Pop)        (LightGBM)          │
│               │                │                    │               │
│               ▼                ▼                    ▼               │
│         LRU+TTL Cache    500 candidates      Top 10 ranked        │
│                                                    │               │
│                                          Exploration Layer         │
│                                          (Thompson Sampling)       │
│                                                    │               │
│                                          Explainability            │
│                                          (Template-based)          │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│                       OFFLINE TRAINING PATH                       │
│                                                                    │
│  Raw Data ──► Preprocessing ──► Feature Engineering ──► Training   │
│                                                                    │
│  Models produced:                                                  │
│  • ALS user/item factors (als_user_factors.npy, als_item_factors)  │
│  • User embeddings (user_embeddings.npy)                           │
│  • LightGBM ranker (ranking_model.pkl)                             │
└──────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Data Layer (`src/data/`)
- **preprocessing.py**: Loads CSV files, parses dates, handles missing values, builds sparse interaction matrix
- **embeddings.py**: Manages 50K × 128 BERT content embeddings, provides cosine similarity search, PCA compression

### 2. Feature Engineering (`src/features/`)
- **user_features.py** (25 features): Genre preferences, temporal patterns, behavioral stats, cold-start flag
- **content_features.py** (24 features): Genre encoding, popularity, quality, recency, content type
- **interaction_features.py** (12 features): User-content similarity, genre overlap, time/device context

### 3. Candidate Generation (`src/models/candidate_generation.py`)

Three retrieval strategies combined:

| Strategy | Weight | Items | Method |
|----------|--------|-------|--------|
| Collaborative Filtering | 40% | 200 | ALS matrix factorization (implicit library) |
| Content-Based | 40% | 200 | Cosine similarity on BERT embeddings |
| Popularity | 20% | 100 | Genre-filtered trending scores |

**Cold-start handling**: Users with <5 watches skip CF and use 60% content-based + 40% popularity.

### 4. Ranking Model (`src/models/ranking_model.py`)

- LightGBM with LambdaRank objective
- 61 features = 25 user + 24 content + 12 interaction
- Labels: 0 (negative), 1 (abandoned), 2 (partial), 3 (completed)
- Temporal validation: train on older data, validate on recent

### 5. Exploration (`src/models/exploration.py`)

- Slots 1-8: Exploitation (highest ranked items)
- Slots 9-10: Thompson Sampling from exploration pool
- Pool sources: under-explored genres, new releases, dissimilar content
- Each candidate modeled as Beta(α, β) distribution

### 6. API (`src/api/`)

- **app.py**: FastAPI with async endpoints, model loading at startup, request logging
- **cache.py**: Thread-safe LRU cache with TTL (5 min default), per-user invalidation
- **explainability.py**: 9 explanation types, template-based, references actual user history

## Data Flow

1. **Request arrives** → validate + extract context
2. **Cache check** → return if hit
3. **Feature extraction** → user features (in-memory lookup) + contextual features (computed)
4. **Candidate generation** → 3 parallel retrievals, merge + dedup → 500 candidates
5. **Ranking** → assemble 61-feature vectors for 500 items, batch LightGBM predict → sorted
6. **Exploration** → replace slots 9-10 with Thompson Sampling picks
7. **Explanation** → map features → explanation type → fill template
8. **Cache store** → cache result, return JSON

## Scalability Considerations

| Component | Current (10K users) | Production (5M users) |
|-----------|--------------------|-----------------------|
| User data | In-memory dict | Redis / Feature Store (Feast) |
| Embeddings | NumPy array | FAISS / Milvus |
| Cache | functools LRU | Redis cluster |
| Model serving | Single process | Model server (Triton / TorchServe) |
| Logging | JSON file | Kafka + data lake |
