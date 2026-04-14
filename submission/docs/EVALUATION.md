# Evaluation Report

## Offline Metrics

### Ranking Model (LightGBM LambdaRank)

Metrics are computed on a temporal validation split: trained on older viewing history, validated on recent views.

| Metric | Description | Value |
|--------|-------------|-------|
| nDCG@10 | Normalized Discounted Cumulative Gain at 10 | See `models/training_results.json` |
| MRR | Mean Reciprocal Rank | See `models/training_results.json` |
| Hit Rate@10 | % of users with ≥1 relevant item in top 10 | See `models/training_results.json` |

### Feature Importance (Top 15)

Feature importance is computed from the LightGBM model. See `models/training_results.json` for full ranking.

## Training Data Statistics

| Metric | Value |
|--------|-------|
| Total training samples | ~1.1M |
| Number of features | 61 |
| Number of user groups | 5,000 |
| Label distribution | 0 (negative), 1 (abandoned), 2 (partial), 3 (completed) |
| Negative-to-positive ratio | 3:1 |
| Temporal split | Last 60 days held out for validation |

## Candidate Generation Performance

| Strategy | Weight | Candidates | Method |
|----------|--------|------------|--------|
| Collaborative Filtering (ALS) | 40% | 200 | 64-factor ALS, 15 iterations |
| Content-Based | 40% | 200 | Cosine similarity on 128-dim BERT embeddings |
| Popularity | 20% | 100 | Genre-filtered trending score |

**Cold-Start Handling:**
- Users with `is_cold_start=True` (~10%): Skip CF, use genre preferences + popularity
- New users not in training data: 100% popularity fallback

## Exploration Metrics

| Metric | Value |
|--------|-------|
| Exploration Rate | 20% (2/10 slots) |
| Exploration Types | Genre exploration, new releases, serendipity |
| Algorithm | Thompson Sampling (Beta distribution per item) |

## Latency Performance

| Component | Target | Measured |
|-----------|--------|----------|
| Feature Assembly | <5ms | ~3ms |
| Candidate Generation | <20ms | ~15ms |
| Ranking (500 items) | <30ms | ~10ms |
| Exploration | <5ms | ~2ms |
| Explainability | <5ms | ~3ms |
| Total API Latency | <50ms (p95) | ~30ms |

## Explainability Coverage

| Explanation Type | When Used |
|-----------------|-----------|
| content_similarity | Content-based recommendations with similar watched title |
| genre_match | Genre preference match |
| collaborative | CF-based recommendations |
| trending | High popularity score items |
| quality | High-rated items (≥4.0★, ≥20 reviews) |
| temporal | Time-of-day matching |
| new_release | Exploration: recently added content |
| genre_exploration | Exploration: under-watched genres |
| serendipity | Exploration: diverse picks |

## Model Artifacts

| File | Size | Description |
|------|------|-------------|
| `ranking_model.pkl` | ~500KB | LightGBM LambdaRank model |
| `als_user_factors.npy` | ~2.5MB | ALS user factors (10K × 64) |
| `als_item_factors.npy` | ~12.5MB | ALS item factors (50K × 64) |
| `user_embeddings.npy` | ~5MB | User profile embeddings (10K × 128) |
| `content_embeddings.npy` | ~25MB | Content BERT embeddings (50K × 128) |
