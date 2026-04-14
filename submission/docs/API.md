# API Documentation

## Base URL

```
http://localhost:8000
```

## Endpoints

### POST /recommendations

Get personalized recommendations for a single user.

**Request:**
```json
{
  "user_id": "USR0000001",
  "session_context": {
    "device_type": "mobile",
    "time_of_day": "evening",
    "recent_watches": ["CNT000001", "CNT000002"]
  },
  "num_recommendations": 10
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| user_id | string | ✅ | - | User identifier |
| session_context | object | ❌ | mobile/auto | Device and time context |
| num_recommendations | int | ❌ | 10 | Number of recs (1-50) |

**Response:**
```json
{
  "recommendations": [
    {
      "content_id": "CNT003045",
      "title": "Space Odyssey 2024",
      "predicted_score": 0.87,
      "explanation": "Because you watched 'Dark Horizon' and enjoy sci-fi content",
      "genres": ["scifi"],
      "rank": 1,
      "is_exploration": false,
      "exploration_type": null
    }
  ],
  "model_version": "v1.0",
  "latency_ms": 42.3,
  "exploration_count": 2,
  "user_id": "USR0000001",
  "is_cold_start": false,
  "cache_hit": false
}
```

### POST /recommendations/batch

Get recommendations for multiple users in one request.

**Request:**
```json
{
  "user_ids": ["USR0000001", "USR0000002", "USR0000003"],
  "session_context": {
    "device_type": "smart_tv",
    "time_of_day": "evening"
  },
  "num_recommendations": 10
}
```

**Response:**
```json
{
  "results": [
    { "user_id": "USR0000001", "recommendations": [...], ... },
    { "user_id": "USR0000002", "recommendations": [...], ... },
    { "user_id": "USR0000003", "recommendations": [...], ... }
  ],
  "total_latency_ms": 125.6,
  "num_users": 3
}
```

### POST /cache/invalidate

Invalidate cached recommendations for a user (after new watch event).

**Request:**
```json
{
  "user_id": "USR0000001",
  "content_id": "CNT003045"
}
```

### GET /health

Health check and system status.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "num_users": 10000,
  "num_content": 50000,
  "cache_stats": {
    "recommendations": {
      "size": 150,
      "maxsize": 10000,
      "hits": 45,
      "misses": 30,
      "hit_rate": 0.6
    }
  }
}
```

### GET /model/features

Get ranking model feature importance.

**Response:**
```json
{
  "features": [
    {"name": "interaction_cosine_sim", "importance": 1250},
    {"name": "content_popularity", "importance": 980},
    ...
  ],
  "model_version": "v1.0"
}
```

## Edge Cases

| Scenario | Behavior |
|----------|----------|
| Unknown user_id | Returns cold-start recommendations (popularity-based) |
| Missing session_context | Uses defaults (mobile, auto-detected time) |
| num_recommendations > available | Returns what's available |
| Model failure | Falls back to popularity-based recommendations |
| Invalid request body | Returns 422 with validation errors |

## Error Responses

```json
{
  "detail": "Models not loaded yet"
}
```
Status code: 503 (Service Unavailable)
