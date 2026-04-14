"""
FastAPI application for StreamFlix Real-Time Recommendation System.

Serves real-time recommendations via REST API with:
- Single user recommendations
- Batch recommendations
- Cache management
- Health checks
- Request logging

All models and data are loaded at startup for fast inference.
"""

import os
import sys
import time
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Set
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config import get_config, GENRE_NAMES, TIME_OF_DAY_BINS
from src.data.preprocessing import DataLoader
from src.data.embeddings import EmbeddingManager
from src.features.user_features import UserFeatureExtractor
from src.features.content_features import ContentFeatureExtractor
from src.features.interaction_features import InteractionFeatureExtractor
from src.models.candidate_generation import (
    CollaborativeFilter, ContentBasedRetriever,
    PopularityRetriever, CandidateGenerator,
)
from src.models.ranking_model import RankingModel
from src.models.exploration import ExplorationManager
from src.api.explainability import ExplanationGenerator
from src.api.cache import RecommendationCache

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Pydantic Models for API Request/Response
# ──────────────────────────────────────────────

class SessionContext(BaseModel):
    """Session context for contextual recommendations."""
    device_type: str = Field(default="mobile", description="User's device type")
    time_of_day: str = Field(default="evening", description="Time of day category")
    recent_watches: List[str] = Field(
        default_factory=list,
        description="Content IDs recently watched in this session"
    )


class RecommendationRequest(BaseModel):
    """Request body for single-user recommendations."""
    user_id: str = Field(..., description="User identifier")
    session_context: Optional[SessionContext] = Field(
        default=None, description="Optional session context"
    )
    num_recommendations: int = Field(
        default=10, ge=1, le=50, description="Number of recommendations"
    )


class BatchRecommendationRequest(BaseModel):
    """Request body for batch recommendations."""
    user_ids: List[str] = Field(..., description="List of user identifiers")
    session_context: Optional[SessionContext] = None
    num_recommendations: int = Field(default=10, ge=1, le=50)


class RecommendationItem(BaseModel):
    """A single recommendation in the response."""
    content_id: str
    title: str
    predicted_score: float
    explanation: str
    genres: List[str]
    rank: int
    is_exploration: bool = False
    exploration_type: Optional[str] = None


class RecommendationResponse(BaseModel):
    """Response for recommendation requests."""
    recommendations: List[RecommendationItem]
    model_version: str = "v1.0"
    latency_ms: float
    exploration_count: int
    user_id: str
    is_cold_start: bool = False
    cache_hit: bool = False


class BatchRecommendationResponse(BaseModel):
    """Response for batch recommendation requests."""
    results: List[RecommendationResponse]
    total_latency_ms: float
    num_users: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    num_users: int
    num_content: int
    cache_stats: Dict


class CacheInvalidateRequest(BaseModel):
    """Request to invalidate cache for a user."""
    user_id: str
    content_id: Optional[str] = None


# ──────────────────────────────────────────────
# Global state (loaded at startup)
# ──────────────────────────────────────────────

class AppState:
    """Holds all loaded models and data."""
    data_loader: Optional[DataLoader] = None
    embedding_manager: Optional[EmbeddingManager] = None
    user_feature_ext: Optional[UserFeatureExtractor] = None
    content_feature_ext: Optional[ContentFeatureExtractor] = None
    interaction_ext: Optional[InteractionFeatureExtractor] = None
    candidate_generator: Optional[CandidateGenerator] = None
    ranking_model: Optional[RankingModel] = None
    exploration_manager: Optional[ExplorationManager] = None
    explanation_generator: Optional[ExplanationGenerator] = None
    cache: Optional[RecommendationCache] = None
    is_loaded: bool = False
    model_version: str = "v1.0"


state = AppState()


def load_models():
    """Load all models and data into memory."""
    logger.info("Loading models and data...")
    start_time = time.time()
    
    config = get_config()
    
    # 1. Load data
    state.data_loader = DataLoader(config)
    state.data_loader.load_all()
    logger.info("Data loaded successfully")
    
    # 2. Set up embedding manager
    state.embedding_manager = EmbeddingManager(
        content_embeddings=state.data_loader.content_embeddings,
        content_id_to_idx=state.data_loader.content_id_to_idx,
        idx_to_content_id=state.data_loader.idx_to_content_id,
    )
    logger.info("Embedding manager initialized")
    
    # 3. Feature extractors
    state.user_feature_ext = UserFeatureExtractor(
        user_profiles=state.data_loader.user_profiles,
        viewing_history=state.data_loader.viewing_history,
        embedding_manager=state.embedding_manager,
        user_id_to_idx=state.data_loader.user_id_to_idx,
    )
    state.user_feature_ext.compute_all_user_embeddings()
    logger.info("User feature extractor initialized + embeddings computed")
    
    state.content_feature_ext = ContentFeatureExtractor(
        content_catalog=state.data_loader.content_catalog,
        content_id_to_idx=state.data_loader.content_id_to_idx,
    )
    logger.info("Content feature extractor initialized")
    
    state.interaction_ext = InteractionFeatureExtractor()
    
    # 4. Collaborative Filter
    cf_model = CollaborativeFilter(
        n_factors=config["candidate_generation"]["als"]["factors"],
        regularization=config["candidate_generation"]["als"]["regularization"],
        iterations=config["candidate_generation"]["als"]["iterations"],
        alpha=config["candidate_generation"]["als"]["alpha"],
    )
    
    # Check for pre-trained model
    models_dir = os.path.join(PROJECT_ROOT, config["data"]["models_dir"])
    user_factors_path = os.path.join(models_dir, "als_user_factors.npy")
    item_factors_path = os.path.join(models_dir, "als_item_factors.npy")
    
    if os.path.exists(user_factors_path) and os.path.exists(item_factors_path):
        cf_model.load(user_factors_path, item_factors_path)
        logger.info("Loaded pre-trained ALS model")
    else:
        interaction_matrix = state.data_loader.build_interaction_matrix()
        cf_model.fit(interaction_matrix)
        os.makedirs(models_dir, exist_ok=True)
        cf_model.save(user_factors_path, item_factors_path)
        logger.info("Trained and saved ALS model")
    
    # 5. Candidate Generator
    cb_retriever = ContentBasedRetriever(state.embedding_manager)
    pop_retriever = PopularityRetriever(state.data_loader.content_catalog)
    
    state.candidate_generator = CandidateGenerator(
        cf_model=cf_model,
        cb_retriever=cb_retriever,
        popularity_retriever=pop_retriever,
        embedding_manager=state.embedding_manager,
        user_id_to_idx=state.data_loader.user_id_to_idx,
        content_id_to_idx=state.data_loader.content_id_to_idx,
        idx_to_content_id=state.data_loader.idx_to_content_id,
        config=config,
    )
    logger.info("Candidate generator initialized")
    
    # 6. Ranking Model
    state.ranking_model = RankingModel(config)
    ranking_path = os.path.join(models_dir, "ranking_model.pkl")
    
    if os.path.exists(ranking_path):
        state.ranking_model.load(ranking_path)
        logger.info("Loaded pre-trained ranking model")
    else:
        logger.warning("No pre-trained ranking model found. Will use candidate scores only.")
    
    # 7. Exploration Manager
    state.exploration_manager = ExplorationManager(
        embedding_manager=state.embedding_manager,
        content_feature_extractor=state.content_feature_ext,
        config=config,
    )
    
    # 8. Explanation Generator
    state.explanation_generator = ExplanationGenerator(
        content_feature_extractor=state.content_feature_ext,
        embedding_manager=state.embedding_manager,
        feature_importances=state.ranking_model.feature_importances,
    )
    
    # 9. Cache
    api_config = config.get("api", {})
    state.cache = RecommendationCache(
        rec_cache_size=api_config.get("cache_maxsize", 10000),
        rec_ttl=api_config.get("cache_ttl_seconds", 300),
    )
    
    state.is_loaded = True
    elapsed = time.time() - start_time
    logger.info(f"All models loaded in {elapsed:.1f}s")


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    load_models()
    yield
    logger.info("Shutting down...")


app = FastAPI(
    title="StreamFlix Recommendation API",
    description=(
        "Real-time, contextual recommendation system for StreamFlix. "
        "Provides personalized content recommendations with explainability, "
        "exploration-exploitation balancing, and cold-start handling."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _derive_time_of_day() -> str:
    """Get current time of day category."""
    hour = datetime.now().hour
    if 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 17:
        return "afternoon"
    elif 17 <= hour < 22:
        return "evening"
    return "night"


def _get_user_watched_set(user_id: str) -> Set[str]:
    """Get set of content IDs the user has already watched."""
    history = state.data_loader.get_user_watch_history(user_id)
    if len(history) == 0:
        return set()
    return set(history["content_id"].values)


def _get_user_watch_list(user_id: str, max_items: int = 20) -> List[str]:
    """Get ordered list of user's recently watched content IDs."""
    history = state.data_loader.get_user_watch_history(user_id)
    if len(history) == 0:
        return []
    return history["content_id"].head(max_items).tolist()


def _generate_recommendations(
    user_id: str,
    session_context: Optional[SessionContext],
    num_recommendations: int,
) -> RecommendationResponse:
    """Core recommendation logic for a single user.
    
    Pipeline:
    1. Check cache
    2. Extract user features
    3. Generate candidates (500)
    4. Rank candidates
    5. Apply exploration
    6. Generate explanations
    7. Cache and return
    """
    start_time = time.time()
    
    # Resolve context
    if session_context is None:
        session_context = SessionContext(
            device_type="mobile",
            time_of_day=_derive_time_of_day(),
        )
    
    # Check cache
    context_key = f"{session_context.device_type}:{session_context.time_of_day}"
    cached = state.cache.get_recommendations(user_id, context_key)
    if cached is not None and len(cached) >= num_recommendations:
        latency = (time.time() - start_time) * 1000
        return RecommendationResponse(
            recommendations=cached[:num_recommendations],
            model_version=state.model_version,
            latency_ms=round(latency, 2),
            exploration_count=sum(1 for r in cached[:num_recommendations] 
                                if isinstance(r, dict) and r.get("is_exploration")),
            user_id=user_id,
            cache_hit=True,
        )
    
    # Determine cold start
    is_cold_start = False
    if user_id in state.data_loader.user_id_to_idx:
        user_idx = state.data_loader.user_id_to_idx[user_id]
        if user_id in state.user_feature_ext.user_profiles.index:
            is_cold_start = bool(
                state.user_feature_ext.user_profiles.loc[user_id, "is_cold_start"]
            )
    else:
        is_cold_start = True
    
    # Get user data
    user_embedding = state.user_feature_ext.get_user_embedding(user_id)
    user_genre_prefs = state.user_feature_ext.get_genre_preferences(user_id)
    user_features = state.user_feature_ext.extract_feature_vector(user_id)
    user_temporal = state.user_feature_ext.get_temporal_pattern(user_id)
    watched_set = _get_user_watched_set(user_id)
    watch_list = _get_user_watch_list(user_id)
    
    # Update with session context
    if session_context.recent_watches:
        watched_set.update(session_context.recent_watches)
    
    # ─── Stage 1: Candidate Generation ───
    candidates = state.candidate_generator.generate(
        user_id=user_id,
        user_embedding=user_embedding,
        user_genre_prefs=user_genre_prefs,
        watched_content_ids=watched_set,
        is_cold_start=is_cold_start,
    )
    
    if not candidates:
        # Fallback: return global popular items
        latency = (time.time() - start_time) * 1000
        return _fallback_response(user_id, num_recommendations, latency)
    
    candidate_ids = [c["content_id"] for c in candidates]
    
    # ─── Stage 2: Ranking ───
    if state.ranking_model.model is not None:
        ranked = state.ranking_model.rank_candidates(
            candidate_content_ids=candidate_ids,
            user_features=user_features,
            user_embedding=user_embedding,
            user_genre_prefs=user_genre_prefs,
            user_temporal_pattern=user_temporal,
            content_feature_extractor=state.content_feature_ext,
            embedding_manager=state.embedding_manager,
            interaction_extractor=state.interaction_ext,
            time_of_day=session_context.time_of_day,
            device_type=session_context.device_type,
        )
    else:
        # No ranking model: use candidate scores
        ranked = [(c["content_id"], c["score"]) for c in candidates]
    
    # ─── Stage 3: Exploration ───
    final_recs = state.exploration_manager.apply_exploration(
        ranked_items=ranked,
        user_embedding=user_embedding,
        user_genre_prefs=user_genre_prefs,
        watched_content_ids=watched_set,
        total_recommendations=num_recommendations,
    )
    
    # ─── Stage 4: Explanations ───
    # Build candidate source map
    candidate_sources = {c["content_id"]: c.get("sources", []) for c in candidates}
    
    for rec in final_recs:
        rec["sources"] = candidate_sources.get(rec["content_id"], [])
    
    explanations = state.explanation_generator.generate_batch_explanations(
        recommendations=final_recs,
        user_genre_prefs=user_genre_prefs,
        user_watch_history=watch_list,
        time_of_day=session_context.time_of_day,
        device_type=session_context.device_type,
    )
    
    # ─── Build Response ───
    rec_items = []
    for i, (rec, explanation) in enumerate(zip(final_recs, explanations)):
        metadata = state.content_feature_ext.get_content_metadata(rec["content_id"])
        rec_items.append(RecommendationItem(
            content_id=rec["content_id"],
            title=metadata.get("title", "Unknown"),
            predicted_score=round(float(rec["score"]), 4),
            explanation=explanation,
            genres=[metadata.get("genre", "unknown")],
            rank=i + 1,
            is_exploration=rec.get("is_exploration", False),
            exploration_type=rec.get("exploration_type"),
        ))
    
    latency = (time.time() - start_time) * 1000
    exploration_count = sum(1 for r in rec_items if r.is_exploration)
    
    response = RecommendationResponse(
        recommendations=rec_items,
        model_version=state.model_version,
        latency_ms=round(latency, 2),
        exploration_count=exploration_count,
        user_id=user_id,
        is_cold_start=is_cold_start,
        cache_hit=False,
    )
    
    # Cache the result
    state.cache.set_recommendations(user_id, context_key, rec_items)
    
    # Log request
    _log_request(user_id, latency, len(candidates), exploration_count, is_cold_start)
    
    return response


def _fallback_response(
    user_id: str, num_recommendations: int, latency_ms: float
) -> RecommendationResponse:
    """Generate fallback popularity-based recommendations."""
    from src.models.candidate_generation import PopularityRetriever
    
    pop = PopularityRetriever(state.data_loader.content_catalog)
    popular_items = pop.recommend(top_k=num_recommendations)
    
    rec_items = []
    for i, (content_id, score) in enumerate(popular_items[:num_recommendations]):
        metadata = state.content_feature_ext.get_content_metadata(content_id)
        rec_items.append(RecommendationItem(
            content_id=content_id,
            title=metadata.get("title", "Unknown"),
            predicted_score=round(float(score), 4),
            explanation="Trending on StreamFlix — popular among all viewers",
            genres=[metadata.get("genre", "unknown")],
            rank=i + 1,
            is_exploration=False,
        ))
    
    return RecommendationResponse(
        recommendations=rec_items,
        model_version=state.model_version,
        latency_ms=round(latency_ms, 2),
        exploration_count=0,
        user_id=user_id,
        is_cold_start=True,
        cache_hit=False,
    )


def _log_request(
    user_id: str, latency_ms: float, num_candidates: int,
    exploration_count: int, is_cold_start: bool
):
    """Log recommendation request for offline analysis."""
    config = get_config()
    log_file = config.get("api", {}).get("log_file", "logs/api_requests.jsonl")
    log_dir = os.path.dirname(os.path.join(PROJECT_ROOT, log_file))
    os.makedirs(log_dir, exist_ok=True)
    
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "user_id": user_id,
        "latency_ms": round(latency_ms, 2),
        "num_candidates": num_candidates,
        "exploration_count": exploration_count,
        "is_cold_start": is_cold_start,
        "model_version": state.model_version,
    }
    
    try:
        with open(os.path.join(PROJECT_ROOT, log_file), "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write log: {e}")


# ──────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────

@app.post(
    "/recommendations",
    response_model=RecommendationResponse,
    summary="Get personalized recommendations",
    description="Returns personalized recommendations for a single user with explanations.",
)
async def get_recommendations(request: RecommendationRequest):
    """Get personalized recommendations for a user."""
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    try:
        response = _generate_recommendations(
            user_id=request.user_id,
            session_context=request.session_context,
            num_recommendations=request.num_recommendations,
        )
        return response
    except Exception as e:
        logger.error(f"Recommendation error for {request.user_id}: {e}", exc_info=True)
        # Fallback
        return _fallback_response(request.user_id, request.num_recommendations, 0)


@app.post(
    "/recommendations/batch",
    response_model=BatchRecommendationResponse,
    summary="Get batch recommendations",
    description="Returns recommendations for multiple users in one request.",
)
async def get_batch_recommendations(request: BatchRecommendationRequest):
    """Get recommendations for multiple users."""
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    config = get_config()
    max_batch = config.get("api", {}).get("max_batch_size", 50)
    
    if len(request.user_ids) > max_batch:
        raise HTTPException(
            status_code=400,
            detail=f"Max batch size is {max_batch}. Got {len(request.user_ids)}.",
        )
    
    start_time = time.time()
    results = []
    
    for user_id in request.user_ids:
        try:
            response = _generate_recommendations(
                user_id=user_id,
                session_context=request.session_context,
                num_recommendations=request.num_recommendations,
            )
            results.append(response)
        except Exception as e:
            logger.error(f"Batch error for {user_id}: {e}")
            results.append(_fallback_response(user_id, request.num_recommendations, 0))
    
    total_latency = (time.time() - start_time) * 1000
    
    return BatchRecommendationResponse(
        results=results,
        total_latency_ms=round(total_latency, 2),
        num_users=len(request.user_ids),
    )


@app.post(
    "/cache/invalidate",
    summary="Invalidate user cache",
    description="Invalidate cached recommendations after a new watch event.",
)
async def invalidate_cache(request: CacheInvalidateRequest):
    """Invalidate cache for a user after new watch."""
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    state.cache.invalidate_user(request.user_id)
    return {"status": "ok", "user_id": request.user_id, "message": "Cache invalidated"}


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check if the API is ready and models are loaded.",
)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if state.is_loaded else "loading",
        model_loaded=state.is_loaded,
        num_users=len(state.data_loader.user_id_to_idx) if state.data_loader else 0,
        num_content=len(state.data_loader.content_id_to_idx) if state.data_loader else 0,
        cache_stats=state.cache.stats() if state.cache else {},
    )


@app.get(
    "/model/features",
    summary="Get feature importance",
    description="Returns the top features used by the ranking model.",
)
async def get_feature_importance():
    """Get ranking model feature importance."""
    if not state.is_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded yet")
    
    if state.ranking_model and state.ranking_model.feature_importances:
        top_features = state.ranking_model.get_top_features(n=20)
        return {
            "features": [
                {"name": name, "importance": imp} 
                for name, imp in top_features
            ],
            "model_version": state.model_version,
        }
    
    return {"features": [], "message": "No trained ranking model available"}


# ──────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    config = get_config()
    api_config = config.get("api", {})
    
    uvicorn.run(
        "src.api.app:app",
        host=api_config.get("host", "0.0.0.0"),
        port=api_config.get("port", 8000),
        reload=False,
        workers=1,
    )
