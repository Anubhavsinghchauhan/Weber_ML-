"""
Two-Stage Candidate Generation for StreamFlix Recommendation System.

Implements three retrieval strategies:
1. Collaborative Filtering (ALS matrix factorization)
2. Content-Based (embedding similarity)
3. Popularity-Based (genre-filtered trending)

Handles cold-start users and merges candidates with source weighting.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from typing import Dict, List, Optional, Set, Tuple
import logging
import time
import joblib

try:
    from implicit.als import AlternatingLeastSquares
    HAS_IMPLICIT = True
except ImportError:
    HAS_IMPLICIT = False

from sklearn.decomposition import TruncatedSVD

from src.data.embeddings import EmbeddingManager
from src.utils.config import get_config, GENRE_COLUMNS, GENRE_NAMES

logger = logging.getLogger(__name__)


class CollaborativeFilter:
    """Collaborative Filtering using ALS or SVD matrix factorization."""
    
    def __init__(self, n_factors: int = 64, regularization: float = 0.1,
                 iterations: int = 15, alpha: float = 40.0):
        """Initialize Collaborative Filter.
        
        Args:
            n_factors: Number of latent factors.
            regularization: L2 regularization parameter.
            iterations: Number of ALS iterations.
            alpha: Confidence scaling factor for implicit feedback.
        """
        self.n_factors = n_factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        self._model = None
        self._is_fitted = False
    
    def fit(self, interaction_matrix: sparse.csr_matrix):
        """Train the collaborative filtering model.
        
        Args:
            interaction_matrix: User-item interaction matrix (N_users x N_items).
                              Values are completion_rate.
        """
        logger.info(
            f"Training CF model on matrix of shape {interaction_matrix.shape} "
            f"with {interaction_matrix.nnz} interactions"
        )
        start_time = time.time()
        
        if HAS_IMPLICIT:
            self._model = AlternatingLeastSquares(
                factors=self.n_factors,
                regularization=self.regularization,
                iterations=self.iterations,
                alpha=self.alpha,
                random_state=42,
            )
            # implicit expects items x users for item-item
            self._model.fit(interaction_matrix)
            self.user_factors = self._model.user_factors
            self.item_factors = self._model.item_factors
        else:
            # Fallback to SVD
            logger.warning("implicit not found, falling back to TruncatedSVD")
            svd = TruncatedSVD(
                n_components=self.n_factors, random_state=42
            )
            user_factors = svd.fit_transform(interaction_matrix)
            item_factors = svd.components_.T
            
            self.user_factors = user_factors.astype(np.float32)
            self.item_factors = item_factors.astype(np.float32)
        
        self._is_fitted = True
        elapsed = time.time() - start_time
        logger.info(
            f"CF model trained in {elapsed:.2f}s. "
            f"User factors: {self.user_factors.shape}, "
            f"Item factors: {self.item_factors.shape}"
        )
    
    def recommend(
        self, 
        user_idx: int, 
        top_k: int = 200,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Get top-K recommendations for a user.
        
        Args:
            user_idx: User index in the interaction matrix.
            top_k: Number of candidates to return.
            exclude_items: Set of item indices to exclude.
        
        Returns:
            List of (item_idx, score) tuples, sorted by score descending.
        """
        if not self._is_fitted:
            return []
        
        if user_idx >= len(self.user_factors):
            return []
        
        # Score all items
        scores = self.user_factors[user_idx] @ self.item_factors.T
        
        if exclude_items:
            for idx in exclude_items:
                if idx < len(scores):
                    scores[idx] = -float("inf")
        
        # Get top indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
    
    def save(self, user_factors_path: str, item_factors_path: str):
        """Save model factors to disk."""
        if self.user_factors is not None:
            np.save(user_factors_path, self.user_factors)
        if self.item_factors is not None:
            np.save(item_factors_path, self.item_factors)
    
    def load(self, user_factors_path: str, item_factors_path: str):
        """Load model factors from disk."""
        self.user_factors = np.load(user_factors_path)
        self.item_factors = np.load(item_factors_path)
        self._is_fitted = True


class ContentBasedRetriever:
    """Content-Based retrieval using embedding similarity."""
    
    def __init__(self, embedding_manager: EmbeddingManager):
        """Initialize Content-Based Retriever.
        
        Args:
            embedding_manager: EmbeddingManager with content embeddings.
        """
        self.embedding_manager = embedding_manager
    
    def recommend(
        self,
        user_embedding: np.ndarray,
        top_k: int = 200,
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Get top-K content items most similar to user profile.
        
        Args:
            user_embedding: User embedding vector (D,).
            top_k: Number of candidates to return.
            exclude_ids: Set of content_ids to exclude.
        
        Returns:
            List of (content_id, similarity_score) tuples.
        """
        return self.embedding_manager.find_similar(
            query_embedding=user_embedding,
            top_k=top_k,
            exclude_ids=exclude_ids,
        )


class PopularityRetriever:
    """Popularity-based retrieval with genre filtering."""
    
    def __init__(self, content_catalog: pd.DataFrame):
        """Initialize Popularity Retriever.
        
        Args:
            content_catalog: Content catalog DataFrame.
        """
        self.content_catalog = content_catalog.copy()
        
        # Pre-compute recency boost
        if "added_date" in self.content_catalog.columns:
            max_date = pd.to_datetime(self.content_catalog["added_date"]).max()
            days_old = (max_date - pd.to_datetime(self.content_catalog["added_date"])).dt.days
            self.content_catalog["recency_boost"] = np.exp(-days_old / 90.0)
        else:
            self.content_catalog["recency_boost"] = 1.0
        
        # Combined score
        self.content_catalog["trending_score"] = (
            self.content_catalog["popularity_score"] * 
            self.content_catalog["recency_boost"]
        )
    
    def recommend(
        self,
        top_k: int = 100,
        genre_filter: Optional[List[str]] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Get popular content, optionally filtered by genre.
        
        Args:
            top_k: Number of candidates to return.
            genre_filter: List of genre names to filter by.
            exclude_ids: Set of content_ids to exclude.
        
        Returns:
            List of (content_id, trending_score) tuples.
        """
        df = self.content_catalog
        
        # Apply genre filter
        if genre_filter:
            genre_mapping = {
                "action": "pref_action", "drama": "pref_drama",
                "comedy": "pref_comedy", "thriller": "pref_thriller",
                "sci-fi": "pref_scifi", "scifi": "pref_scifi",
                "documentary": "pref_documentary", "horror": "pref_horror",
                "animation": "pref_animation", "romance": "pref_romance",
                "fantasy": "pref_fantasy",
            }
            
            mask = pd.Series(False, index=df.index)
            for genre in genre_filter:
                col = genre_mapping.get(genre.lower())
                if col and col in df.columns:
                    mask |= (df[col] > 0)
                else:
                    mask |= (df["genre"].str.lower() == genre.lower())
            
            df = df[mask]
        
        # Exclude already-watched
        if exclude_ids:
            df = df[~df["content_id"].isin(exclude_ids)]
        
        # Sort by trending score
        df = df.nlargest(top_k, "trending_score")
        
        return [
            (row["content_id"], float(row["trending_score"]))
            for _, row in df.iterrows()
        ]


class CandidateGenerator:
    """Two-stage candidate generation pipeline.
    
    Combines collaborative filtering, content-based, and popularity-based
    retrieval strategies to generate 500 candidates from 50K items.
    """
    
    def __init__(
        self,
        cf_model: CollaborativeFilter,
        cb_retriever: ContentBasedRetriever,
        popularity_retriever: PopularityRetriever,
        embedding_manager: EmbeddingManager,
        user_id_to_idx: Dict[str, int],
        content_id_to_idx: Dict[str, int],
        idx_to_content_id: Dict[int, str],
        config: Optional[Dict] = None,
    ):
        """Initialize CandidateGenerator.
        
        Args:
            cf_model: Trained collaborative filtering model.
            cb_retriever: Content-based retriever.
            popularity_retriever: Popularity-based retriever.
            embedding_manager: EmbeddingManager.
            user_id_to_idx: User ID to index mapping.
            content_id_to_idx: Content ID to index mapping.
            idx_to_content_id: Index to content ID mapping.
            config: Configuration dict.
        """
        self.cf_model = cf_model
        self.cb_retriever = cb_retriever
        self.popularity_retriever = popularity_retriever
        self.embedding_manager = embedding_manager
        self.user_id_to_idx = user_id_to_idx
        self.content_id_to_idx = content_id_to_idx
        self.idx_to_content_id = idx_to_content_id
        
        config = config or get_config()
        cg_config = config.get("candidate_generation", {})
        self.num_candidates = cg_config.get("num_candidates", 500)
        self.cf_weight = cg_config.get("collaborative_weight", 0.4)
        self.cb_weight = cg_config.get("content_based_weight", 0.4)
        self.pop_weight = cg_config.get("popularity_weight", 0.2)
    
    def generate(
        self,
        user_id: str,
        user_embedding: np.ndarray,
        user_genre_prefs: np.ndarray,
        watched_content_ids: Set[str],
        is_cold_start: bool = False,
    ) -> List[Dict]:
        """Generate candidate items for a user.
        
        Args:
            user_id: User identifier.
            user_embedding: User embedding vector.
            user_genre_prefs: User genre preference vector (10,).
            watched_content_ids: Set of already-watched content IDs.
            is_cold_start: Whether user is cold-start.
        
        Returns:
            List of dicts with 'content_id', 'score', 'source' keys.
            Up to self.num_candidates items.
        """
        start_time = time.time()
        candidates: Dict[str, Dict] = {}
        
        # Get user's top genres for filtering
        top_genre_indices = np.argsort(user_genre_prefs)[::-1][:3]
        top_genres = [GENRE_NAMES[i].lower() for i in top_genre_indices]
        
        if is_cold_start or user_id not in self.user_id_to_idx:
            # Cold start: skip collaborative filtering
            self._add_popularity_candidates(
                candidates, top_genres, watched_content_ids, n=300
            )
            self._add_content_based_candidates(
                candidates, user_embedding, watched_content_ids, n=200
            )
        else:
            # Full pipeline
            self._add_cf_candidates(
                candidates, user_id, watched_content_ids, n=200
            )
            self._add_content_based_candidates(
                candidates, user_embedding, watched_content_ids, n=200
            )
            self._add_popularity_candidates(
                candidates, top_genres, watched_content_ids, n=100
            )
        
        # Sort by weighted score and trim
        result = sorted(
            candidates.values(), 
            key=lambda x: x["score"], 
            reverse=True
        )[:self.num_candidates]
        
        elapsed = (time.time() - start_time) * 1000
        logger.info(
            f"Generated {len(result)} candidates for {user_id} "
            f"in {elapsed:.1f}ms (cold_start={is_cold_start})"
        )
        
        return result
    
    def _add_cf_candidates(
        self,
        candidates: Dict[str, Dict],
        user_id: str,
        exclude_ids: Set[str],
        n: int = 200,
    ):
        """Add collaborative filtering candidates."""
        user_idx = self.user_id_to_idx.get(user_id)
        if user_idx is None:
            return
        
        exclude_indices = {
            self.content_id_to_idx[cid]
            for cid in exclude_ids
            if cid in self.content_id_to_idx
        }
        
        cf_results = self.cf_model.recommend(
            user_idx=user_idx, top_k=n, exclude_items=exclude_indices
        )
        
        for item_idx, score in cf_results:
            content_id = self.idx_to_content_id.get(item_idx)
            if content_id and content_id not in exclude_ids:
                if content_id in candidates:
                    # Boost score for multi-source items
                    candidates[content_id]["score"] += score * self.cf_weight
                    candidates[content_id]["sources"].append("collaborative")
                else:
                    candidates[content_id] = {
                        "content_id": content_id,
                        "score": score * self.cf_weight,
                        "sources": ["collaborative"],
                    }
    
    def _add_content_based_candidates(
        self,
        candidates: Dict[str, Dict],
        user_embedding: np.ndarray,
        exclude_ids: Set[str],
        n: int = 200,
    ):
        """Add content-based candidates."""
        cb_results = self.cb_retriever.recommend(
            user_embedding=user_embedding,
            top_k=n,
            exclude_ids=exclude_ids,
        )
        
        for content_id, score in cb_results:
            if content_id not in exclude_ids:
                if content_id in candidates:
                    candidates[content_id]["score"] += score * self.cb_weight
                    candidates[content_id]["sources"].append("content_based")
                else:
                    candidates[content_id] = {
                        "content_id": content_id,
                        "score": score * self.cb_weight,
                        "sources": ["content_based"],
                    }
    
    def _add_popularity_candidates(
        self,
        candidates: Dict[str, Dict],
        genre_filter: List[str],
        exclude_ids: Set[str],
        n: int = 100,
    ):
        """Add popularity-based candidates."""
        pop_results = self.popularity_retriever.recommend(
            top_k=n,
            genre_filter=genre_filter,
            exclude_ids=exclude_ids,
        )
        
        for content_id, score in pop_results:
            if content_id not in exclude_ids:
                if content_id in candidates:
                    candidates[content_id]["score"] += score * self.pop_weight
                    candidates[content_id]["sources"].append("popularity")
                else:
                    candidates[content_id] = {
                        "content_id": content_id,
                        "score": score * self.pop_weight,
                        "sources": ["popularity"],
                    }
