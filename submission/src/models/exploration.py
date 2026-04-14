"""
Exploration vs. Exploitation module for StreamFlix Recommendation System.

Implements Thompson Sampling to balance:
- Exploitation: High-confidence recommendations (slots 1-8)
- Exploration: Novel/diverse content discovery (slots 9-10)

Tracks exploration metrics: serendipity, exploration rate, genre coverage.
"""

import numpy as np
from typing import Dict, List, Optional, Set, Tuple
import logging

from src.data.embeddings import EmbeddingManager
from src.features.content_features import ContentFeatureExtractor
from src.utils.config import get_config, GENRE_NAMES

logger = logging.getLogger(__name__)


class ExplorationManager:
    """Manages exploration-exploitation balance in recommendations."""
    
    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        content_feature_extractor: ContentFeatureExtractor,
        config: Optional[Dict] = None,
    ):
        """Initialize ExplorationManager.
        
        Args:
            embedding_manager: EmbeddingManager for content similarity.
            content_feature_extractor: ContentFeatureExtractor for metadata.
            config: Configuration dict.
        """
        self.embedding_manager = embedding_manager
        self.content_feature_extractor = content_feature_extractor
        
        config = config or get_config()
        explore_config = config.get("exploration", {})
        self.num_exploitation = explore_config.get("num_exploitation", 8)
        self.num_exploration = explore_config.get("num_exploration", 2)
        
        ts_config = explore_config.get("thompson_sampling", {})
        self.prior_alpha = ts_config.get("prior_alpha", 1.0)
        self.prior_beta = ts_config.get("prior_beta", 1.0)
        
        sources_config = explore_config.get("exploration_sources", {})
        self.genre_explore_n = sources_config.get("genre_exploration", 20)
        self.new_releases_days = sources_config.get("new_releases_days", 30)
        self.new_releases_n = sources_config.get("new_releases_count", 20)
        self.dissimilar_n = sources_config.get("dissimilar_count", 10)
        
        # Thompson Sampling parameters: track success/failure per content
        # Beta(alpha, beta) distribution per item
        self._item_alpha: Dict[str, float] = {}
        self._item_beta: Dict[str, float] = {}
    
    def apply_exploration(
        self,
        ranked_items: List[Tuple[str, float]],
        user_embedding: np.ndarray,
        user_genre_prefs: np.ndarray,
        watched_content_ids: Set[str],
        total_recommendations: int = 10,
    ) -> List[Dict]:
        """Apply exploration to a ranked list of recommendations.
        
        Takes the top exploitation items and adds exploration items.
        
        Args:
            ranked_items: List of (content_id, score) from ranker.
            user_embedding: User embedding for dissimilarity computation.
            user_genre_prefs: User genre preferences (10,).
            watched_content_ids: Set of already-watched content IDs.
            total_recommendations: Total items to return.
        
        Returns:
            List of recommendation dicts with 'content_id', 'score', 
            'is_exploration', 'explanation_type' keys.
        """
        recommendations = []
        
        # Exploitation slots: top items from ranker
        exploitation_n = min(self.num_exploitation, len(ranked_items))
        exploitation_ids = set()
        
        for content_id, score in ranked_items[:exploitation_n]:
            recommendations.append({
                "content_id": content_id,
                "score": float(score),
                "is_exploration": False,
                "exploration_type": None,
            })
            exploitation_ids.add(content_id)
        
        # Exploration slots
        exclude_ids = watched_content_ids | exploitation_ids
        exploration_pool = self._build_exploration_pool(
            user_embedding=user_embedding,
            user_genre_prefs=user_genre_prefs,
            exclude_ids=exclude_ids,
        )
        
        # Apply Thompson Sampling to select from pool
        exploration_items = self._thompson_sample(
            candidates=exploration_pool,
            n=self.num_exploration,
        )
        
        for item in exploration_items:
            recommendations.append(item)
        
        # If we still need more, fill from ranked list
        remaining = total_recommendations - len(recommendations)
        if remaining > 0:
            used_ids = {r["content_id"] for r in recommendations}
            for content_id, score in ranked_items[exploitation_n:]:
                if content_id not in used_ids:
                    recommendations.append({
                        "content_id": content_id,
                        "score": float(score),
                        "is_exploration": False,
                        "exploration_type": None,
                    })
                    if len(recommendations) >= total_recommendations:
                        break
        
        return recommendations[:total_recommendations]
    
    def _build_exploration_pool(
        self,
        user_embedding: np.ndarray,
        user_genre_prefs: np.ndarray,
        exclude_ids: Set[str],
    ) -> List[Dict]:
        """Build a pool of exploration candidates.
        
        Sources:
        1. Under-explored genres (genres user watches least)
        2. New releases
        3. Dissimilar content (serendipity)
        
        Args:
            user_embedding: User embedding.
            user_genre_prefs: User genre preferences.
            exclude_ids: IDs to exclude.
        
        Returns:
            List of candidate dicts with exploration metadata.
        """
        pool = []
        
        # 1. Genre exploration: pick from user's weakest genres
        weak_genre_indices = np.argsort(user_genre_prefs)[:3]
        for genre_idx in weak_genre_indices:
            genre_name = GENRE_NAMES[genre_idx].lower()
            popular_in_genre = (
                self.content_feature_extractor.get_popular_by_genre(
                    genre_name, top_k=self.genre_explore_n
                )
            )
            for cid in popular_in_genre:
                if cid not in exclude_ids:
                    pool.append({
                        "content_id": cid,
                        "score": 0.5,  # Base exploration score
                        "is_exploration": True,
                        "exploration_type": "genre_exploration",
                        "exploration_detail": genre_name,
                    })
        
        # 2. New releases
        catalog = self.content_feature_extractor.content_catalog
        if "added_date" in catalog.columns:
            import pandas as pd
            max_date = pd.to_datetime(catalog["added_date"]).max()
            cutoff = max_date - pd.Timedelta(days=self.new_releases_days)
            new_releases = catalog[
                pd.to_datetime(catalog["added_date"]) >= cutoff
            ].nlargest(self.new_releases_n, "popularity_score")
            
            for cid in new_releases.index:
                if cid not in exclude_ids:
                    pool.append({
                        "content_id": cid,
                        "score": 0.6,
                        "is_exploration": True,
                        "exploration_type": "new_release",
                        "exploration_detail": "recent",
                    })
        
        # 3. Dissimilar content (for serendipity)
        if np.linalg.norm(user_embedding) > 1e-8:
            # Find content with LOWEST similarity to user
            all_sims = self.embedding_manager.normalized_embeddings @ (
                user_embedding / (np.linalg.norm(user_embedding) + 1e-8)
            )
            
            # Get items with moderate dissimilarity (not too different, not too similar)
            # Target: 0.2-0.4 similarity range (somewhat different but not random)
            target_sim = 0.3
            distances_from_target = np.abs(all_sims - target_sim)
            nearest_indices = np.argsort(distances_from_target)[:self.dissimilar_n * 2]
            
            for idx in nearest_indices[:self.dissimilar_n]:
                cid = self.embedding_manager.idx_to_content_id.get(idx)
                if cid and cid not in exclude_ids:
                    pool.append({
                        "content_id": cid,
                        "score": 0.4,
                        "is_exploration": True,
                        "exploration_type": "serendipity",
                        "exploration_detail": "diverse",
                    })
        
        return pool
    
    def _thompson_sample(
        self,
        candidates: List[Dict],
        n: int,
    ) -> List[Dict]:
        """Select exploration items using Thompson Sampling.
        
        Each candidate has a Beta(α, β) distribution. We sample from
        each distribution and pick the top N samples.
        
        Args:
            candidates: List of exploration candidate dicts.
            n: Number of items to select.
        
        Returns:
            List of selected exploration item dicts.
        """
        if not candidates:
            return []
        
        rng = np.random.RandomState()
        
        scored_candidates = []
        for candidate in candidates:
            cid = candidate["content_id"]
            alpha = self._item_alpha.get(cid, self.prior_alpha)
            beta = self._item_beta.get(cid, self.prior_beta)
            
            # Sample from Beta distribution
            thompson_score = rng.beta(alpha, beta)
            scored_candidates.append((thompson_score, candidate))
        
        # Sort by Thompson score and pick top N
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        
        selected = []
        seen_types = set()
        
        for score, candidate in scored_candidates:
            # Ensure diversity: try to pick different exploration types
            exp_type = candidate["exploration_type"]
            if exp_type not in seen_types or len(selected) >= n - 1:
                candidate["score"] = float(score)
                selected.append(candidate)
                seen_types.add(exp_type)
                if len(selected) >= n:
                    break
        
        return selected
    
    def update_feedback(self, content_id: str, was_positive: bool):
        """Update Thompson Sampling parameters based on user feedback.
        
        Args:
            content_id: Content that was recommended.
            was_positive: Whether the user engaged positively.
        """
        if content_id not in self._item_alpha:
            self._item_alpha[content_id] = self.prior_alpha
            self._item_beta[content_id] = self.prior_beta
        
        if was_positive:
            self._item_alpha[content_id] += 1
        else:
            self._item_beta[content_id] += 1
    
    def compute_exploration_metrics(
        self,
        recommendations: List[Dict],
        user_embedding: np.ndarray,
    ) -> Dict[str, float]:
        """Compute exploration-related metrics.
        
        Args:
            recommendations: List of recommendation dicts.
            user_embedding: User embedding for serendipity.
        
        Returns:
            Dict of exploration metrics.
        """
        n_total = len(recommendations)
        n_exploration = sum(1 for r in recommendations if r.get("is_exploration"))
        
        metrics = {
            "exploration_rate": n_exploration / n_total if n_total > 0 else 0.0,
            "exploitation_rate": (n_total - n_exploration) / n_total if n_total > 0 else 0.0,
        }
        
        # Serendipity: average dissimilarity of exploration items
        if n_exploration > 0 and np.linalg.norm(user_embedding) > 1e-8:
            user_norm = user_embedding / np.linalg.norm(user_embedding)
            explore_sims = []
            for rec in recommendations:
                if rec.get("is_exploration"):
                    emb = self.embedding_manager.get_embedding(rec["content_id"])
                    if emb is not None:
                        sim = float(np.dot(emb, user_norm))
                        explore_sims.append(sim)
            
            if explore_sims:
                metrics["serendipity"] = float(1.0 - np.mean(explore_sims))
        
        # Exploration type distribution
        type_counts: Dict[str, int] = {}
        for rec in recommendations:
            if rec.get("is_exploration") and rec.get("exploration_type"):
                t = rec["exploration_type"]
                type_counts[t] = type_counts.get(t, 0) + 1
        metrics["exploration_type_distribution"] = type_counts
        
        return metrics
