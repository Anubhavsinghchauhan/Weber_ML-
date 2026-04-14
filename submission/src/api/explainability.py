"""
Explainability module for StreamFlix Recommendation System.

Generates natural language explanations for each recommendation
using template-based generation with feature importance signals.

Explanation types:
- Collaborative: "Users with similar taste enjoyed this"
- Content-based: "Because you watched X, Y, Z"
- Genre-based: "Recommended for fans of [genre]"
- Trending: "Popular among viewers this week"
- Temporal: "Great for evening watching"
- Quality: "Highly rated content"
- Exploration: "Something different to discover"
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

from src.features.content_features import ContentFeatureExtractor
from src.data.embeddings import EmbeddingManager
from src.utils.config import GENRE_NAMES

logger = logging.getLogger(__name__)


# Explanation templates with placeholders
EXPLANATION_TEMPLATES = {
    "content_similarity": [
        "Because you watched '{similar_title}' and enjoy {genre} content",
        "Similar to '{similar_title}' which you completed — a {genre} {content_type}",
        "If you liked '{similar_title}', you'll enjoy this {genre} {content_type}",
    ],
    "genre_match": [
        "Recommended for fans of {genre} — matches your viewing preferences",
        "A top-rated {genre} pick based on your taste profile",
        "Right up your alley: {genre} content you haven't seen yet",
    ],
    "collaborative": [
        "Viewers with similar taste also enjoyed this {genre} {content_type}",
        "Popular among users who share your viewing preferences",
        "Recommended based on what similar viewers watched and loved",
    ],
    "trending": [
        "Trending now with a {rating}★ rating from {num_reviews} reviews",
        "Popular this week — {rating}★ rated {genre} {content_type}",
        "Highly watched: a {genre} {content_type} that's trending",
    ],
    "quality": [
        "Highly rated {genre} {content_type} — {rating}★ from {num_reviews} reviews",
        "A critically acclaimed {genre} title with {rating}★ rating",
        "Top-rated: {rating}★ {genre} {content_type} loved by viewers",
    ],
    "temporal": [
        "Great pick for {time_of_day} watching on your {device}",
        "Perfect for your {time_of_day} session — a {genre} {content_type}",
    ],
    "new_release": [
        "New on StreamFlix: a {genre} {content_type} just added to the catalog",
        "Recently added {genre} {content_type} — be among the first to watch",
        "Fresh content alert: new {genre} {content_type} available now",
    ],
    "genre_exploration": [
        "Explore {genre}: discover something outside your usual picks",
        "Broaden your horizons with this {genre} {content_type}",
        "Try something new: a highly rated {genre} title you might enjoy",
    ],
    "serendipity": [
        "A surprising pick: this {genre} {content_type} has delighted many viewers",
        "Something different: step outside your comfort zone with this {rating}★ pick",
        "An unexpected gem — {genre} {content_type} worth discovering",
    ],
}


class ExplanationGenerator:
    """Generates natural language explanations for recommendations."""
    
    def __init__(
        self,
        content_feature_extractor: ContentFeatureExtractor,
        embedding_manager: EmbeddingManager,
        feature_importances: Optional[Dict[str, float]] = None,
    ):
        """Initialize ExplanationGenerator.
        
        Args:
            content_feature_extractor: Content feature extractor for metadata.
            embedding_manager: EmbeddingManager for finding similar titles.
            feature_importances: Feature importance dict from ranking model.
        """
        self.content_feature_extractor = content_feature_extractor
        self.embedding_manager = embedding_manager
        self.feature_importances = feature_importances or {}
    
    def generate_explanation(
        self,
        content_id: str,
        user_genre_prefs: np.ndarray,
        user_watch_history: List[str],
        source: Optional[str] = None,
        is_exploration: bool = False,
        exploration_type: Optional[str] = None,
        time_of_day: str = "evening",
        device_type: str = "mobile",
    ) -> str:
        """Generate an explanation for a single recommendation.
        
        Args:
            content_id: Recommended content ID.
            user_genre_prefs: User genre preferences (10,).
            user_watch_history: List of recently watched content IDs.
            source: Source of the recommendation (collaborative, content_based, etc.).
            is_exploration: Whether this is an exploration item.
            exploration_type: Type of exploration (genre, new_release, serendipity).
            time_of_day: Current time of day.
            device_type: Current device type.
        
        Returns:
            Natural language explanation string.
        """
        # Get content metadata
        metadata = self.content_feature_extractor.get_content_metadata(content_id)
        content_embedding = self.embedding_manager.get_embedding(content_id)
        
        # Build template variables
        template_vars = {
            "genre": metadata.get("genre", "").capitalize(),
            "content_type": metadata.get("content_type", "title"),
            "rating": f"{metadata.get('avg_rating', 0):.1f}",
            "num_reviews": metadata.get("num_reviews", 0),
            "time_of_day": time_of_day,
            "device": device_type.replace("_", " "),
            "title": metadata.get("title", "Unknown"),
        }
        
        # Find most similar watched item for content-based explanations
        similar_title = self._find_most_similar_watched(
            content_embedding, user_watch_history
        )
        if similar_title:
            template_vars["similar_title"] = similar_title
        
        # Determine explanation type
        explanation_type = self._determine_explanation_type(
            source=source,
            is_exploration=is_exploration,
            exploration_type=exploration_type,
            user_genre_prefs=user_genre_prefs,
            content_metadata=metadata,
            has_similar_title=similar_title is not None,
        )
        
        # Select and fill template
        templates = EXPLANATION_TEMPLATES.get(explanation_type, 
                                              EXPLANATION_TEMPLATES["genre_match"])
        
        rng = np.random.RandomState(hash(content_id) % (2**31))
        template = templates[rng.randint(len(templates))]
        
        try:
            explanation = template.format(**template_vars)
        except KeyError:
            # Fallback to simpler template
            explanation = f"Recommended {template_vars['genre']} {template_vars['content_type']} based on your viewing preferences"
        
        return explanation
    
    def _determine_explanation_type(
        self,
        source: Optional[str],
        is_exploration: bool,
        exploration_type: Optional[str],
        user_genre_prefs: np.ndarray,
        content_metadata: Dict,
        has_similar_title: bool,
    ) -> str:
        """Determine the best explanation type for a recommendation.
        
        Args:
            source: Recommendation source.
            is_exploration: Whether this is an exploration item.
            exploration_type: Type of exploration.
            user_genre_prefs: User genre preferences.
            content_metadata: Content metadata dict.
            has_similar_title: Whether a similar watched title was found.
        
        Returns:
            Explanation type string.
        """
        # Exploration items get exploration-specific explanations
        if is_exploration:
            if exploration_type == "new_release":
                return "new_release"
            elif exploration_type == "genre_exploration":
                return "genre_exploration"
            elif exploration_type == "serendipity":
                return "serendipity"
        
        # Content-based with a specific similar title
        if has_similar_title and source in ("content_based", None):
            return "content_similarity"
        
        # Collaborative filtering
        if source == "collaborative":
            return "collaborative"
        
        # High rating
        rating = content_metadata.get("avg_rating", 0)
        num_reviews = content_metadata.get("num_reviews", 0)
        if rating >= 4.0 and num_reviews >= 20:
            return "quality"
        
        # High popularity
        pop = content_metadata.get("popularity_score", 0)
        if pop >= 15:
            return "trending"
        
        # Default to genre match
        return "genre_match"
    
    def _find_most_similar_watched(
        self,
        content_embedding: Optional[np.ndarray],
        user_watch_history: List[str],
        max_history: int = 10,
    ) -> Optional[str]:
        """Find the most similar previously-watched title.
        
        Args:
            content_embedding: Embedding of the recommended content.
            user_watch_history: List of watched content IDs.
            max_history: Max history items to search.
        
        Returns:
            Title of the most similar watched item, or None.
        """
        if content_embedding is None or not user_watch_history:
            return None
        
        best_sim = -1
        best_title = None
        
        for cid in user_watch_history[:max_history]:
            watched_emb = self.embedding_manager.get_embedding(cid)
            if watched_emb is not None:
                sim = self.embedding_manager.cosine_similarity(
                    content_embedding, watched_emb
                )
                if sim > best_sim:
                    best_sim = sim
                    best_title = self.content_feature_extractor.get_content_metadata(
                        cid
                    ).get("title", "Unknown")
        
        # Only return if reasonably similar
        if best_sim > 0.3:
            return best_title
        return None
    
    def generate_batch_explanations(
        self,
        recommendations: List[Dict],
        user_genre_prefs: np.ndarray,
        user_watch_history: List[str],
        time_of_day: str = "evening",
        device_type: str = "mobile",
    ) -> List[str]:
        """Generate explanations for a batch of recommendations.
        
        Args:
            recommendations: List of recommendation dicts.
            user_genre_prefs: User genre preferences.
            user_watch_history: User's watched content IDs.
            time_of_day: Current time of day.
            device_type: Current device.
        
        Returns:
            List of explanation strings.
        """
        explanations = []
        
        for rec in recommendations:
            sources = rec.get("sources", [])
            primary_source = sources[0] if sources else None
            
            explanation = self.generate_explanation(
                content_id=rec["content_id"],
                user_genre_prefs=user_genre_prefs,
                user_watch_history=user_watch_history,
                source=primary_source,
                is_exploration=rec.get("is_exploration", False),
                exploration_type=rec.get("exploration_type"),
                time_of_day=time_of_day,
                device_type=device_type,
            )
            explanations.append(explanation)
        
        return explanations
