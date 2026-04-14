"""
Interaction and contextual feature engineering for StreamFlix.

Computes features that depend on the combination of user + content + context:
- User-content cosine similarity
- Genre overlap score
- Temporal match
- Contextual features (time of day, device)
- Source feature (how user discovered content)
"""

import numpy as np
from typing import Dict, List, Optional

from src.utils.config import GENRE_COLUMNS, DEVICE_TYPES, TIME_OF_DAY_BINS


class InteractionFeatureExtractor:
    """Extracts interaction-level and contextual features."""
    
    def __init__(self):
        """Initialize InteractionFeatureExtractor."""
        self._device_map = {d: i for i, d in enumerate(DEVICE_TYPES)}
        self._tod_map = {t: i for i, t in enumerate(TIME_OF_DAY_BINS)}
    
    def compute_user_content_similarity(
        self,
        user_embedding: np.ndarray,
        content_embedding: np.ndarray,
    ) -> float:
        """Compute cosine similarity between user and content embeddings.
        
        Args:
            user_embedding: User embedding vector (D,).
            content_embedding: Content embedding vector (D,).
        
        Returns:
            Cosine similarity in [-1, 1].
        """
        norm_u = np.linalg.norm(user_embedding)
        norm_c = np.linalg.norm(content_embedding)
        if norm_u < 1e-8 or norm_c < 1e-8:
            return 0.0
        return float(np.dot(user_embedding, content_embedding) / (norm_u * norm_c))
    
    def compute_genre_overlap(
        self,
        user_genre_prefs: np.ndarray,
        content_genre_vector: np.ndarray,
    ) -> float:
        """Compute genre overlap score between user preferences and content genre.
        
        Uses dot product of user preference distribution and content genre one-hot.
        
        Args:
            user_genre_prefs: User genre preference vector (10,).
            content_genre_vector: Content genre one-hot vector (10,).
        
        Returns:
            Genre overlap score (higher = better match).
        """
        return float(np.dot(user_genre_prefs, content_genre_vector))
    
    def compute_temporal_match(
        self,
        user_temporal_pattern: np.ndarray,
        current_time_of_day: str,
        content_genre: Optional[str] = None,
        user_genre_by_time: Optional[Dict] = None,
    ) -> float:
        """Compute temporal match score.
        
        Measures how well the recommendation timing matches the user's
        typical watching pattern.
        
        Args:
            user_temporal_pattern: User's time-of-day distribution (4,).
            current_time_of_day: Current time category string.
            content_genre: Genre of the content.
            user_genre_by_time: Optional historical genre-by-time data.
        
        Returns:
            Temporal match score in [0, 1].
        """
        tod_idx = self._tod_map.get(current_time_of_day, 2)
        return float(user_temporal_pattern[tod_idx])
    
    def encode_device(self, device_type: str) -> np.ndarray:
        """One-hot encode device type.
        
        Args:
            device_type: Device type string.
        
        Returns:
            5-dim one-hot vector.
        """
        encoding = np.zeros(len(DEVICE_TYPES), dtype=np.float32)
        idx = self._device_map.get(device_type.lower(), 0)
        encoding[idx] = 1.0
        return encoding
    
    def encode_time_of_day(self, time_of_day: str) -> np.ndarray:
        """One-hot encode time of day.
        
        Args:
            time_of_day: Time category string.
        
        Returns:
            4-dim one-hot vector.
        """
        encoding = np.zeros(len(TIME_OF_DAY_BINS), dtype=np.float32)
        idx = self._tod_map.get(time_of_day.lower(), 2)
        encoding[idx] = 1.0
        return encoding
    
    def encode_source(self, source: str) -> np.ndarray:
        """One-hot encode recommendation source.
        
        Args:
            source: Source string (browse, search, recommendation, etc.).
        
        Returns:
            3-dim one-hot vector [browse, search, recommendation].
        """
        sources = ["browse", "search", "recommendation"]
        encoding = np.zeros(len(sources), dtype=np.float32)
        src = source.lower() if isinstance(source, str) else "browse"
        if src in sources:
            encoding[sources.index(src)] = 1.0
        else:
            encoding[0] = 1.0  # default to browse
        return encoding
    
    def extract_interaction_features(
        self,
        user_embedding: np.ndarray,
        content_embedding: np.ndarray,
        user_genre_prefs: np.ndarray,
        content_genre_vector: np.ndarray,
        user_temporal_pattern: np.ndarray,
        time_of_day: str = "evening",
        device_type: str = "mobile",
    ) -> np.ndarray:
        """Extract all interaction + contextual features for a user-content pair.
        
        Feature vector composition (12 features):
            [0]    - user_content_cosine_similarity
            [1]    - genre_overlap_score
            [2]    - temporal_match_score
            [3:7]  - time_of_day one-hot (4)
            [7:12] - device_type one-hot (5)
        
        Args:
            user_embedding: User embedding (D,).
            content_embedding: Content embedding (D,).
            user_genre_prefs: User genre preferences (10,).
            content_genre_vector: Content genre one-hot (10,).
            user_temporal_pattern: User temporal pattern (4,).
            time_of_day: Current time of day string.
            device_type: Current device type string.
        
        Returns:
            Feature vector (12,).
        """
        features = []
        
        # Similarity features
        features.append(
            self.compute_user_content_similarity(user_embedding, content_embedding)
        )
        features.append(
            self.compute_genre_overlap(user_genre_prefs, content_genre_vector)
        )
        features.append(
            self.compute_temporal_match(user_temporal_pattern, time_of_day)
        )
        
        # Contextual features
        features.extend(self.encode_time_of_day(time_of_day).tolist())
        features.extend(self.encode_device(device_type).tolist())
        
        return np.array(features, dtype=np.float32)
    
    def extract_batch_interaction_features(
        self,
        user_embedding: np.ndarray,
        content_embeddings: np.ndarray,
        user_genre_prefs: np.ndarray,
        content_genre_vectors: np.ndarray,
        user_temporal_pattern: np.ndarray,
        time_of_day: str = "evening",
        device_type: str = "mobile",
    ) -> np.ndarray:
        """Extract interaction features for a user against multiple content items.
        
        Vectorized for performance (~500 candidates in <5ms).
        
        Args:
            user_embedding: User embedding (D,).
            content_embeddings: Content embedding matrix (N x D).
            user_genre_prefs: User genre preferences (10,).
            content_genre_vectors: Content genre one-hot matrix (N x 10).
            user_temporal_pattern: User temporal pattern (4,).
            time_of_day: Current time of day.
            device_type: Current device type.
        
        Returns:
            Feature matrix (N x 12).
        """
        n_items = len(content_embeddings)
        
        # Vectorized cosine similarity
        user_norm = np.linalg.norm(user_embedding)
        if user_norm > 1e-8:
            user_normalized = user_embedding / user_norm
        else:
            user_normalized = user_embedding
        
        content_norms = np.linalg.norm(content_embeddings, axis=1) + 1e-8
        cos_sims = (content_embeddings @ user_normalized) / content_norms
        
        # Vectorized genre overlap
        genre_overlaps = content_genre_vectors @ user_genre_prefs
        
        # Temporal match (same for all items)
        temporal_match = self.compute_temporal_match(
            user_temporal_pattern, time_of_day
        )
        
        # Contextual one-hots (same for all items)
        tod_encoding = self.encode_time_of_day(time_of_day)
        device_encoding = self.encode_device(device_type)
        
        # Assemble features
        features = np.zeros((n_items, 12), dtype=np.float32)
        features[:, 0] = cos_sims
        features[:, 1] = genre_overlaps
        features[:, 2] = temporal_match
        features[:, 3:7] = tod_encoding[np.newaxis, :]
        features[:, 7:12] = device_encoding[np.newaxis, :]
        
        return features
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Get the names of all interaction features in order.
        
        Returns:
            List of feature name strings.
        """
        return [
            "interaction_cosine_sim",
            "interaction_genre_overlap",
            "interaction_temporal_match",
            "context_tod_morning", "context_tod_afternoon",
            "context_tod_evening", "context_tod_night",
            "context_device_mobile", "context_device_smart_tv",
            "context_device_tablet", "context_device_laptop",
            "context_device_web",
        ]
