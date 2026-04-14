"""
Content feature engineering for StreamFlix Recommendation System.

Computes content-level features from catalog metadata and embeddings:
- Popularity scores (normalized)
- Recency features
- Genre encoding
- Duration bucketing
- Content quality metrics
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from sklearn.preprocessing import StandardScaler

from src.utils.config import GENRE_COLUMNS, GENRE_NAMES


class ContentFeatureExtractor:
    """Extracts and manages content features for the recommendation pipeline."""
    
    def __init__(
        self,
        content_catalog: pd.DataFrame,
        content_id_to_idx: Dict[str, int],
    ):
        """Initialize ContentFeatureExtractor.
        
        Args:
            content_catalog: Cleaned content catalog DataFrame.
            content_id_to_idx: Content ID to index mapping.
        """
        self.content_catalog = content_catalog.set_index("content_id")
        self.content_id_to_idx = content_id_to_idx
        
        # Pre-computed feature arrays
        self._content_features: Optional[np.ndarray] = None
        self._scaler: Optional[StandardScaler] = None
        
        # Reference date for recency
        self.reference_date = content_catalog["added_date"].max()
        
        # Genre name to column mapping
        self._genre_to_col = {
            "action": "pref_action", "drama": "pref_drama",
            "comedy": "pref_comedy", "thriller": "pref_thriller",
            "sci-fi": "pref_scifi", "scifi": "pref_scifi",
            "documentary": "pref_documentary", "horror": "pref_horror",
            "animation": "pref_animation", "romance": "pref_romance",
            "fantasy": "pref_fantasy",
        }
    
    def _compute_recency_score(self, added_date: pd.Timestamp) -> float:
        """Compute recency score (exponential decay).
        
        Args:
            added_date: Date content was added.
        
        Returns:
            Recency score in [0, 1]. Higher = more recent.
        """
        if pd.isna(added_date):
            return 0.0
        days_old = (self.reference_date - added_date).days
        return float(np.exp(-days_old / 365.0))
    
    def _compute_quality_score(self, row: pd.Series) -> float:
        """Compute content quality score from ratings and reviews.
        
        Uses Bayesian average to handle items with few reviews.
        
        Args:
            row: Content catalog row.
        
        Returns:
            Quality score.
        """
        avg_rating = row.get("avg_rating", 3.0)
        num_reviews = row.get("num_reviews", 0)
        
        # Bayesian average: pull toward global mean with few reviews
        global_mean = 3.5
        min_reviews = 10
        
        bayesian_avg = (
            (num_reviews * avg_rating + min_reviews * global_mean)
            / (num_reviews + min_reviews)
        )
        return float(bayesian_avg)
    
    def _encode_content_type(self, content_type: str) -> List[float]:
        """One-hot encode content type.
        
        Args:
            content_type: Content type string.
        
        Returns:
            4-dim one-hot vector [movie, series, documentary, special].
        """
        types = ["movie", "series", "documentary", "special"]
        encoding = [0.0] * len(types)
        ct = str(content_type).lower()
        if ct in types:
            encoding[types.index(ct)] = 1.0
        return encoding
    
    def _encode_duration(self, duration_mins: float) -> List[float]:
        """Encode duration as bucket features.
        
        Args:
            duration_mins: Content duration in minutes.
        
        Returns:
            3-dim vector [short, medium, long].
        """
        if pd.isna(duration_mins):
            return [0.0, 1.0, 0.0]  # Default to medium
        if duration_mins < 45:
            return [1.0, 0.0, 0.0]
        elif duration_mins < 120:
            return [0.0, 1.0, 0.0]
        else:
            return [0.0, 0.0, 1.0]
    
    def extract_feature_vector(self, content_id: str) -> np.ndarray:
        """Extract the complete content feature vector for the ranking model.
        
        Feature vector composition (24 features):
            [0:10]   - Genre one-hot matching user pref columns (10)
            [10]     - popularity_score (normalized)
            [11]     - quality_score (Bayesian avg rating)
            [12]     - num_reviews (log-scaled)
            [13]     - recency_score (exponential decay)
            [14:17]  - duration bucket (short/medium/long) (3)
            [17:21]  - content_type one-hot (4)
            [21]     - is_original (0 or 1)
            [22]     - release_year (normalized)
            [23]     - maturity_rating_encoded
        
        Args:
            content_id: Content identifier.
        
        Returns:
            Feature vector as numpy array (24,).
        """
        if content_id not in self.content_catalog.index:
            return np.zeros(24, dtype=np.float32)
        
        row = self.content_catalog.loc[content_id]
        features = []
        
        # Genre one-hot (10 dims) — matches user pref columns
        for col in GENRE_COLUMNS:
            features.append(float(row.get(col, 0.0)))
        
        # Popularity score (already computed, normalize to [0,1])
        pop = float(row.get("popularity_score", 0))
        max_pop = self.content_catalog["popularity_score"].max()
        features.append(pop / max_pop if max_pop > 0 else 0)
        
        # Quality score (Bayesian average)
        features.append(self._compute_quality_score(row))
        
        # Num reviews (log scaled)
        num_reviews = float(row.get("num_reviews", 0))
        features.append(np.log1p(num_reviews))
        
        # Recency score
        features.append(self._compute_recency_score(row.get("added_date")))
        
        # Duration bucket (3 dims)
        features.extend(self._encode_duration(row.get("duration_mins")))
        
        # Content type one-hot (4 dims)
        features.extend(self._encode_content_type(row.get("content_type", "")))
        
        # Is original
        features.append(float(row.get("is_original", False)))
        
        # Release year (normalized to [0, 1] range)
        year = float(row.get("release_year", 2000))
        features.append((year - 1970) / (2025 - 1970))
        
        # Maturity rating encoded
        maturity_map = {"G": 0.0, "PG": 0.2, "PG-13": 0.4, 
                       "R": 0.6, "NC-17": 0.8, "TV-MA": 1.0}
        maturity = str(row.get("maturity_rating", "PG-13"))
        features.append(maturity_map.get(maturity, 0.4))
        
        return np.array(features, dtype=np.float32)
    
    def compute_all_features(self) -> np.ndarray:
        """Pre-compute feature vectors for all content items.
        
        Returns:
            Feature matrix (N x 24).
        """
        n_items = len(self.content_id_to_idx)
        self._content_features = np.zeros((n_items, 24), dtype=np.float32)
        
        for content_id, idx in self.content_id_to_idx.items():
            self._content_features[idx] = self.extract_feature_vector(content_id)
        
        return self._content_features
    
    def get_content_genre_vector(self, content_id: str) -> np.ndarray:
        """Get genre one-hot vector for a content item.
        
        Args:
            content_id: Content identifier.
        
        Returns:
            10-dim genre vector.
        """
        if content_id not in self.content_catalog.index:
            return np.zeros(len(GENRE_COLUMNS), dtype=np.float32)
        
        row = self.content_catalog.loc[content_id]
        return np.array(
            [float(row.get(col, 0.0)) for col in GENRE_COLUMNS], 
            dtype=np.float32
        )
    
    def get_content_metadata(self, content_id: str) -> Dict:
        """Get human-readable metadata for a content item.
        
        Args:
            content_id: Content identifier.
        
        Returns:
            Dict with title, genre, rating, etc.
        """
        if content_id not in self.content_catalog.index:
            return {"content_id": content_id, "title": "Unknown", "genre": "unknown"}
        
        row = self.content_catalog.loc[content_id]
        return {
            "content_id": content_id,
            "title": str(row.get("title", "Unknown")),
            "genre": str(row.get("genre", "unknown")),
            "subgenre": str(row.get("subgenre", "")),
            "content_type": str(row.get("content_type", "")),
            "avg_rating": float(row.get("avg_rating", 0)),
            "num_reviews": int(row.get("num_reviews", 0)),
            "popularity_score": float(row.get("popularity_score", 0)),
            "release_year": int(row.get("release_year", 2000)),
            "duration_mins": int(row.get("duration_mins", 0)),
            "language": str(row.get("language", "")),
            "is_original": bool(row.get("is_original", False)),
        }
    
    def get_popular_by_genre(
        self, genre: str, top_k: int = 100
    ) -> List[str]:
        """Get most popular content items for a specific genre.
        
        Args:
            genre: Genre name (lowercase).
            top_k: Number of items to return.
        
        Returns:
            List of content_ids sorted by popularity.
        """
        genre_col = self._genre_to_col.get(genre.lower())
        if genre_col and genre_col in self.content_catalog.columns:
            genre_items = self.content_catalog[
                self.content_catalog[genre_col] > 0
            ]
        else:
            # Try matching on the genre column directly
            genre_items = self.content_catalog[
                self.content_catalog["genre"].str.lower() == genre.lower()
            ]
        
        if len(genre_items) == 0:
            return []
        
        sorted_items = genre_items.nlargest(top_k, "popularity_score")
        return sorted_items.index.tolist()
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Get the names of all content features in order.
        
        Returns:
            List of feature name strings.
        """
        names = [f"content_{g}" for g in GENRE_NAMES]
        names += [
            "content_popularity", "content_quality_score", 
            "content_log_num_reviews", "content_recency",
            "content_duration_short", "content_duration_medium",
            "content_duration_long",
            "content_type_movie", "content_type_series",
            "content_type_documentary", "content_type_special",
            "content_is_original", "content_release_year_norm",
            "content_maturity",
        ]
        return names
