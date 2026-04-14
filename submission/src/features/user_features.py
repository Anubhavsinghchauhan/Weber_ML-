"""
User feature engineering for StreamFlix Recommendation System.

Computes user-level features from profiles and viewing history:
- User embeddings (weighted average of content embeddings)
- Genre preference scores
- Behavioral features (binge score, diversity, recency)
- Temporal patterns
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy.stats import entropy

from src.utils.config import GENRE_COLUMNS, GENRE_NAMES
from src.data.embeddings import EmbeddingManager


class UserFeatureExtractor:
    """Extracts and manages user features for the recommendation pipeline."""
    
    def __init__(
        self,
        user_profiles: pd.DataFrame,
        viewing_history: pd.DataFrame,
        embedding_manager: EmbeddingManager,
        user_id_to_idx: Dict[str, int],
    ):
        """Initialize UserFeatureExtractor.
        
        Args:
            user_profiles: Cleaned user profiles DataFrame.
            viewing_history: Cleaned viewing history DataFrame.
            embedding_manager: EmbeddingManager for computing user embeddings.
            user_id_to_idx: User ID to index mapping.
        """
        self.user_profiles = user_profiles.set_index("user_id")
        self.viewing_history = viewing_history
        self.embedding_manager = embedding_manager
        self.user_id_to_idx = user_id_to_idx
        
        # Pre-computed caches
        self._user_embeddings: Dict[str, np.ndarray] = {}
        self._user_features: Dict[str, np.ndarray] = {}
        self._user_watch_stats: Optional[pd.DataFrame] = None
        self._user_genre_prefs: Dict[str, np.ndarray] = {}
        
        # Reference date for recency computation
        self.reference_date = viewing_history["watch_date"].max()
    
    def compute_all_user_embeddings(self) -> Dict[str, np.ndarray]:
        """Compute embeddings for all users based on their watch history.
        
        Returns:
            Dict mapping user_id to 128-dim embedding vector.
        """
        # Group viewing history by user
        user_history = self.viewing_history.groupby("user_id").agg(
            content_ids=("content_id", list),
            completion_rates=("completion_rate", list),
        )
        
        for user_id in self.user_id_to_idx:
            if user_id in user_history.index:
                row = user_history.loc[user_id]
                self._user_embeddings[user_id] = (
                    self.embedding_manager.compute_user_embedding(
                        watched_content_ids=row["content_ids"],
                        weights=row["completion_rates"],
                    )
                )
            else:
                # No history — use genre preferences as a proxy
                self._user_embeddings[user_id] = np.zeros(
                    self.embedding_manager.embedding_dim, dtype=np.float32
                )
        
        return self._user_embeddings
    
    def get_user_embedding(self, user_id: str) -> np.ndarray:
        """Get the embedding for a single user.
        
        Args:
            user_id: User identifier.
        
        Returns:
            128-dim embedding vector.
        """
        if user_id in self._user_embeddings:
            return self._user_embeddings[user_id]
        
        # Compute on the fly
        history = self.viewing_history[
            self.viewing_history["user_id"] == user_id
        ]
        if len(history) > 0:
            emb = self.embedding_manager.compute_user_embedding(
                watched_content_ids=history["content_id"].tolist(),
                weights=history["completion_rate"].tolist(),
            )
        else:
            emb = np.zeros(
                self.embedding_manager.embedding_dim, dtype=np.float32
            )
        
        self._user_embeddings[user_id] = emb
        return emb
    
    def get_genre_preferences(self, user_id: str) -> np.ndarray:
        """Get the 10-dim genre preference vector for a user.
        
        Args:
            user_id: User identifier.
        
        Returns:
            10-dim array of genre preferences.
        """
        if user_id in self._user_genre_prefs:
            return self._user_genre_prefs[user_id]
        
        if user_id in self.user_profiles.index:
            prefs = self.user_profiles.loc[user_id, GENRE_COLUMNS].values.astype(
                np.float32
            )
        else:
            # Unknown user: uniform preferences
            prefs = np.ones(len(GENRE_COLUMNS), dtype=np.float32) / len(GENRE_COLUMNS)
        
        self._user_genre_prefs[user_id] = prefs
        return prefs
    
    def compute_behavioral_features(self, user_id: str) -> Dict[str, float]:
        """Compute behavioral features for a user.
        
        Features:
            - total_watch_hours: Total watch time
            - avg_session_mins: Average session duration
            - binge_score: Tendency to watch multiple items in succession
            - diversity_entropy: How varied the viewing history is (genre diversity)
            - days_since_last_watch: Recency of last activity
            - avg_completion_rate: Average completion rate
            - num_watches: Total number of views
        
        Args:
            user_id: User identifier.
        
        Returns:
            Dict of behavioral feature name-value pairs.
        """
        features = {}
        
        # From user profile
        if user_id in self.user_profiles.index:
            profile = self.user_profiles.loc[user_id]
            features["total_watch_hours"] = float(profile.get("total_watch_hours", 0))
            features["avg_session_mins"] = float(profile.get("avg_session_mins", 0))
        else:
            features["total_watch_hours"] = 0.0
            features["avg_session_mins"] = 0.0
        
        # From viewing history
        user_history = self.viewing_history[
            self.viewing_history["user_id"] == user_id
        ]
        
        if len(user_history) > 0:
            features["num_watches"] = len(user_history)
            features["avg_completion_rate"] = float(
                user_history["completion_rate"].mean()
            )
            
            # Days since last watch
            last_watch = user_history["watch_date"].max()
            features["days_since_last_watch"] = (
                self.reference_date - last_watch
            ).days
            
            # Binge score: average number of watches per day on active days  
            watch_dates = user_history["watch_date"].dt.date
            watches_per_day = watch_dates.value_counts()
            features["binge_score"] = float(watches_per_day.mean())
            
            # Diversity entropy from genre preferences
            genre_prefs = self.get_genre_preferences(user_id)
            genre_prefs_safe = genre_prefs + 1e-10
            features["diversity_entropy"] = float(entropy(genre_prefs_safe))
            
        else:
            features["num_watches"] = 0
            features["avg_completion_rate"] = 0.0
            features["days_since_last_watch"] = 999
            features["binge_score"] = 0.0
            features["diversity_entropy"] = float(
                entropy(np.ones(len(GENRE_COLUMNS)) / len(GENRE_COLUMNS))
            )
        
        return features
    
    def get_temporal_pattern(self, user_id: str) -> np.ndarray:
        """Get time-of-day preference distribution for a user.
        
        Returns 4-dim vector: [morning, afternoon, evening, night] probabilities.
        
        Args:
            user_id: User identifier.
        
        Returns:
            4-dim probability vector.
        """
        user_history = self.viewing_history[
            self.viewing_history["user_id"] == user_id
        ]
        
        time_counts = np.zeros(4, dtype=np.float32)
        time_map = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}
        
        if len(user_history) > 0:
            for tod in user_history["time_of_day"]:
                idx = time_map.get(tod, 3)
                time_counts[idx] += 1
            
            total = time_counts.sum()
            if total > 0:
                time_counts = time_counts / total
        else:
            time_counts = np.array([0.15, 0.2, 0.4, 0.25], dtype=np.float32)
        
        return time_counts
    
    def get_device_preference(self, user_id: str) -> str:
        """Get preferred device for a user.
        
        Args:
            user_id: User identifier.
        
        Returns:
            Device type string.
        """
        if user_id in self.user_profiles.index:
            return str(self.user_profiles.loc[user_id, "preferred_device"])
        return "mobile"
    
    def extract_feature_vector(self, user_id: str) -> np.ndarray:
        """Extract the complete user feature vector for the ranking model.
        
        Feature vector composition (25 features):
            [0:10]   - Genre preferences (10)
            [10:14]  - Temporal pattern (4)
            [14]     - total_watch_hours
            [15]     - avg_session_mins
            [16]     - binge_score
            [17]     - diversity_entropy
            [18]     - days_since_last_watch
            [19]     - avg_completion_rate
            [20]     - num_watches
            [21]     - is_cold_start (0 or 1)
            [22:24]  - subscription_tier one-hot (basic, standard, premium)
        
        Args:
            user_id: User identifier.
        
        Returns:
            Feature vector as numpy array.
        """
        if user_id in self._user_features:
            return self._user_features[user_id]
        
        features = []
        
        # Genre preferences (10 dims)
        features.extend(self.get_genre_preferences(user_id).tolist())
        
        # Temporal pattern (4 dims)
        features.extend(self.get_temporal_pattern(user_id).tolist())
        
        # Behavioral features
        behavioral = self.compute_behavioral_features(user_id)
        features.append(behavioral["total_watch_hours"])
        features.append(behavioral["avg_session_mins"])
        features.append(behavioral["binge_score"])
        features.append(behavioral["diversity_entropy"])
        features.append(behavioral["days_since_last_watch"])
        features.append(behavioral["avg_completion_rate"])
        features.append(behavioral["num_watches"])
        
        # Cold start flag
        if user_id in self.user_profiles.index:
            features.append(
                float(self.user_profiles.loc[user_id, "is_cold_start"])
            )
        else:
            features.append(1.0)  # Unknown user = cold start
        
        # Subscription tier one-hot
        if user_id in self.user_profiles.index:
            tier = str(self.user_profiles.loc[user_id, "subscription_tier"])
        else:
            tier = "basic"
        
        features.append(1.0 if tier == "basic" else 0.0)
        features.append(1.0 if tier == "standard" else 0.0)
        features.append(1.0 if tier == "premium" else 0.0)
        
        feature_vector = np.array(features, dtype=np.float32)
        self._user_features[user_id] = feature_vector
        return feature_vector
    
    def save_user_embeddings(self, path: str):
        """Save all user embeddings to a .npy file.
        
        Args:
            path: Output file path.
        """
        if not self._user_embeddings:
            self.compute_all_user_embeddings()
        
        n_users = len(self.user_id_to_idx)
        emb_dim = self.embedding_manager.embedding_dim
        emb_matrix = np.zeros((n_users, emb_dim), dtype=np.float32)
        
        for user_id, idx in self.user_id_to_idx.items():
            if user_id in self._user_embeddings:
                emb_matrix[idx] = self._user_embeddings[user_id]
        
        np.save(path, emb_matrix)
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Get the names of all user features in order.
        
        Returns:
            List of feature name strings.
        """
        names = [f"user_{g}" for g in GENRE_NAMES]
        names += ["user_tod_morning", "user_tod_afternoon", 
                   "user_tod_evening", "user_tod_night"]
        names += [
            "user_total_watch_hours", "user_avg_session_mins",
            "user_binge_score", "user_diversity_entropy",
            "user_days_since_last_watch", "user_avg_completion_rate",
            "user_num_watches", "user_is_cold_start",
            "user_tier_basic", "user_tier_standard", "user_tier_premium",
        ]
        return names
