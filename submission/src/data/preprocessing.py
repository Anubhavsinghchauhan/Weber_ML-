"""
Data preprocessing pipeline for StreamFlix Recommendation System.

Handles loading, cleaning, and transforming raw datasets into 
analysis-ready formats. Creates user-content interaction matrices
and derives temporal features.
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse
from typing import Dict, Tuple, Optional
from datetime import datetime

from src.utils.config import get_config, get_data_paths, GENRE_COLUMNS, GENRE_NAMES


class DataLoader:
    """Loads and preprocesses all StreamFlix datasets."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize DataLoader.
        
        Args:
            config: Configuration dictionary. Loaded from YAML if None.
        """
        self.config = config or get_config()
        self.paths = get_data_paths(self.config)
        
        # Data containers
        self.user_profiles: Optional[pd.DataFrame] = None
        self.content_catalog: Optional[pd.DataFrame] = None
        self.viewing_history: Optional[pd.DataFrame] = None
        self.real_time_sessions: Optional[pd.DataFrame] = None
        self.content_embeddings: Optional[np.ndarray] = None
        
        # Mappings
        self.user_id_to_idx: Dict[str, int] = {}
        self.idx_to_user_id: Dict[int, str] = {}
        self.content_id_to_idx: Dict[str, int] = {}
        self.idx_to_content_id: Dict[int, str] = {}
    
    def load_all(self) -> "DataLoader":
        """Load all datasets. Returns self for chaining."""
        self.load_user_profiles()
        self.load_content_catalog()
        self.load_viewing_history()
        self.load_real_time_sessions()
        self.load_content_embeddings()
        self._build_id_mappings()
        return self
    
    def load_user_profiles(self) -> pd.DataFrame:
        """Load and clean user profiles."""
        self.user_profiles = pd.read_csv(self.paths["user_profiles"])
        
        # Parse dates
        self.user_profiles["registration_date"] = pd.to_datetime(
            self.user_profiles["registration_date"]
        )
        
        # Fill missing values
        self.user_profiles["total_watch_hours"] = self.user_profiles[
            "total_watch_hours"
        ].fillna(0)
        self.user_profiles["avg_session_mins"] = self.user_profiles[
            "avg_session_mins"
        ].fillna(0)
        
        # Fill missing genre preferences with uniform distribution
        for col in GENRE_COLUMNS:
            self.user_profiles[col] = self.user_profiles[col].fillna(0.1)
        
        # Ensure is_cold_start is boolean
        self.user_profiles["is_cold_start"] = self.user_profiles[
            "is_cold_start"
        ].astype(bool)
        
        return self.user_profiles
    
    def load_content_catalog(self) -> pd.DataFrame:
        """Load and clean content catalog."""
        self.content_catalog = pd.read_csv(self.paths["content_catalog"])
        
        # Parse dates
        self.content_catalog["added_date"] = pd.to_datetime(
            self.content_catalog["added_date"]
        )
        
        # Fill missing values
        self.content_catalog["avg_rating"] = self.content_catalog[
            "avg_rating"
        ].fillna(self.content_catalog["avg_rating"].median())
        self.content_catalog["num_reviews"] = self.content_catalog[
            "num_reviews"
        ].fillna(0)
        self.content_catalog["popularity_score"] = self.content_catalog[
            "popularity_score"
        ].fillna(0)
        self.content_catalog["duration_mins"] = self.content_catalog[
            "duration_mins"
        ].fillna(self.content_catalog["duration_mins"].median())
        self.content_catalog["release_year"] = self.content_catalog[
            "release_year"
        ].fillna(self.content_catalog["release_year"].median())
        
        # Standardize genre to lowercase
        self.content_catalog["genre"] = self.content_catalog["genre"].str.lower().fillna("unknown")
        self.content_catalog["subgenre"] = self.content_catalog["subgenre"].str.lower().fillna("unknown")
        
        # Create genre one-hot columns for matching with user prefs
        genre_mapping = {
            "action": "pref_action", "drama": "pref_drama",
            "comedy": "pref_comedy", "thriller": "pref_thriller",
            "sci-fi": "pref_scifi", "scifi": "pref_scifi",
            "documentary": "pref_documentary", "horror": "pref_horror",
            "animation": "pref_animation", "romance": "pref_romance",
            "fantasy": "pref_fantasy",
        }
        
        for genre_col in GENRE_COLUMNS:
            self.content_catalog[genre_col] = 0.0
        
        for idx, row in self.content_catalog.iterrows():
            genre = row["genre"].lower()
            if genre in genre_mapping:
                self.content_catalog.at[idx, genre_mapping[genre]] = 1.0
        
        return self.content_catalog
    
    def load_viewing_history(self) -> pd.DataFrame:
        """Load and clean viewing history."""
        self.viewing_history = pd.read_csv(self.paths["viewing_history"])
        
        # Parse dates
        self.viewing_history["watch_date"] = pd.to_datetime(
            self.viewing_history["watch_date"]
        )
        
        # Derive time of day
        hours = self.viewing_history["watch_date"].dt.hour
        conditions = [
            (hours >= 6) & (hours < 12),
            (hours >= 12) & (hours < 17),
            (hours >= 17) & (hours < 22),
        ]
        choices = ["morning", "afternoon", "evening"]
        self.viewing_history["time_of_day"] = np.select(
            conditions, choices, default="night"
        )
        
        # Fill missing values
        self.viewing_history["completion_rate"] = self.viewing_history[
            "completion_rate"
        ].fillna(0).clip(0, 1)
        self.viewing_history["watch_mins"] = self.viewing_history[
            "watch_mins"
        ].fillna(0)
        self.viewing_history["rating_given"] = self.viewing_history[
            "rating_given"
        ].fillna(0)  # 0 means no rating
        
        # Derive completion flag
        self.viewing_history["completed"] = (
            self.viewing_history["completion_rate"] >= 0.8
        )
        
        return self.viewing_history
    
    def load_real_time_sessions(self) -> pd.DataFrame:
        """Load and clean real-time session data."""
        self.real_time_sessions = pd.read_csv(self.paths["real_time_session"])
        
        # Parse dates
        self.real_time_sessions["event_timestamp"] = pd.to_datetime(
            self.real_time_sessions["event_timestamp"]
        )
        
        return self.real_time_sessions
    
    def load_content_embeddings(self) -> np.ndarray:
        """Load pre-computed content embeddings."""
        self.content_embeddings = np.load(self.paths["content_embeddings"])
        return self.content_embeddings
    
    def _build_id_mappings(self):
        """Build bidirectional ID mappings for users and content."""
        if self.user_profiles is not None:
            user_ids = self.user_profiles["user_id"].values
            self.user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
            self.idx_to_user_id = {i: uid for i, uid in enumerate(user_ids)}
        
        if self.content_catalog is not None:
            content_ids = self.content_catalog["content_id"].values
            self.content_id_to_idx = {cid: i for i, cid in enumerate(content_ids)}
            self.idx_to_content_id = {i: cid for i, cid in enumerate(content_ids)}
    
    def build_interaction_matrix(self) -> sparse.csr_matrix:
        """Build user-content interaction matrix (sparse).
        
        Values are completion_rate (implicit feedback signal).
        
        Returns:
            Sparse CSR matrix of shape (num_users, num_content).
        """
        assert self.viewing_history is not None, "Load viewing history first"
        assert self.user_id_to_idx, "Build ID mappings first"
        
        # Filter to known users and content
        valid_mask = (
            self.viewing_history["user_id"].isin(self.user_id_to_idx) &
            self.viewing_history["content_id"].isin(self.content_id_to_idx)
        )
        valid_history = self.viewing_history[valid_mask]
        
        # For duplicate user-content pairs, take the max completion rate
        interactions = valid_history.groupby(
            ["user_id", "content_id"]
        )["completion_rate"].max().reset_index()
        
        rows = interactions["user_id"].map(self.user_id_to_idx).values
        cols = interactions["content_id"].map(self.content_id_to_idx).values
        values = interactions["completion_rate"].values.astype(np.float32)
        
        n_users = len(self.user_id_to_idx)
        n_items = len(self.content_id_to_idx)
        
        interaction_matrix = sparse.csr_matrix(
            (values, (rows, cols)), 
            shape=(n_users, n_items),
            dtype=np.float32
        )
        
        return interaction_matrix
    
    def get_user_watch_history(self, user_id: str) -> pd.DataFrame:
        """Get watching history for a specific user, sorted by date.
        
        Args:
            user_id: User identifier.
        
        Returns:
            DataFrame of user's viewing history sorted by watch_date descending.
        """
        if self.viewing_history is None:
            return pd.DataFrame()
        
        user_history = self.viewing_history[
            self.viewing_history["user_id"] == user_id
        ].sort_values("watch_date", ascending=False)
        
        return user_history
    
    def save_processed_data(self):
        """Save processed datasets to the processed data directory."""
        processed_dir = self.paths["processed_dir"]
        os.makedirs(processed_dir, exist_ok=True)
        
        if self.user_profiles is not None:
            self.user_profiles.to_parquet(
                os.path.join(processed_dir, "user_profiles.parquet"), index=False
            )
        if self.content_catalog is not None:
            self.content_catalog.to_parquet(
                os.path.join(processed_dir, "content_catalog.parquet"), index=False
            )
        if self.viewing_history is not None:
            self.viewing_history.to_parquet(
                os.path.join(processed_dir, "viewing_history.parquet"), index=False
            )
