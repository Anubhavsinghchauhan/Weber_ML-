"""
Learning-to-Rank model for StreamFlix Recommendation System.

Uses LightGBM with LambdaRank objective to score and rank
candidate items for each user. Handles training data construction,
model training, evaluation, and inference.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Set
import logging
import time
import joblib
import os

import lightgbm as lgb
from sklearn.model_selection import GroupShuffleSplit

from src.features.user_features import UserFeatureExtractor
from src.features.content_features import ContentFeatureExtractor
from src.features.interaction_features import InteractionFeatureExtractor
from src.data.embeddings import EmbeddingManager
from src.utils.config import get_config
from src.utils.metrics import ndcg_at_k, mean_reciprocal_rank, hit_rate_at_k

logger = logging.getLogger(__name__)


class RankingModel:
    """LightGBM LambdaRank model for candidate ranking."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize RankingModel.
        
        Args:
            config: Configuration dict. Loaded from YAML if None.
        """
        self.config = config or get_config()
        ranking_config = self.config.get("ranking", {})
        lgb_config = ranking_config.get("lightgbm", {})
        
        self.params = {
            "objective": lgb_config.get("objective", "lambdarank"),
            "metric": lgb_config.get("metric", "ndcg"),
            "num_leaves": lgb_config.get("num_leaves", 63),
            "learning_rate": lgb_config.get("learning_rate", 0.05),
            "max_depth": lgb_config.get("max_depth", 7),
            "min_child_samples": lgb_config.get("min_child_samples", 20),
            "subsample": lgb_config.get("subsample", 0.8),
            "colsample_bytree": lgb_config.get("colsample_bytree", 0.8),
            "n_estimators": lgb_config.get("n_estimators", 300),
            "eval_at": lgb_config.get("eval_at", [5, 10]),
            "verbose": -1,
            "random_state": 42,
            "force_row_wise": True,
        }
        
        self.negative_ratio = ranking_config.get("negative_sample_ratio", 3)
        self.completion_thresholds = ranking_config.get(
            "completion_thresholds", {"positive": 0.8, "partial": 0.5}
        )
        
        self.model: Optional[lgb.LGBMRanker] = None
        self.feature_names: List[str] = []
        self.feature_importances: Optional[Dict[str, float]] = None
    
    def build_training_data(
        self,
        viewing_history: pd.DataFrame,
        user_feature_extractor: UserFeatureExtractor,
        content_feature_extractor: ContentFeatureExtractor,
        interaction_extractor: InteractionFeatureExtractor,
        embedding_manager: EmbeddingManager,
        content_id_to_idx: Dict[str, int],
        max_users: int = 5000,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build training data for the ranking model.
        
        Creates labeled feature vectors from viewing history:
        - Positive: completion_rate >= 0.8 -> label 1.0
        - Partial: 0.5 <= completion_rate < 0.8 -> label 0.5
        - Abandoned: completion_rate < 0.5 -> label 0.25
        - Negative (random): label 0.0
        
        Args:
            viewing_history: Cleaned viewing history DataFrame.
            user_feature_extractor: User feature extractor.
            content_feature_extractor: Content feature extractor.
            interaction_extractor: Interaction feature extractor.
            embedding_manager: EmbeddingManager.
            content_id_to_idx: Content ID to index mapping.
            max_users: Max number of users to include (for efficiency).
        
        Returns:
            Tuple of (features, labels, group_sizes):
            - features: (N x D) feature matrix
            - labels: (N,) relevance labels
            - group_sizes: Array of group sizes for LambdaRank
        """
        logger.info("Building training data for ranking model...")
        start_time = time.time()
        
        # Build feature names
        self.feature_names = (
            UserFeatureExtractor.get_feature_names() +
            ContentFeatureExtractor.get_feature_names() +
            InteractionFeatureExtractor.get_feature_names()
        )
        
        all_content_ids = list(content_id_to_idx.keys())
        
        # Sample users for training
        user_ids = viewing_history["user_id"].unique()
        if len(user_ids) > max_users:
            rng = np.random.RandomState(42)
            user_ids = rng.choice(user_ids, size=max_users, replace=False)
        
        all_features = []
        all_labels = []
        group_sizes = []
        
        for i, user_id in enumerate(user_ids):
            if i % 500 == 0:
                logger.info(f"Processing user {i+1}/{len(user_ids)}")
            
            user_history = viewing_history[
                viewing_history["user_id"] == user_id
            ]
            
            if len(user_history) == 0:
                continue
            
            # Get user features
            user_features = user_feature_extractor.extract_feature_vector(user_id)
            user_embedding = user_feature_extractor.get_user_embedding(user_id)
            user_genre_prefs = user_feature_extractor.get_genre_preferences(user_id)
            user_temporal = user_feature_extractor.get_temporal_pattern(user_id)
            
            group_features = []
            group_labels = []
            
            # Positive and partial samples from history
            for _, row in user_history.iterrows():
                content_id = row["content_id"]
                
                if content_id not in content_id_to_idx:
                    continue
                
                completion = row["completion_rate"]
                if completion >= self.completion_thresholds["positive"]:
                    label = 3  # completed
                elif completion >= self.completion_thresholds["partial"]:
                    label = 2  # partial
                else:
                    label = 1  # abandoned
                
                # Get features
                content_features = content_feature_extractor.extract_feature_vector(
                    content_id
                )
                content_embedding = embedding_manager.get_embedding(content_id)
                if content_embedding is None:
                    content_embedding = np.zeros(embedding_manager.embedding_dim)
                content_genre_vector = content_feature_extractor.get_content_genre_vector(
                    content_id
                )
                
                # Get device and time from the viewing record
                device = row.get("device", "mobile")
                time_of_day = row.get("time_of_day", "evening")
                
                interaction_features = interaction_extractor.extract_interaction_features(
                    user_embedding=user_embedding,
                    content_embedding=content_embedding,
                    user_genre_prefs=user_genre_prefs,
                    content_genre_vector=content_genre_vector,
                    user_temporal_pattern=user_temporal,
                    time_of_day=time_of_day,
                    device_type=device,
                )
                
                combined = np.concatenate([
                    user_features, content_features, interaction_features
                ])
                group_features.append(combined)
                group_labels.append(label)
            
            # Negative samples (random content not watched)
            watched_set = set(user_history["content_id"].values)
            n_negatives = min(
                len(group_features) * self.negative_ratio,
                len(all_content_ids) - len(watched_set)
            )
            
            if n_negatives > 0:
                rng = np.random.RandomState(hash(user_id) % (2**31))
                neg_candidates = [
                    cid for cid in all_content_ids if cid not in watched_set
                ]
                if len(neg_candidates) > n_negatives:
                    neg_sample = rng.choice(
                        neg_candidates, size=n_negatives, replace=False
                    )
                else:
                    neg_sample = neg_candidates
                
                for content_id in neg_sample:
                    content_features = content_feature_extractor.extract_feature_vector(
                        content_id
                    )
                    content_embedding = embedding_manager.get_embedding(content_id)
                    if content_embedding is None:
                        content_embedding = np.zeros(embedding_manager.embedding_dim)
                    content_genre_vector = (
                        content_feature_extractor.get_content_genre_vector(content_id)
                    )
                    
                    interaction_features = (
                        interaction_extractor.extract_interaction_features(
                            user_embedding=user_embedding,
                            content_embedding=content_embedding,
                            user_genre_prefs=user_genre_prefs,
                            content_genre_vector=content_genre_vector,
                            user_temporal_pattern=user_temporal,
                            time_of_day="evening",
                            device_type="mobile",
                        )
                    )
                    
                    combined = np.concatenate([
                        user_features, content_features, interaction_features
                    ])
                    group_features.append(combined)
                    group_labels.append(0)  # negative
            
            if group_features:
                all_features.extend(group_features)
                all_labels.extend(group_labels)
                group_sizes.append(len(group_features))
        
        features = np.array(all_features, dtype=np.float32)
        labels = np.array(all_labels, dtype=np.int32)
        groups = np.array(group_sizes, dtype=np.int32)
        
        # Replace NaN/inf with 0
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        elapsed = time.time() - start_time
        logger.info(
            f"Built training data: {features.shape[0]} samples, "
            f"{features.shape[1]} features, {len(groups)} groups "
            f"in {elapsed:.1f}s"
        )
        
        return features, labels, groups
    
    def train(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        groups: np.ndarray,
        val_split: float = 0.2,
    ) -> Dict[str, float]:
        """Train the LightGBM ranking model.
        
        Args:
            features: Training feature matrix (N x D).
            labels: Relevance labels (N,).
            groups: Group sizes for LambdaRank.
            val_split: Fraction of groups to hold out for validation.
        
        Returns:
            Dict of evaluation metrics.
        """
        logger.info("Training LightGBM ranking model...")
        start_time = time.time()
        
        # Split by group (keep groups intact)
        n_groups = len(groups)
        split_idx = int(n_groups * (1 - val_split))
        
        train_end = sum(groups[:split_idx])
        
        X_train = features[:train_end]
        y_train = labels[:train_end]
        groups_train = groups[:split_idx]
        
        X_val = features[train_end:]
        y_val = labels[train_end:]
        groups_val = groups[split_idx:]
        
        logger.info(
            f"Train: {X_train.shape[0]} samples, {len(groups_train)} groups | "
            f"Val: {X_val.shape[0]} samples, {len(groups_val)} groups"
        )
        
        # Create model
        # label_gain maps integer labels to relevance values:
        # 0 -> 0 (negative), 1 -> 1 (abandoned), 2 -> 2 (partial), 3 -> 3 (completed)
        self.model = lgb.LGBMRanker(
            objective=self.params["objective"],
            metric=self.params["metric"],
            n_estimators=self.params["n_estimators"],
            num_leaves=self.params["num_leaves"],
            learning_rate=self.params["learning_rate"],
            max_depth=self.params["max_depth"],
            min_child_samples=self.params["min_child_samples"],
            subsample=self.params["subsample"],
            colsample_bytree=self.params["colsample_bytree"],
            label_gain=[0, 1, 2, 3],
            verbose=-1,
            random_state=42,
            force_row_wise=True,
        )
        
        # Train with callbacks
        callbacks = [
            lgb.log_evaluation(period=50),
            lgb.early_stopping(stopping_rounds=30),
        ]
        
        self.model.fit(
            X_train, y_train,
            group=groups_train,
            eval_set=[(X_val, y_val)],
            eval_group=[groups_val],
            eval_at=self.params["eval_at"],
            feature_name=self.feature_names if self.feature_names else "auto",
            callbacks=callbacks,
        )
        
        # Feature importance
        if self.feature_names:
            importance = self.model.feature_importances_
            self.feature_importances = dict(
                zip(self.feature_names, importance.tolist())
            )
        
        # Evaluate
        metrics = self._evaluate(X_val, y_val, groups_val)
        
        elapsed = time.time() - start_time
        logger.info(f"Training completed in {elapsed:.1f}s")
        logger.info(f"Validation metrics: {metrics}")
        
        return metrics
    
    def _evaluate(
        self, X: np.ndarray, y: np.ndarray, groups: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate model on validation data.
        
        Args:
            X: Feature matrix.
            y: Labels.
            groups: Group sizes.
        
        Returns:
            Dict of metrics.
        """
        predictions = self.model.predict(X)
        
        # Split back into groups
        ndcg_scores = []
        mrr_relevances = []
        offset = 0
        
        for group_size in groups:
            group_preds = predictions[offset:offset + group_size]
            group_labels = y[offset:offset + group_size]
            offset += group_size
            
            # Sort by predicted score
            sorted_indices = np.argsort(group_preds)[::-1]
            sorted_labels = group_labels[sorted_indices]
            
            # Binary relevance for MRR and Hit Rate
            binary_labels = (sorted_labels >= 2).astype(float)
            
            ndcg_scores.append(ndcg_at_k(sorted_labels, 10))
            mrr_relevances.append(binary_labels)
        
        return {
            "nDCG@10": float(np.mean(ndcg_scores)),
            "MRR": mean_reciprocal_rank(mrr_relevances),
            "HitRate@10": hit_rate_at_k(mrr_relevances, 10),
        }
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict relevance scores for candidates.
        
        Args:
            features: Feature matrix (N x D).
        
        Returns:
            Array of predicted scores (N,).
        """
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return self.model.predict(features)
    
    def rank_candidates(
        self,
        candidate_content_ids: List[str],
        user_features: np.ndarray,
        user_embedding: np.ndarray,
        user_genre_prefs: np.ndarray,
        user_temporal_pattern: np.ndarray,
        content_feature_extractor: ContentFeatureExtractor,
        embedding_manager: EmbeddingManager,
        interaction_extractor: InteractionFeatureExtractor,
        time_of_day: str = "evening",
        device_type: str = "mobile",
    ) -> List[Tuple[str, float]]:
        """Rank a set of candidate items for a user.
        
        Args:
            candidate_content_ids: List of candidate content IDs.
            user_features: Pre-computed user feature vector.
            user_embedding: User embedding.
            user_genre_prefs: User genre preferences.
            user_temporal_pattern: User temporal pattern.
            content_feature_extractor: Content feature extractor.
            embedding_manager: EmbeddingManager.
            interaction_extractor: Interaction feature extractor.
            time_of_day: Current time of day.
            device_type: Current device type.
        
        Returns:
            List of (content_id, score) tuples, sorted by score descending.
        """
        if not candidate_content_ids:
            return []
        
        # Batch compute content features
        n = len(candidate_content_ids)
        content_features_list = []
        content_embeddings = []
        content_genre_vectors = []
        
        for cid in candidate_content_ids:
            content_features_list.append(
                content_feature_extractor.extract_feature_vector(cid)
            )
            emb = embedding_manager.get_embedding(cid)
            if emb is None:
                emb = np.zeros(embedding_manager.embedding_dim, dtype=np.float32)
            content_embeddings.append(emb)
            content_genre_vectors.append(
                content_feature_extractor.get_content_genre_vector(cid)
            )
        
        content_features_matrix = np.array(content_features_list, dtype=np.float32)
        content_emb_matrix = np.array(content_embeddings, dtype=np.float32)
        content_genre_matrix = np.array(content_genre_vectors, dtype=np.float32)
        
        # Batch interaction features
        interaction_features = (
            interaction_extractor.extract_batch_interaction_features(
                user_embedding=user_embedding,
                content_embeddings=content_emb_matrix,
                user_genre_prefs=user_genre_prefs,
                content_genre_vectors=content_genre_matrix,
                user_temporal_pattern=user_temporal_pattern,
                time_of_day=time_of_day,
                device_type=device_type,
            )
        )
        
        # Tile user features
        user_features_tiled = np.tile(user_features, (n, 1))
        
        # Combine all features
        all_features = np.concatenate(
            [user_features_tiled, content_features_matrix, interaction_features],
            axis=1,
        )
        
        # Predict scores
        scores = self.predict(all_features)
        
        # Sort by score
        ranked = sorted(
            zip(candidate_content_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        
        return ranked
    
    def get_top_features(self, n: int = 15) -> List[Tuple[str, float]]:
        """Get the top N most important features.
        
        Args:
            n: Number of top features.
        
        Returns:
            List of (feature_name, importance) tuples.
        """
        if not self.feature_importances:
            return []
        
        sorted_features = sorted(
            self.feature_importances.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_features[:n]
    
    def save(self, path: str):
        """Save model to disk.
        
        Args:
            path: Output file path (.pkl).
        """
        save_dict = {
            "model": self.model,
            "feature_names": self.feature_names,
            "feature_importances": self.feature_importances,
            "params": self.params,
        }
        joblib.dump(save_dict, path)
        logger.info(f"Ranking model saved to {path}")
    
    def load(self, path: str):
        """Load model from disk.
        
        Args:
            path: Model file path (.pkl).
        """
        save_dict = joblib.load(path)
        self.model = save_dict["model"]
        self.feature_names = save_dict["feature_names"]
        self.feature_importances = save_dict["feature_importances"]
        self.params = save_dict.get("params", self.params)
        logger.info(f"Ranking model loaded from {path}")
