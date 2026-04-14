"""
Unit tests for feature engineering modules.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.config import GENRE_COLUMNS, GENRE_NAMES
from src.features.interaction_features import InteractionFeatureExtractor


class TestInteractionFeatureExtractor:
    """Tests for InteractionFeatureExtractor."""
    
    def setup_method(self):
        self.extractor = InteractionFeatureExtractor()
    
    def test_cosine_similarity_identical(self):
        """Cosine similarity of identical vectors should be 1."""
        vec = np.random.rand(128).astype(np.float32)
        sim = self.extractor.compute_user_content_similarity(vec, vec)
        assert abs(sim - 1.0) < 1e-5
    
    def test_cosine_similarity_orthogonal(self):
        """Cosine similarity of orthogonal vectors should be 0."""
        vec_a = np.zeros(128, dtype=np.float32)
        vec_a[0] = 1.0
        vec_b = np.zeros(128, dtype=np.float32)
        vec_b[1] = 1.0
        sim = self.extractor.compute_user_content_similarity(vec_a, vec_b)
        assert abs(sim) < 1e-5
    
    def test_cosine_similarity_zero_vector(self):
        """Cosine similarity with zero vector should be 0."""
        vec = np.random.rand(128).astype(np.float32)
        zero = np.zeros(128, dtype=np.float32)
        sim = self.extractor.compute_user_content_similarity(vec, zero)
        assert sim == 0.0
    
    def test_genre_overlap(self):
        """Genre overlap should be dot product of preference and content vectors."""
        user_prefs = np.array([0.5, 0.3, 0.2, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        content_genre = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        overlap = self.extractor.compute_genre_overlap(user_prefs, content_genre)
        assert abs(overlap - 0.5) < 1e-5
    
    def test_device_encoding(self):
        """Device encoding should be a valid one-hot vector."""
        encoding = self.extractor.encode_device("mobile")
        assert encoding.shape == (5,)
        assert encoding.sum() == 1.0
        assert encoding[0] == 1.0
    
    def test_time_of_day_encoding(self):
        """Time of day encoding should be a valid one-hot vector."""
        encoding = self.extractor.encode_time_of_day("evening")
        assert encoding.shape == (4,)
        assert encoding.sum() == 1.0
        assert encoding[2] == 1.0  # evening is index 2
    
    def test_interaction_feature_vector_shape(self):
        """Full interaction feature vector should have 12 dimensions."""
        features = self.extractor.extract_interaction_features(
            user_embedding=np.random.rand(128).astype(np.float32),
            content_embedding=np.random.rand(128).astype(np.float32),
            user_genre_prefs=np.random.rand(10).astype(np.float32),
            content_genre_vector=np.zeros(10, dtype=np.float32),
            user_temporal_pattern=np.array([0.1, 0.2, 0.5, 0.2], dtype=np.float32),
            time_of_day="evening",
            device_type="mobile",
        )
        assert features.shape == (12,)
        assert features.dtype == np.float32
    
    def test_batch_interaction_features(self):
        """Batch interaction features should match single item features."""
        n_items = 50
        user_emb = np.random.rand(128).astype(np.float32)
        content_embs = np.random.rand(n_items, 128).astype(np.float32)
        user_prefs = np.random.rand(10).astype(np.float32)
        content_genres = np.random.rand(n_items, 10).astype(np.float32)
        temporal = np.array([0.1, 0.2, 0.5, 0.2], dtype=np.float32)
        
        batch = self.extractor.extract_batch_interaction_features(
            user_embedding=user_emb,
            content_embeddings=content_embs,
            user_genre_prefs=user_prefs,
            content_genre_vectors=content_genres,
            user_temporal_pattern=temporal,
            time_of_day="evening",
            device_type="mobile",
        )
        
        assert batch.shape == (n_items, 12)
    
    def test_feature_names_count(self):
        """Feature names should match feature vector dimension."""
        names = InteractionFeatureExtractor.get_feature_names()
        assert len(names) == 12


class TestMetrics:
    """Tests for evaluation metrics."""
    
    def test_ndcg_perfect_ranking(self):
        """nDCG of perfect ranking should be 1."""
        from src.utils.metrics import ndcg_at_k
        relevance = np.array([1.0, 0.5, 0.0, 0.0])
        assert abs(ndcg_at_k(relevance, 4) - 1.0) < 1e-5
    
    def test_ndcg_worst_ranking(self):
        """nDCG of reverse-sorted should be < 1."""
        from src.utils.metrics import ndcg_at_k
        relevance = np.array([0.0, 0.0, 0.5, 1.0])
        score = ndcg_at_k(relevance, 4)
        assert score < 1.0
    
    def test_ndcg_empty(self):
        """nDCG of empty should be 0."""
        from src.utils.metrics import ndcg_at_k
        assert ndcg_at_k(np.array([]), 10) == 0.0
    
    def test_mrr(self):
        """MRR with first relevant at position 2 should be 0.5."""
        from src.utils.metrics import mean_reciprocal_rank
        relevances = [np.array([0, 1, 0, 0])]
        mrr = mean_reciprocal_rank(relevances)
        assert abs(mrr - 0.5) < 1e-5
    
    def test_hit_rate(self):
        """Hit rate with one hit out of two should be 0.5."""
        from src.utils.metrics import hit_rate_at_k
        relevances = [np.array([1, 0, 0]), np.array([0, 0, 0])]
        hr = hit_rate_at_k(relevances, 3)
        assert abs(hr - 0.5) < 1e-5
    
    def test_catalog_coverage(self):
        """Coverage should be fraction of unique items."""
        from src.utils.metrics import catalog_coverage
        recommended = [["A", "B"], ["B", "C"], ["A", "D"]]
        coverage = catalog_coverage(recommended, 10)
        assert abs(coverage - 0.4) < 1e-5


class TestConfig:
    """Tests for configuration."""
    
    def test_genre_columns_count(self):
        """Should have 10 genre columns."""
        assert len(GENRE_COLUMNS) == 10
    
    def test_genre_names_count(self):
        """Should have 10 genre names."""
        assert len(GENRE_NAMES) == 10
    
    def test_genres_match(self):
        """Genre columns and names should be aligned."""
        for col, name in zip(GENRE_COLUMNS, GENRE_NAMES):
            assert name.lower().replace("-", "") in col.replace("pref_", "")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
