"""
Unit tests for ranking model.
"""

import os
import sys
import pytest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


class TestRankingModel:
    """Tests for RankingModel."""
    
    def test_model_import(self):
        """Should be able to import RankingModel."""
        from src.models.ranking_model import RankingModel
        model = RankingModel()
        assert model is not None
    
    def test_feature_names(self):
        """Feature names should be consistent across extractors."""
        from src.features.user_features import UserFeatureExtractor
        from src.features.content_features import ContentFeatureExtractor
        from src.features.interaction_features import InteractionFeatureExtractor
        
        user_names = UserFeatureExtractor.get_feature_names()
        content_names = ContentFeatureExtractor.get_feature_names()
        interaction_names = InteractionFeatureExtractor.get_feature_names()
        
        # Total should be 25 + 24 + 12 = 61
        total = len(user_names) + len(content_names) + len(interaction_names)
        assert total == 61, f"Expected 61 features, got {total}"
        
        # No duplicates
        all_names = user_names + content_names + interaction_names
        assert len(all_names) == len(set(all_names)), "Duplicate feature names found"
    
    def test_prediction_shape(self):
        """If model is loaded, predictions should match input shape."""
        from src.models.ranking_model import RankingModel
        
        model = RankingModel()
        model_path = os.path.join(PROJECT_ROOT, "models", "ranking_model.pkl")
        
        if os.path.exists(model_path):
            model.load(model_path)
            # 61 features
            test_features = np.random.rand(10, 61).astype(np.float32)
            predictions = model.predict(test_features)
            assert predictions.shape == (10,)
        else:
            pytest.skip("Model not trained yet")


class TestCandidateGeneration:
    """Tests for candidate generation components."""
    
    def test_collaborative_filter_import(self):
        """Should be able to import CollaborativeFilter."""
        from src.models.candidate_generation import CollaborativeFilter
        cf = CollaborativeFilter(n_factors=32)
        assert cf.n_factors == 32
        assert not cf._is_fitted
    
    def test_collaborative_filter_recommend_unfitted(self):
        """Unfitted model should return empty list."""
        from src.models.candidate_generation import CollaborativeFilter
        cf = CollaborativeFilter()
        result = cf.recommend(user_idx=0, top_k=10)
        assert result == []


class TestExploration:
    """Tests for exploration module."""
    
    def test_exploration_import(self):
        """Should be able to import ExplorationManager."""
        from src.models.exploration import ExplorationManager
        assert ExplorationManager is not None
    
    def test_thompson_sampling_convergence(self):
        """Thompson sampling should converge: items with more 
        positive feedback should have higher scores."""
        from src.models.exploration import ExplorationManager
        
        # Create minimal mock objects
        class MockEmbeddingManager:
            embedding_dim = 128
            normalized_embeddings = np.random.rand(100, 128).astype(np.float32)
            idx_to_content_id = {i: f"C{i}" for i in range(100)}
            def get_embedding(self, cid):
                return np.random.rand(128).astype(np.float32)
        
        class MockContentFeatureExt:
            content_catalog = None
            def get_popular_by_genre(self, genre, top_k):
                return []
            def get_content_metadata(self, cid):
                return {"genre": "action"}
        
        mock_emb = MockEmbeddingManager()
        mock_cfe = MockContentFeatureExt()
        
        mgr = ExplorationManager(mock_emb, mock_cfe)
        
        # Simulate feedback: item A gets positive, item B gets negative
        for _ in range(100):
            mgr.update_feedback("item_A", was_positive=True)
            mgr.update_feedback("item_B", was_positive=False)
        
        # Item A should have much higher alpha
        assert mgr._item_alpha["item_A"] > mgr._item_alpha["item_B"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
