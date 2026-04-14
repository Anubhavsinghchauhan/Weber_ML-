"""
End-to-end integration test for StreamFlix Recommendation System.

Tests the full pipeline from data loading to API response.
Requires models to be trained first (run src/train_pipeline.py).
"""

import os
import sys
import pytest
import numpy as np
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)


class TestEndToEnd:
    """End-to-end integration tests."""
    
    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up test fixtures."""
        self.models_dir = os.path.join(PROJECT_ROOT, "models")
        self.has_models = os.path.exists(
            os.path.join(self.models_dir, "ranking_model.pkl")
        )
    
    def test_data_loading(self):
        """Should load all datasets without error."""
        from src.data.preprocessing import DataLoader
        
        loader = DataLoader()
        loader.load_all()
        
        assert loader.user_profiles is not None
        assert len(loader.user_profiles) > 0
        assert loader.content_catalog is not None
        assert len(loader.content_catalog) > 0
        assert loader.viewing_history is not None
        assert len(loader.viewing_history) > 0
        assert loader.content_embeddings is not None
        assert loader.content_embeddings.shape[1] == 128
    
    def test_interaction_matrix(self):
        """Interaction matrix should be sparse and correctly shaped."""
        from src.data.preprocessing import DataLoader
        
        loader = DataLoader()
        loader.load_all()
        matrix = loader.build_interaction_matrix()
        
        assert matrix.shape[0] == len(loader.user_id_to_idx)
        assert matrix.shape[1] == len(loader.content_id_to_idx)
        assert matrix.nnz > 0
        assert matrix.dtype == np.float32
    
    def test_embedding_manager(self):
        """Embedding manager should compute similarities correctly."""
        from src.data.preprocessing import DataLoader
        from src.data.embeddings import EmbeddingManager
        
        loader = DataLoader()
        loader.load_all()
        
        emb_mgr = EmbeddingManager(
            loader.content_embeddings,
            loader.content_id_to_idx,
            loader.idx_to_content_id,
        )
        
        # Get a content embedding - find one with non-zero norm
        emb = None
        test_cid = None
        for cid in list(loader.content_id_to_idx.keys())[:100]:
            candidate_emb = emb_mgr.get_embedding(cid)
            if candidate_emb is not None and np.linalg.norm(candidate_emb) > 0.1:
                emb = candidate_emb
                test_cid = cid
                break
        
        assert emb is not None, "No content with non-zero embedding found"
        assert emb.shape == (128,)
        
        # Find similar
        similar = emb_mgr.find_similar(emb, top_k=10)
        assert len(similar) == 10
        assert similar[0][1] > similar[-1][1]  # Should be sorted
    
    def test_full_recommendation_pipeline(self):
        """Should generate recommendations end-to-end."""
        if not self.has_models:
            pytest.skip("Models not trained yet")
        
        from src.data.preprocessing import DataLoader
        from src.data.embeddings import EmbeddingManager
        from src.features.user_features import UserFeatureExtractor
        from src.features.content_features import ContentFeatureExtractor
        from src.features.interaction_features import InteractionFeatureExtractor
        from src.models.candidate_generation import (
            CollaborativeFilter, ContentBasedRetriever,
            PopularityRetriever, CandidateGenerator,
        )
        from src.models.ranking_model import RankingModel
        from src.models.exploration import ExplorationManager
        
        # Load everything
        loader = DataLoader()
        loader.load_all()
        
        emb_mgr = EmbeddingManager(
            loader.content_embeddings,
            loader.content_id_to_idx,
            loader.idx_to_content_id,
        )
        
        user_ext = UserFeatureExtractor(
            loader.user_profiles, loader.viewing_history,
            emb_mgr, loader.user_id_to_idx,
        )
        user_ext.compute_all_user_embeddings()
        
        content_ext = ContentFeatureExtractor(
            loader.content_catalog, loader.content_id_to_idx,
        )
        
        interaction_ext = InteractionFeatureExtractor()
        
        # Load CF model
        cf = CollaborativeFilter()
        cf.load(
            os.path.join(self.models_dir, "als_user_factors.npy"),
            os.path.join(self.models_dir, "als_item_factors.npy"),
        )
        
        # Candidate generator
        cb = ContentBasedRetriever(emb_mgr)
        pop = PopularityRetriever(loader.content_catalog)
        cg = CandidateGenerator(
            cf, cb, pop, emb_mgr,
            loader.user_id_to_idx,
            loader.content_id_to_idx,
            loader.idx_to_content_id,
        )
        
        # Pick a user
        test_user = list(loader.user_id_to_idx.keys())[0]
        user_emb = user_ext.get_user_embedding(test_user)
        user_prefs = user_ext.get_genre_preferences(test_user)
        watched = set(
            loader.viewing_history[
                loader.viewing_history["user_id"] == test_user
            ]["content_id"].values
        )
        
        # Generate candidates
        start = time.time()
        candidates = cg.generate(
            test_user, user_emb, user_prefs, watched
        )
        candidate_time = (time.time() - start) * 1000
        
        assert len(candidates) > 0
        assert len(candidates) <= 500
        
        # Rank
        ranking_model = RankingModel()
        ranking_model.load(os.path.join(self.models_dir, "ranking_model.pkl"))
        
        user_features = user_ext.extract_feature_vector(test_user)
        user_temporal = user_ext.get_temporal_pattern(test_user)
        
        start = time.time()
        ranked = ranking_model.rank_candidates(
            [c["content_id"] for c in candidates],
            user_features, user_emb, user_prefs, user_temporal,
            content_ext, emb_mgr, interaction_ext,
        )
        ranking_time = (time.time() - start) * 1000
        
        assert len(ranked) == len(candidates)
        
        # Total latency check
        total_ms = candidate_time + ranking_time
        print(f"\nLatency: candidates={candidate_time:.1f}ms, "
              f"ranking={ranking_time:.1f}ms, total={total_ms:.1f}ms")
        
        # Should be reasonably fast (relaxed for test environment)
        assert total_ms < 5000, f"Total latency {total_ms:.1f}ms exceeds 5s"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
