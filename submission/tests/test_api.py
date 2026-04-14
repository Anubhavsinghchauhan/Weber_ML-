"""
API endpoint tests for StreamFlix Recommendation System.
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


class TestCacheModule:
    """Tests for the caching module (no server needed)."""
    
    def test_ttl_cache_set_get(self):
        """Should set and get cached values."""
        from src.api.cache import TTLCache
        cache = TTLCache(maxsize=100, ttl_seconds=60)
        cache.set("key1", {"data": "value1"})
        result = cache.get("key1")
        assert result == {"data": "value1"}
    
    def test_ttl_cache_miss(self):
        """Should return None for missing keys."""
        from src.api.cache import TTLCache
        cache = TTLCache()
        assert cache.get("nonexistent") is None
    
    def test_ttl_cache_invalidate(self):
        """Should remove specific keys."""
        from src.api.cache import TTLCache
        cache = TTLCache()
        cache.set("key1", "value1")
        cache.invalidate("key1")
        assert cache.get("key1") is None
    
    def test_ttl_cache_prefix_invalidation(self):
        """Should remove all keys with matching prefix."""
        from src.api.cache import TTLCache
        cache = TTLCache()
        cache.set("user:1:rec", "rec1")
        cache.set("user:1:emb", "emb1")
        cache.set("user:2:rec", "rec2")
        
        cache.invalidate_prefix("user:1")
        assert cache.get("user:1:rec") is None
        assert cache.get("user:1:emb") is None
        assert cache.get("user:2:rec") == "rec2"
    
    def test_ttl_cache_maxsize(self):
        """Should evict oldest entries when maxsize is reached."""
        from src.api.cache import TTLCache
        cache = TTLCache(maxsize=3, ttl_seconds=60)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)  # Should evict "a"
        
        assert cache.get("a") is None
        assert cache.get("d") == 4
    
    def test_ttl_cache_stats(self):
        """Should track hits and misses."""
        from src.api.cache import TTLCache
        cache = TTLCache()
        cache.set("key1", "value1")
        cache.get("key1")  # hit
        cache.get("key2")  # miss
        
        stats = cache.stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert abs(stats["hit_rate"] - 0.5) < 1e-5
    
    def test_recommendation_cache(self):
        """Should manage recommendations and user invalidation."""
        from src.api.cache import RecommendationCache
        
        cache = RecommendationCache()
        
        recs = [{"content_id": "C1", "score": 0.9}]
        cache.set_recommendations("user1", "mobile:evening", recs)
        
        result = cache.get_recommendations("user1", "mobile:evening")
        assert result == recs
        
        # Invalidate user
        cache.invalidate_user("user1")
        result = cache.get_recommendations("user1", "mobile:evening")
        assert result is None


class TestAPIModels:
    """Tests for Pydantic API models."""
    
    def test_session_context_defaults(self):
        """SessionContext should have sensible defaults."""
        from src.api.app import SessionContext
        ctx = SessionContext()
        assert ctx.device_type == "mobile"
        assert ctx.time_of_day == "evening"
        assert ctx.recent_watches == []
    
    def test_recommendation_request_validation(self):
        """RecommendationRequest should validate num_recommendations."""
        from src.api.app import RecommendationRequest
        
        req = RecommendationRequest(user_id="U-001", num_recommendations=5)
        assert req.num_recommendations == 5
    
    def test_recommendation_request_requires_user_id(self):
        """RecommendationRequest should require user_id."""
        from src.api.app import RecommendationRequest
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            RecommendationRequest(num_recommendations=5)


class TestExplainability:
    """Tests for explainability module."""
    
    def test_explanation_templates_exist(self):
        """All explanation types should have templates."""
        from src.api.explainability import EXPLANATION_TEMPLATES
        
        expected_types = [
            "content_similarity", "genre_match", "collaborative",
            "trending", "quality", "temporal", "new_release",
            "genre_exploration", "serendipity",
        ]
        
        for etype in expected_types:
            assert etype in EXPLANATION_TEMPLATES, f"Missing template: {etype}"
            assert len(EXPLANATION_TEMPLATES[etype]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
