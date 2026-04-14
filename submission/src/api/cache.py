"""
Caching layer for StreamFlix Recommendation System.

Implements an LRU cache with TTL for user recommendations and 
user embeddings. Provides cache invalidation on new watch events.
"""

import time
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from collections import OrderedDict
import logging

logger = logging.getLogger(__name__)


class TTLCache:
    """Thread-safe LRU cache with Time-To-Live (TTL) expiration.
    
    Used to cache:
    - User recommendation results (invalidated on new watch)
    - User embeddings (invalidated on new watch)
    """
    
    def __init__(self, maxsize: int = 10000, ttl_seconds: int = 300):
        """Initialize TTLCache.
        
        Args:
            maxsize: Maximum number of cache entries.
            ttl_seconds: Time-to-live in seconds for each entry.
        """
        self.maxsize = maxsize
        self.ttl_seconds = ttl_seconds
        self._cache: OrderedDict = OrderedDict()
        self._timestamps: Dict[str, float] = {}
        self._lock = threading.Lock()
        
        # Stats
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """Get a value from the cache.
        
        Args:
            key: Cache key.
        
        Returns:
            Cached value or None if not found/expired.
        """
        with self._lock:
            if key not in self._cache:
                self.misses += 1
                return None
            
            # Check TTL
            if time.time() - self._timestamps[key] > self.ttl_seconds:
                # Expired
                del self._cache[key]
                del self._timestamps[key]
                self.misses += 1
                return None
            
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            self.hits += 1
            return self._cache[key]
    
    def set(self, key: str, value: Any):
        """Set a value in the cache.
        
        Args:
            key: Cache key.
            value: Value to cache.
        """
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.maxsize:
                    # Remove oldest entry
                    oldest_key, _ = self._cache.popitem(last=False)
                    del self._timestamps[oldest_key]
            
            self._cache[key] = value
            self._timestamps[key] = time.time()
    
    def invalidate(self, key: str):
        """Remove a specific key from the cache.
        
        Args:
            key: Cache key to invalidate.
        """
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                del self._timestamps[key]
                logger.debug(f"Cache invalidated for key: {key}")
    
    def invalidate_prefix(self, prefix: str):
        """Remove all keys matching a prefix.
        
        Useful for invalidating all cached results for a user.
        
        Args:
            prefix: Key prefix to match.
        """
        with self._lock:
            keys_to_remove = [
                k for k in self._cache if k.startswith(prefix)
            ]
            for key in keys_to_remove:
                del self._cache[key]
                del self._timestamps[key]
            
            if keys_to_remove:
                logger.debug(
                    f"Cache invalidated {len(keys_to_remove)} entries "
                    f"with prefix: {prefix}"
                )
    
    def clear(self):
        """Clear the entire cache."""
        with self._lock:
            self._cache.clear()
            self._timestamps.clear()
            self.hits = 0
            self.misses = 0
    
    def stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dict with cache stats.
        """
        total = self.hits + self.misses
        return {
            "size": len(self._cache),
            "maxsize": self.maxsize,
            "ttl_seconds": self.ttl_seconds,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hits / total if total > 0 else 0.0,
        }


class RecommendationCache:
    """Manages caching for the recommendation pipeline.
    
    Two cache layers:
    1. User embeddings (recomputed on new watch)
    2. Full recommendation results (invalidated on context change)
    """
    
    def __init__(
        self,
        rec_cache_size: int = 10000,
        rec_ttl: int = 300,
        emb_cache_size: int = 50000,
        emb_ttl: int = 3600,
    ):
        """Initialize RecommendationCache.
        
        Args:
            rec_cache_size: Max recommendation cache entries.
            rec_ttl: Recommendation cache TTL in seconds.
            emb_cache_size: Max embedding cache entries.
            emb_ttl: Embedding cache TTL in seconds.
        """
        self.recommendation_cache = TTLCache(
            maxsize=rec_cache_size, ttl_seconds=rec_ttl
        )
        self.embedding_cache = TTLCache(
            maxsize=emb_cache_size, ttl_seconds=emb_ttl
        )
    
    def get_recommendations(
        self, user_id: str, context_key: str
    ) -> Optional[List[Dict]]:
        """Get cached recommendations for a user + context.
        
        Args:
            user_id: User identifier.
            context_key: Context hash (device + time_of_day).
        
        Returns:
            Cached recommendations or None.
        """
        key = f"rec:{user_id}:{context_key}"
        return self.recommendation_cache.get(key)
    
    def set_recommendations(
        self, user_id: str, context_key: str, recommendations: List[Dict]
    ):
        """Cache recommendations for a user + context.
        
        Args:
            user_id: User identifier.
            context_key: Context hash.
            recommendations: List of recommendation dicts.
        """
        key = f"rec:{user_id}:{context_key}"
        self.recommendation_cache.set(key, recommendations)
    
    def invalidate_user(self, user_id: str):
        """Invalidate all cached data for a user (after new watch).
        
        Args:
            user_id: User identifier.
        """
        self.recommendation_cache.invalidate_prefix(f"rec:{user_id}:")
        self.embedding_cache.invalidate(f"emb:{user_id}")
    
    def stats(self) -> Dict[str, Dict]:
        """Get cache statistics for both layers.
        
        Returns:
            Dict with recommendation and embedding cache stats.
        """
        return {
            "recommendations": self.recommendation_cache.stats(),
            "embeddings": self.embedding_cache.stats(),
        }
