"""
Content embedding utilities for StreamFlix Recommendation System.

Handles loading, normalization, and similarity computation for 
pre-computed BERT content embeddings.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.decomposition import PCA


class EmbeddingManager:
    """Manages content embeddings and provides similarity operations."""
    
    def __init__(
        self, 
        content_embeddings: np.ndarray,
        content_id_to_idx: Dict[str, int],
        idx_to_content_id: Dict[int, str],
    ):
        """Initialize EmbeddingManager.
        
        Args:
            content_embeddings: Pre-computed embeddings (N x D).
            content_id_to_idx: Mapping from content_id to matrix index.
            idx_to_content_id: Reverse mapping from index to content_id.
        """
        self.raw_embeddings = content_embeddings.astype(np.float32)
        self.content_id_to_idx = content_id_to_idx
        self.idx_to_content_id = idx_to_content_id
        
        # Pre-normalize for cosine similarity
        norms = np.linalg.norm(self.raw_embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.normalized_embeddings = self.raw_embeddings / norms
        # Handle any NaN values from edge cases
        self.normalized_embeddings = np.nan_to_num(
            self.normalized_embeddings, nan=0.0, posinf=0.0, neginf=0.0
        )
        
        # PCA-compressed version for ranking features
        self._pca: Optional[PCA] = None
        self._compressed_embeddings: Optional[np.ndarray] = None
    
    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimensionality."""
        return self.raw_embeddings.shape[1]
    
    @property
    def num_items(self) -> int:
        """Return the number of content items."""
        return self.raw_embeddings.shape[0]
    
    def get_embedding(self, content_id: str) -> Optional[np.ndarray]:
        """Get the normalized embedding for a content item.
        
        Args:
            content_id: Content identifier.
        
        Returns:
            Normalized embedding vector (D,) or None if not found.
        """
        idx = self.content_id_to_idx.get(content_id)
        if idx is None:
            return None
        return self.normalized_embeddings[idx]
    
    def get_embeddings_batch(self, content_ids: List[str]) -> np.ndarray:
        """Get embeddings for multiple content items.
        
        Args:
            content_ids: List of content identifiers.
        
        Returns:
            Embedding matrix (N x D). Missing items get zero vectors.
        """
        embeddings = np.zeros(
            (len(content_ids), self.embedding_dim), dtype=np.float32
        )
        for i, cid in enumerate(content_ids):
            idx = self.content_id_to_idx.get(cid)
            if idx is not None:
                embeddings[i] = self.normalized_embeddings[idx]
        return embeddings
    
    def compute_user_embedding(
        self,
        watched_content_ids: List[str],
        weights: Optional[List[float]] = None,
    ) -> np.ndarray:
        """Compute user embedding as weighted average of watched content embeddings.
        
        Args:
            watched_content_ids: List of content IDs the user has watched.
            weights: Optional weights (e.g., completion_rate). 
                    Uniform weights if None.
        
        Returns:
            User embedding vector (D,), L2-normalized.
        """
        if not watched_content_ids:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        embeddings = self.get_embeddings_batch(watched_content_ids)
        
        if weights is None:
            weights = np.ones(len(watched_content_ids), dtype=np.float32)
        else:
            weights = np.array(weights, dtype=np.float32)
        
        # Weighted average
        weights = weights / (weights.sum() + 1e-8)
        user_emb = (embeddings.T @ weights)
        
        # Normalize
        norm = np.linalg.norm(user_emb)
        if norm > 1e-8:
            user_emb = user_emb / norm
        
        return user_emb
    
    def find_similar(
        self,
        query_embedding: np.ndarray,
        top_k: int = 200,
        exclude_ids: Optional[set] = None,
    ) -> List[Tuple[str, float]]:
        """Find most similar content items to a query embedding.
        
        Uses exact cosine similarity (fast enough for 50K items).
        
        Args:
            query_embedding: Query embedding vector (D,).
            top_k: Number of top results to return.
            exclude_ids: Set of content_ids to exclude.
        
        Returns:
            List of (content_id, similarity_score) tuples, sorted descending.
        """
        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm < 1e-8:
            return []
        query_normalized = query_embedding / norm
        
        # Cosine similarity with all items
        similarities = self.normalized_embeddings @ query_normalized
        # Handle NaN values
        similarities = np.nan_to_num(similarities, nan=-1.0)
        
        # Get top indices
        if exclude_ids:
            exclude_indices = {
                self.content_id_to_idx[cid] 
                for cid in exclude_ids 
                if cid in self.content_id_to_idx
            }
            for idx in exclude_indices:
                similarities[idx] = -1.0
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            content_id = self.idx_to_content_id[idx]
            score = float(similarities[idx])
            if score > -0.99:  # Skip excluded items
                results.append((content_id, score))
        
        return results
    
    def compress_embeddings(self, n_components: int = 8) -> np.ndarray:
        """Compress embeddings using PCA for use as ranker features.
        
        Args:
            n_components: Number of PCA components.
        
        Returns:
            Compressed embedding matrix (N x n_components).
        """
        if self._compressed_embeddings is None or (
            self._pca is not None and self._pca.n_components != n_components
        ):
            self._pca = PCA(n_components=n_components)
            self._compressed_embeddings = self._pca.fit_transform(
                self.raw_embeddings
            ).astype(np.float32)
        
        return self._compressed_embeddings
    
    def get_compressed_embedding(self, content_id: str) -> Optional[np.ndarray]:
        """Get PCA-compressed embedding for a content item.
        
        Args:
            content_id: Content identifier.
        
        Returns:
            Compressed embedding vector or None.
        """
        if self._compressed_embeddings is None:
            self.compress_embeddings()
        
        idx = self.content_id_to_idx.get(content_id)
        if idx is None:
            return None
        return self._compressed_embeddings[idx]
    
    def cosine_similarity(
        self, embedding_a: np.ndarray, embedding_b: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings.
        
        Args:
            embedding_a: First embedding vector.
            embedding_b: Second embedding vector.
        
        Returns:
            Cosine similarity in [-1, 1].
        """
        norm_a = np.linalg.norm(embedding_a)
        norm_b = np.linalg.norm(embedding_b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0
        return float(np.dot(embedding_a, embedding_b) / (norm_a * norm_b))
