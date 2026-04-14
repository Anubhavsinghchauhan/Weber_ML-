"""
Evaluation metrics for recommendation systems.

Implements nDCG@K, MRR, Hit Rate@K, Coverage, Serendipity, and Exploration Rate.
"""

import numpy as np
from typing import List, Dict, Set, Optional


def dcg_at_k(relevance_scores: np.ndarray, k: int) -> float:
    """Compute Discounted Cumulative Gain at K.
    
    Args:
        relevance_scores: Array of relevance scores in ranked order.
        k: Number of top items to consider.
    
    Returns:
        DCG@K value.
    """
    relevance_scores = np.asarray(relevance_scores)[:k]
    if len(relevance_scores) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(relevance_scores) + 2))
    return np.sum(relevance_scores / discounts)


def ndcg_at_k(relevance_scores: np.ndarray, k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain at K.
    
    Args:
        relevance_scores: Array of relevance scores in ranked order.
        k: Number of top items to consider.
    
    Returns:
        nDCG@K value in [0, 1].
    """
    actual_dcg = dcg_at_k(relevance_scores, k)
    ideal_relevance = np.sort(relevance_scores)[::-1]
    ideal_dcg = dcg_at_k(ideal_relevance, k)
    
    if ideal_dcg == 0:
        return 0.0
    return actual_dcg / ideal_dcg


def mean_reciprocal_rank(ranked_relevance: List[np.ndarray]) -> float:
    """Compute Mean Reciprocal Rank across multiple queries.
    
    Args:
        ranked_relevance: List of arrays, each containing binary relevance 
                         scores in ranked order for a query.
    
    Returns:
        MRR value in [0, 1].
    """
    reciprocal_ranks = []
    for relevance in ranked_relevance:
        relevance = np.asarray(relevance)
        relevant_positions = np.where(relevance > 0)[0]
        if len(relevant_positions) > 0:
            reciprocal_ranks.append(1.0 / (relevant_positions[0] + 1))
        else:
            reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def hit_rate_at_k(ranked_relevance: List[np.ndarray], k: int) -> float:
    """Compute Hit Rate at K: fraction of queries with at least one 
    relevant item in top K.
    
    Args:
        ranked_relevance: List of arrays with binary relevance scores.
        k: Number of top items to consider.
    
    Returns:
        Hit Rate@K value in [0, 1].
    """
    hits = 0
    for relevance in ranked_relevance:
        relevance = np.asarray(relevance)[:k]
        if np.any(relevance > 0):
            hits += 1
    
    return hits / len(ranked_relevance) if ranked_relevance else 0.0


def catalog_coverage(
    recommended_items: List[List[str]], 
    total_catalog_size: int
) -> float:
    """Compute catalog coverage: fraction of catalog recommended at least once.
    
    Args:
        recommended_items: List of recommendation lists (each is list of content_ids).
        total_catalog_size: Total number of items in the catalog.
    
    Returns:
        Coverage value in [0, 1].
    """
    all_recommended = set()
    for items in recommended_items:
        all_recommended.update(items)
    
    return len(all_recommended) / total_catalog_size if total_catalog_size > 0 else 0.0


def serendipity_score(
    recommended_embeddings: np.ndarray,
    user_embedding: np.ndarray
) -> float:
    """Compute serendipity: how surprising the recommendations are.
    
    Measured as 1 - mean cosine similarity between recommended items 
    and user profile.
    
    Args:
        recommended_embeddings: Matrix of recommended item embeddings (N x D).
        user_embedding: User embedding vector (D,).
    
    Returns:
        Serendipity score in [0, 1]. Higher = more surprising.
    """
    if len(recommended_embeddings) == 0:
        return 0.0
    
    # Normalize
    user_norm = user_embedding / (np.linalg.norm(user_embedding) + 1e-8)
    rec_norms = recommended_embeddings / (
        np.linalg.norm(recommended_embeddings, axis=1, keepdims=True) + 1e-8
    )
    
    similarities = rec_norms @ user_norm
    return float(1.0 - np.mean(similarities))


def diversity_score(recommended_embeddings: np.ndarray) -> float:
    """Compute intra-list diversity: average pairwise distance between 
    recommended items.
    
    Args:
        recommended_embeddings: Matrix of recommended item embeddings (N x D).
    
    Returns:
        Diversity score in [0, 1]. Higher = more diverse.
    """
    if len(recommended_embeddings) < 2:
        return 0.0
    
    # Normalize
    norms = recommended_embeddings / (
        np.linalg.norm(recommended_embeddings, axis=1, keepdims=True) + 1e-8
    )
    
    # Pairwise cosine similarity
    sim_matrix = norms @ norms.T
    n = len(sim_matrix)
    
    # Average off-diagonal similarity
    mask = ~np.eye(n, dtype=bool)
    avg_similarity = np.mean(sim_matrix[mask])
    
    return float(1.0 - avg_similarity)


def exploration_rate(
    num_exploration_items: int, 
    total_recommendations: int
) -> float:
    """Compute exploration rate: fraction of recommendations from exploration.
    
    Args:
        num_exploration_items: Number of exploration items in recommendations.
        total_recommendations: Total number of recommendations.
    
    Returns:
        Exploration rate in [0, 1].
    """
    if total_recommendations == 0:
        return 0.0
    return num_exploration_items / total_recommendations


def evaluate_recommendations(
    predictions: List[Dict],
    ground_truth: Dict[str, Set[str]],
    k: int = 10,
    content_embeddings: Optional[np.ndarray] = None,
    content_id_to_idx: Optional[Dict[str, int]] = None,
    user_embeddings: Optional[Dict[str, np.ndarray]] = None,
    total_catalog_size: int = 50000,
) -> Dict[str, float]:
    """Compute all evaluation metrics for a set of recommendations.
    
    Args:
        predictions: List of dicts with 'user_id' and 'recommended_ids' keys.
        ground_truth: Dict mapping user_id to set of relevant content_ids.
        k: Number of top items for metrics.
        content_embeddings: Optional content embedding matrix for diversity/serendipity.
        content_id_to_idx: Optional mapping from content_id to embedding index.
        user_embeddings: Optional dict mapping user_id to embedding for serendipity.
        total_catalog_size: Total catalog size for coverage.
    
    Returns:
        Dictionary of metric names to values.
    """
    all_relevance = []
    all_recommended = []
    ndcg_scores = []
    
    for pred in predictions:
        user_id = pred["user_id"]
        rec_ids = pred["recommended_ids"][:k]
        all_recommended.append(rec_ids)
        
        relevant = ground_truth.get(user_id, set())
        relevance = np.array([1.0 if rid in relevant else 0.0 for rid in rec_ids])
        all_relevance.append(relevance)
        ndcg_scores.append(ndcg_at_k(relevance, k))
    
    metrics = {
        f"nDCG@{k}": float(np.mean(ndcg_scores)),
        f"HitRate@{k}": hit_rate_at_k(all_relevance, k),
        "MRR": mean_reciprocal_rank(all_relevance),
        "Coverage": catalog_coverage(all_recommended, total_catalog_size),
    }
    
    # Compute diversity and serendipity if embeddings provided
    if content_embeddings is not None and content_id_to_idx is not None:
        diversities = []
        serendipities = []
        for pred in predictions:
            rec_ids = pred["recommended_ids"][:k]
            user_id = pred["user_id"]
            
            # Get embeddings for recommended items
            valid_indices = [content_id_to_idx[rid] for rid in rec_ids 
                          if rid in content_id_to_idx]
            if valid_indices:
                rec_embs = content_embeddings[valid_indices]
                diversities.append(diversity_score(rec_embs))
                
                if user_embeddings and user_id in user_embeddings:
                    serendipities.append(
                        serendipity_score(rec_embs, user_embeddings[user_id])
                    )
        
        if diversities:
            metrics["Diversity"] = float(np.mean(diversities))
        if serendipities:
            metrics["Serendipity"] = float(np.mean(serendipities))
    
    return metrics
