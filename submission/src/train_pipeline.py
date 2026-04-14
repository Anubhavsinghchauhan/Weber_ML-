"""
Training pipeline for StreamFlix Recommendation System.

Runs the full training pipeline:
1. Load and preprocess data
2. Compute user embeddings
3. Train ALS collaborative filtering
4. Build training data for ranking model
5. Train LightGBM ranking model
6. Evaluate on validation set
7. Save all model artifacts

Usage:
    cd submission
    python -m src.train_pipeline
"""

import os
import sys
import time
import json
import logging
import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config import get_config, get_data_paths
from src.data.preprocessing import DataLoader
from src.data.embeddings import EmbeddingManager
from src.features.user_features import UserFeatureExtractor
from src.features.content_features import ContentFeatureExtractor
from src.features.interaction_features import InteractionFeatureExtractor
from src.models.candidate_generation import CollaborativeFilter
from src.models.ranking_model import RankingModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run the full training pipeline."""
    total_start = time.time()
    config = get_config()
    
    # ═══════════════════════════════════════
    # Step 1: Load and Preprocess Data
    # ═══════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 1: Loading and preprocessing data")
    logger.info("=" * 60)
    
    data_loader = DataLoader(config)
    data_loader.load_all()
    
    logger.info(f"Users: {len(data_loader.user_id_to_idx)}")
    logger.info(f"Content: {len(data_loader.content_id_to_idx)}")
    logger.info(f"Viewing history: {len(data_loader.viewing_history)}")
    logger.info(f"Content embeddings: {data_loader.content_embeddings.shape}")
    
    # Save processed data
    data_loader.save_processed_data()
    logger.info("Processed data saved")
    
    # ═══════════════════════════════════════
    # Step 2: Build Interaction Matrix & Train ALS
    # ═══════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 2: Training Collaborative Filtering (ALS)")
    logger.info("=" * 60)
    
    interaction_matrix = data_loader.build_interaction_matrix()
    logger.info(
        f"Interaction matrix: {interaction_matrix.shape}, "
        f"nnz: {interaction_matrix.nnz}, "
        f"density: {interaction_matrix.nnz / (interaction_matrix.shape[0] * interaction_matrix.shape[1]):.4%}"
    )
    
    als_config = config["candidate_generation"]["als"]
    cf_model = CollaborativeFilter(
        n_factors=als_config["factors"],
        regularization=als_config["regularization"],
        iterations=als_config["iterations"],
        alpha=als_config["alpha"],
    )
    cf_model.fit(interaction_matrix)
    
    # Save ALS factors
    models_dir = os.path.join(PROJECT_ROOT, config["data"]["models_dir"])
    os.makedirs(models_dir, exist_ok=True)
    
    cf_model.save(
        os.path.join(models_dir, "als_user_factors.npy"),
        os.path.join(models_dir, "als_item_factors.npy"),
    )
    logger.info("ALS model factors saved")
    
    # ═══════════════════════════════════════
    # Step 3: Compute User Embeddings
    # ═══════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 3: Computing user embeddings")
    logger.info("=" * 60)
    
    embedding_manager = EmbeddingManager(
        content_embeddings=data_loader.content_embeddings,
        content_id_to_idx=data_loader.content_id_to_idx,
        idx_to_content_id=data_loader.idx_to_content_id,
    )
    
    user_feature_ext = UserFeatureExtractor(
        user_profiles=data_loader.user_profiles,
        viewing_history=data_loader.viewing_history,
        embedding_manager=embedding_manager,
        user_id_to_idx=data_loader.user_id_to_idx,
    )
    
    user_embeddings = user_feature_ext.compute_all_user_embeddings()
    user_feature_ext.save_user_embeddings(
        os.path.join(models_dir, "user_embeddings.npy")
    )
    logger.info(f"User embeddings computed for {len(user_embeddings)} users")
    
    # ═══════════════════════════════════════
    # Step 4: Build Training Data for Ranker
    # ═══════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 4: Building training data for ranking model")
    logger.info("=" * 60)
    
    content_feature_ext = ContentFeatureExtractor(
        content_catalog=data_loader.content_catalog,
        content_id_to_idx=data_loader.content_id_to_idx,
    )
    
    interaction_ext = InteractionFeatureExtractor()
    
    ranking_model = RankingModel(config)
    
    features, labels, groups = ranking_model.build_training_data(
        viewing_history=data_loader.viewing_history,
        user_feature_extractor=user_feature_ext,
        content_feature_extractor=content_feature_ext,
        interaction_extractor=interaction_ext,
        embedding_manager=embedding_manager,
        content_id_to_idx=data_loader.content_id_to_idx,
        max_users=5000,
    )
    
    logger.info(f"Training data: {features.shape[0]} samples, "
                f"{features.shape[1]} features, {len(groups)} groups")
    
    # ═══════════════════════════════════════
    # Step 5: Train LightGBM Ranking Model
    # ═══════════════════════════════════════
    logger.info("=" * 60)
    logger.info("STEP 5: Training LightGBM ranking model")
    logger.info("=" * 60)
    
    metrics = ranking_model.train(features, labels, groups, val_split=0.2)
    
    logger.info("=" * 40)
    logger.info("VALIDATION METRICS:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value:.4f}")
    logger.info("=" * 40)
    
    # Save model
    ranking_model.save(os.path.join(models_dir, "ranking_model.pkl"))
    
    # Save feature importance
    top_features = ranking_model.get_top_features(n=20)
    logger.info("\nTop 20 Feature Importances:")
    for name, importance in top_features:
        logger.info(f"  {name}: {importance}")
    
    # Save metrics and feature importance
    results = {
        "metrics": metrics,
        "feature_importance": dict(top_features),
        "training_samples": int(features.shape[0]),
        "num_features": int(features.shape[1]),
        "num_groups": int(len(groups)),
    }
    
    with open(os.path.join(models_dir, "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # ═══════════════════════════════════════
    # Step 6: Copy content embeddings
    # ═══════════════════════════════════════
    import shutil
    src_emb = os.path.join(PROJECT_ROOT, config["data"]["raw_data_dir"], "content_embeddings.npy")
    dst_emb = os.path.join(models_dir, "content_embeddings.npy")
    if os.path.exists(src_emb) and not os.path.exists(dst_emb):
        shutil.copy2(src_emb, dst_emb)
        logger.info("Content embeddings copied to models directory")
    
    # ═══════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════
    total_elapsed = time.time() - total_start
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETE")
    logger.info(f"Total time: {total_elapsed:.1f}s")
    logger.info(f"Models saved to: {models_dir}")
    logger.info("Artifacts:")
    for f in os.listdir(models_dir):
        fpath = os.path.join(models_dir, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        logger.info(f"  {f}: {size_mb:.1f} MB")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
