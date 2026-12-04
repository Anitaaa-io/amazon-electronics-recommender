"""
Phase 11: Hybrid Candidate Retrieval and Hybrid Scoring Engine.
Blends Collaborative Filtering (ALS / Item-CF), Semantic Vector Similarity, and Popularity signals.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS, DEFAULT_ALS_WEIGHT, DEFAULT_SEMANTIC_WEIGHT
from src.evaluation.metrics import evaluate_batch_recommendations
from src.models.popularity import PopularityRecommender
from src.models.collaborative_filtering import ALSMatrixFactorizationRecommender
from src.models.embeddings import SemanticEmbeddingRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Hybrid Recommender combining Collaborative Filtering, Semantic Similarity, and Popularity.
    """
    def __init__(self, als_weight: float = DEFAULT_ALS_WEIGHT, semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT):
        self.als_weight = als_weight
        self.semantic_weight = semantic_weight
        self.popularity_model = PopularityRecommender()
        self.als_model = ALSMatrixFactorizationRecommender()
        self.semantic_model = SemanticEmbeddingRecommender()

    def fit_or_load_components(self, train_df: pd.DataFrame, catalog_df: pd.DataFrame, n_users: int, n_items: int):
        logger.info("Fitting/Loading Hybrid component models...")
        self.popularity_model.load_or_fit(train_df)
        self.als_model.load_or_fit(train_df, n_users, n_items)
        self.semantic_model.fit_or_load(catalog_df)
        logger.info("Hybrid recommender components initialized.")

    def recommend_for_user(
        self,
        user_idx: int,
        user_pos_items: Set[int],
        top_k: int = 50,
        exclude_items: Set[int] = None
    ) -> List[int]:
        candidate_scores: Dict[int, float] = {}

        # 1. Candidate Source A: ALS Collaborative Filtering
        als_recs = self.als_model.recommend_for_user(user_idx, top_k=100, exclude_items=exclude_items)
        for rank, item in enumerate(als_recs):
            rank_score = 1.0 / (rank + 1.0)
            candidate_scores[item] = candidate_scores.get(item, 0.0) + self.als_weight * rank_score

        # 2. Candidate Source B: Semantic Vector Similarity
        sem_recs = self.semantic_model.recommend_for_user(user_pos_items, top_k=100, exclude_items=exclude_items)
        for rank, item in enumerate(sem_recs):
            rank_score = 1.0 / (rank + 1.0)
            candidate_scores[item] = candidate_scores.get(item, 0.0) + self.semantic_weight * rank_score

        # 3. Fallback/Cold-start blend: Popularity
        if len(candidate_scores) < top_k:
            pop_recs = self.popularity_model.recommend(user_idx=user_idx, top_k=top_k, exclude_items=exclude_items)
            for rank, item in enumerate(pop_recs):
                if item not in candidate_scores:
                    rank_score = 1.0 / (rank + 50.0)
                    candidate_scores[item] = rank_score

        sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        return [item for item, score in sorted_candidates[:top_k]]


def evaluate_hybrid_recommender() -> Dict[str, Any]:
    logger.info("Loading data for Hybrid Recommender evaluation...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet")

    n_users = max(train_df['user_idx'].max(), val_df['user_idx'].max(), test_df['user_idx'].max()) + 1
    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    train_pos_user_items = train_df[train_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_users_sample = list(val_gt.keys())[:3000]
    test_users_sample = list(test_gt.keys())[:3000]

    hybrid = HybridRecommender(als_weight=0.60, semantic_weight=0.40)
    hybrid.fit_or_load_components(train_df, catalog_df, n_users, n_items)

    logger.info("Evaluating Hybrid Recommender on Validation Set...")
    val_recs = {
        u: hybrid.recommend_for_user(
            u, train_pos_user_items.get(u, set()), top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in val_users_sample
    }
    val_metrics = evaluate_batch_recommendations(val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating Hybrid Recommender on Test Set...")
    test_recs = {
        u: hybrid.recommend_for_user(
            u, train_pos_user_items.get(u, set()), top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in test_users_sample
    }
    test_metrics = evaluate_batch_recommendations(test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    results = {
        "model_name": "Hybrid (ALS 0.60 + Semantic 0.40 + Popularity Fallback)",
        "config": {"als_weight": 0.60, "semantic_weight": 0.40},
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase11_hybrid_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 11 Hybrid Recommender evaluation complete. Saved report to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_hybrid_recommender()
