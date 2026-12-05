"""
Phase 6: Popularity Baseline Recommendation Model.
Trained strictly on training set interactions to compute top popular products.
Evaluated on Validation and Test sets.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
import numpy as np

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class _ItemStatsScoreProxy:
    """Zero-copy dict-like proxy reading precomputed pop_score from CompactItemStats."""

    def __init__(self, item_stats: Any):
        self._item_stats = item_stats

    def get(self, item_idx: int, default: float = 0.0) -> float:
        if hasattr(self._item_stats, "get_tuple"):
            cnt, _, _, pop = self._item_stats.get_tuple(int(item_idx))
            return pop if cnt > 0.0 else default
        info = self._item_stats.get(item_idx)
        return float(info.get("pop_score", default)) if info else default


class PopularityRecommender:
    """
    Popularity Recommender Baseline.
    Ranks products based on total positive interactions and interaction volume.
    """
    def __init__(self, smoothing: float = 10.0):
        self.smoothing = smoothing
        self.popular_items_idx: List[int] = []
        self.item_scores: Dict[int, float] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame):
        """Fit popularity model using training data only."""
        logger.info(f"Fitting Popularity Recommender on {len(train_df):,} training interactions...")
        
        # Calculate positive interactions and total count per item
        item_stats = train_df.groupby('item_idx').agg(
            total_count=('rating', 'count'),
            pos_count=('is_relevant', 'sum'),
            mean_rating=('rating', 'mean')
        ).reset_index()

        # Popularity score with Bayesian smoothing: pos_count / (total_count + smoothing) * log1p(total_count)
        item_stats['pop_score'] = (item_stats['pos_count'] / (item_stats['total_count'] + self.smoothing)) * np.log1p(item_stats['total_count'])
        
        # Sort items by popularity score descending
        item_stats.sort_values(by='pop_score', ascending=False, inplace=True)
        
        self.popular_items_idx = item_stats['item_idx'].tolist()
        self.item_scores = dict(zip(item_stats['item_idx'], item_stats['pop_score']))
        self.is_fitted = True
        logger.info(f"Popularity model fitted across {len(self.popular_items_idx):,} catalog items.")

    def load_or_fit(self, train_df: pd.DataFrame = None, item_stats: Any = None):
        """Load precomputed popular items parquet if available, otherwise fit."""
        pop_path = MODELS_DIR / "popularity" / "popular_items.parquet"
        if pop_path.exists():
            logger.info(f"Loading precomputed popular items from {pop_path}...")
            if item_stats is not None:
                pop_df = pd.read_parquet(pop_path, columns=['item_idx'])
                self.popular_items_idx = pop_df['item_idx'].tolist()
                self.item_scores = _ItemStatsScoreProxy(item_stats)
            else:
                pop_df = pd.read_parquet(pop_path)
                self.popular_items_idx = pop_df['item_idx'].tolist()
                self.item_scores = dict(zip(pop_df['item_idx'], pop_df['pop_score']))
            self.is_fitted = True
            return
        if train_df is not None:
            self.fit(train_df)

    def recommend(self, user_idx: int = None, top_k: int = 50, exclude_items: set = None) -> List[int]:
        """Recommend top-K popular products excluding user's historical items."""
        if not self.is_fitted:
            raise RuntimeError("PopularityRecommender is not fitted yet!")
        
        if exclude_items is None:
            return self.popular_items_idx[:top_k]

        recs = []
        for item in self.popular_items_idx:
            if item not in exclude_items:
                recs.append(item)
                if len(recs) == top_k:
                    break
        return recs


def evaluate_popularity_baseline() -> Dict[str, Any]:
    """Train and evaluate Popularity Baseline model on Validation and Test sets."""
    train_path = PROCESSED_DATA_DIR / "train.parquet"
    val_path = PROCESSED_DATA_DIR / "val.parquet"
    test_path = PROCESSED_DATA_DIR / "test.parquet"

    logger.info("Loading Train, Val, and Test splits...")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    total_catalog_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    model = PopularityRecommender()
    model.fit(train_df)

    # Save trained model artifacts
    model_dir = MODELS_DIR / "popularity"
    model_dir.mkdir(parents=True, exist_ok=True)
    pop_df = pd.DataFrame({"item_idx": model.popular_items_idx, "pop_score": [model.item_scores[i] for i in model.popular_items_idx]})
    pop_df.to_parquet(model_dir / "popular_items.parquet", index=False)

    # 1. Validation Evaluation
    logger.info("Evaluating Popularity Baseline on Validation Set...")
    # Group validation positive ground truth items per user
    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    # Group user train interactions to exclude seen items
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_recs = {}
    # Evaluate sample of 10,000 active validation users for speed & statistical precision
    val_users_sample = list(val_gt.keys())[:10000]
    for u in val_users_sample:
        seen = train_seen.get(u, set())
        val_recs[u] = model.recommend(user_idx=u, top_k=max(EVAL_KS), exclude_items=seen)

    val_metrics = evaluate_batch_recommendations(
        recommendations_map=val_recs,
        ground_truth_map={u: val_gt[u] for u in val_users_sample},
        total_catalog_items=total_catalog_items,
        ks=EVAL_KS
    )

    # 2. Test Evaluation
    logger.info("Evaluating Popularity Baseline on Test Set...")
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_recs = {}
    test_users_sample = list(test_gt.keys())[:10000]
    for u in test_users_sample:
        seen = train_seen.get(u, set())
        test_recs[u] = model.recommend(user_idx=u, top_k=max(EVAL_KS), exclude_items=seen)

    test_metrics = evaluate_batch_recommendations(
        recommendations_map=test_recs,
        ground_truth_map={u: test_gt[u] for u in test_users_sample},
        total_catalog_items=total_catalog_items,
        ks=EVAL_KS
    )

    results = {
        "model_name": "Popularity Baseline",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase6_popularity_baseline_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 6 Popularity Baseline evaluation complete. Saved report to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_popularity_baseline()
