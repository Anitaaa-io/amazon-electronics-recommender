"""
Phase 13: Cold-Start Engine.
Provides robust, high-quality fallback strategies for:
1. New Users (zero history): category-preferred or stratified popular exploration across categories.
2. New Items (zero interactions): content metadata & dense semantic embedding matching.
3. Completely Cold: guaranteed exploration and diversity without empty screens.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, Tuple
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations
from src.models.popularity import PopularityRecommender
from src.models.embeddings import SemanticEmbeddingRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ColdStartEngine:
    """
    Cold-Start Recommendation Engine handling new users, new items, and onboarding preferences.
    """
    def __init__(self):
        self.popularity_model = PopularityRecommender()
        self.semantic_model = SemanticEmbeddingRecommender()
        self.catalog_df: pd.DataFrame = None
        self.categories: List[str] = []
        self.category_to_popular_items: Dict[str, List[int]] = {}
        self.item_to_category: Dict[int, str] = {}
        self.item_to_brand: Dict[int, str] = {}
        self.item_to_title: Dict[int, str] = {}
        self._shared_item_metadata: Optional[Dict[int, Dict[str, Any]]] = None
        self.is_initialized = False

    @property
    def is_ready(self) -> bool:
        return self.is_initialized

    def _get_item_category(self, item_idx: int) -> str:
        if self.item_to_category:
            return self.item_to_category.get(item_idx, "Electronics")
        if self._shared_item_metadata is not None:
            return self._shared_item_metadata.get(item_idx, {}).get("category", "Electronics")
        return "Electronics"

    def initialize(
        self,
        catalog_path: Path = METADATA_DIR / "product_catalog.parquet",
        catalog_df: Optional[pd.DataFrame] = None,
        item_metadata: Optional[Any] = None,
        item_to_category: Optional[Any] = None,
        catalog_store: Optional[Any] = None,
        embeddings_obj: Optional[Any] = None,
        item_stats: Optional[Any] = None,
    ):
        """Load catalog metadata, precomputed popularity, and embeddings."""
        logger.info("Initializing ColdStartEngine...")
        self.popularity_model.load_or_fit(item_stats=item_stats)

        if catalog_store is not None:
            self.catalog_df = None
            self.semantic_model.fit_or_load(
                embeddings_obj=embeddings_obj,
                n_items=catalog_store.n_items,
            )
            self.categories = sorted(catalog_store.categories)
            self._shared_item_metadata = item_metadata
            self.item_to_category = item_to_category if item_to_category is not None else catalog_store.category_lookup

            logger.info("Indexing popular items per category for stratified cold-start exploration...")
            pop_rank = np.full(catalog_store.n_items, 9_999_999, dtype=np.int32)
            for rank, item_idx in enumerate(self.popularity_model.popular_items_idx):
                if 0 <= item_idx < catalog_store.n_items:
                    pop_rank[item_idx] = rank

            for cat in self.categories:
                cid = catalog_store.cat_to_id.get(cat)
                if cid is not None:
                    cat_items = np.flatnonzero(catalog_store.item_cat_id == cid)
                    ordered = cat_items[np.argsort(pop_rank[cat_items], kind='stable')[:2000]]
                    self.category_to_popular_items[cat] = ordered.tolist()
                else:
                    self.category_to_popular_items[cat] = []

            self.is_initialized = True
            logger.info(f"ColdStartEngine ready across {len(self.categories)} categories and {catalog_store.n_items:,} products.")
            return

        self.catalog_df = catalog_df if catalog_df is not None else pd.read_parquet(catalog_path)
        self.semantic_model.fit_or_load(self.catalog_df, embeddings_obj=embeddings_obj)

        self.categories = sorted(self.catalog_df['category'].dropna().unique().tolist())
        if item_metadata is not None:
            self._shared_item_metadata = item_metadata
            self.item_to_category = item_to_category if item_to_category is not None else {}
        else:
            self.item_to_category = item_to_category if item_to_category is not None else dict(zip(self.catalog_df['item_idx'], self.catalog_df['category']))
            self.item_to_brand = dict(zip(self.catalog_df['item_idx'], self.catalog_df['brand']))
            self.item_to_title = dict(zip(self.catalog_df['item_idx'], self.catalog_df['title']))

        # Index popular items by category for instant stratified retrieval
        logger.info("Indexing popular items per category for stratified cold-start exploration...")
        pop_order = {item_idx: rank for rank, item_idx in enumerate(self.popularity_model.popular_items_idx)}
        
        for cat in self.categories:
            cat_items = self.catalog_df[self.catalog_df['category'] == cat]['item_idx'].tolist()
            # Sort by global popularity
            cat_items.sort(key=lambda i: pop_order.get(i, 9999999))
            self.category_to_popular_items[cat] = cat_items

        self.is_initialized = True
        logger.info(f"ColdStartEngine ready across {len(self.categories)} categories and {len(self.catalog_df):,} products.")

    def recommend_for_new_user(
        self,
        preferred_categories: Optional[List[str]] = None,
        top_k: int = 10,
        exclude_items: Optional[Set[int]] = None
    ) -> List[Tuple[int, float, str]]:
        """
        Recommend items for a brand new user.
        If preferred_categories is provided: round-robin top items from those categories.
        If empty: round-robin stratified top popular items across all electronics categories.
        Returns list of (item_idx, score, reason).
        """
        if not self.is_initialized:
            raise RuntimeError("ColdStartEngine is not initialized.")

        exclude = exclude_items or set()
        chosen_categories = [c for c in (preferred_categories or []) if c in self.category_to_popular_items]
        if not chosen_categories:
            chosen_categories = self.categories

        recommendations = []
        seen_items = set(exclude)
        cat_ptrs = {cat: 0 for cat in chosen_categories}

        # Round-robin selection across categories to enforce diversity
        while len(recommendations) < top_k:
            added_in_round = False
            for cat in chosen_categories:
                items_in_cat = self.category_to_popular_items[cat]
                ptr = cat_ptrs[cat]
                while ptr < len(items_in_cat):
                    cand = items_in_cat[ptr]
                    ptr += 1
                    cat_ptrs[cat] = ptr
                    if cand not in seen_items:
                        seen_items.add(cand)
                        rank_score = 1.0 / (len(recommendations) + 1.0)
                        reason = f"Top trending in {cat}" if not preferred_categories else f"Matches your interest in {cat}"
                        recommendations.append((cand, rank_score, reason))
                        added_in_round = True
                        break
                if len(recommendations) >= top_k:
                    break
            if not added_in_round:
                break

        # Fallback to general popular items if still needed
        if len(recommendations) < top_k:
            for cand in self.popularity_model.popular_items_idx:
                if cand not in seen_items:
                    seen_items.add(cand)
                    rank_score = 1.0 / (len(recommendations) + 1.0)
                    recommendations.append((cand, rank_score, "Popular Amazon Electronics choice"))
                    if len(recommendations) >= top_k:
                        break

        return recommendations[:top_k]

    def recommend_for_cold_item(
        self,
        item_text_or_metadata: str,
        top_k: int = 10
    ) -> List[Tuple[int, float, str]]:
        """
        Find related catalog items for a brand-new item using text semantics.
        """
        if not self.is_initialized:
            raise RuntimeError("ColdStartEngine is not initialized.")

        matches = self.semantic_model.query_by_text(item_text_or_metadata, top_k=top_k)
        results = []
        for item_idx, sim_score in matches:
            cat = self._get_item_category(item_idx)
            results.append((item_idx, sim_score, f"Semantically related in {cat}"))
        return results

    def find_similar_items(
        self,
        item_idx: int,
        top_k: int = 10
    ) -> List[Tuple[int, float, str]]:
        """Find similar catalog items using embedding vector similarity."""
        if not self.is_initialized:
            raise RuntimeError("ColdStartEngine is not initialized.")
        sim_items = self.semantic_model.query_similar_items(item_idx, top_k=top_k)
        results = []
        for i_idx, score in sim_items:
            cat = self._get_item_category(i_idx)
            results.append((i_idx, score, f"Similar specifications & features in {cat}"))
        return results


def evaluate_cold_start() -> Dict[str, Any]:
    """
    Evaluate cold-start recommendation performance on unseen/new users in Validation and Test sets.
    """
    logger.info("Loading validation and test sets for Cold-Start evaluation...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")

    engine = ColdStartEngine()
    engine.initialize()

    # Identify purely new users in validation and test sets (zero training interactions)
    train_users = set(train_df['user_idx'].unique())
    val_new_users = val_df[~val_df['user_idx'].isin(train_users)]
    test_new_users = test_df[~test_df['user_idx'].isin(train_users)]

    val_cold_gt = val_new_users[val_new_users['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_cold_gt = test_new_users[test_new_users['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    n_items = len(engine.catalog_df)
    sample_val_users = list(val_cold_gt.keys())[:3000]
    sample_test_users = list(test_cold_gt.keys())[:3000]

    logger.info(f"Evaluating Cold-Start on {len(sample_val_users):,} new validation users...")
    val_cold_recs = {
        u: [it for it, sc, reas in engine.recommend_for_new_user(top_k=max(EVAL_KS))]
        for u in sample_val_users
    }
    val_metrics = evaluate_batch_recommendations(val_cold_recs, {u: val_cold_gt[u] for u in sample_val_users}, n_items, EVAL_KS)

    logger.info(f"Evaluating Cold-Start on {len(sample_test_users):,} new test users...")
    test_cold_recs = {
        u: [it for it, sc, reas in engine.recommend_for_new_user(top_k=max(EVAL_KS))]
        for u in sample_test_users
    }
    test_metrics = evaluate_batch_recommendations(test_cold_recs, {u: test_cold_gt[u] for u in sample_test_users}, n_items, EVAL_KS)

    # Sanity checks on Cold Item retrieval
    sample_query = "Wireless Noise Canceling Headphones Sony Bluetooth"
    cold_item_matches = engine.recommend_for_cold_item(sample_query, top_k=5)

    results = {
        "engine_name": "Cold-Start Engine (Stratified Category Popularity + Semantic Retrieval)",
        "num_cold_validation_users_evaluated": len(sample_val_users),
        "num_cold_test_users_evaluated": len(sample_test_users),
        "coverage_guarantee": "100% non-empty recommendations",
        "sample_cold_item_test": [
            {"item_idx": it, "score": round(sc, 4), "reason": reas, "title": engine.item_to_title.get(it, "")}
            for it, sc, reas in cold_item_matches
        ],
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase13_cold_start_summary.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 13 Cold Start evaluation complete. Report saved to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_cold_start()
