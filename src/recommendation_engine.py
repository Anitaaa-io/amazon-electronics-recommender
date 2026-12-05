"""
Phase 18: Canonical Production Recommendation Engine.
Integrates:
- Fast multi-channel candidate retrieval (ALS, Item-CF, Semantic, Popularity)
- Personalized ranking (Feature-engineered logistic ranker)
- Business filtering (category, price range)
- Diversity & Novelty reranking (MMR + category caps)
- Cold-start handling for unknown users and unknown items
- Factually grounded explainability
Loads saved models once at initialization without inference training.
"""

import gc
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Set, Any, Optional, Union
import numpy as np
import pandas as pd

from src.config import METADATA_DIR, MODELS_DIR, PROCESSED_DATA_DIR
from src.retrieval.candidate_retrieval import FastCandidateRetriever
from src.models.ranking import PersonalizedRankingModel
from src.models.cold_start import ColdStartEngine
from src.models.diversity_novelty import DiversityNoveltyReranker
from src.models.explainability import RecommendationExplainer
from src.storage.compact_store import (
    CompactAsinToIdxMap,
    CompactCatalogStore,
    CompactEmbeddingMatrix,
    CompactIdxToAsinMap,
    CompactItemMetadataMap,
    CompactItemStats,
    CompactTopCategoryMap,
    CompactUserHistory,
    CompactUserMap,
    CompactUserStats,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class RecommendationEngine:
    """
    Unified Production Recommendation Engine.
    """
    def __init__(self):
        self.retriever = FastCandidateRetriever()
        self.ranker = PersonalizedRankingModel()
        self.cold_start = ColdStartEngine()
        self.reranker = DiversityNoveltyReranker(mmr_lambda=0.70, novelty_weight=0.15, max_items_per_category=3)
        self.explainer = RecommendationExplainer()

        self.user_to_idx: Any = {}
        self._user_idx_upper_bound: int = 0
        self._valid_user_indices: Optional[Set[int]] = None
        self.asin_to_idx: Any = {}
        self.idx_to_asin: Any = {}
        self.user_history: Any = {}
        self.catalog_df: Optional[pd.DataFrame] = None
        self.catalog_store: Optional[CompactCatalogStore] = None
        self.is_ready = False

        self._load_all_artifacts()

    def _load_all_artifacts(self):
        """Load all precomputed models and metadata indexes into memory."""
        logger.info("Initializing Canonical RecommendationEngine...")
        t0 = time.perf_counter()

        user_map_path = METADATA_DIR / "user_mapping.parquet"
        item_map_path = METADATA_DIR / "item_mapping.parquet"
        catalog_path = METADATA_DIR / "product_catalog.parquet"
        compact_dir = METADATA_DIR / "compact_stores"
        compact_meta_path = compact_dir / "store_meta.json"
        catalog_db_path = METADATA_DIR / "catalog_store.db"
        catalog_hot_path = compact_dir / "catalog_hot_arrays.npz"
        compact_emb_path = MODELS_DIR / "embeddings" / "compact_embeddings.npz"

        # Fast-path: Zero-bloat memory-mapped + SQLite serving stores (exact numerical equivalence)
        if (
            compact_meta_path.exists()
            and catalog_db_path.exists()
            and catalog_hot_path.exists()
            and compact_emb_path.exists()
        ):
            logger.info("Loading compact mmap/SQLite serving stores...")
            with open(compact_meta_path, "r") as f:
                meta = json.load(f)

            self.user_to_idx = CompactUserMap(compact_dir, meta)
            self._user_idx_upper_bound = int(meta["n_users_total"])
            self._valid_user_indices = None

            self.catalog_store = CompactCatalogStore(catalog_db_path, catalog_hot_path)
            self.asin_to_idx = CompactAsinToIdxMap(self.catalog_store)
            self.idx_to_asin = CompactIdxToAsinMap(self.catalog_store)
            self.catalog_df = None

            self.user_history = CompactUserHistory(compact_dir, meta["n_known_history_users"])
            user_stats = CompactUserStats(compact_dir / "user_stats.npy", meta["n_user_stats"])
            item_stats = CompactItemStats(compact_dir / "item_stats.npy", meta["n_item_stats"])
            user_top_category = CompactTopCategoryMap(
                compact_dir / "user_top_category.npy",
                meta["categories"],
                meta["n_top_cat"],
            )
            item_metadata = CompactItemMetadataMap(self.catalog_store)
            shared_item_category = self.catalog_store.category_lookup
            shared_embeddings = CompactEmbeddingMatrix.from_npz(compact_emb_path)

            self.retriever.initialize(
                catalog_path=catalog_path,
                catalog_store=self.catalog_store,
                item_category=shared_item_category,
                embeddings_obj=shared_embeddings,
            )
            self.ranker.load()
            self.ranker.load_precomputed_stores(
                user_stats=user_stats,
                item_stats=item_stats,
                user_top_category=user_top_category,
                item_category=shared_item_category,
            )
            self.cold_start.initialize(
                catalog_path=catalog_path,
                catalog_store=self.catalog_store,
                item_metadata=item_metadata,
                item_to_category=shared_item_category,
                embeddings_obj=shared_embeddings,
                item_stats=item_stats,
            )
            self.reranker.initialize(
                catalog_path=catalog_path,
                catalog_store=self.catalog_store,
                item_stats=item_stats,
                item_category=shared_item_category,
                embeddings_obj=shared_embeddings,
            )
            self.explainer.load_precomputed_stores(
                user_history=self.user_history,
                user_top_category=user_top_category,
                item_metadata=item_metadata,
                catalog_df=None,
            )
            self.is_ready = True
            gc.collect()
            logger.info(f"Canonical RecommendationEngine ready (compact mode) in {(time.perf_counter() - t0):.2f}s.")
            return

        # 1. Load Mappings
        user_map_path = METADATA_DIR / "user_mapping.parquet"
        item_map_path = METADATA_DIR / "item_mapping.parquet"
        catalog_path = METADATA_DIR / "product_catalog.parquet"

        if user_map_path.exists():
            u_df = pd.read_parquet(user_map_path)
            self.user_to_idx = dict(zip(u_df['user_id'], u_df['user_idx']))
            n_users = len(u_df)
            if (
                n_users > 0
                and int(u_df['user_idx'].min()) == 0
                and int(u_df['user_idx'].max()) == n_users - 1
                and u_df['user_idx'].is_unique
            ):
                self._user_idx_upper_bound = n_users
                self._valid_user_indices = None
            else:
                self._user_idx_upper_bound = 0
                self._valid_user_indices = set(u_df['user_idx'].astype(int))
            del u_df

        if item_map_path.exists():
            i_df = pd.read_parquet(item_map_path)
            self.asin_to_idx = dict(zip(i_df['parent_asin'], i_df['item_idx']))
            self.idx_to_asin = dict(zip(i_df['item_idx'], i_df['parent_asin']))
            del i_df

        if catalog_path.exists():
            self.catalog_df = pd.read_parquet(catalog_path)

        shared_item_category = (
            dict(zip(self.catalog_df['item_idx'], self.catalog_df['category']))
            if self.catalog_df is not None
            else {}
        )

        # 2. Check for precomputed feature cache
        cache_path = METADATA_DIR / "precomputed_features.pkl"
        if cache_path.exists():
            import pickle
            logger.info("Loading precomputed feature store from cache...")
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            self.user_history = cached.get("user_history", {})
            item_stats = cached.get("item_stats", {})
            user_stats = cached.get("user_stats", {})
            user_top_category = cached.get("user_top_category", {})
            item_metadata = cached.get("item_metadata", {})
            del cached

            self.retriever.initialize(
                catalog_path=catalog_path,
                catalog_df=self.catalog_df,
                item_category=shared_item_category,
            )
            self.ranker.load()
            self.ranker.load_precomputed_stores(
                user_stats=user_stats,
                item_stats=item_stats,
                user_top_category=user_top_category,
                catalog_df=self.catalog_df,
                item_category=shared_item_category,
            )
            self.cold_start.initialize(
                catalog_path=catalog_path,
                catalog_df=self.catalog_df,
                item_metadata=item_metadata,
                item_to_category=shared_item_category,
            )
            self.reranker.initialize(
                catalog_path=catalog_path,
                item_stats=item_stats,
                catalog_df=self.catalog_df,
                item_category=shared_item_category,
            )
            self.explainer.load_precomputed_stores(
                user_history=self.user_history,
                user_top_category=user_top_category,
                item_metadata=item_metadata,
                catalog_df=self.catalog_df,
            )
            self.is_ready = True
            gc.collect()
            logger.info(f"Canonical RecommendationEngine ready in {(time.perf_counter() - t0):.2f}s.")
            return

        # Fallback to computing from raw training split
        train_path = PROCESSED_DATA_DIR / "train.parquet"
        if train_path.exists():
            train_df = pd.read_parquet(train_path, columns=['user_idx', 'item_idx', 'is_relevant'])
            pos_df = train_df[train_df['is_relevant']]
            self.user_history = pos_df.groupby('user_idx')['item_idx'].apply(list).to_dict()

        # 3. Initialize components
        self.retriever.initialize(
            catalog_path=catalog_path,
            catalog_df=self.catalog_df,
            item_category=shared_item_category,
        )
        self.ranker.load()
        if train_path.exists() and catalog_path.exists():
            from src.models.popularity import PopularityRecommender
            pop = PopularityRecommender()
            pop.load_or_fit()
            self.ranker.prepare_feature_stores(pd.read_parquet(train_path), self.catalog_df, pop)

        self.cold_start.initialize(
            catalog_path=catalog_path,
            catalog_df=self.catalog_df,
            item_to_category=shared_item_category,
        )
        self.reranker.initialize(
            catalog_path=catalog_path,
            catalog_df=self.catalog_df,
            item_category=shared_item_category,
        )
        self.explainer.initialize(catalog_path=catalog_path, train_path=train_path)

        self.is_ready = True
        gc.collect()
        logger.info(f"Canonical RecommendationEngine ready in {(time.perf_counter() - t0):.2f}s.")

    def _resolve_user_idx(self, user_id: Union[str, int]) -> Optional[int]:
        """Convert string user_id or int to canonical user_idx."""
        if isinstance(user_id, int):
            if self._valid_user_indices is not None:
                return user_id if user_id in self._valid_user_indices else None
            return user_id if 0 <= user_id < self._user_idx_upper_bound else None
        return self.user_to_idx.get(str(user_id))

    def _resolve_item_idx(self, item_id: Union[str, int]) -> Optional[int]:
        """Convert string parent_asin or int to canonical item_idx."""
        if isinstance(item_id, int):
            return item_id if item_id in self.idx_to_asin else None
        return self.asin_to_idx.get(str(item_id))

    def recommend_for_user(
        self,
        user_id: Union[str, int],
        top_k: int = 10,
        enable_diversity: bool = True,
        category_filter: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Generate recommendations for a user.
        Automatically detects known vs. unknown (cold-start) user.
        """
        t0 = time.perf_counter()
        user_idx = self._resolve_user_idx(user_id)

        # 1. Cold Start Route for Unknown Users
        if user_idx is None or user_idx not in self.user_history:
            cats = [category_filter] if category_filter and category_filter != "All" else None
            cold_recs = self.cold_start.recommend_for_new_user(preferred_categories=cats, top_k=top_k * 2)
            
            # Filter and format
            results = []
            for item_idx, score, reason in cold_recs:
                if self.catalog_store is not None:
                    price = self.catalog_store.get_price(item_idx)
                else:
                    price = self.explainer.item_metadata.get(item_idx, {}).get("price", 0.0)
                if min_price is not None and price < min_price:
                    continue
                if max_price is not None and price > max_price:
                    continue
                
                exp = self.explainer.explain_recommendation(
                    user_idx=None,
                    item_idx=item_idx,
                    popularity_score=score
                )
                results.append(exp)
                if len(results) == top_k:
                    break

            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "user_id": str(user_id),
                "is_cold_user": True,
                "strategy": "Cold-Start Stratified Popularity",
                "count": len(results),
                "recommendations": results,
                "latency_ms": round(latency_ms, 2)
            }

        # 2. Known User Pipeline: Retrieve -> Filter -> Rank -> Diversify -> Explain
        history = self.user_history.get(user_idx, [])
        seen_set = set(history)

        candidates, channel_scores, ret_lat = self.retriever.retrieve_candidate_pool(
            user_idx=user_idx,
            user_history_items=history,
            preferred_category=category_filter if category_filter != "All" else None,
            exclude_items=seen_set
        )

        # Apply category and price filtering on candidate pool
        filtered_cands = []
        for it in candidates:
            if self.catalog_store is not None:
                cat = self.catalog_store.get_category(it, "")
                price = self.catalog_store.get_price(it)
            else:
                meta = self.explainer.item_metadata.get(it, {})
                cat = meta.get("category", "")
                price = meta.get("price", 0.0)
            if category_filter and category_filter != "All" and cat != category_filter:
                continue
            if min_price is not None and price < min_price:
                continue
            if max_price is not None and price > max_price:
                continue
            filtered_cands.append(it)

        if not filtered_cands:
            filtered_cands = candidates[:top_k * 2]

        # Rank candidates using Personalized Ranker
        ranked_pairs = self.ranker.rank_candidates(
            user_idx=user_idx,
            candidate_items=filtered_cands,
            als_scores=channel_scores.get("als", {}),
            sem_scores=channel_scores.get("semantic", {}),
            top_k=top_k * 2
        )

        # Apply Diversity & Novelty Reranking if enabled
        if enable_diversity:
            final_cands = self.reranker.rerank_mmr(
                ranked_pairs,
                top_k=top_k,
                enforce_category_diversity=(category_filter is None or category_filter == "All")
            )
            item_ids = [it for it, sc, reas in final_cands]
        else:
            item_ids = [it for it, sc in ranked_pairs[:top_k]]

        # Generate factually grounded explanations
        recommendations = []
        for it in item_ids:
            als_s = channel_scores.get("als", {}).get(it, 0.0)
            sem_s = channel_scores.get("semantic", {}).get(it, 0.0)
            pop_s = self.cold_start.popularity_model.item_scores.get(it, 0.0)
            
            exp = self.explainer.explain_recommendation(
                user_idx=user_idx,
                item_idx=it,
                als_score=als_s,
                semantic_score=sem_s,
                popularity_score=pop_s,
                most_similar_liked_item=history[-1] if history else None
            )
            recommendations.append(exp)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "user_id": str(user_id),
            "user_idx": user_idx,
            "is_cold_user": False,
            "strategy": "Personalized Ranking + MMR Diversity" if enable_diversity else "Personalized Ranking",
            "count": len(recommendations),
            "recommendations": recommendations,
            "latency_ms": round(latency_ms, 2)
        }

    def recommend_for_item(
        self,
        item_id: Union[str, int],
        top_k: int = 10,
        category_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """Item-to-item similarity recommendations."""
        t0 = time.perf_counter()
        item_idx = self._resolve_item_idx(item_id)

        if item_idx is None:
            # Cold Item: perform text-based query
            matches = self.cold_start.recommend_for_cold_item(str(item_id), top_k=top_k)
            recommendations = []
            for it, sc, reas in matches:
                exp = self.explainer.explain_recommendation(user_idx=None, item_idx=it, semantic_score=sc)
                recommendations.append(exp)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "item_id": str(item_id),
                "is_cold_item": True,
                "strategy": "Semantic Text Query",
                "count": len(recommendations),
                "similar_items": recommendations,
                "latency_ms": round(latency_ms, 2)
            }

        # Known Item
        matches = self.cold_start.find_similar_items(item_idx, top_k=top_k * 2)
        recommendations = []
        for it, sc, reas in matches:
            cat = self.catalog_store.get_category(it, "") if self.catalog_store is not None else self.explainer.item_metadata.get(it, {}).get("category", "")
            if category_filter and category_filter != "All" and cat != category_filter:
                continue
            exp = self.explainer.explain_recommendation(
                user_idx=None,
                item_idx=it,
                semantic_score=sc,
                most_similar_liked_item=item_idx
            )
            recommendations.append(exp)
            if len(recommendations) == top_k:
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "item_id": str(item_id),
            "item_idx": item_idx,
            "is_cold_item": False,
            "strategy": "Embedding Cosine Similarity",
            "count": len(recommendations),
            "similar_items": recommendations,
            "latency_ms": round(latency_ms, 2)
        }

    def recommend_for_new_user(
        self,
        preferred_categories: Optional[List[str]] = None,
        top_k: int = 10,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """Dedicated cold-start onboarding endpoint."""
        t0 = time.perf_counter()
        cold_recs = self.cold_start.recommend_for_new_user(
            preferred_categories=preferred_categories,
            top_k=top_k * 2
        )
        results = []
        for it, sc, reas in cold_recs:
            meta = self.explainer.item_metadata.get(it, {})
            price = meta.get("price", 0.0)
            if min_price is not None and price < min_price:
                continue
            if max_price is not None and price > max_price:
                continue
            exp = self.explainer.explain_recommendation(user_idx=None, item_idx=it, popularity_score=sc)
            results.append(exp)
            if len(results) == top_k:
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "preferred_categories": preferred_categories or ["All Categories"],
            "strategy": "Stratified Category Exploration",
            "count": len(results),
            "recommendations": results,
            "latency_ms": round(latency_ms, 2)
        }

    def recommend_with_context(
        self,
        query_text: Optional[str] = None,
        preferred_categories: Optional[List[str]] = None,
        max_price: Optional[float] = None,
        min_rating: Optional[float] = None,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """Contextual and conversational constraint recommendation."""
        t0 = time.perf_counter()
        if not query_text:
            return self.recommend_for_new_user(preferred_categories=preferred_categories, top_k=top_k, max_price=max_price)

        cand_pool_size = max(top_k * 50, 500)
        matched_items = self.cold_start.recommend_for_cold_item(query_text, top_k=cand_pool_size)

        results = []
        for it, sc, reas in matched_items:
            if self.catalog_store is not None:
                cat = self.catalog_store.get_category(it, "")
                price = self.catalog_store.get_price(it)
            else:
                meta = self.explainer.item_metadata.get(it, {})
                cat = meta.get("category", "")
                price = meta.get("price", 0.0)
            if preferred_categories and cat not in preferred_categories:
                continue
            if max_price is not None and price > max_price:
                continue

            exp = self.explainer.explain_recommendation(user_idx=None, item_idx=it, semantic_score=sc)
            results.append(exp)
            if len(results) == top_k:
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "query_text": query_text,
            "applied_filters": {
                "categories": preferred_categories,
                "max_price": max_price,
                "min_rating": min_rating
            },
            "count": len(results),
            "recommendations": results,
            "latency_ms": round(latency_ms, 2)
        }


def test_production_engine():
    """Verify Canonical RecommendationEngine across all modes."""
    logger.info("Instantiating and testing RecommendationEngine...")
    engine = RecommendationEngine()

    # 1. Known User
    res_known = engine.recommend_for_user(user_id=100, top_k=5)
    assert res_known["count"] == 5
    assert not res_known["is_cold_user"]

    # 2. Unknown User (Cold Start)
    res_unknown = engine.recommend_for_user(user_id="UNKNOWN_USER_12345", top_k=5)
    assert res_unknown["count"] == 5
    assert res_unknown["is_cold_user"]

    # 3. Item-to-Item
    res_item = engine.recommend_for_item(item_id=0, top_k=5)
    assert res_item["count"] == 5
    assert not res_item["is_cold_item"]

    # 4. Context / Search
    res_ctx = engine.recommend_with_context(query_text="Wireless Noise Canceling Headphones", max_price=200.0, top_k=5)
    assert res_ctx["count"] == 5

    logger.info("All RecommendationEngine unit verification checks passed!")
    return True


if __name__ == "__main__":
    test_production_engine()
