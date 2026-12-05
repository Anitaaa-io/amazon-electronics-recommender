"""
Canonical Recommendation Service for Production Backend.
Encapsulates RecommendationEngine, ConversationalAgent, and Catalog operations.
Ensures models are loaded once at startup and reused across requests.
"""

import math
import logging
import time
from typing import Dict, List, Optional, Union, Any

import pandas as pd

from src.recommendation_engine import RecommendationEngine
from src.conversational import ConversationalAgent
from src.config import API_VERSION

logger = logging.getLogger(__name__)


class RecommendationService:
    """
    Singleton service wrapper around RecommendationEngine and ConversationalAgent.
    """
    _instance: Optional["RecommendationService"] = None

    def __init__(self):
        self.engine: Optional[RecommendationEngine] = None
        self.chat_agent: Optional[ConversationalAgent] = None
        self.feedback_manager = None
        self._is_initialized = False
        self._init_error: Optional[str] = None
        self._catalog_asin_index: Dict[str, int] = {}

    @classmethod
    def get_instance(cls) -> "RecommendationService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def initialize(self):
        """Load RecommendationEngine and ConversationalAgent once into memory."""
        if self._is_initialized:
            logger.info("RecommendationService is already initialized.")
            return

        logger.info("Initializing Production RecommendationService...")
        t0 = time.perf_counter()
        try:
            self.engine = RecommendationEngine()
            self.chat_agent = ConversationalAgent(self.engine)
            from src.features.feedback_manager import FeedbackManager
            self.feedback_manager = FeedbackManager()

            # Reuse ASIN -> item_idx index already built by RecommendationEngine
            if self.engine.asin_to_idx:
                self._catalog_asin_index = self.engine.asin_to_idx
            elif self.engine.catalog_df is not None:
                self._catalog_asin_index = dict(
                    zip(
                        self.engine.catalog_df["parent_asin"].astype(str),
                        self.engine.catalog_df["item_idx"].astype(int)
                    )
                )

            self._is_initialized = True
            catalog_count = (
                self.engine.catalog_store.n_items
                if self.engine.catalog_store is not None
                else (len(self.engine.catalog_df) if self.engine.catalog_df is not None else 0)
            )
            logger.info(
                f"RecommendationService initialized in {(time.perf_counter() - t0):.2f}s "
                f"({catalog_count:,} catalog items, {len(self.engine.user_history):,} users indexed)."
            )
        except Exception as e:
            self._init_error = str(e)
            logger.exception("Failed to initialize RecommendationService")
            raise

    def check_health(self) -> Dict[str, Any]:
        """Perform non-leaking health check of all required models and dependencies."""
        if not self._is_initialized or self.engine is None or not self.engine.is_ready:
            return {
                "status": "initializing" if not self._init_error else "degraded",
                "engine_ready": False,
                "version": API_VERSION,
                "total_catalog_items": 0,
                "known_users": 0,
                "dependencies": {
                    "als_candidate_retriever": False,
                    "item_similarity_cf": False,
                    "dense_semantic_embeddings": False,
                    "ranking_model": False,
                    "cold_start_engine": False,
                    "diversity_reranker": False,
                    "explainer_metadata": False,
                    "product_catalog": False,
                }
            }

        e = self.engine
        catalog_count = (
            e.catalog_store.n_items
            if getattr(e, "catalog_store", None) is not None
            else (len(e.catalog_df) if e.catalog_df is not None else 0)
        )
        deps = {
            "als_candidate_retriever": bool(e.retriever and e.retriever.als_user_factors is not None),
            "item_similarity_cf": bool(e.retriever and e.retriever.item_sim_matrix is not None),
            "dense_semantic_embeddings": bool(e.retriever and e.retriever.product_embeddings is not None),
            "ranking_model": bool(e.ranker and e.ranker.model is not None),
            "cold_start_engine": bool(e.cold_start and (getattr(e.cold_start, "is_ready", False) or getattr(e.cold_start, "is_initialized", False))),
            "diversity_reranker": bool(e.reranker and e.reranker.is_ready),
            "explainer_metadata": bool(e.explainer and e.explainer.is_initialized),
            "product_catalog": bool(catalog_count > 0),
        }

        all_ok = all(deps.values())

        return {
            "status": "healthy" if all_ok else "degraded",
            "engine_ready": e.is_ready,
            "version": API_VERSION,
            "total_catalog_items": catalog_count,
            "known_users": len(e.user_history),
            "dependencies": deps
        }

    def _ensure_ready(self):
        if not self._is_initialized or self.engine is None or not self.engine.is_ready:
            raise RuntimeError("RecommendationEngine is not ready for inference.")

    def recommend_for_user(
        self,
        user_id: Union[str, int],
        top_k: int = 10,
        enable_diversity: bool = True,
        category_filter: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None
    ) -> Dict[str, Any]:
        """Generate personalized recommendations with fallback cold-start handling."""
        self._ensure_ready()
        u_val: Union[str, int] = int(user_id) if isinstance(user_id, str) and user_id.isdigit() else user_id
        return self.engine.recommend_for_user(
            user_id=u_val,
            top_k=top_k,
            enable_diversity=enable_diversity,
            category_filter=category_filter if category_filter != "All" else None,
            min_price=min_price,
            max_price=max_price
        )

    def recommend_for_item(
        self,
        item_id: Union[str, int],
        top_k: int = 10,
        category_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """Item-to-item similarity recommendations."""
        self._ensure_ready()
        i_val: Union[str, int] = int(item_id) if isinstance(item_id, str) and item_id.isdigit() else item_id
        return self.engine.recommend_for_item(
            item_id=i_val,
            top_k=top_k,
            category_filter=category_filter if category_filter != "All" else None
        )

    def get_trending(
        self,
        category: Optional[str] = None,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """Retrieve top trending items across catalog or category."""
        self._ensure_ready()
        cats = [category] if category and category != "All" else None
        return self.engine.recommend_for_new_user(preferred_categories=cats, top_k=top_k)

    def get_explanation(
        self,
        user_id: Union[str, int],
        item_id: Union[str, int]
    ) -> Dict[str, Any]:
        """Retrieve factually grounded model explanation for user-item pair."""
        self._ensure_ready()
        u_val = int(user_id) if isinstance(user_id, str) and user_id.isdigit() else user_id
        i_val = int(item_id) if isinstance(item_id, str) and item_id.isdigit() else item_id

        user_idx = self.engine._resolve_user_idx(u_val)
        item_idx = self.engine._resolve_item_idx(i_val)

        if item_idx is None:
            raise KeyError(f"Item '{item_id}' not found in catalog.")

        popularity_score = self.engine.cold_start.popularity_model.item_scores.get(item_idx, 0.5)
        return self.engine.explainer.explain_recommendation(
            user_idx=user_idx,
            item_idx=item_idx,
            popularity_score=popularity_score
        )

    def get_product_details(self, item_id: Union[str, int]) -> Dict[str, Any]:
        """Retrieve complete catalog metadata, specs, and features for a product."""
        self._ensure_ready()
        i_val = int(item_id) if isinstance(item_id, str) and item_id.isdigit() else item_id
        item_idx = self.engine._resolve_item_idx(i_val)

        if item_idx is None:
            # Check fast ASIN index directly
            item_idx = self._catalog_asin_index.get(str(item_id))

        if item_idx is None or item_idx not in self.engine.explainer.item_metadata:
            raise KeyError(f"Product '{item_id}' not found in catalog.")

        if getattr(self.engine, "catalog_store", None) is not None:
            details = self.engine.catalog_store.get_product_details(item_idx)
            if details is not None:
                return details

        meta = self.engine.explainer.item_metadata[item_idx]
        result = {
            "item_idx": item_idx,
            "parent_asin": meta.get("asin", str(item_id)),
            "title": meta.get("title", ""),
            "category": meta.get("category", ""),
            "brand": meta.get("brand", ""),
            "price": meta.get("price", 0.0),
            "description": "",
            "features": ""
        }

        # Supplement with description and features from catalog_df if available
        if self.engine.catalog_df is not None:
            # item_idx is unique; look up row directly
            df_match = self.engine.catalog_df[self.engine.catalog_df["item_idx"] == item_idx]
            if not df_match.empty:
                row = df_match.iloc[0]
                result["description"] = str(row.get("description", ""))
                result["features"] = str(row.get("features", ""))

        return result

    def get_user_profile(self, user_id: Union[str, int]) -> Dict[str, Any]:
        """Retrieve user history, activity level, and top category affinity."""
        self._ensure_ready()
        u_val = int(user_id) if isinstance(user_id, str) and user_id.isdigit() else user_id
        user_idx = self.engine._resolve_user_idx(u_val)

        if user_idx is None:
            return {
                "user_id": str(user_id),
                "user_idx": None,
                "is_known_user": False,
                "history_count": 0,
                "top_category": None,
                "recent_positive_interactions": []
            }

        history_items = self.engine.user_history.get(user_idx, [])
        history_products = [
            self.engine.explainer.item_metadata.get(i, {"item_idx": i})
            for i in history_items[:10]
        ]

        return {
            "user_id": str(user_id),
            "user_idx": user_idx,
            "is_known_user": True,
            "history_count": len(history_items),
            "top_category": self.engine.explainer.user_top_category.get(user_idx),
            "recent_positive_interactions": history_products
        }

    def chat(self, message: str, top_k: int = 5, user_id: Optional[Union[str, int]] = None) -> Dict[str, Any]:
        """Natural language conversational shopping assistant."""
        self._ensure_ready()
        if self.chat_agent is None:
            raise RuntimeError("ConversationalAgent is not initialized.")
        return self.chat_agent.chat(message, top_k=top_k)

    def browse_products(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        brand: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        sort_by: str = "popular",
        page: int = 1,
        page_size: int = 12
    ) -> Dict[str, Any]:
        """Browse, search, filter and paginate through catalog without raw CSV scans."""
        self._ensure_ready()
        if getattr(self.engine, "catalog_store", None) is not None:
            clean_items, total = self.engine.catalog_store.browse_products(
                query=query,
                category=category,
                brand=brand,
                min_price=min_price,
                max_price=max_price,
                sort_by=sort_by,
                page=page,
                page_size=page_size,
            )
            total_pages = max(1, math.ceil(total / page_size))
            return {
                "products": clean_items,
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
            }

        if self.engine.catalog_df is None:
            raise RuntimeError("Product catalog DataFrame is not loaded.")

        df = self.engine.catalog_df

        if category and category != "All":
            df = df[df["category"] == category]

        if brand and brand != "All":
            df = df[df["brand"].str.lower() == brand.lower()]

        if min_price is not None:
            df = df[df["price"] >= min_price]

        if max_price is not None:
            df = df[df["price"] <= max_price]

        if query and query.strip():
            q = query.strip()
            df = df[df["title"].str.contains(q, case=False, na=False) | df["features"].str.contains(q, case=False, na=False)]

        if sort_by == "price_asc":
            df = df.sort_values("price", ascending=True)
        elif sort_by == "price_desc":
            df = df.sort_values("price", ascending=False)
        elif sort_by == "title":
            df = df.sort_values("title", ascending=True)
        else:
            df = df.sort_values("item_idx", ascending=True)

        total = len(df)
        total_pages = max(1, math.ceil(total / page_size))
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size

        page_items = df.iloc[start_idx:end_idx].to_dict(orient="records")
        clean_items = []
        for row in page_items:
            clean_items.append({
                "item_idx": int(row["item_idx"]),
                "parent_asin": str(row["parent_asin"]),
                "title": str(row["title"]),
                "category": str(row["category"]),
                "brand": str(row["brand"]),
                "price": float(row["price"]),
                "description": str(row.get("description", "")),
                "features": str(row.get("features", ""))
            })

        return {
            "products": clean_items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages
        }

    def get_categories(self) -> List[Dict[str, Any]]:
        """List available categories with product counts."""
        self._ensure_ready()
        if getattr(self.engine, "catalog_store", None) is not None:
            return self.engine.catalog_store.get_category_counts()
        if self.engine.catalog_df is None:
            return []
        counts = self.engine.catalog_df["category"].value_counts().to_dict()
        return [{"category": k, "count": int(v)} for k, v in counts.items()]

    def get_sample_users(self) -> List[Dict[str, Any]]:
        """Retrieve curated known and cold users for interactive testing."""
        self._ensure_ready()
        samples = [100, 200, 500, 1000, 2500]
        users_list = []
        for uid in samples:
            if uid in self.engine.user_history:
                h_len = len(self.engine.user_history[uid])
                top_cat = self.engine.explainer.user_top_category.get(uid, "Electronics")
                users_list.append({
                    "user_id": str(uid),
                    "user_idx": uid,
                    "is_cold": False,
                    "interactions_count": h_len,
                    "top_category": top_cat,
                    "label": f"Known User #{uid} ({top_cat} - {h_len} items)"
                })
        users_list.append({
            "user_id": "COLD_NEW_USER",
            "user_idx": None,
            "is_cold": True,
            "interactions_count": 0,
            "top_category": "New Shopper",
            "label": "Cold-Start User (Brand New Visitor)"
        })
        return users_list

    def record_feedback(self, user_id: str, item_idx: int, action: str = "like", rating: Optional[int] = None) -> Dict[str, Any]:
        """Record live interaction feedback into database."""
        if self.feedback_manager is None:
            from src.features.feedback_manager import FeedbackManager
            self.feedback_manager = FeedbackManager()
        self.feedback_manager.record_feedback(user_id=user_id, item_idx=item_idx, action=action, rating=rating)
        return {"status": "success", "user_id": user_id, "item_idx": item_idx, "action": action}
