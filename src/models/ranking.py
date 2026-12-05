"""
Phase 12: Personalized Ranking Model.
Learns a point-wise/pairwise ranking model combining collaborative, semantic, popularity,
user historical statistics, and item statistics strictly derived from the training set.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations
from src.models.popularity import PopularityRecommender
from src.models.embeddings import SemanticEmbeddingRecommender

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "als_score",
    "semantic_score",
    "hybrid_score",
    "candidate_rank",
    "user_interaction_count",
    "user_pos_count",
    "user_mean_rating",
    "item_interaction_count",
    "item_pos_count",
    "item_mean_rating",
    "item_pop_score",
    "category_match"
]


class PersonalizedRankingModel:
    """
    Personalized Ranking Model utilizing multi-source feature blending.
    """
    def __init__(self):
        self.model = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        self.feature_names = FEATURE_NAMES
        self.feature_means = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        self.feature_stds = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        self.is_fitted = False

        # Preloaded signals
        self.user_stats: Dict[int, Dict[str, float]] = {}
        self.item_stats: Dict[int, Dict[str, float]] = {}
        self.user_top_category: Dict[int, str] = {}
        self.item_category: Dict[int, str] = {}

    def load_precomputed_stores(
        self,
        user_stats: Any,
        item_stats: Any,
        user_top_category: Any,
        catalog_df: Optional[pd.DataFrame] = None,
        item_category: Optional[Any] = None,
    ):
        """Directly populate feature stores from precomputed cache."""
        self.user_stats = user_stats
        self.item_stats = item_stats
        self.user_top_category = user_top_category
        if item_category is not None:
            self.item_category = item_category
        elif catalog_df is not None:
            self.item_category = dict(zip(catalog_df['item_idx'], catalog_df['category']))
        else:
            self.item_category = {}
        logger.info(f"Loaded feature stores from cache ({len(self.user_stats):,} users, {len(self.item_stats):,} items).")

    def prepare_feature_stores(self, train_df: pd.DataFrame, catalog_df: pd.DataFrame, pop_model: PopularityRecommender):
        """Build user and item feature stores strictly from training data."""
        logger.info("Computing user training statistics...")
        u_agg = train_df.groupby('user_idx').agg(
            u_count=('rating', 'count'),
            u_pos=('is_relevant', 'sum'),
            u_mean=('rating', 'mean')
        ).reset_index()
        self.user_stats = {
            int(r.user_idx): {
                'count': float(r.u_count),
                'pos_count': float(r.u_pos),
                'mean_rating': float(r.u_mean)
            } for r in u_agg.itertuples()
        }

        logger.info("Computing item training statistics...")
        i_agg = train_df.groupby('item_idx').agg(
            i_count=('rating', 'count'),
            i_pos=('is_relevant', 'sum'),
            i_mean=('rating', 'mean')
        ).reset_index()
        self.item_stats = {
            int(r.item_idx): {
                'count': float(r.i_count),
                'pos_count': float(r.i_pos),
                'mean_rating': float(r.i_mean),
                'pop_score': float(pop_model.item_scores.get(r.item_idx, 0.0))
            } for r in i_agg.itertuples()
        }

        # Item category mapping
        self.item_category = dict(zip(catalog_df['item_idx'], catalog_df['category']))

        # User preferred category based on training interactions
        logger.info("Computing user preferred categories...")
        train_with_cat = train_df[train_df['is_relevant']].copy()
        train_with_cat['category'] = train_with_cat['item_idx'].map(self.item_category)
        user_cat_series = train_with_cat.groupby(['user_idx', 'category']).size().reset_index(name='c')
        idx_max = user_cat_series.groupby('user_idx')['c'].idxmax()
        top_cats = user_cat_series.loc[idx_max]
        self.user_top_category = dict(zip(top_cats['user_idx'], top_cats['category']))

    def extract_features(
        self,
        user_idx: int,
        item_idx: int,
        rank: int,
        als_score: float,
        sem_score: float
    ) -> np.ndarray:
        if hasattr(self.user_stats, "get_tuple"):
            u_cnt, u_pos, u_mean = self.user_stats.get_tuple(user_idx)
        else:
            u_info = self.user_stats.get(user_idx, {'count': 0.0, 'pos_count': 0.0, 'mean_rating': 4.0})
            u_cnt, u_pos, u_mean = u_info['count'], u_info['pos_count'], u_info['mean_rating']

        if hasattr(self.item_stats, "get_tuple"):
            i_cnt, i_pos, i_mean, i_pop = self.item_stats.get_tuple(item_idx)
        else:
            i_info = self.item_stats.get(item_idx, {'count': 0.0, 'pos_count': 0.0, 'mean_rating': 4.0, 'pop_score': 0.0})
            i_cnt, i_pos, i_mean, i_pop = i_info['count'], i_info['pos_count'], i_info['mean_rating'], i_info['pop_score']

        hybrid_score = 0.60 * als_score + 0.40 * sem_score
        candidate_rank = 1.0 / (rank + 1.0)

        u_cat = self.user_top_category.get(user_idx, "")
        i_cat = self.item_category.get(item_idx, "")
        category_match = 1.0 if (u_cat and i_cat and u_cat == i_cat) else 0.0

        feats = np.array([
            als_score,
            sem_score,
            hybrid_score,
            candidate_rank,
            u_cnt,
            u_pos,
            u_mean,
            i_cnt,
            i_pos,
            i_mean,
            i_pop,
            category_match
        ], dtype=np.float32)
        return feats

    def fit(self, X: np.ndarray, y: np.ndarray):
        logger.info(f"Fitting Personalized Ranking Model on {len(X):,} candidate pairs (positive ratio: {np.mean(y):.3f})...")
        self.feature_means = np.nanmean(X, axis=0)
        self.feature_stds = np.nanstd(X, axis=0)
        self.feature_stds[self.feature_stds == 0] = 1.0

        X_norm = (X - self.feature_means) / self.feature_stds
        self.model.fit(X_norm, y)
        self.is_fitted = True
        logger.info("Personalized Ranking Model fitted successfully.")

    def rank_candidates(
        self,
        user_idx: int,
        candidate_items: List[int],
        als_scores: Dict[int, float],
        sem_scores: Dict[int, float],
        top_k: int = 50
    ) -> List[Tuple[int, float]]:
        if not candidate_items:
            return []

        X_cand = []
        for rank, item_idx in enumerate(candidate_items):
            als_s = als_scores.get(item_idx, 0.0)
            sem_s = sem_scores.get(item_idx, 0.0)
            feats = self.extract_features(user_idx, item_idx, rank, als_s, sem_s)
            X_cand.append(feats)

        X_cand = np.array(X_cand, dtype=np.float32)
        X_cand_norm = (X_cand - self.feature_means) / self.feature_stds

        # Predict probability of positive relevance
        probs = self.model.predict_proba(X_cand_norm)[:, 1]
        sorted_indices = np.argsort(probs)[::-1][:top_k]

        return [(candidate_items[idx], float(probs[idx])) for idx in sorted_indices]

    def save(self, model_dir: Path = MODELS_DIR / "ranking"):
        model_dir.mkdir(parents=True, exist_ok=True)
        with open(model_dir / "ranking_model.pkl", "wb") as f:
            pickle.dump(self.model, f)
        np.savez(
            model_dir / "normalization_params.npz",
            means=self.feature_means,
            stds=self.feature_stds
        )
        feature_importance = dict(zip(self.feature_names, [float(c) for c in self.model.coef_[0]]))
        with open(model_dir / "feature_importance.json", "w") as f:
            json.dump(feature_importance, f, indent=2)
        logger.info(f"Saved ranking model artifacts to {model_dir}")

    def load(self, model_dir: Path = MODELS_DIR / "ranking"):
        with open(model_dir / "ranking_model.pkl", "rb") as f:
            self.model = pickle.load(f)
        norm_data = np.load(model_dir / "normalization_params.npz")
        self.feature_means = norm_data["means"]
        self.feature_stds = norm_data["stds"]
        self.is_fitted = True
        logger.info(f"Loaded ranking model from {model_dir}")


def train_and_evaluate_ranking() -> Dict[str, Any]:
    from src.models.collaborative_filtering import ALSMatrixFactorizationRecommender
    logger.info("Loading datasets for Phase 12 Personalized Ranking...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet")

    n_users = max(train_df['user_idx'].max(), val_df['user_idx'].max(), test_df['user_idx'].max()) + 1
    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    # Load component models
    logger.info("Initializing component retrieval models...")
    pop_model = PopularityRecommender()
    pop_model.load_or_fit(train_df)

    als_model = ALSMatrixFactorizationRecommender()
    als_model.load_or_fit(train_df, n_users, n_items)

    sem_model = SemanticEmbeddingRecommender()
    sem_model.fit_or_load(catalog_df)

    # Initialize Ranking Model
    ranker = PersonalizedRankingModel()
    ranker.prepare_feature_stores(train_df, catalog_df, pop_model)

    # Build Training Feature Set from candidate pairs
    logger.info("Building training candidate dataset for ranking model...")
    train_pos_user_items = train_df[train_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

    sample_train_users = list(train_pos_user_items.keys())[:5000]
    X_train_list = []
    y_train_list = []

    for u in sample_train_users:
        pos_items = train_pos_user_items[u]
        # Retrieve candidates via ALS
        als_cands = als_model.recommend_for_user(u, top_k=20)
        als_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(als_cands)}

        # Semantic candidates
        sem_cands = sem_model.recommend_for_user(pos_items, top_k=20)
        sem_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(sem_cands)}

        candidates = list(dict.fromkeys(als_cands[:10] + sem_cands[:10]))
        for rank, it in enumerate(candidates):
            label = 1 if it in pos_items else 0
            feats = ranker.extract_features(u, it, rank, als_scores.get(it, 0.0), sem_scores.get(it, 0.0))
            X_train_list.append(feats)
            y_train_list.append(label)

        # Include explicit ground truth positive item if available
        for p_item in list(pos_items)[:2]:
            if p_item not in candidates:
                feats = ranker.extract_features(u, p_item, len(candidates), 0.5, 0.5)
                X_train_list.append(feats)
                y_train_list.append(1)

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int32)

    ranker.fit(X_train, y_train)
    ranker.save()

    # Evaluation on Validation and Test Sets
    logger.info("Evaluating Personalized Ranking on Validation Set...")
    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_users_sample = list(val_gt.keys())[:3000]
    test_users_sample = list(test_gt.keys())[:3000]

    def generate_ranked_recommendations(user_sample: List[int]) -> Dict[int, List[int]]:
        recs = {}
        for u in user_sample:
            seen = train_seen.get(u, set())
            u_pos = train_pos_user_items.get(u, set())

            als_cands = als_model.recommend_for_user(u, top_k=50, exclude_items=seen)
            als_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(als_cands)}

            sem_cands = sem_model.recommend_for_user(u_pos, top_k=50, exclude_items=seen)
            sem_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(sem_cands)}

            merged_cands = list(dict.fromkeys(als_cands + sem_cands))
            if len(merged_cands) < max(EVAL_KS):
                pop_fallback = pop_model.recommend(u, top_k=max(EVAL_KS), exclude_items=seen)
                for p_it in pop_fallback:
                    if p_it not in merged_cands:
                        merged_cands.append(p_it)

            ranked = ranker.rank_candidates(u, merged_cands, als_scores, sem_scores, top_k=max(EVAL_KS))
            recs[u] = [item_id for item_id, score in ranked]
        return recs

    val_recs = generate_ranked_recommendations(val_users_sample)
    val_metrics = evaluate_batch_recommendations(val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating Personalized Ranking on Test Set...")
    test_recs = generate_ranked_recommendations(test_users_sample)
    test_metrics = evaluate_batch_recommendations(test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    with open(MODELS_DIR / "ranking" / "feature_importance.json") as f:
        feat_importance = json.load(f)

    results = {
        "model_name": "Personalized Ranker (Logistic Regression + Multi-Source Features)",
        "features": FEATURE_NAMES,
        "feature_importance": feat_importance,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase12_personalized_ranking_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 12 Personalized Ranking evaluation complete. Report saved to {report_path}")
    return results


if __name__ == "__main__":
    train_and_evaluate_ranking()
