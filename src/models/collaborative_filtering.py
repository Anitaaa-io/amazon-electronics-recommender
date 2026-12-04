"""
Phase 7: Collaborative Filtering Recommenders (Item-Item CF & ALS Matrix Factorization).
Trained strictly on training set user-item interactions. Evaluated on Validation & Test sets.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ItemItemCFRecommender:
    """
    Item-Item Collaborative Filtering using Sparse Cosine Similarity.
    Memory-conscious sparse implementation for large catalogs.
    """
    def __init__(self, top_k_neighbors: int = 50, max_active_items: int = 15000):
        self.top_k_neighbors = top_k_neighbors
        self.max_active_items = max_active_items
        self.item_similarity_matrix: sp.csr_matrix = None
        self.train_user_item_matrix: sp.csr_matrix = None
        self.n_items = 0

    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int):
        logger.info(f"Building Item-Item CF model for {n_users:,} users and {n_items:,} items...")
        self.n_items = n_items
        
        rows = train_df['user_idx'].values
        cols = train_df['item_idx'].values
        data = train_df['rating'].values.astype(np.float32)

        self.train_user_item_matrix = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
        item_user_matrix = self.train_user_item_matrix.T.tocsr()
        
        # Select top popular items for similarity matrix to maintain sub-second memory footprint
        popular_item_counts = np.asarray((item_user_matrix > 0).sum(axis=1)).ravel()
        top_active_idx = np.argsort(popular_item_counts)[::-1][:self.max_active_items]
        top_active_idx = top_active_idx[popular_item_counts[top_active_idx] >= 2] # At least 2 interactions

        logger.info(f"Computing sparse cosine similarity for top {len(top_active_idx):,} active catalog items...")
        sub_matrix = item_user_matrix[top_active_idx]
        
        # Normalize rows to unit L2 norm
        norms = sp.linalg.norm(sub_matrix, axis=1)
        norms[norms == 0] = 1e-10
        inv_norms = sp.diags(1.0 / norms)
        sub_matrix_norm = inv_norms.dot(sub_matrix)

        # Batch-wise cosine similarity calculation
        batch_size = 1000
        rows_list, cols_list, values_list = [], [], []

        for start_idx in range(0, len(top_active_idx), batch_size):
            end_idx = min(start_idx + batch_size, len(top_active_idx))
            batch = sub_matrix_norm[start_idx:end_idx]
            sim_batch = batch.dot(sub_matrix_norm.T).toarray()
            
            # Remove self-similarity
            for i_local in range(end_idx - start_idx):
                sim_batch[i_local, start_idx + i_local] = 0.0

            # Retain top K neighbors per row
            top_k_rel = np.argsort(sim_batch, axis=1)[:, -self.top_k_neighbors:]
            for i_local in range(end_idx - start_idx):
                global_i = top_active_idx[start_idx + i_local]
                for j_local in top_k_rel[i_local]:
                    val = sim_batch[i_local, j_local]
                    if val > 0.02:
                        global_j = top_active_idx[j_local]
                        rows_list.append(global_i)
                        cols_list.append(global_j)
                        values_list.append(val)

        self.item_similarity_matrix = sp.csr_matrix(
            (values_list, (rows_list, cols_list)), shape=(n_items, n_items)
        )
        logger.info(f"Item-Item CF similarity matrix constructed with {self.item_similarity_matrix.nnz:,} non-zero entries.")

    def recommend_for_user(self, user_idx: int, top_k: int = 50, exclude_items: set = None) -> List[int]:
        if user_idx >= self.train_user_item_matrix.shape[0]:
            return []
        
        user_vector = self.train_user_item_matrix[user_idx]
        if user_vector.nnz == 0:
            return []

        scores = user_vector.dot(self.item_similarity_matrix).toarray().ravel()
        
        if exclude_items:
            for item_idx in exclude_items:
                if item_idx < len(scores):
                    scores[item_idx] = -1.0

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [int(idx) for idx in top_indices if scores[idx] > 0]


class ALSMatrixFactorizationRecommender:
    """
    Alternating Least Squares (ALS) Matrix Factorization Recommender using `implicit`.
    """
    def __init__(self, factors: int = 64, regularization: float = 0.05, iterations: int = 15):
        import implicit
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.model = implicit.als.AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42
        )
        self.user_item_sparse = None

    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int):
        logger.info(f"Fitting ALS Matrix Factorization (factors={self.factors}, iterations={self.iterations})...")
        rows = train_df['user_idx'].values
        cols = train_df['item_idx'].values
        data = train_df['rating'].values.astype(np.float32)

        self.user_item_sparse = sp.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
        self.model.fit(self.user_item_sparse)
        self.user_factors = self.model.user_factors
        self.item_factors = self.model.item_factors
        self.is_loaded = True
        logger.info("ALS model fitting complete.")

    def load_or_fit(self, train_df: pd.DataFrame = None, n_users: int = None, n_items: int = None):
        """Load precomputed factor matrices if available, otherwise fit."""
        user_factors_path = MODELS_DIR / "cf" / "user_factors.npy"
        item_factors_path = MODELS_DIR / "cf" / "item_factors.npy"
        if user_factors_path.exists() and item_factors_path.exists():
            logger.info("Loading precomputed ALS factor matrices...")
            self.user_factors = np.load(user_factors_path, mmap_mode='r')
            self.item_factors = np.load(item_factors_path, mmap_mode='r')
            self.is_loaded = True
            return
        if train_df is not None:
            self.fit(train_df, n_users, n_items)

    def recommend_for_user(self, user_idx: int, top_k: int = 50, exclude_items: set = None) -> List[int]:
        if getattr(self, "is_loaded", False):
            if user_idx >= len(self.user_factors):
                return []
            u_vec = np.asarray(self.user_factors[user_idx])
            scores = np.dot(self.item_factors, u_vec)
            if exclude_items:
                for it in exclude_items:
                    if it < len(scores):
                        scores[it] = -1e9
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [int(x) for x in top_indices if scores[x] > -1e8]

        if self.user_item_sparse is None or user_idx >= self.user_item_sparse.shape[0]:
            return []
        
        ids, scores = self.model.recommend(
            user_idx,
            self.user_item_sparse[user_idx],
            N=top_k,
            filter_already_liked_items=True
        )
        return [int(x) for x in ids]


def evaluate_collaborative_filtering() -> Dict[str, Any]:
    """Train and evaluate Item-Item CF and ALS models."""
    logger.info("Loading train, val, and test splits for Collaborative Filtering...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")

    n_users = max(train_df['user_idx'].max(), val_df['user_idx'].max(), test_df['user_idx'].max()) + 1
    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()
    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_users_sample = [u for u in list(val_gt.keys())[:5000] if u in train_seen]
    test_users_sample = [u for u in list(test_gt.keys())[:5000] if u in train_seen]

    model_dir = MODELS_DIR / "cf"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Item-Item CF Evaluation
    item_cf = ItemItemCFRecommender()
    item_cf.fit(train_df, n_users, n_items)

    logger.info("Evaluating Item-Item CF on Validation Set...")
    item_cf_val_recs = {u: item_cf.recommend_for_user(u, top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())) for u in val_users_sample}
    item_cf_val_metrics = evaluate_batch_recommendations(item_cf_val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating Item-Item CF on Test Set...")
    item_cf_test_recs = {u: item_cf.recommend_for_user(u, top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())) for u in test_users_sample}
    item_cf_test_metrics = evaluate_batch_recommendations(item_cf_test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    # Save Item-Item CF similarity matrix
    sp.save_npz(model_dir / "item_similarity.npz", item_cf.item_similarity_matrix)

    # 2. ALS Model Evaluation
    als_model = ALSMatrixFactorizationRecommender()
    als_model.fit(train_df, n_users, n_items)

    logger.info("Evaluating ALS Matrix Factorization on Validation Set...")
    als_val_recs = {u: als_model.recommend_for_user(u, top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())) for u in val_users_sample}
    als_val_metrics = evaluate_batch_recommendations(als_val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating ALS Matrix Factorization on Test Set...")
    als_test_recs = {u: als_model.recommend_for_user(u, top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())) for u in test_users_sample}
    als_test_metrics = evaluate_batch_recommendations(als_test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    # Save ALS model factors
    np.save(model_dir / "user_factors.npy", als_model.model.user_factors)
    np.save(model_dir / "item_factors.npy", als_model.model.item_factors)

    results = {
        "item_cf": {
            "validation_metrics": item_cf_val_metrics,
            "test_metrics": item_cf_test_metrics
        },
        "als": {
            "validation_metrics": als_val_metrics,
            "test_metrics": als_test_metrics
        }
    }

    report_path = REPORTS_DIR / "phase7_collaborative_filtering_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 7 Collaborative Filtering evaluation complete. Report saved to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_collaborative_filtering()
