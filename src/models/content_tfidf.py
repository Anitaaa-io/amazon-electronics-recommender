"""
Phase 8: Content-Based Recommendation using TF-IDF text representations.
Uses product titles, categories, brands, descriptions, and features.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Set, Any
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ContentTFIDFRecommender:
    """
    Content-Based Recommender using TF-IDF product representations.
    """
    def __init__(self, max_features: int = 10000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.tfidf_matrix: sp.csr_matrix = None
        self.item_idx_to_row: Dict[int, int] = {}
        self.row_to_item_idx: Dict[int, int] = {}

    def fit(self, catalog_df: pd.DataFrame):
        logger.info(f"Fitting TF-IDF Vectorizer on {len(catalog_df):,} product descriptions...")
        content_texts = catalog_df['content_text'].fillna("").tolist()
        self.tfidf_matrix = self.vectorizer.fit_transform(content_texts)
        
        self.item_idx_to_row = {idx: i for i, idx in enumerate(catalog_df['item_idx'])}
        self.row_to_item_idx = {i: idx for i, idx in enumerate(catalog_df['item_idx'])}
        logger.info(f"TF-IDF matrix created with shape {self.tfidf_matrix.shape}.")

    def recommend_for_user(
        self,
        user_pos_items: Set[int],
        top_k: int = 50,
        exclude_items: Set[int] = None
    ) -> List[int]:
        if not user_pos_items:
            return []

        # Find rows for user's liked items
        valid_rows = [self.item_idx_to_row[i] for i in user_pos_items if i in self.item_idx_to_row]
        if not valid_rows:
            return []

        # Compute User Profile Vector = Average TF-IDF vector of liked items
        user_profile = self.tfidf_matrix[valid_rows].mean(axis=0)
        
        # Compute Cosine Similarity between User Profile and all Catalog Items
        user_profile_arr = np.asarray(user_profile).reshape(-1, 1)
        scores = np.asarray(self.tfidf_matrix.dot(user_profile_arr)).ravel()

        if exclude_items:
            for i in exclude_items:
                if i in self.item_idx_to_row:
                    scores[self.item_idx_to_row[i]] = -1.0

        top_rows = np.argsort(scores)[::-1][:top_k]
        return [self.row_to_item_idx[r] for r in top_rows if scores[r] > 0]


def evaluate_content_recommendations() -> Dict[str, Any]:
    logger.info("Loading Train, Val, Test, and Product Catalog for Content-Based Recommender...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet")

    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    # Extract user positive interaction history from training data
    train_pos_user_items = train_df[train_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_users_sample = [u for u in list(val_gt.keys())[:3000] if u in train_pos_user_items]
    test_users_sample = [u for u in list(test_gt.keys())[:3000] if u in train_pos_user_items]

    recommender = ContentTFIDFRecommender()
    recommender.fit(catalog_df)

    # Save artifacts
    model_dir = MODELS_DIR / "content"
    model_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(model_dir / "tfidf_matrix.npz", recommender.tfidf_matrix)
    with open(model_dir / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(recommender.vectorizer, f)

    logger.info("Evaluating Content-Based TF-IDF Recommender on Validation Set...")
    val_recs = {
        u: recommender.recommend_for_user(
            train_pos_user_items[u], top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in val_users_sample
    }
    val_metrics = evaluate_batch_recommendations(val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating Content-Based TF-IDF Recommender on Test Set...")
    test_recs = {
        u: recommender.recommend_for_user(
            train_pos_user_items[u], top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in test_users_sample
    }
    test_metrics = evaluate_batch_recommendations(test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    results = {
        "model_name": "Content-Based TF-IDF",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase8_content_tfidf_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 8 Content-Based evaluation complete. Saved report to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_content_recommendations()
