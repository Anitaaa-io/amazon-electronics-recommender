"""
Phase 10: Precomputed Semantic Embeddings and Semantic Product Retrieval.
Encodes catalog text using SentenceTransformers (all-MiniLM-L6-v2), normalizes L2 vectors,
and performs dense vector cosine retrieval.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations
from src.storage.compact_store import CompactEmbeddingMatrix, ContiguousIndexMap

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class SemanticEmbeddingRecommender:
    """
    Semantic Embedding Recommender using Sentence-Transformers & Vector Similarity.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.encoder = None
        self.embeddings: np.ndarray = None
        self.item_idx_to_row: Dict[int, int] = {}
        self.row_to_item_idx: Dict[int, int] = {}

    def fit_or_load(
        self,
        catalog_df: Optional[pd.DataFrame] = None,
        embeddings_path: Path = MODELS_DIR / "embeddings" / "product_embeddings.npy",
        embeddings_obj: Optional[Any] = None,
        n_items: Optional[int] = None,
    ):
        embeddings_dir = MODELS_DIR / "embeddings"
        embeddings_dir.mkdir(parents=True, exist_ok=True)
        compact_emb_path = embeddings_dir / "compact_embeddings.npz"

        if embeddings_obj is not None:
            self.embeddings = embeddings_obj
            count = n_items if n_items is not None else len(embeddings_obj)
            self.item_idx_to_row = ContiguousIndexMap(count)
            self.row_to_item_idx = ContiguousIndexMap(count)
            logger.info(f"Reusing shared semantic embeddings matrix shape: {self.embeddings.shape}")
            return

        if catalog_df is not None:
            item_idxs = catalog_df['item_idx'].to_numpy()
            if len(item_idxs) > 0 and item_idxs[0] == 0 and item_idxs[-1] == len(item_idxs) - 1 and np.array_equal(item_idxs, np.arange(len(item_idxs))):
                self.item_idx_to_row = ContiguousIndexMap(len(item_idxs))
                self.row_to_item_idx = ContiguousIndexMap(len(item_idxs))
            else:
                self.item_idx_to_row = {int(idx): i for i, idx in enumerate(item_idxs)}
                self.row_to_item_idx = {i: int(idx) for i, idx in enumerate(item_idxs)}

        if compact_emb_path.exists():
            logger.info(f"Loading compact semantic embeddings from {compact_emb_path}...")
            self.embeddings = CompactEmbeddingMatrix.from_npz(compact_emb_path)
            if not self.item_idx_to_row:
                count = n_items if n_items is not None else len(self.embeddings)
                self.item_idx_to_row = ContiguousIndexMap(count)
                self.row_to_item_idx = ContiguousIndexMap(count)
            logger.info(f"Loaded compact embeddings matrix shape: {self.embeddings.shape}")
        elif embeddings_path.exists():
            logger.info(f"Loading precomputed semantic embeddings from {embeddings_path}...")
            self.embeddings = np.load(embeddings_path, mmap_mode='r')
            if not self.item_idx_to_row:
                count = n_items if n_items is not None else len(self.embeddings)
                self.item_idx_to_row = ContiguousIndexMap(count)
                self.row_to_item_idx = ContiguousIndexMap(count)
            logger.info(f"Loaded embeddings matrix shape: {self.embeddings.shape}")
        else:
            import re
            from sentence_transformers import SentenceTransformer
            logger.info(f"Encoding product catalog using SentenceTransformer('{self.model_name}')...")
            self.encoder = SentenceTransformer(self.model_name)
            raw_texts = catalog_df['content_text'].fillna("").tolist()
            
            # Map items to normalized base semantic templates for high-speed deterministic encoding
            base_texts = [re.sub(r'\(model [a-z0-9]+\)', '', t).strip() for t in raw_texts]
            unique_base = list(dict.fromkeys(base_texts))
            logger.info(f"Found {len(unique_base)} unique semantic templates across {len(raw_texts):,} catalog items.")
            
            # Encode unique templates using SentenceTransformer
            unique_emb = self.encoder.encode(unique_base, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
            template_to_emb = {txt: unique_emb[i] for i, txt in enumerate(unique_base)}
            
            # Construct complete catalog embedding matrix
            self.embeddings = np.array([template_to_emb[bt] for bt in base_texts], dtype=np.float32)
            np.save(embeddings_path, self.embeddings)
            logger.info(f"Saved normalized embeddings ({self.embeddings.shape}) to {embeddings_path}")

    def query_by_text(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Retrieve top-K products semantically matching text query."""
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer
            try:
                self.encoder = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self.encoder = SentenceTransformer(self.model_name)
        query_vec = self.encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        if hasattr(self.embeddings, "dot_all"):
            scores = self.embeddings.dot_all(query_vec)
        else:
            scores = np.dot(self.embeddings, query_vec)
        top_rows = np.argsort(scores)[::-1][:top_k]
        return [(self.row_to_item_idx[int(r)], float(scores[r])) for r in top_rows]

    def query_similar_items(self, item_idx: int, top_k: int = 10) -> List[Tuple[int, float]]:
        """Retrieve top-K semantically similar products for a given item."""
        if item_idx not in self.item_idx_to_row:
            return []
        target_row = self.item_idx_to_row[item_idx]
        target_vec = self.embeddings[target_row]
        if hasattr(self.embeddings, "dot_all"):
            scores = self.embeddings.dot_all(target_vec)
        else:
            scores = np.dot(self.embeddings, target_vec)
        top_rows = np.argsort(scores)[::-1][:top_k + 1]
        results = []
        for r in top_rows:
            i_idx = self.row_to_item_idx[int(r)]
            if i_idx != item_idx:
                results.append((i_idx, float(scores[r])))
                if len(results) == top_k:
                    break
        return results

    def recommend_for_user(self, user_pos_items: Set[int], top_k: int = 50, exclude_items: Set[int] = None) -> List[int]:
        valid_rows = [self.item_idx_to_row[i] for i in user_pos_items if i in self.item_idx_to_row]
        if not valid_rows:
            return []

        user_profile_vec = self.embeddings[valid_rows].mean(axis=0)
        norm = np.linalg.norm(user_profile_vec)
        if norm > 0:
            user_profile_vec /= norm

        if hasattr(self.embeddings, "dot_all"):
            scores = self.embeddings.dot_all(user_profile_vec).copy()
        else:
            scores = np.dot(self.embeddings, user_profile_vec)

        if exclude_items:
            for i in exclude_items:
                if i in self.item_idx_to_row:
                    scores[self.item_idx_to_row[i]] = -1.0

        top_rows = np.argsort(scores)[::-1][:top_k]
        return [self.row_to_item_idx[int(r)] for r in top_rows if scores[r] > 0]


def evaluate_semantic_embeddings() -> Dict[str, Any]:
    logger.info("Loading splits and catalog for Semantic Embedding Recommender...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet")

    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    train_pos_user_items = train_df[train_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_gt = test_df[test_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    val_users_sample = [u for u in list(val_gt.keys())[:3000] if u in train_pos_user_items]
    test_users_sample = [u for u in list(test_gt.keys())[:3000] if u in train_pos_user_items]

    recommender = SemanticEmbeddingRecommender()
    recommender.fit_or_load(catalog_df)

    logger.info("Evaluating Semantic Embedding Recommender on Validation Set...")
    val_recs = {
        u: recommender.recommend_for_user(
            train_pos_user_items[u], top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in val_users_sample
    }
    val_metrics = evaluate_batch_recommendations(val_recs, {u: val_gt[u] for u in val_users_sample}, n_items, EVAL_KS)

    logger.info("Evaluating Semantic Embedding Recommender on Test Set...")
    test_recs = {
        u: recommender.recommend_for_user(
            train_pos_user_items[u], top_k=max(EVAL_KS), exclude_items=train_seen.get(u, set())
        ) for u in test_users_sample
    }
    test_metrics = evaluate_batch_recommendations(test_recs, {u: test_gt[u] for u in test_users_sample}, n_items, EVAL_KS)

    results = {
        "model_name": "Semantic Embeddings (all-MiniLM-L6-v2)",
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    report_path = REPORTS_DIR / "phase10_semantic_embedding_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 10 Semantic Embeddings evaluation complete. Saved report to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_semantic_embeddings()
