"""
Phase 14: Diversity and Novelty Reranking Engine.
Implements:
1. Maximal Marginal Relevance (MMR) based on semantic embedding similarity.
2. Category diversification & penalty controls.
3. Novelty boost (penalizing over-exposed popular blockbusters to surface the long-tail).
4. Rigorous evaluation of Intra-List Diversity (ILD), Novelty (Self-Information),
   Long-Tail Exposure, and Average Popularity before and after reranking.
"""

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Set, Any, Tuple, Optional
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR, EVAL_KS
from src.evaluation.metrics import evaluate_batch_recommendations
from src.models.embeddings import SemanticEmbeddingRecommender
from src.models.ranking import PersonalizedRankingModel
from src.models.popularity import PopularityRecommender
from src.storage.compact_store import CompactEmbeddingMatrix, CompactItemStats, ContiguousIndexMap

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class DiversityNoveltyReranker:
    """
    Reranks candidate item recommendations to optimize trade-off between
    relevance, intra-list diversity, category spread, and long-tail novelty.
    """
    def __init__(
        self,
        mmr_lambda: float = 0.70,
        novelty_weight: float = 0.15,
        max_items_per_category: int = 3
    ):
        self.mmr_lambda = mmr_lambda
        self.novelty_weight = novelty_weight
        self.max_items_per_category = max_items_per_category

        self.item_embeddings: Any = None
        self.item_idx_to_row: Any = {}
        self.item_category: Any = {}
        self.item_popularity_prob: Any = {}
        self.long_tail_items: Any = set()
        self._item_pop_prob_arr: Optional[np.ndarray] = None
        self._long_tail_mask: Optional[np.ndarray] = None
        self.is_initialized: bool = False

    @property
    def is_ready(self) -> bool:
        return self.is_initialized or (self.item_embeddings is not None)

    def initialize(
        self,
        catalog_path: Path = METADATA_DIR / "product_catalog.parquet",
        embeddings_path: Path = MODELS_DIR / "embeddings" / "product_embeddings.npy",
        train_path: Path = PROCESSED_DATA_DIR / "train.parquet",
        item_stats: Optional[Any] = None,
        catalog_df: Optional[pd.DataFrame] = None,
        item_category: Optional[Any] = None,
        catalog_store: Optional[Any] = None,
        embeddings_obj: Optional[Any] = None,
    ):
        logger.info("Initializing Diversity & Novelty Reranker...")
        if catalog_store is not None:
            self.item_idx_to_row = ContiguousIndexMap(catalog_store.n_items)
            self.item_category = item_category if item_category is not None else catalog_store.category_lookup
        else:
            cat_df = catalog_df if catalog_df is not None else pd.read_parquet(catalog_path)
            self.item_idx_to_row = {idx: i for i, idx in enumerate(cat_df['item_idx'])}
            self.item_category = item_category if item_category is not None else dict(zip(cat_df['item_idx'], cat_df['category']))

        compact_emb_path = MODELS_DIR / "embeddings" / "compact_embeddings.npz"
        if embeddings_obj is not None:
            self.item_embeddings = embeddings_obj
        elif compact_emb_path.exists():
            logger.info("Loading compact semantic embeddings...")
            self.item_embeddings = CompactEmbeddingMatrix.from_npz(compact_emb_path)
        else:
            logger.info("Loading precomputed semantic embeddings...")
            self.item_embeddings = np.load(embeddings_path, mmap_mode='r')

        logger.info("Computing catalog-wide interaction probabilities for self-information novelty...")
        if isinstance(item_stats, CompactItemStats):
            counts = np.asarray(item_stats.arr[:, 0], dtype=np.float32)
            pos_mask = counts > 0.0
            total_interactions = float(counts[pos_mask].sum()) or 1.0
            self._item_pop_prob_arr = np.where(pos_mask, counts / total_interactions, 0.0).astype(np.float32)
            pos_counts_sorted = np.sort(counts[pos_mask])[::-1]
            top_20_pct_count = int(0.20 * len(pos_counts_sorted))
            popular_cutoff = float(pos_counts_sorted[top_20_pct_count]) if top_20_pct_count < len(pos_counts_sorted) else 1.0
            self._long_tail_mask = pos_mask & (counts < popular_cutoff)
            long_tail_count = int(self._long_tail_mask.sum())
            self.is_initialized = True
            logger.info(f"Initialized DiversityNoveltyReranker with {long_tail_count:,} long-tail items identified.")
            return
        elif item_stats:
            counts_dict = {int(it): float(st.get('count', 0.0)) for it, st in item_stats.items() if st.get('count', 0.0) > 0}
            total_interactions = sum(counts_dict.values()) or 1.0
            self.item_popularity_prob = {
                it: cnt / total_interactions
                for it, cnt in counts_dict.items()
            }
            sorted_counts = sorted(counts_dict.values(), reverse=True)
            top_20_pct_count = int(0.20 * len(sorted_counts))
            popular_cutoff = sorted_counts[top_20_pct_count] if top_20_pct_count < len(sorted_counts) else 1.0
            self.long_tail_items = {it for it, cnt in counts_dict.items() if cnt < popular_cutoff}
        elif train_path.exists():
            train_df = pd.read_parquet(train_path, columns=['item_idx'])
            item_counts = train_df['item_idx'].value_counts()
            total_interactions = len(train_df)

            self.item_popularity_prob = {
                int(it): float(cnt / total_interactions)
                for it, cnt in item_counts.items()
            }

            # Identify long tail: items outside top 20% by interactions
            top_20_pct_count = int(0.20 * len(item_counts))
            popular_cutoff = item_counts.iloc[top_20_pct_count] if top_20_pct_count < len(item_counts) else 1
            self.long_tail_items = set(item_counts[item_counts < popular_cutoff].index)
        else:
            logger.warning("Neither item_stats nor train.parquet found; novelty scores will use uniform prior.")
            self.item_popularity_prob = {}
            self.long_tail_items = set(self.item_idx_to_row.keys())

        self.is_initialized = True
        logger.info(f"Initialized DiversityNoveltyReranker with {len(self.long_tail_items):,} long-tail items identified.")

    def compute_self_information(self, item_idx: int) -> float:
        """Self-information -log2(P(item)). Higher = more novel."""
        if self._item_pop_prob_arr is not None:
            prob = float(self._item_pop_prob_arr[item_idx]) if 0 <= item_idx < len(self._item_pop_prob_arr) else 0.0
            if prob <= 0.0:
                prob = 1e-7
            return -math.log2(max(prob, 1e-8))
        prob = self.item_popularity_prob.get(item_idx, 1e-7)
        return -math.log2(max(prob, 1e-8))

    def compute_intra_list_diversity(self, item_list: List[int]) -> float:
        """Mean pairwise cosine distance (1 - cosine_similarity)."""
        if len(item_list) <= 1:
            return 0.0

        rows = [self.item_idx_to_row[i] for i in item_list if i in self.item_idx_to_row]
        if len(rows) <= 1:
            return 0.0

        vecs = self.item_embeddings[rows]
        sim_matrix = np.dot(vecs, vecs.T)
        dist_matrix = 1.0 - sim_matrix
        np.fill_diagonal(dist_matrix, 0.0)

        n = len(rows)
        return float(np.sum(dist_matrix) / (n * (n - 1)))

    def compute_list_novelty(self, item_list: List[int]) -> float:
        """Mean self-information of items in recommendation list."""
        if not item_list:
            return 0.0
        return float(np.mean([self.compute_self_information(i) for i in item_list]))

    def compute_long_tail_ratio(self, item_list: List[int]) -> float:
        """Fraction of recommended items belonging to long tail."""
        if not item_list:
            return 0.0
        if self._long_tail_mask is not None:
            n = len(self._long_tail_mask)
            return float(sum(1 for i in item_list if 0 <= i < n and bool(self._long_tail_mask[i])) / len(item_list))
        return float(sum(1 for i in item_list if i in self.long_tail_items) / len(item_list))

    def rerank_mmr(
        self,
        candidate_scores: List[Tuple[int, float]],
        top_k: int = 10,
        enforce_category_diversity: bool = True
    ) -> List[Tuple[int, float, str]]:
        """
        Rerank candidates using Maximal Marginal Relevance with novelty adjustment
        and category balance constraints.
        candidate_scores: List of (item_idx, relevance_score)
        """
        if not candidate_scores:
            return []

        # Normalize relevance scores to [0, 1]
        scores_arr = np.array([sc for _, sc in candidate_scores], dtype=np.float32)
        min_sc, max_sc = float(scores_arr.min()), float(scores_arr.max())
        norm_scores = (scores_arr - min_sc) / (max_sc - min_sc + 1e-8)

        candidates = [item for item, _ in candidate_scores]
        pool = list(range(len(candidates)))

        selected_indices: List[int] = []
        selected_items: List[int] = []
        category_counts: Dict[str, int] = {}

        # Pre-fetch candidate embedding vectors
        cand_rows = [self.item_idx_to_row.get(candidates[i], 0) for i in pool]
        cand_vectors = self.item_embeddings[cand_rows]

        # Max novelty scaling factor
        novelty_scores = np.array([self.compute_self_information(candidates[i]) for i in pool], dtype=np.float32)
        norm_novelty = novelty_scores / (novelty_scores.max() + 1e-8)

        while pool and len(selected_indices) < top_k:
            best_idx_in_pool = None
            best_mmr_score = -float('inf')

            for p_pos, idx in enumerate(pool):
                item_idx = candidates[idx]
                cat = self.item_category.get(item_idx, "Other")

                # Check category cap
                if enforce_category_diversity and category_counts.get(cat, 0) >= self.max_items_per_category:
                    # Allow only if no other choice
                    if len(pool) > (top_k - len(selected_indices)):
                        continue

                rel = norm_scores[idx]
                nov = norm_novelty[idx]

                # Max similarity to already selected items
                if not selected_indices:
                    sim_to_selected = 0.0
                else:
                    curr_vec = cand_vectors[idx]
                    sel_vecs = cand_vectors[selected_indices]
                    sim_to_selected = float(np.max(np.dot(sel_vecs, curr_vec)))

                # MMR combined score: relevance + novelty bonus - redundancy penalty
                mmr = (self.mmr_lambda * rel) + (self.novelty_weight * nov) - ((1.0 - self.mmr_lambda) * sim_to_selected)

                if mmr > best_mmr_score:
                    best_mmr_score = mmr
                    best_idx_in_pool = p_pos

            if best_idx_in_pool is None:
                # If constrained out, pick remaining highest relevance
                best_idx_in_pool = 0

            chosen_idx = pool.pop(best_idx_in_pool)
            chosen_item = candidates[chosen_idx]
            chosen_cat = self.item_category.get(chosen_item, "Other")

            selected_indices.append(chosen_idx)
            selected_items.append(chosen_item)
            category_counts[chosen_cat] = category_counts.get(chosen_cat, 0) + 1

        results = []
        for rank, item_id in enumerate(selected_items):
            cat = self.item_category.get(item_id, "Electronics")
            results.append((item_id, float(1.0 / (rank + 1.0)), f"Diverse choice in {cat}"))
        return results


def evaluate_diversity_and_novelty() -> Dict[str, Any]:
    """
    Benchmark recommendations before vs. after diversity and novelty reranking.
    """
    from src.models.collaborative_filtering import ALSMatrixFactorizationRecommender
    logger.info("Loading models and evaluation data for Diversity & Novelty benchmarking...")
    train_df = pd.read_parquet(PROCESSED_DATA_DIR / "train.parquet")
    val_df = pd.read_parquet(PROCESSED_DATA_DIR / "val.parquet")
    test_df = pd.read_parquet(PROCESSED_DATA_DIR / "test.parquet")
    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet")

    n_users = max(train_df['user_idx'].max(), val_df['user_idx'].max(), test_df['user_idx'].max()) + 1
    n_items = max(train_df['item_idx'].max(), val_df['item_idx'].max(), test_df['item_idx'].max()) + 1

    reranker = DiversityNoveltyReranker(mmr_lambda=0.70, novelty_weight=0.15, max_items_per_category=3)
    reranker.initialize()

    # Load ranking components
    als_model = ALSMatrixFactorizationRecommender()
    als_model.load_or_fit(train_df, n_users, n_items)

    sem_model = SemanticEmbeddingRecommender()
    sem_model.fit_or_load(catalog_df)

    ranker = PersonalizedRankingModel()
    ranker.load()
    pop_model = PopularityRecommender()
    pop_model.load_or_fit()
    ranker.prepare_feature_stores(train_df, catalog_df, pop_model)

    train_pos_user_items = train_df[train_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()
    train_seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()
    val_gt = val_df[val_df['is_relevant']].groupby('user_idx')['item_idx'].apply(set).to_dict()

    eval_users = list(val_gt.keys())[:1000]

    logger.info(f"Generating recommendations before & after MMR diversity for {len(eval_users)} users...")
    base_recs: Dict[int, List[int]] = {}
    div_recs: Dict[int, List[int]] = {}

    for u in eval_users:
        seen = train_seen.get(u, set())
        u_pos = train_pos_user_items.get(u, set())

        als_cands = als_model.recommend_for_user(u, top_k=50, exclude_items=seen)
        als_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(als_cands)}

        sem_cands = sem_model.recommend_for_user(u_pos, top_k=50, exclude_items=seen)
        sem_scores = {it: 1.0 / (r + 1.0) for r, it in enumerate(sem_cands)}

        merged_cands = list(dict.fromkeys(als_cands + sem_cands))
        if len(merged_cands) < 50:
            for p_it in pop_model.popular_items_idx:
                if p_it not in merged_cands and p_it not in seen:
                    merged_cands.append(p_it)
                if len(merged_cands) >= 50:
                    break

        # Base ranking
        base_ranked = ranker.rank_candidates(u, merged_cands, als_scores, sem_scores, top_k=20)
        base_list = [it for it, sc in base_ranked]
        base_recs[u] = base_list

        # Diversity reranked
        div_reranked = reranker.rerank_mmr(base_ranked, top_k=20, enforce_category_diversity=True)
        div_list = [it for it, sc, reas in div_reranked]
        div_recs[u] = div_list

    # Compute Diversity & Novelty Metrics
    logger.info("Computing Intra-List Diversity (ILD), Novelty, and Long-Tail metrics...")
    base_ild = float(np.mean([reranker.compute_intra_list_diversity(base_recs[u][:10]) for u in eval_users]))
    div_ild = float(np.mean([reranker.compute_intra_list_diversity(div_recs[u][:10]) for u in eval_users]))

    base_nov = float(np.mean([reranker.compute_list_novelty(base_recs[u][:10]) for u in eval_users]))
    div_nov = float(np.mean([reranker.compute_list_novelty(div_recs[u][:10]) for u in eval_users]))

    base_lt = float(np.mean([reranker.compute_long_tail_ratio(base_recs[u][:10]) for u in eval_users]))
    div_lt = float(np.mean([reranker.compute_long_tail_ratio(div_recs[u][:10]) for u in eval_users]))

    # Accuracy metrics comparison
    val_gt_eval = {u: val_gt[u] for u in eval_users}
    base_acc = evaluate_batch_recommendations(base_recs, val_gt_eval, n_items, [5, 10, 20])
    div_acc = evaluate_batch_recommendations(div_recs, val_gt_eval, n_items, [5, 10, 20])

    results = {
        "evaluation_name": "Phase 14: Diversity and Novelty Reranking (MMR + Category Diversification)",
        "eval_users_count": len(eval_users),
        "comparison": {
            "intra_list_diversity@10": {
                "before_reranking": round(base_ild, 4),
                "after_diversity_reranking": round(div_ild, 4),
                "diversity_improvement_pct": round(((div_ild - base_ild) / (base_ild + 1e-8)) * 100, 2)
            },
            "novelty_self_information@10": {
                "before_reranking": round(base_nov, 4),
                "after_diversity_reranking": round(div_nov, 4),
                "novelty_improvement_pct": round(((div_nov - base_nov) / (base_nov + 1e-8)) * 100, 2)
            },
            "long_tail_exposure_pct@10": {
                "before_reranking": round(base_lt * 100, 2),
                "after_diversity_reranking": round(div_lt * 100, 2),
                "long_tail_exposure_increase_pct": round((div_lt - base_lt) * 100, 2)
            }
        },
        "accuracy_tradeoff": {
            "base_ranking_metrics": base_acc,
            "diversity_reranked_metrics": div_acc
        }
    }

    report_path = REPORTS_DIR / "phase14_diversity_novelty_metrics.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Phase 14 Diversity and Novelty evaluation complete. Report saved to {report_path}")
    return results


if __name__ == "__main__":
    evaluate_diversity_and_novelty()
