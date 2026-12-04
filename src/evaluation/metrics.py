"""
Phase 5: Reusable Recommendation Evaluation Metrics.
Computes Precision@K, Recall@K, HitRate@K, NDCG@K, MAP@K, MRR@K, and Catalog Coverage@K.
"""

import math
from typing import Dict, List, Set, Union
import numpy as np


def precision_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute Precision@K."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for item in rec_k if item in ground_truth)
    return hits / float(k)


def recall_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute Recall@K."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for item in rec_k if item in ground_truth)
    return hits / float(len(ground_truth))


def hit_rate_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute HitRate@K (1.0 if at least one item in rec_k is relevant, else 0.0)."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    for item in rec_k:
        if item in ground_truth:
            return 1.0
    return 0.0


def ndcg_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute Normalized Discounted Cumulative Gain at K (NDCG@K)."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    dcg = 0.0
    for idx, item in enumerate(rec_k):
        if item in ground_truth:
            dcg += 1.0 / math.log2(idx + 2)
    
    # Ideal DCG: best possible DCG assuming min(k, len(ground_truth)) hits at top ranks
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(ground_truth))))
    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute Mean Average Precision at K (MAP@K)."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    score = 0.0
    num_hits = 0.0

    for idx, item in enumerate(rec_k):
        if item in ground_truth:
            num_hits += 1.0
            score += num_hits / (idx + 1.0)

    return score / min(len(ground_truth), k) if min(len(ground_truth), k) > 0 else 0.0


def mrr_at_k(recommended: List[int], ground_truth: Set[int], k: int) -> float:
    """Compute Mean Reciprocal Rank at K (MRR@K)."""
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    for idx, item in enumerate(rec_k):
        if item in ground_truth:
            return 1.0 / (idx + 1.0)
    return 0.0


def evaluate_user_recommendations(
    recommended_items: List[int],
    ground_truth_items: Set[int],
    ks: List[int] = [5, 10, 20, 50]
) -> Dict[str, float]:
    """
    Evaluate top-K recommendations for a single user across multiple K values.
    """
    metrics = {}
    for k in ks:
        metrics[f"precision@{k}"] = precision_at_k(recommended_items, ground_truth_items, k)
        metrics[f"recall@{k}"] = recall_at_k(recommended_items, ground_truth_items, k)
        metrics[f"hit_rate@{k}"] = hit_rate_at_k(recommended_items, ground_truth_items, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(recommended_items, ground_truth_items, k)
        metrics[f"map@{k}"] = map_at_k(recommended_items, ground_truth_items, k)
        metrics[f"mrr@{k}"] = mrr_at_k(recommended_items, ground_truth_items, k)
    return metrics


def evaluate_batch_recommendations(
    recommendations_map: Dict[int, List[int]],
    ground_truth_map: Dict[int, Set[int]],
    total_catalog_items: int,
    ks: List[int] = [5, 10, 20, 50]
) -> Dict[str, float]:
    """
    Evaluate batch recommendations across all test users and compute average metrics + catalog coverage.
    """
    user_metrics_accum = {f"{m}@{k}": [] for k in ks for m in ["precision", "recall", "hit_rate", "ndcg", "map", "mrr"]}
    recommended_all_items = {k: set() for k in ks}

    valid_user_count = 0

    for u_idx, gt_set in ground_truth_map.items():
        if not gt_set or u_idx not in recommendations_map:
            continue
        valid_user_count += 1
        recs = recommendations_map[u_idx]

        for k in ks:
            rec_k = recs[:k]
            recommended_all_items[k].update(rec_k)
            
            user_metrics_accum[f"precision@{k}"].append(precision_at_k(recs, gt_set, k))
            user_metrics_accum[f"recall@{k}"].append(recall_at_k(recs, gt_set, k))
            user_metrics_accum[f"hit_rate@{k}"].append(hit_rate_at_k(recs, gt_set, k))
            user_metrics_accum[f"ndcg@{k}"].append(ndcg_at_k(recs, gt_set, k))
            user_metrics_accum[f"map@{k}"].append(map_at_k(recs, gt_set, k))
            user_metrics_accum[f"mrr@{k}"].append(mrr_at_k(recs, gt_set, k))

    # Compute mean across users
    aggregated_metrics = {}
    for metric_key, values in user_metrics_accum.items():
        aggregated_metrics[metric_key] = float(np.mean(values)) if values else 0.0

    # Compute Catalog Coverage@K
    for k in ks:
        coverage = len(recommended_all_items[k]) / float(total_catalog_items) if total_catalog_items > 0 else 0.0
        aggregated_metrics[f"catalog_coverage@{k}"] = float(coverage)

    aggregated_metrics["evaluated_users_count"] = valid_user_count
    return aggregated_metrics
