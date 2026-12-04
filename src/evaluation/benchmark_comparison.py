"""
Phase 16: Final Comprehensive Multi-Model Benchmarking & Evaluation Matrix.
Compares:
1. Popularity Baseline
2. Item-Item Collaborative Filtering
3. ALS Matrix Factorization
4. Content-Based TF-IDF
5. Semantic Embeddings (Sentence-Transformers)
6. Hybrid Model (ALS + Semantic + Popularity)
7. Personalized Ranking (Feature-based Logistic Ranker)
8. Personalized Ranking + Diversity (MMR Reranking)

Outputs full comparison metrics matrix (Precision@K, Recall@K, HitRate@K, NDCG@K, MAP@K, MRR@K, Coverage@K, Diversity@K, Novelty@K)
and generates a comparison plot.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_benchmark_matrix() -> Dict[str, Any]:
    logger.info("Gathering model evaluation outputs for Phase 16 Final Evaluation Matrix...")

    reports = {}
    
    # 1. Popularity
    with open(REPORTS_DIR / "phase6_popularity_baseline_metrics.json") as f:
        reports["Popularity"] = json.load(f)["test_metrics"]

    # 2. Collaborative Filtering (Item-CF & ALS)
    with open(REPORTS_DIR / "phase7_collaborative_filtering_metrics.json") as f:
        cf_data = json.load(f)
        reports["Item-Item CF"] = cf_data["item_cf"]["test_metrics"]
        reports["ALS Matrix Factorization"] = cf_data["als"]["test_metrics"]

    # 3. Content TF-IDF
    with open(REPORTS_DIR / "phase8_content_tfidf_metrics.json") as f:
        reports["Content TF-IDF"] = json.load(f)["test_metrics"]

    # 4. Semantic Embeddings
    with open(REPORTS_DIR / "phase10_semantic_embedding_metrics.json") as f:
        reports["Semantic Embeddings"] = json.load(f)["test_metrics"]

    # 5. Hybrid
    with open(REPORTS_DIR / "phase11_hybrid_metrics.json") as f:
        reports["Hybrid Engine"] = json.load(f)["test_metrics"]

    # 6. Personalized Ranking
    with open(REPORTS_DIR / "phase12_personalized_ranking_metrics.json") as f:
        reports["Personalized Ranking"] = json.load(f)["test_metrics"]

    # 7. Diversity Reranked
    with open(REPORTS_DIR / "phase14_diversity_novelty_metrics.json") as f:
        div_data = json.load(f)
        reports["Personalized Ranking + MMR Diversity"] = div_data["accuracy_tradeoff"]["diversity_reranked_metrics"]
        diversity_info = div_data["comparison"]

    models_order = [
        "Popularity",
        "Item-Item CF",
        "ALS Matrix Factorization",
        "Content TF-IDF",
        "Semantic Embeddings",
        "Hybrid Engine",
        "Personalized Ranking",
        "Personalized Ranking + MMR Diversity"
    ]

    rows = []
    for m in models_order:
        data = reports[m]
        row = {
            "Model": m,
            "Precision@5": data.get("precision@5", 0.0),
            "Recall@5": data.get("recall@5", 0.0),
            "HitRate@5": data.get("hit_rate@5", 0.0),
            "NDCG@5": data.get("ndcg@5", 0.0),
            "MAP@5": data.get("map@5", 0.0),
            "MRR@5": data.get("mrr@5", 0.0),
            "Precision@10": data.get("precision@10", 0.0),
            "Recall@10": data.get("recall@10", 0.0),
            "HitRate@10": data.get("hit_rate@10", 0.0),
            "NDCG@10": data.get("ndcg@10", 0.0),
            "MAP@10": data.get("map@10", 0.0),
            "MRR@10": data.get("mrr@10", 0.0),
            "Catalog_Coverage@10": data.get("catalog_coverage@10", 0.0),
            "Intra_List_Diversity@10": diversity_info["intra_list_diversity@10"]["after_diversity_reranking"] if "Diversity" in m else diversity_info["intra_list_diversity@10"]["before_reranking"],
            "Novelty_Self_Info@10": diversity_info["novelty_self_information@10"]["after_diversity_reranking"] if "Diversity" in m else diversity_info["novelty_self_information@10"]["before_reranking"]
        }
        rows.append(row)

    df_summary = pd.DataFrame(rows)
    csv_path = REPORTS_DIR / "phase16_final_evaluation_summary.csv"
    df_summary.to_csv(csv_path, index=False)
    logger.info(f"Saved evaluation matrix summary table to {csv_path}")

    # Generate comparison visualization
    logger.info("Generating evaluation comparison plot...")
    plt.figure(figsize=(12, 6))
    
    # Subplot 1: NDCG@10 comparison
    plt.subplot(1, 2, 1)
    plt.barh(df_summary["Model"], df_summary["NDCG@10"] * 1000, color="#2563EB")
    plt.xlabel("NDCG@10 (x10^-3)")
    plt.title("Ranking Quality (NDCG@10)")
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    # Subplot 2: Catalog Coverage@10 comparison
    plt.subplot(1, 2, 2)
    plt.barh(df_summary["Model"], df_summary["Catalog_Coverage@10"] * 100, color="#10B981")
    plt.xlabel("Catalog Coverage@10 (%)")
    plt.title("Catalog Exploration & Coverage")
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    plt.tight_layout()
    plot_path = REPORTS_DIR / "plots" / "model_comparison_ndcg_coverage.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    logger.info(f"Saved comparison plot to {plot_path}")

    json_matrix = {
        "title": "Phase 16: Final Comprehensive Multi-Model Evaluation Matrix",
        "models_benchmarked": models_order,
        "metrics_table": rows,
        "summary_csv": str(csv_path),
        "comparison_plot": str(plot_path)
    }

    report_json_path = REPORTS_DIR / "phase16_final_evaluation_matrix.json"
    with open(report_json_path, "w") as f:
        json.dump(json_matrix, f, indent=2)

    logger.info(f"Phase 16 Final Evaluation complete. Matrix saved to {report_json_path}")
    return json_matrix


if __name__ == "__main__":
    generate_benchmark_matrix()
