"""
Phase 4: Exploratory Data Analysis (EDA) for Recommendation System.
Analyzes rating distributions, user activity, item popularity (long-tail), temporal trends,
and saves statistical summaries and visual plots.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_eda(parquet_path: Path = PROCESSED_DATA_DIR / "canonical_interactions.parquet") -> Dict[str, Any]:
    """
    Perform complete exploratory data analysis on the canonical interactions dataset.
    """
    logger.info(f"Loading canonical dataset from {parquet_path} for EDA...")
    df = pd.read_parquet(parquet_path)

    plots_dir = REPORTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Basic Stats
    total_interactions = len(df)
    n_users = df['user_idx'].nunique()
    n_items = df['item_idx'].nunique()

    # 2. Rating distribution
    rating_counts = df['rating'].value_counts().sort_index().to_dict()
    rating_pcts = {k: float(v / total_interactions * 100) for k, v in rating_counts.items()}

    # 3. User Activity Distribution
    user_counts = df['user_idx'].value_counts()
    user_activity_buckets = {
        "5-10": int((user_counts.between(5, 10)).sum()),
        "11-20": int((user_counts.between(11, 20)).sum()),
        "21-50": int((user_counts.between(21, 50)).sum()),
        "51-100": int((user_counts.between(51, 100)).sum()),
        ">100": int((user_counts > 100).sum())
    }

    # 4. Item Popularity & Long Tail Analysis
    item_counts = df['item_idx'].value_counts().values
    total_item_interactions = item_counts.sum()
    
    # Sort items by popularity descending
    sorted_item_counts = np.sort(item_counts)[::-1]
    cum_sum = np.cumsum(sorted_item_counts)
    
    head_20_pct_idx = int(0.20 * n_items)
    head_20_pct_interactions = int(cum_sum[head_20_pct_idx - 1]) if head_20_pct_idx > 0 else 0
    head_20_pct_share = float(head_20_pct_interactions / total_item_interactions * 100.0)

    head_80_pct_volume_items = int(np.searchsorted(cum_sum, 0.80 * total_item_interactions) + 1)
    head_80_pct_volume_item_share = float(head_80_pct_volume_items / n_items * 100.0)

    # 5. Temporal Trends (Interactions per year)
    yearly_counts = df['year'].value_counts().sort_index().to_dict()

    eda_summary = {
        "total_interactions": total_interactions,
        "total_unique_users": n_users,
        "total_unique_items": n_items,
        "matrix_sparsity_pct": float((1.0 - (total_interactions / (n_users * n_items))) * 100.0),
        "rating_distribution_counts": {str(k): v for k, v in rating_counts.items()},
        "rating_distribution_pcts": {str(k): round(v, 2) for k, v in rating_pcts.items()},
        "user_activity": {
            "mean_interactions": float(user_counts.mean()),
            "median_interactions": float(user_counts.median()),
            "max_interactions": int(user_counts.max()),
            "activity_buckets": user_activity_buckets
        },
        "item_popularity_long_tail": {
            "mean_interactions": float(np.mean(item_counts)),
            "median_interactions": float(np.median(item_counts)),
            "max_interactions": int(np.max(item_counts)),
            "top_20_pct_items_share_of_interactions_pct": round(head_20_pct_share, 2),
            "pct_items_generating_80_pct_interactions": round(head_80_pct_volume_item_share, 2)
        },
        "yearly_interactions_trend": {str(k): int(v) for k, v in yearly_counts.items()}
    }

    report_path = REPORTS_DIR / "phase4_eda_summary.json"
    with open(report_path, "w") as f:
        json.dump(eda_summary, f, indent=2)

    logger.info(f"EDA complete. Statistical report saved to {report_path}")

    # Generate static plots using matplotlib
    try:
        import matplotlib.pyplot as plt
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
        
        # Plot 1: Rating Distribution
        fig, ax = plt.subplots(figsize=(8, 5))
        r_keys = sorted(list(rating_counts.keys()))
        r_vals = [rating_counts[k] for k in r_keys]
        ax.bar([str(k) for k in r_keys], r_vals, color='#1f77b4', edgecolor='black', alpha=0.85)
        ax.set_title("Amazon Electronics - Rating Distribution", fontsize=14, fontweight='bold')
        ax.set_xlabel("Star Rating", fontsize=12)
        ax.set_ylabel("Total Reviews", fontsize=12)
        plt.tight_layout()
        fig.savefig(plots_dir / "rating_distribution.png", dpi=150)
        plt.close(fig)

        # Plot 2: Long-tail Item Distribution (Log-Log plot)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(np.arange(1, len(sorted_item_counts) + 1), sorted_item_counts, color='#d62728', lw=2)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title("Item Popularity Long-Tail Distribution (Log-Log)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Item Popularity Rank (Log Scale)", fontsize=12)
        ax.set_ylabel("Interaction Count (Log Scale)", fontsize=12)
        plt.tight_layout()
        fig.savefig(plots_dir / "item_long_tail.png", dpi=150)
        plt.close(fig)

        # Plot 3: Interactions over years
        fig, ax = plt.subplots(figsize=(10, 5))
        y_keys = sorted(list(yearly_counts.keys()))
        y_vals = [yearly_counts[k] for k in y_keys]
        ax.plot(y_keys, y_vals, marker='o', color='#2ca02c', linewidth=2)
        ax.set_title("Amazon Electronics Interactions Over Time (1999 - 2023)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel("Total Interactions", fontsize=12)
        plt.tight_layout()
        fig.savefig(plots_dir / "interactions_over_time.png", dpi=150)
        plt.close(fig)

        logger.info(f"Generated and saved EDA plots to {plots_dir}")
    except Exception as e:
        logger.warning(f"Could not generate matplotlib plots: {e}")

    return eda_summary


if __name__ == "__main__":
    run_eda()
