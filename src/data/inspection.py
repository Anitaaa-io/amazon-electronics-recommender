"""
Phase 1: Dataset Inspection Pipeline for Amazon Electronics dataset.
Memory-conscious chunked execution for large CSV files.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd
from src.config import RAW_DATA_PATH, REPORTS_DIR, CHUNK_SIZE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def inspect_dataset(raw_csv_path: Path = RAW_DATA_PATH) -> Dict[str, Any]:
    """
    Inspect raw dataset without modifying it.
    Performs chunked analysis for memory efficiency.
    """
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset file not found at: {raw_csv_path}")

    logger.info(f"Starting inspection of raw dataset: {raw_csv_path}")
    
    # 1. Schema & Sample Inspection
    sample_df = pd.read_csv(raw_csv_path, nrows=100)
    columns = sample_df.columns.tolist()
    
    # 2. Initialize tracking variables
    total_rows = 0
    missing_counts = {col: 0 for col in columns}
    rating_counts = {}
    
    user_interaction_counts = {}
    item_interaction_counts = {}
    
    min_timestamp = float("inf")
    max_timestamp = float("-inf")
    exact_duplicates = 0

    logger.info("Iterating through CSV in chunks...")
    chunk_idx = 0
    for chunk in pd.read_csv(raw_csv_path, chunksize=CHUNK_SIZE):
        chunk_idx += 1
        chunk_rows = len(chunk)
        total_rows += chunk_rows

        # Missing values check
        for col in columns:
            missing_counts[col] += int(chunk[col].isna().sum())

        # Rating distribution
        r_vc = chunk['rating'].value_counts().to_dict()
        for r, cnt in r_vc.items():
            rating_counts[float(r)] = rating_counts.get(float(r), 0) + int(cnt)

        # Timestamps
        ts = chunk['timestamp'].dropna()
        if not ts.empty:
            min_ts = ts.min()
            max_ts = ts.max()
            if min_ts < min_timestamp:
                min_timestamp = float(min_ts)
            if max_ts > max_timestamp:
                max_timestamp = float(max_ts)

        # User and Item interaction counts aggregation
        u_vc = chunk['user_id'].value_counts().to_dict()
        for u, c in u_vc.items():
            user_interaction_counts[u] = user_interaction_counts.get(u, 0) + c

        i_vc = chunk['parent_asin'].value_counts().to_dict()
        for i, c in i_vc.items():
            item_interaction_counts[i] = item_interaction_counts.get(i, 0) + c

        # Sample check for exact duplicates within chunk
        exact_duplicates += int(chunk.duplicated(subset=['user_id', 'parent_asin', 'timestamp']).sum())

        if chunk_idx % 10 == 0:
            logger.info(f"Processed {total_rows:,} rows across {chunk_idx} chunks...")

    unique_users = len(user_interaction_counts)
    unique_items = len(item_interaction_counts)

    # Compute interaction statistics
    user_counts_arr = np.array(list(user_interaction_counts.values()))
    item_counts_arr = np.array(list(item_interaction_counts.values()))

    # Convert timestamps (assume milliseconds if > 1e11)
    min_ts_sec = min_timestamp / 1000.0 if min_timestamp > 1e11 else min_timestamp
    max_ts_sec = max_timestamp / 1000.0 if max_timestamp > 1e11 else max_timestamp
    
    start_date = pd.to_datetime(min_ts_sec, unit='s').strftime('%Y-%m-%d %H:%M:%S')
    end_date = pd.to_datetime(max_ts_sec, unit='s').strftime('%Y-%m-%d %H:%M:%S')

    summary = {
        "dataset_path": str(raw_csv_path),
        "columns": columns,
        "total_rows": total_rows,
        "unique_users": unique_users,
        "unique_products": unique_items,
        "rating_distribution": rating_counts,
        "missing_values": missing_counts,
        "duplicate_user_item_ts_count": exact_duplicates,
        "timestamp_range": {
            "min_raw": min_timestamp,
            "max_raw": max_timestamp,
            "start_date": start_date,
            "end_date": end_date
        },
        "user_interaction_stats": {
            "mean": float(np.mean(user_counts_arr)),
            "median": float(np.median(user_counts_arr)),
            "min": int(np.min(user_counts_arr)),
            "max": int(np.max(user_counts_arr)),
            "p25": float(np.percentile(user_counts_arr, 25)),
            "p75": float(np.percentile(user_counts_arr, 75)),
            "p95": float(np.percentile(user_counts_arr, 95))
        },
        "item_interaction_stats": {
            "mean": float(np.mean(item_counts_arr)),
            "median": float(np.median(item_counts_arr)),
            "min": int(np.min(item_counts_arr)),
            "max": int(np.max(item_counts_arr)),
            "p25": float(np.percentile(item_counts_arr, 25)),
            "p75": float(np.percentile(item_counts_arr, 75)),
            "p95": float(np.percentile(item_counts_arr, 95))
        },
        "sparsity": 1.0 - (total_rows / (unique_users * unique_items)) if unique_users * unique_items > 0 else 1.0
    }

    # Save summary report
    output_report_path = REPORTS_DIR / "phase1_dataset_summary.json"
    with open(output_report_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Dataset inspection complete. Summary saved to: {output_report_path}")
    return summary


if __name__ == "__main__":
    summary = inspect_dataset()
    print("\n--- PHASE 1 DATASET SUMMARY ---")
    print(json.dumps(summary, indent=2))
