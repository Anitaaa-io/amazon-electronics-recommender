"""
Phase 5: Chronological Train/Validation/Test Data Splitting.
Ensures strict temporal order without lookahead or data leakage.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import numpy as np

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def create_chronological_splits(
    canonical_parquet_path: Path = PROCESSED_DATA_DIR / "canonical_interactions.parquet",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10
) -> Tuple[Path, Path, Path, Dict]:
    """
    Split canonical interactions into Train, Validation, and Test sets based strictly on timestamp.
    """
    if not canonical_parquet_path.exists():
        raise FileNotFoundError(f"Canonical dataset missing at {canonical_parquet_path}")

    logger.info(f"Loading canonical dataset from {canonical_parquet_path}...")
    df = pd.read_parquet(canonical_parquet_path)

    # Verify chronological sorting
    if not df['timestamp'].is_monotonic_increasing:
        logger.info("Sorting dataframe chronologically by timestamp...")
        df.sort_values(by='timestamp', inplace=True, ignore_index=True)

    total_rows = len(df)
    train_cutoff_idx = int(total_rows * train_ratio)
    val_cutoff_idx = int(total_rows * (train_ratio + val_ratio))

    train_df = df.iloc[:train_cutoff_idx].copy()
    val_df = df.iloc[train_cutoff_idx:val_cutoff_idx].copy()
    test_df = df.iloc[val_cutoff_idx:].copy()

    # Save split datasets
    train_path = PROCESSED_DATA_DIR / "train.parquet"
    val_path = PROCESSED_DATA_DIR / "val.parquet"
    test_path = PROCESSED_DATA_DIR / "test.parquet"

    logger.info(f"Saving train dataset ({len(train_df):,} rows) to {train_path}...")
    train_df.to_parquet(train_path, index=False)

    logger.info(f"Saving validation dataset ({len(val_df):,} rows) to {val_path}...")
    val_df.to_parquet(val_path, index=False)

    logger.info(f"Saving test dataset ({len(test_df):,} rows) to {test_path}...")
    test_df.to_parquet(test_path, index=False)

    # Compute statistics
    train_users = set(train_df['user_idx'].unique())
    val_users = set(val_df['user_idx'].unique())
    test_users = set(test_df['user_idx'].unique())

    train_items = set(train_df['item_idx'].unique())
    val_items = set(val_df['item_idx'].unique())
    test_items = set(test_df['item_idx'].unique())

    split_summary = {
        "total_interactions": total_rows,
        "train": {
            "rows": len(train_df),
            "ratio": len(train_df) / float(total_rows),
            "unique_users": len(train_users),
            "unique_items": len(train_items),
            "min_date": str(train_df['date'].iloc[0]),
            "max_date": str(train_df['date'].iloc[-1]),
            "min_timestamp": int(train_df['timestamp'].iloc[0]),
            "max_timestamp": int(train_df['timestamp'].iloc[-1])
        },
        "validation": {
            "rows": len(val_df),
            "ratio": len(val_df) / float(total_rows),
            "unique_users": len(val_users),
            "unique_items": len(val_items),
            "new_users_count": len(val_users - train_users),
            "min_date": str(val_df['date'].iloc[0]),
            "max_date": str(val_df['date'].iloc[-1]),
            "min_timestamp": int(val_df['timestamp'].iloc[0]),
            "max_timestamp": int(val_df['timestamp'].iloc[-1])
        },
        "test": {
            "rows": len(test_df),
            "ratio": len(test_df) / float(total_rows),
            "unique_users": len(test_users),
            "unique_items": len(test_items),
            "new_users_count": len(test_users - train_users),
            "min_date": str(test_df['date'].iloc[0]),
            "max_date": str(test_df['date'].iloc[-1]),
            "min_timestamp": int(test_df['timestamp'].iloc[0]),
            "max_timestamp": int(test_df['timestamp'].iloc[-1])
        },
        "temporal_leakage_check": {
            "train_max_ts_less_equal_val_min_ts": int(train_df['timestamp'].iloc[-1]) <= int(val_df['timestamp'].iloc[0]),
            "val_max_ts_less_equal_test_min_ts": int(val_df['timestamp'].iloc[-1]) <= int(test_df['timestamp'].iloc[0])
        }
    }

    summary_path = REPORTS_DIR / "phase5_split_summary.json"
    with open(summary_path, "w") as f:
        json.dump(split_summary, f, indent=2)

    logger.info(f"Chronological split completed cleanly. Summary saved to {summary_path}")
    return train_path, val_path, test_path, split_summary


if __name__ == "__main__":
    create_chronological_splits()
