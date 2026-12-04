"""
Phase 2 & 3: Data Ingestion & Data Cleaning Pipeline.
Reads raw dataset, validates schema, encodes categorical indices, parses dates,
computes positive relevance flag, and exports compressed Parquet files.
"""

import json
import logging
from pathlib import Path
from typing import Tuple, Dict
import pandas as pd
import numpy as np

from src.config import RAW_DATA_PATH, PROCESSED_DATA_DIR, METADATA_DIR, REPORTS_DIR, POS_RATING_THRESHOLD, CHUNK_SIZE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def run_ingestion_and_cleaning(raw_csv_path: Path = RAW_DATA_PATH) -> Tuple[Path, Dict[str, int]]:
    """
    Ingest raw dataset, clean schema, encode user and item indices, extract temporal features,
    and save processed artifacts as parquet files.
    """
    logger.info(f"Starting Data Ingestion & Cleaning from {raw_csv_path}")

    # Step 1: Pass 1 - Build index mappings for unique users and items
    logger.info("Pass 1: Extracting unique user_id and parent_asin mappings...")
    unique_users = set()
    unique_items = set()

    for chunk in pd.read_csv(raw_csv_path, usecols=['user_id', 'parent_asin'], chunksize=CHUNK_SIZE):
        unique_users.update(chunk['user_id'].dropna())
        unique_items.update(chunk['parent_asin'].dropna())

    sorted_users = sorted(list(unique_users))
    sorted_items = sorted(list(unique_items))

    user2idx = {u: i for i, u in enumerate(sorted_users)}
    item2idx = {it: i for i, it in enumerate(sorted_items)}

    logger.info(f"Created index mappings: {len(user2idx):,} users, {len(item2idx):,} items.")

    # Save index mappings for inference & API lookups
    user_mapping_df = pd.DataFrame({"user_id": sorted_users, "user_idx": np.arange(len(sorted_users), dtype=np.int32)})
    item_mapping_df = pd.DataFrame({"parent_asin": sorted_items, "item_idx": np.arange(len(sorted_items), dtype=np.int32)})

    user_map_path = METADATA_DIR / "user_mapping.parquet"
    item_map_path = METADATA_DIR / "item_mapping.parquet"
    
    user_mapping_df.to_parquet(user_map_path, index=False)
    item_mapping_df.to_parquet(item_map_path, index=False)
    logger.info(f"Saved mappings to {user_map_path} and {item_map_path}")

    # Step 2: Pass 2 - Ingest, clean, map, and output canonical parquet chunks
    logger.info("Pass 2: Cleaning, parsing temporal features, and creating canonical chunks...")
    processed_chunks = []
    total_valid_rows = 0

    chunk_idx = 0
    for chunk in pd.read_csv(raw_csv_path, chunksize=CHUNK_SIZE):
        chunk_idx += 1
        
        # 1. Validation & Missing check
        chunk = chunk.dropna(subset=['user_id', 'parent_asin', 'rating', 'timestamp']).copy()
        chunk = chunk[(chunk['rating'] >= 1.0) & (chunk['rating'] <= 5.0)]

        # 2. Dtype optimization
        chunk['rating'] = chunk['rating'].astype(np.float32)
        chunk['timestamp'] = chunk['timestamp'].astype(np.int64)

        # 3. Canonical indices mapping
        chunk['user_idx'] = chunk['user_id'].map(user2idx).astype(np.int32)
        chunk['item_idx'] = chunk['parent_asin'].map(item2idx).astype(np.int32)

        # 4. Binary relevance flag (Rating >= 4.0 is positive/relevant)
        chunk['is_relevant'] = chunk['rating'] >= POS_RATING_THRESHOLD

        # 5. Datetime features (timestamps in ms)
        # Convert timestamp to seconds datetime
        ts_sec = (chunk['timestamp'] / 1000.0).astype(np.int64)
        dates = pd.to_datetime(ts_sec, unit='s', errors='coerce')

        chunk['date'] = dates.dt.strftime('%Y-%m-%d')
        chunk['year'] = dates.dt.year.astype(np.int16)
        chunk['month'] = dates.dt.month.astype(np.int8)
        chunk['day_of_week'] = dates.dt.dayofweek.astype(np.int8)

        total_valid_rows += len(chunk)
        processed_chunks.append(chunk)

        if chunk_idx % 10 == 0:
            logger.info(f"Ingested and cleaned {total_valid_rows:,} rows...")

    logger.info("Concatenating canonical dataset...")
    df_canonical = pd.concat(processed_chunks, ignore_index=True)

    # Sort canonically by timestamp for reproducibility and chronological downstream splitting
    df_canonical.sort_values(by='timestamp', inplace=True, ignore_index=True)

    output_parquet_path = PROCESSED_DATA_DIR / "canonical_interactions.parquet"
    logger.info(f"Saving canonical parquet file ({len(df_canonical):,} rows) to: {output_parquet_path}")
    df_canonical.to_parquet(output_parquet_path, index=False, compression='zstd')

    # Create & save validation report
    report = {
        "raw_csv": str(raw_csv_path),
        "processed_parquet": str(output_parquet_path),
        "total_canonical_rows": int(len(df_canonical)),
        "unique_users": int(len(user2idx)),
        "unique_items": int(len(item2idx)),
        "positive_relevance_count": int(df_canonical['is_relevant'].sum()),
        "positive_relevance_pct": float(df_canonical['is_relevant'].mean() * 100.0),
        "start_date": str(df_canonical['date'].iloc[0]),
        "end_date": str(df_canonical['date'].iloc[-1]),
        "columns": df_canonical.columns.tolist()
    }
    
    report_path = REPORTS_DIR / "phase2_3_ingestion_cleaning_summary.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Phase 2 & 3 completed successfully. Summary saved to {report_path}")
    return output_parquet_path, report


if __name__ == "__main__":
    run_ingestion_and_cleaning()
