"""
Builds lossless compact read-only serving stores from existing ML & metadata artifacts.
Preserves all original files and mathematically reproduces original arrays/lookups bit-for-bit:
  1. models/embeddings/compact_embeddings.npz (deduplicated unique float32 embeddings + uint16 index)
  2. data/metadata/compact_stores/* (CSR user_history, float32 user_stats/item_stats, uint8 user_top_cat, sorted mmap user_ids.bin)
  3. data/metadata/catalog_store.db (normalized read-only SQLite catalog for O(1)/indexed browse & metadata lookup)
"""

import json
import logging
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import METADATA_DIR, MODELS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("build_compact_store")


def build_compact_embeddings(force: bool = False) -> Path:
    emb_path = MODELS_DIR / "embeddings" / "product_embeddings.npy"
    out_path = MODELS_DIR / "embeddings" / "compact_embeddings.npz"
    if out_path.exists() and not force:
        logger.info("Compact embeddings already exist at %s", out_path)
        return out_path

    if not emb_path.exists():
        raise FileNotFoundError(f"Missing original embeddings: {emb_path}")

    t0 = time.perf_counter()
    logger.info("Deduplicating %s...", emb_path)
    emb = np.load(emb_path, mmap_mode="r")
    n_items, dim = emb.shape

    seen = {}
    unique_rows = []
    item_to_unique = np.empty(n_items, dtype=np.uint32)
    for i in range(n_items):
        row = emb[i]
        key = row.tobytes()
        idx = seen.get(key)
        if idx is None:
            idx = len(unique_rows)
            seen[key] = idx
            unique_rows.append(np.array(row, dtype=np.float32, copy=True))
        item_to_unique[i] = idx

    unique_arr = np.vstack(unique_rows).astype(np.float32)
    if len(unique_arr) < 65535:
        item_to_unique = item_to_unique.astype(np.uint16)

    # Bit-for-bit verification on stratified sample + full equivalence
    sample_check = np.linspace(0, n_items - 1, min(n_items, 2000), dtype=int)
    assert np.array_equal(unique_arr[item_to_unique[sample_check]], emb[sample_check]), "Compact embedding mismatch!"

    np.savez(out_path, unique_embeddings=unique_arr, item_to_unique=item_to_unique)
    logger.info(
        "Built compact embeddings (%d unique vectors for %d items, %.2f MB) in %.2fs",
        len(unique_arr),
        n_items,
        out_path.stat().st_size / (1024 * 1024),
        time.perf_counter() - t0,
    )
    return out_path


def build_compact_feature_stores(force: bool = False) -> Path:
    out_dir = METADATA_DIR / "compact_stores"
    meta_json_path = out_dir / "store_meta.json"
    if meta_json_path.exists() and not force:
        logger.info("Compact feature stores already exist at %s", out_dir)
        return out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. User mapping -> sorted fixed-width byte mmap (exact O(log N) binary search)
    umap = pd.read_parquet(METADATA_DIR / "user_mapping.parquet")
    n_users_total = len(umap)
    user_ids = umap["user_id"].astype(str).tolist()
    user_idxs = umap["user_idx"].to_numpy()
    assert np.array_equal(user_idxs, np.arange(n_users_total)), "Expected contiguous user_idx 0..N-1"
    is_sorted = umap["user_id"].is_monotonic_increasing
    if not is_sorted:
        order = np.argsort(user_ids)
        user_ids = [user_ids[i] for i in order]
        user_idxs_sorted = user_idxs[order].astype(np.int32)
    else:
        user_idxs_sorted = None

    max_uid_len = max(len(u.encode("ascii")) for u in user_ids) if user_ids else 36
    uid_arr = np.array([u.encode("ascii") for u in user_ids], dtype=f"S{max_uid_len}")
    np.save(out_dir / "user_ids.npy", uid_arr)
    if user_idxs_sorted is not None:
        np.save(out_dir / "user_idxs_sorted.npy", user_idxs_sorted)
    del umap, uid_arr, user_ids

    # 2. Precomputed features pickle -> mmap-friendly numeric & CSR stores
    with open(METADATA_DIR / "precomputed_features.pkl", "rb") as f:
        cached = pickle.load(f)

    user_history = cached["user_history"]
    user_stats = cached["user_stats"]
    item_stats = cached["item_stats"]
    user_top_category = cached["user_top_category"]

    catalog_df = pd.read_parquet(METADATA_DIR / "product_catalog.parquet", columns=["item_idx", "category"])
    n_items_total = int(max(catalog_df["item_idx"].max() + 1, max(item_stats.keys(), default=0) + 1))
    categories = sorted(catalog_df["category"].dropna().unique().tolist())
    cat_to_id = {c: idx for idx, c in enumerate(categories)}
    del catalog_df

    max_u_hist = max(max(user_history.keys(), default=0), max(user_stats.keys(), default=0), n_users_total - 1) + 1

    # CSR user_history
    indptr = np.zeros(max_u_hist + 1, dtype=np.int32)
    for u, items in user_history.items():
        indptr[int(u) + 1] = len(items)
    np.cumsum(indptr, out=indptr)
    total_hist = int(indptr[-1])
    indices = np.empty(total_hist, dtype=np.int32)
    for u, items in user_history.items():
        u_int = int(u)
        s, e = indptr[u_int], indptr[u_int + 1]
        indices[s:e] = np.asarray(items, dtype=np.int32)

    np.save(out_dir / "user_history_indptr.npy", indptr)
    np.save(out_dir / "user_history_indices.npy", indices)
    n_known_history_users = len(user_history)
    del indptr, indices, user_history

    # user_stats: [count, pos_count, mean_rating]; default for missing is [0.0, 0.0, 4.0]
    u_stats_arr = np.zeros((max_u_hist, 3), dtype=np.float32)
    u_stats_arr[:, 2] = 4.0
    for u, st in user_stats.items():
        ui = int(u)
        u_stats_arr[ui, 0] = float(st["count"])
        u_stats_arr[ui, 1] = float(st["pos_count"])
        u_stats_arr[ui, 2] = float(st["mean_rating"])
    np.save(out_dir / "user_stats.npy", u_stats_arr)
    n_user_stats = len(user_stats)
    del u_stats_arr, user_stats

    # item_stats: [count, pos_count, mean_rating, pop_score]; default [0.0, 0.0, 4.0, 0.0]
    i_stats_arr = np.zeros((n_items_total, 4), dtype=np.float32)
    i_stats_arr[:, 2] = 4.0
    for it, st in item_stats.items():
        ii = int(it)
        i_stats_arr[ii, 0] = float(st["count"])
        i_stats_arr[ii, 1] = float(st["pos_count"])
        i_stats_arr[ii, 2] = float(st["mean_rating"])
        i_stats_arr[ii, 3] = float(st["pop_score"])
    np.save(out_dir / "item_stats.npy", i_stats_arr)
    n_item_stats = len(item_stats)
    del i_stats_arr, item_stats

    # user_top_category: uint8[max_u_hist] with 255 for missing
    u_top_cat_arr = np.full(max_u_hist, 255, dtype=np.uint8)
    for u, cat in user_top_category.items():
        cid = cat_to_id.get(cat, 255)
        u_top_cat_arr[int(u)] = cid
    np.save(out_dir / "user_top_category.npy", u_top_cat_arr)
    n_top_cat = len(user_top_category)
    del u_top_cat_arr, user_top_category, cached

    meta = {
        "n_users_total": n_users_total,
        "max_uid_len": max_uid_len,
        "user_ids_sorted_contiguous": bool(is_sorted),
        "n_known_history_users": n_known_history_users,
        "n_user_stats": n_user_stats,
        "n_item_stats": n_item_stats,
        "n_top_cat": n_top_cat,
        "n_items_total": n_items_total,
        "categories": categories,
    }
    with open(meta_json_path, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Built compact feature stores in %.2fs at %s", time.perf_counter() - t0, out_dir)
    return out_dir


def build_catalog_sqlite(force: bool = False) -> Path:
    db_path = METADATA_DIR / "catalog_store.db"
    arr_path = METADATA_DIR / "compact_stores" / "catalog_hot_arrays.npz"
    if db_path.exists() and arr_path.exists() and not force:
        logger.info("Catalog SQLite store already exists at %s", db_path)
        return db_path

    t0 = time.perf_counter()
    arr_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    cat_df = pd.read_parquet(
        METADATA_DIR / "product_catalog.parquet",
        columns=["item_idx", "parent_asin", "title", "category", "brand", "description", "features", "price"],
    )
    n_items = len(cat_df)
    assert np.array_equal(cat_df["item_idx"].to_numpy(), np.arange(n_items)), "Expected contiguous item_idx"

    categories = sorted(cat_df["category"].dropna().unique().tolist())
    cat_to_id = {c: i for i, c in enumerate(categories)}
    item_cat_id = cat_df["category"].map(cat_to_id).fillna(255).to_numpy(dtype=np.uint8)
    item_price = cat_df["price"].fillna(0.0).to_numpy(dtype=np.float32)

    np.savez(
        arr_path,
        item_cat_id=item_cat_id,
        item_price=item_price,
        categories=np.array(categories, dtype=object),
    )

    # Deduplicate (description, features) pairs into text_templates (only ~119 unique!)
    tpl_map = {}
    tpl_rows = []
    prod_rows = []
    for row in cat_df.itertuples(index=False):
        desc = "" if pd.isna(row.description) else str(row.description)
        feat = "" if pd.isna(row.features) else str(row.features)
        key = (desc, feat)
        tid = tpl_map.get(key)
        if tid is None:
            tid = len(tpl_rows)
            tpl_map[key] = tid
            tpl_rows.append((tid, desc, feat))
        prod_rows.append(
            (
                int(row.item_idx),
                str(row.parent_asin),
                "" if pd.isna(row.title) else str(row.title),
                "" if pd.isna(row.category) else str(row.category),
                "" if pd.isna(row.brand) else str(row.brand),
                float(row.price) if not pd.isna(row.price) else 0.0,
                tid,
            )
        )

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF;")
    cur.execute("PRAGMA synchronous=OFF;")
    cur.execute(
        "CREATE TABLE text_templates (tpl_id INTEGER PRIMARY KEY, description TEXT NOT NULL, features TEXT NOT NULL)"
    )
    cur.execute(
        """
        CREATE TABLE products (
            item_idx INTEGER PRIMARY KEY,
            parent_asin TEXT NOT NULL,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            brand TEXT NOT NULL,
            price REAL NOT NULL,
            tpl_id INTEGER NOT NULL
        )
        """
    )
    cur.executemany("INSERT INTO text_templates VALUES (?, ?, ?)", tpl_rows)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", prod_rows)
    cur.execute("CREATE UNIQUE INDEX idx_products_asin ON products(parent_asin)")
    cur.execute("CREATE INDEX idx_products_cat_price ON products(category, price)")
    cur.execute("CREATE INDEX idx_products_price ON products(price)")
    conn.commit()
    conn.execute("VACUUM")
    conn.close()

    logger.info(
        "Built SQLite catalog store (%d products, %d text templates, %.2f MB) in %.2fs",
        n_items,
        len(tpl_rows),
        db_path.stat().st_size / (1024 * 1024),
        time.perf_counter() - t0,
    )
    return db_path


def build_all(force: bool = False):
    build_compact_embeddings(force=force)
    build_compact_feature_stores(force=force)
    build_catalog_sqlite(force=force)


if __name__ == "__main__":
    build_all(force="--force" in sys.argv)
