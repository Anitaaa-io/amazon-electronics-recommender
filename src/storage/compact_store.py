"""
Lossless, memory-mapped & SQLite-backed compact serving stores for RecommendationEngine.
Replaces gigabytes of redundant Python dicts/DataFrames/tiled embeddings with shared
compact arrays and indexed read-only SQLite lookups while preserving exact numerical outputs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np


class CompactEmbeddingMatrix:
    """
    Exact deduplicated view over a dense float32 embedding matrix.
    Stores unique base vectors (~510 x 384 float32 = 0.78 MB) + uint16 item index (0.74 MB)
    and yields bit-for-bit identical rows and dot products as (368228, 384) float32.
    """

    def __init__(self, unique_embeddings: np.ndarray, item_to_unique: np.ndarray):
        self.unique_embeddings = np.ascontiguousarray(unique_embeddings, dtype=np.float32)
        self.item_to_unique = np.ascontiguousarray(item_to_unique)
        self.shape = (len(self.item_to_unique), self.unique_embeddings.shape[1])
        self.dtype = self.unique_embeddings.dtype
        self.ndim = 2

    @classmethod
    def from_npz(cls, npz_path: Path) -> "CompactEmbeddingMatrix":
        with np.load(npz_path, allow_pickle=False) as data:
            unique_emb = data["unique_embeddings"]
            item_to_unique = data["item_to_unique"]
        return cls(unique_emb, item_to_unique)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: Union[int, slice, List[int], np.ndarray]) -> np.ndarray:
        u_idx = self.item_to_unique[idx]
        return self.unique_embeddings[u_idx]

    def dot_all(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute exact float32 cosine/dot scores across all items using unique vectors first."""
        q = np.asarray(query_vec, dtype=np.float32)
        unique_scores = np.dot(self.unique_embeddings, q)
        return unique_scores[self.item_to_unique]


class ContiguousIndexMap:
    """Zero-RAM identity dict-like mapping for contiguous indices 0..n-1."""

    def __init__(self, size: int):
        self._size = int(size)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: object) -> bool:
        return isinstance(key, (int, np.integer)) and 0 <= int(key) < self._size

    def __getitem__(self, key: int) -> int:
        k = int(key)
        if 0 <= k < self._size:
            return k
        raise KeyError(key)

    def get(self, key: int, default: Any = None) -> Any:
        return int(key) if key in self else default


class CompactUserMap:
    """
    Binary-search lookup over sorted memory-mapped fixed-width ASCII user_id bytes.
    Consumes < 0.1 MB active RAM instead of a 235 MB Python dict for 1.64M users.
    """

    def __init__(self, store_dir: Path, meta: Dict[str, Any]):
        self._uids = np.load(store_dir / "user_ids.npy", mmap_mode="r")
        idx_path = store_dir / "user_idxs_sorted.npy"
        self._idxs = np.load(idx_path, mmap_mode="r") if idx_path.exists() else None
        self._size = int(meta["n_users_total"])
        self._max_len = int(meta["max_uid_len"])

    def __len__(self) -> int:
        return self._size

    def _lookup_pos(self, user_id: str) -> Optional[int]:
        if not isinstance(user_id, str):
            user_id = str(user_id)
        try:
            raw = user_id.encode("ascii")
        except UnicodeEncodeError:
            return None
        if len(raw) > self._max_len:
            return None
        key = np.bytes_(raw)
        pos = int(np.searchsorted(self._uids, key))
        if pos < self._size and self._uids[pos] == key:
            return int(self._idxs[pos]) if self._idxs is not None else pos
        return None

    def __contains__(self, user_id: object) -> bool:
        if not isinstance(user_id, str):
            return False
        return self._lookup_pos(user_id) is not None

    def get(self, user_id: str, default: Any = None) -> Any:
        res = self._lookup_pos(user_id)
        return res if res is not None else default

    def __getitem__(self, user_id: str) -> int:
        res = self._lookup_pos(user_id)
        if res is None:
            raise KeyError(user_id)
        return res


class CompactUserHistory:
    """CSR memory-mapped mapping for 1.55M users' positive interaction histories."""

    def __init__(self, store_dir: Path, n_known_users: int):
        self._indptr = np.load(store_dir / "user_history_indptr.npy", mmap_mode="r")
        self._indices = np.load(store_dir / "user_history_indices.npy", mmap_mode="r")
        self._n_known = int(n_known_users)
        self._n_slots = len(self._indptr) - 1

    def __len__(self) -> int:
        return self._n_known

    def __contains__(self, user_idx: object) -> bool:
        if not isinstance(user_idx, (int, np.integer)):
            return False
        u = int(user_idx)
        return 0 <= u < self._n_slots and int(self._indptr[u + 1]) > int(self._indptr[u])

    def __getitem__(self, user_idx: int) -> List[int]:
        if not isinstance(user_idx, (int, np.integer)):
            raise KeyError(user_idx)
        u = int(user_idx)
        if u < 0 or u >= self._n_slots:
            raise KeyError(user_idx)
        s = int(self._indptr[u])
        e = int(self._indptr[u + 1])
        if e <= s:
            raise KeyError(user_idx)
        return self._indices[s:e].tolist()

    def get(self, user_idx: Optional[int], default: Any = None) -> Any:
        if user_idx is None or not isinstance(user_idx, (int, np.integer)):
            return default
        u = int(user_idx)
        if u < 0 or u >= self._n_slots:
            return default
        s = int(self._indptr[u])
        e = int(self._indptr[u + 1])
        if e <= s:
            return default
        return self._indices[s:e].tolist()


class CompactUserStats:
    """Memory-mapped float32[N, 3] view compatible with user_stats dict API."""

    def __init__(self, arr_path: Path, n_entries: int):
        self.arr = np.load(arr_path, mmap_mode="r")
        self._n_entries = int(n_entries)
        self._size = len(self.arr)

    def __len__(self) -> int:
        return self._n_entries

    def __contains__(self, user_idx: object) -> bool:
        if not isinstance(user_idx, (int, np.integer)):
            return False
        u = int(user_idx)
        return 0 <= u < self._size and float(self.arr[u, 0]) > 0.0

    def get_tuple(self, user_idx: int) -> Tuple[float, float, float]:
        if isinstance(user_idx, (int, np.integer)) and 0 <= int(user_idx) < self._size:
            row = self.arr[int(user_idx)]
            return float(row[0]), float(row[1]), float(row[2])
        return 0.0, 0.0, 4.0

    def get(self, user_idx: int, default: Any = None) -> Any:
        if isinstance(user_idx, (int, np.integer)) and 0 <= int(user_idx) < self._size and float(self.arr[int(user_idx), 0]) > 0.0:
            r = self.arr[int(user_idx)]
            return {"count": float(r[0]), "pos_count": float(r[1]), "mean_rating": float(r[2])}
        return default


class CompactItemStats:
    """Memory-mapped float32[M, 4] view compatible with item_stats dict API."""

    def __init__(self, arr_path: Path, n_entries: int):
        self.arr = np.load(arr_path, mmap_mode="r")
        self._n_entries = int(n_entries)
        self._size = len(self.arr)

    def __len__(self) -> int:
        return self._n_entries

    def __contains__(self, item_idx: object) -> bool:
        if not isinstance(item_idx, (int, np.integer)):
            return False
        i = int(item_idx)
        return 0 <= i < self._size and float(self.arr[i, 0]) > 0.0

    def get_tuple(self, item_idx: int) -> Tuple[float, float, float, float]:
        if isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._size:
            r = self.arr[int(item_idx)]
            return float(r[0]), float(r[1]), float(r[2]), float(r[3])
        return 0.0, 0.0, 4.0, 0.0

    def get(self, item_idx: int, default: Any = None) -> Any:
        if isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._size and float(self.arr[int(item_idx), 0]) > 0.0:
            r = self.arr[int(item_idx)]
            return {
                "count": float(r[0]),
                "pos_count": float(r[1]),
                "mean_rating": float(r[2]),
                "pop_score": float(r[3]),
            }
        return default


class CompactTopCategoryMap:
    """Memory-mapped uint8[N] view mapping user_idx -> top category string."""

    def __init__(self, arr_path: Path, categories: List[str], n_entries: int):
        self.arr = np.load(arr_path, mmap_mode="r")
        self.categories = list(categories)
        self._n_entries = int(n_entries)
        self._size = len(self.arr)

    def __len__(self) -> int:
        return self._n_entries

    def __contains__(self, user_idx: object) -> bool:
        if not isinstance(user_idx, (int, np.integer)):
            return False
        u = int(user_idx)
        return 0 <= u < self._size and int(self.arr[u]) < len(self.categories)

    def get(self, user_idx: Optional[int], default: Any = None) -> Any:
        if user_idx is None or not isinstance(user_idx, (int, np.integer)):
            return default
        u = int(user_idx)
        if 0 <= u < self._size:
            cid = int(self.arr[u])
            if cid < len(self.categories):
                return self.categories[cid]
        return default


class CompactCategoryLookup:
    """0.37 MB uint8 array view mapping item_idx -> category string."""

    def __init__(self, item_cat_id: np.ndarray, categories: List[str]):
        self.item_cat_id = item_cat_id
        self.categories = list(categories)
        self.cat_to_id = {c: i for i, c in enumerate(self.categories)}
        self._size = len(item_cat_id)

    def __len__(self) -> int:
        return self._size

    def __contains__(self, item_idx: object) -> bool:
        return isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._size

    def get(self, item_idx: int, default: Any = "") -> Any:
        if isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._size:
            cid = int(self.item_cat_id[int(item_idx)])
            if cid < len(self.categories):
                return self.categories[cid]
        return default

    def __getitem__(self, item_idx: int) -> str:
        res = self.get(item_idx, None)
        if res is None:
            raise KeyError(item_idx)
        return res


class CompactCatalogStore:
    """
    Lightweight catalog backend combining ~1.8 MB hot arrays (category ID & price)
    with read-only indexed SQLite queries and a small LRU cache.
    Eliminates 545 MB catalog_df + 150 MB item_metadata Python dict overhead.
    """

    def __init__(self, db_path: Path, hot_arr_path: Path):
        self.db_path = Path(db_path)
        with np.load(hot_arr_path, allow_pickle=True) as data:
            self.item_cat_id = np.ascontiguousarray(data["item_cat_id"], dtype=np.uint8)
            self.item_price = np.ascontiguousarray(data["item_price"], dtype=np.float32)
            self.categories = [str(c) for c in data["categories"].tolist()]
        self.cat_to_id = {c: i for i, c in enumerate(self.categories)}
        self.n_items = len(self.item_cat_id)
        self.category_lookup = CompactCategoryLookup(self.item_cat_id, self.categories)
        self._local = threading.local()
        self._get_meta_cached = lru_cache(maxsize=4096)(self._fetch_meta_uncached)
        self._cat_counts_cache: Optional[List[Dict[str, Any]]] = None

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.execute("PRAGMA cache_size = -2000;")  # Cap SQLite page cache at ~2 MB
            conn.execute("PRAGMA temp_store = MEMORY;")
            self._local.conn = conn
        return conn

    def __len__(self) -> int:
        return self.n_items

    def contains_idx(self, item_idx: int) -> bool:
        return 0 <= item_idx < self.n_items

    def get_category(self, item_idx: int, default: str = "Electronics") -> str:
        return self.category_lookup.get(item_idx, default)

    def get_price(self, item_idx: int) -> float:
        if 0 <= item_idx < self.n_items:
            return float(self.item_price[item_idx])
        return 0.0

    def resolve_asin(self, parent_asin: str) -> Optional[int]:
        row = self._conn().execute(
            "SELECT item_idx FROM products WHERE parent_asin = ? LIMIT 1",
            (str(parent_asin),),
        ).fetchone()
        return int(row[0]) if row is not None else None

    def _fetch_meta_uncached(self, item_idx: int) -> Optional[Dict[str, Any]]:
        row = self._conn().execute(
            "SELECT parent_asin, title, category, brand, price FROM products WHERE item_idx = ? LIMIT 1",
            (int(item_idx),),
        ).fetchone()
        if row is None:
            return None
        return {
            "asin": str(row[0]),
            "title": str(row[1]),
            "category": str(row[2]),
            "brand": str(row[3]),
            "price": float(row[4]),
        }

    def get_item_metadata(self, item_idx: int) -> Optional[Dict[str, Any]]:
        if not isinstance(item_idx, (int, np.integer)):
            return None
        idx = int(item_idx)
        if idx < 0 or idx >= self.n_items:
            return None
        return self._get_meta_cached(idx)

    def get_product_details(self, item_idx: int) -> Optional[Dict[str, Any]]:
        row = self._conn().execute(
            """
            SELECT p.item_idx, p.parent_asin, p.title, p.category, p.brand, p.price, t.description, t.features
            FROM products p
            JOIN text_templates t ON p.tpl_id = t.tpl_id
            WHERE p.item_idx = ?
            LIMIT 1
            """,
            (int(item_idx),),
        ).fetchone()
        if row is None:
            return None
        return {
            "item_idx": int(row[0]),
            "parent_asin": str(row[1]),
            "title": str(row[2]),
            "category": str(row[3]),
            "brand": str(row[4]),
            "price": float(row[5]),
            "description": str(row[6]),
            "features": str(row[7]),
        }

    def get_category_counts(self) -> List[Dict[str, Any]]:
        if self._cat_counts_cache is None:
            rows = self._conn().execute(
                "SELECT category, COUNT(*) as cnt FROM products GROUP BY category ORDER BY cnt DESC"
            ).fetchall()
            self._cat_counts_cache = [{"category": str(r[0]), "count": int(r[1])} for r in rows]
        return self._cat_counts_cache

    def browse_products(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        brand: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        sort_by: str = "popular",
        page: int = 1,
        page_size: int = 12,
    ) -> Tuple[List[Dict[str, Any]], int]:
        where_clauses: List[str] = []
        params: List[Any] = []
        need_template_join = False

        if category and category != "All":
            where_clauses.append("p.category = ?")
            params.append(category)

        if brand and brand != "All":
            where_clauses.append("LOWER(p.brand) = LOWER(?)")
            params.append(brand)

        if min_price is not None:
            where_clauses.append("p.price >= ?")
            params.append(float(min_price))

        if max_price is not None:
            where_clauses.append("p.price <= ?")
            params.append(float(max_price))

        if query and query.strip():
            need_template_join = True
            q_like = f"%{query.strip()}%"
            where_clauses.append("(p.title LIKE ? OR t.features LIKE ?)")
            params.extend([q_like, q_like])

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        join_sql = "JOIN text_templates t ON p.tpl_id = t.tpl_id" if need_template_join else ""

        if sort_by == "price_asc":
            order_sql = "ORDER BY p.price ASC, p.item_idx ASC"
        elif sort_by == "price_desc":
            order_sql = "ORDER BY p.price DESC, p.item_idx ASC"
        elif sort_by == "title":
            order_sql = "ORDER BY p.title ASC, p.item_idx ASC"
        else:
            order_sql = "ORDER BY p.item_idx ASC"

        conn = self._conn()
        total_row = conn.execute(f"SELECT COUNT(*) FROM products p {join_sql} {where_sql}", params).fetchone()
        total = int(total_row[0]) if total_row else 0

        offset = (page - 1) * page_size
        fetch_join = "JOIN text_templates t ON p.tpl_id = t.tpl_id"
        rows = conn.execute(
            f"""
            SELECT p.item_idx, p.parent_asin, p.title, p.category, p.brand, p.price, t.description, t.features
            FROM products p
            {fetch_join}
            {where_sql}
            {order_sql}
            LIMIT ? OFFSET ?
            """,
            params + [int(page_size), int(offset)],
        ).fetchall()

        products = [
            {
                "item_idx": int(r[0]),
                "parent_asin": str(r[1]),
                "title": str(r[2]),
                "category": str(r[3]),
                "brand": str(r[4]),
                "price": float(r[5]),
                "description": str(r[6]),
                "features": str(r[7]),
            }
            for r in rows
        ]
        return products, total


class CompactItemMetadataMap:
    """Dict-like proxy over CompactCatalogStore preserving explainer.item_metadata API."""

    def __init__(self, catalog_store: CompactCatalogStore):
        self._store = catalog_store

    def __len__(self) -> int:
        return self._store.n_items

    def __contains__(self, item_idx: object) -> bool:
        return isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._store.n_items

    def get(self, item_idx: int, default: Any = None) -> Any:
        res = self._store.get_item_metadata(item_idx)
        return res if res is not None else default

    def __getitem__(self, item_idx: int) -> Dict[str, Any]:
        res = self._store.get_item_metadata(item_idx)
        if res is None:
            raise KeyError(item_idx)
        return res


class CompactAsinToIdxMap:
    """Dict-like proxy over SQLite parent_asin index."""

    def __init__(self, catalog_store: CompactCatalogStore):
        self._store = catalog_store

    def __len__(self) -> int:
        return self._store.n_items

    def __contains__(self, asin: object) -> bool:
        return isinstance(asin, str) and self._store.resolve_asin(asin) is not None

    def get(self, asin: str, default: Any = None) -> Any:
        res = self._store.resolve_asin(asin)
        return res if res is not None else default


class CompactIdxToAsinMap:
    """Dict-like proxy mapping item_idx -> parent_asin via SQLite LRU cache."""

    def __init__(self, catalog_store: CompactCatalogStore):
        self._store = catalog_store

    def __len__(self) -> int:
        return self._store.n_items

    def __contains__(self, item_idx: object) -> bool:
        return isinstance(item_idx, (int, np.integer)) and 0 <= int(item_idx) < self._store.n_items

    def get(self, item_idx: int, default: Any = None) -> Any:
        meta = self._store.get_item_metadata(item_idx)
        return meta["asin"] if meta is not None else default
