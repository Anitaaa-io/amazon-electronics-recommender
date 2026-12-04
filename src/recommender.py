import time
import math
import re
from collections import Counter
import numpy as np
import pandas as pd
from src.database import DatabaseManager

class SimpleTFIDF:
    """Pure Python & NumPy TF-IDF Vectorizer and Cosine Similarity."""
    def __init__(self):
        self.vocabulary_ = {}
        self.idf_ = []

    def _tokenize(self, text: str):
        if not text:
            return []
        return re.findall(r'\b[a-zA-Z0-9]+\b', str(text).lower())

    def fit_transform(self, documents: list) -> np.ndarray:
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        n_docs = len(documents)

        # Build vocabulary
        all_words = set(word for doc in tokenized_docs for word in doc)
        self.vocabulary_ = {word: idx for idx, word in enumerate(sorted(all_words))}
        vocab_size = len(self.vocabulary_)

        if vocab_size == 0:
            return np.zeros((n_docs, 1))

        # Compute Document Frequencies (DF)
        df = np.zeros(vocab_size)
        for doc in tokenized_docs:
            unique_words = set(doc)
            for word in unique_words:
                df[self.vocabulary_[word]] += 1

        # Smooth IDF
        self.idf_ = np.log((1 + n_docs) / (1 + df)) + 1.0

        # Build TF-IDF matrix
        tfidf_matrix = np.zeros((n_docs, vocab_size))
        for doc_idx, doc in enumerate(tokenized_docs):
            if not doc:
                continue
            counts = Counter(doc)
            total_terms = len(doc)
            for word, count in counts.items():
                if word in self.vocabulary_:
                    word_idx = self.vocabulary_[word]
                    tf = count / total_terms
                    tfidf_matrix[doc_idx, word_idx] = tf * self.idf_[word_idx]

        # L2 normalize rows
        norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        tfidf_matrix = tfidf_matrix / norms

        return tfidf_matrix

def compute_cosine_similarity(matrix_a: np.ndarray, matrix_b: np.ndarray = None) -> np.ndarray:
    """Compute pairwise cosine similarity matrix using NumPy."""
    if matrix_b is None:
        matrix_b = matrix_a
    
    norm_a = np.linalg.norm(matrix_a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(matrix_b, axis=1, keepdims=True)
    norm_a[norm_a == 0] = 1.0
    norm_b[norm_b == 0] = 1.0

    dot_product = np.dot(matrix_a, matrix_b.T)
    denom = np.dot(norm_a, norm_b.T)
    return np.clip(dot_product / denom, 0.0, 1.0)


class RecommendationEngine:
    def __init__(self, db_manager: DatabaseManager = None):
        self.db = db_manager or DatabaseManager()
        self.reload_data()

    def reload_data(self):
        """Load items, users, interactions, and compute TF-IDF feature matrices."""
        self.items_df = self.db.get_items()
        self.users_df = self.db.get_users()
        self.interactions_df = self.db.get_interactions()
        self.reviews_df = self.db.get_reviews()

        # Build content features
        self.items_df["combined_features"] = (
            self.items_df["category"].fillna("") + " " +
            self.items_df["tags"].fillna("") + " " +
            self.items_df["description"].fillna("")
        )

        self.tfidf = SimpleTFIDF()
        self.tfidf_matrix = self.tfidf.fit_transform(self.items_df["combined_features"].tolist())
        self.content_sim = compute_cosine_similarity(self.tfidf_matrix)

        # Item ID mapping index
        self.item_id_to_idx = {row.item_id: idx for idx, row in self.items_df.iterrows()}
        self.idx_to_item_id = {idx: row.item_id for idx, row in self.items_df.iterrows()}

        # Build User-Item Rating Matrix for Collaborative Filtering
        if not self.interactions_df.empty:
            ratings_df = self.interactions_df[self.interactions_df["rating"].notnull()].copy()
            if not ratings_df.empty:
                self.user_item_matrix = ratings_df.pivot_table(
                    index="user_id", columns="item_id", values="rating", aggfunc="mean"
                ).fillna(0)
            else:
                self.user_item_matrix = pd.DataFrame()
        else:
            self.user_item_matrix = pd.DataFrame()

    def filter_items(self, df: pd.DataFrame, category: str = None, min_rating: float = 0.0,
                     min_price: float = 0.0, max_price: float = 10000.0) -> pd.DataFrame:
        """Apply categorical and numeric filters safely."""
        filtered = df.copy()
        if category and category != "All":
            filtered = filtered[filtered["category"] == category]
        filtered = filtered[
            (filtered["avg_rating"] >= min_rating) &
            (filtered["price"] >= min_price) &
            (filtered["price"] <= max_price)
        ]
        return filtered

    def recommend_popularity(self, category: str = None, min_rating: float = 0.0,
                             min_price: float = 0.0, max_price: float = 10000.0, top_k: int = 5):
        start_time = time.time()

        filtered = self.filter_items(self.items_df, category, min_rating, min_price, max_price)
        if filtered.empty:
            filtered = self.items_df.copy()

        # Popularity score formula: avg_rating * log1p(num_ratings)
        filtered = filtered.copy()
        filtered["pop_score"] = filtered["avg_rating"] * np.log1p(filtered["num_ratings"])
        ranked = filtered.sort_values(by="pop_score", ascending=False).head(top_k)

        items_list = ranked.to_dict(orient="records")
        scores = ranked["pop_score"].round(2).tolist()
        explanations = [
            f"Top seller in '{row['category']}' with {row['avg_rating']}★ average rating and {row['num_ratings']} reviews."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Popularity Baseline",
            "latency_ms": latency_ms
        }

    def recommend_content_based(self, user_id: int, category: str = None, min_rating: float = 0.0,
                                min_price: float = 0.0, max_price: float = 10000.0, top_k: int = 5):
        start_time = time.time()

        user_ratings = self.interactions_df[
            (self.interactions_df["user_id"] == user_id) &
            (self.interactions_df["rating"].notnull())
        ]

        if user_ratings.empty or user_id not in self.users_df["user_id"].values:
            # Fallback to cold start / popularity
            res = self.recommend_popularity(category, min_rating, min_price, max_price, top_k)
            res["algorithm_name"] = "Content-Based (Cold Fallback)"
            return res

        # Build user profile vector as weighted average of liked items
        user_vector = np.zeros((1, self.tfidf_matrix.shape[1]))

        for _, row in user_ratings.iterrows():
            item_id = row["item_id"]
            if item_id in self.item_id_to_idx:
                idx = self.item_id_to_idx[item_id]
                weight = row["rating"] / 5.0
                user_vector += weight * self.tfidf_matrix[idx:idx+1]

        norm = np.linalg.norm(user_vector)
        if norm > 0:
            user_vector = user_vector / norm

        sim_scores = compute_cosine_similarity(user_vector, self.tfidf_matrix).flatten()

        items_copy = self.items_df.copy()
        items_copy["sim_score"] = sim_scores

        # Exclude already interacted items
        interacted_items = user_ratings["item_id"].tolist()
        items_copy = items_copy[~items_copy["item_id"].isin(interacted_items)]

        filtered = self.filter_items(items_copy, category, min_rating, min_price, max_price)
        if filtered.empty:
            filtered = self.filter_items(items_copy)

        ranked = filtered.sort_values(by="sim_score", ascending=False).head(top_k)

        items_list = ranked.to_dict(orient="records")
        scores = ranked["sim_score"].round(4).tolist()
        explanations = [
            f"Matches your past preferences for features like '{row['tags'].split(',')[0]}'."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Content-Based Filtering",
            "latency_ms": latency_ms
        }

    def recommend_collaborative(self, user_id: int, category: str = None, min_rating: float = 0.0,
                                min_price: float = 0.0, max_price: float = 10000.0, top_k: int = 5,
                                method: str = "user_based"):
        start_time = time.time()

        if self.user_item_matrix.empty or user_id not in self.user_item_matrix.index:
            res = self.recommend_popularity(category, min_rating, min_price, max_price, top_k)
            res["algorithm_name"] = "Collaborative Filtering (Fallback)"
            return res

        user_ratings = self.user_item_matrix.loc[user_id]

        if method == "svd" and len(self.user_item_matrix) >= 3:
            # Pure NumPy Matrix Factorization via SVD
            matrix_vals = self.user_item_matrix.values
            U, S, Vt = np.linalg.svd(matrix_vals, full_matrices=False)
            k_comp = min(5, len(S))
            pred_matrix = np.dot(U[:, :k_comp] * S[:k_comp], Vt[:k_comp, :])
            u_loc = self.user_item_matrix.index.get_loc(user_id)
            item_scores = pd.Series(pred_matrix[u_loc], index=self.user_item_matrix.columns)
        else:
            # User-based Cosine Similarity using Pure NumPy
            user_vals = self.user_item_matrix.values
            user_sim = compute_cosine_similarity(user_vals)
            user_sim_df = pd.DataFrame(user_sim, index=self.user_item_matrix.index, columns=self.user_item_matrix.index)

            sim_users = user_sim_df[user_id].drop(user_id)
            top_sim_users = sim_users.sort_values(ascending=False).head(10)

            sim_ratings = self.user_item_matrix.loc[top_sim_users.index]
            weights = top_sim_users.values
            if weights.sum() > 0:
                item_scores = np.dot(weights, sim_ratings.values) / weights.sum()
                item_scores = pd.Series(item_scores, index=self.user_item_matrix.columns)
            else:
                item_scores = pd.Series(0, index=self.user_item_matrix.columns)

        # Filter out rated items
        unrated_items = item_scores[user_ratings == 0]

        items_copy = self.items_df.copy()
        items_copy["cf_score"] = items_copy["item_id"].map(unrated_items).fillna(0)

        filtered = self.filter_items(items_copy, category, min_rating, min_price, max_price)
        if filtered.empty:
            filtered = self.filter_items(items_copy)

        ranked = filtered.sort_values(by="cf_score", ascending=False).head(top_k)

        items_list = ranked.to_dict(orient="records")
        scores = ranked["cf_score"].round(3).tolist()
        explanations = [
            f"Users with similar taste to you rated this item highly."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Collaborative Filtering",
            "latency_ms": latency_ms
        }

    def recommend_cold_start(self, preferred_categories: list = None, min_rating: float = 0.0,
                             min_price: float = 0.0, max_price: float = 10000.0, top_k: int = 5):
        start_time = time.time()

        items_copy = self.items_df.copy()
        if preferred_categories and len(preferred_categories) > 0:
            filtered = items_copy[items_copy["category"].isin(preferred_categories)]
            if filtered.empty:
                filtered = items_copy
        else:
            filtered = items_copy

        filtered = self.filter_items(filtered, min_rating=min_rating, min_price=min_price, max_price=max_price)
        filtered = filtered.copy()
        filtered["cold_score"] = filtered["avg_rating"] * np.log1p(filtered["num_ratings"])
        ranked = filtered.sort_values(by="cold_score", ascending=False).head(top_k)

        items_list = ranked.to_dict(orient="records")
        scores = ranked["cold_score"].round(2).tolist()
        explanations = [
            f"Recommended based on your preference for {row['category']}."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Cold-Start Hybrid Fallback",
            "latency_ms": latency_ms
        }

    def recommend_hybrid(self, user_id: int, category: str = None, min_rating: float = 0.0,
                         min_price: float = 0.0, max_price: float = 10000.0, top_k: int = 5,
                         weights: dict = None):
        start_time = time.time()
        weights = weights or {"pop": 0.2, "content": 0.4, "collab": 0.4}

        pop_res = self.recommend_popularity(category, min_rating, min_price, max_price, top_k=len(self.items_df))
        content_res = self.recommend_content_based(user_id, category, min_rating, min_price, max_price, top_k=len(self.items_df))
        collab_res = self.recommend_collaborative(user_id, category, min_rating, min_price, max_price, top_k=len(self.items_df))

        # Normalize scores to 0-1
        def get_score_map(res):
            items = res["ranked_items"]
            scores = res["scores"]
            if not scores:
                return {}
            max_s = max(scores) if max(scores) > 0 else 1.0
            return {item["item_id"]: s / max_s for item, s in zip(items, scores)}

        pop_map = get_score_map(pop_res)
        content_map = get_score_map(content_res)
        collab_map = get_score_map(collab_res)

        hybrid_scores = {}
        for item_id in self.items_df["item_id"]:
            s_pop = pop_map.get(item_id, 0.0)
            s_cont = content_map.get(item_id, 0.0)
            s_collab = collab_map.get(item_id, 0.0)
            score = (weights["pop"] * s_pop) + (weights["content"] * s_cont) + (weights["collab"] * s_collab)
            hybrid_scores[item_id] = score

        items_copy = self.items_df.copy()
        items_copy["hybrid_score"] = items_copy["item_id"].map(hybrid_scores)

        filtered = self.filter_items(items_copy, category, min_rating, min_price, max_price)
        if filtered.empty:
            filtered = self.filter_items(items_copy)

        ranked = filtered.sort_values(by="hybrid_score", ascending=False).head(top_k)

        items_list = ranked.to_dict(orient="records")
        scores = ranked["hybrid_score"].round(4).tolist()
        explanations = [
            f"Blended recommendation combining popularity ({int(weights['pop']*100)}%), content match ({int(weights['content']*100)}%), and collaborative signals ({int(weights['collab']*100)}%)."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Hybrid (Popularity + Content + Collaborative)",
            "latency_ms": latency_ms
        }

    def get_similar_items(self, item_id: int, top_k: int = 5, category: str = None):
        start_time = time.time()
        if item_id not in self.item_id_to_idx:
            res = self.recommend_popularity(category=category, top_k=top_k)
            res["algorithm_name"] = "Similar Items (Fallback)"
            return res

        idx = self.item_id_to_idx[item_id]
        sim_scores = self.content_sim[idx]

        items_copy = self.items_df.copy()
        items_copy["similarity"] = sim_scores
        items_copy = items_copy[items_copy["item_id"] != item_id]

        if category and category != "All":
            items_copy = items_copy[items_copy["category"] == category]

        ranked = items_copy.sort_values(by="similarity", ascending=False).head(top_k)

        target_item = self.items_df[self.items_df["item_id"] == item_id].iloc[0]

        items_list = ranked.to_dict(orient="records")
        scores = ranked["similarity"].round(4).tolist()
        explanations = [
            f"Similar to '{target_item['title']}' based on shared category and product specifications."
            for _, row in ranked.iterrows()
        ]
        latency_ms = round((time.time() - start_time) * 1000, 2)

        return {
            "target_item": target_item.to_dict(),
            "ranked_items": items_list,
            "scores": scores,
            "explanations": explanations,
            "algorithm_name": "Content-Based Item Similarity",
            "latency_ms": latency_ms
        }

    def evaluate_metrics(self, k: int = 5):
        """Compute offline metrics across algorithms: Precision@K, Recall@K, NDCG@K, Coverage, Diversity, Novelty."""
        user_activity = self.interactions_df.groupby("user_id").size()
        active_users = user_activity[user_activity >= 3].head(20).index.tolist()

        if not active_users:
            return {"error": "Not enough user interaction data for evaluation"}

        algorithms = ["Popularity", "Content-Based", "Collaborative", "Hybrid"]
        results = {}

        total_items_count = len(self.items_df)

        for algo in algorithms:
            precisions, recalls, ndcgs = [], [], []
            recommended_all_items = set()
            intra_list_sims = []
            novelty_scores = []
            latencies = []

            for u_id in active_users:
                u_interactions = self.interactions_df[
                    (self.interactions_df["user_id"] == u_id) &
                    (self.interactions_df["rating"] >= 4)
                ]
                actual_items = set(u_interactions["item_id"])

                if algo == "Popularity":
                    res = self.recommend_popularity(top_k=k)
                elif algo == "Content-Based":
                    res = self.recommend_content_based(user_id=u_id, top_k=k)
                elif algo == "Collaborative":
                    res = self.recommend_collaborative(user_id=u_id, top_k=k)
                else:
                    res = self.recommend_hybrid(user_id=u_id, top_k=k)

                rec_items = [it["item_id"] for it in res["ranked_items"]]
                latencies.append(res["latency_ms"])
                recommended_all_items.update(rec_items)

                hits = len(set(rec_items).intersection(actual_items))
                prec = hits / k
                rec = hits / len(actual_items) if actual_items else 0.0
                precisions.append(prec)
                recalls.append(rec)

                dcg = sum([1.0 / np.log2(i + 2) for i, item_id in enumerate(rec_items) if item_id in actual_items])
                idcg = sum([1.0 / np.log2(i + 2) for i in range(min(k, len(actual_items)))])
                ndcg = (dcg / idcg) if idcg > 0 else 0.0
                ndcgs.append(ndcg)

                indices = [self.item_id_to_idx[iid] for iid in rec_items if iid in self.item_id_to_idx]
                if len(indices) > 1:
                    sub_sim = self.content_sim[np.ix_(indices, indices)]
                    upper_tri = sub_sim[np.triu_indices_from(sub_sim, k=1)]
                    div = 1.0 - float(np.mean(upper_tri))
                else:
                    div = 0.5
                intra_list_sims.append(div)

                item_pops = [
                    self.items_df[self.items_df["item_id"] == iid]["num_ratings"].values[0]
                    if iid in self.item_id_to_idx else 1
                    for iid in rec_items
                ]
                total_ratings = self.items_df["num_ratings"].sum()
                nov = float(np.mean([-np.log2((p + 1) / total_ratings) for p in item_pops]))
                novelty_scores.append(nov)

            results[algo] = {
                f"Precision@{k}": round(float(np.mean(precisions)), 4),
                f"Recall@{k}": round(float(np.mean(recalls)), 4),
                f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
                "Catalog Coverage %": round(len(recommended_all_items) / total_items_count * 100, 2),
                "Diversity": round(float(np.mean(intra_list_sims)), 4),
                "Novelty": round(float(np.mean(novelty_scores)), 4),
                "Avg Latency (ms)": round(float(np.mean(latencies)), 2)
            }

        return results
