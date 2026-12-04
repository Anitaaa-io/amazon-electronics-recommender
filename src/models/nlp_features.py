"""
Phase 9: NLP Feature Extraction on Product Text & Reviews.
Extracts textual tokens, sentiment polarity signals, readability, and key domain terms.
Used for content representation, personalized ranking, and explanation generation.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import METADATA_DIR, MODELS_DIR, REPORTS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Domain lexicon for sentiment & quality signals
POSITIVE_WORDS = {"excellent", "great", "awesome", "fantastic", "outstanding", "superb", "best", "fast", "durable", "clear", "crisp", "smooth", "high-quality", "perfect"}
NEGATIVE_WORDS = {"poor", "terrible", "horrible", "flimsy", "slow", "broken", "defective", "noisy", "cheap", "useless", "disappointing", "stopped", "worst"}


def clean_text(text: str) -> str:
    """Clean and normalize raw text."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)  # remove HTML tags
    text = re.sub(r'http\S+', ' ', text)  # remove URLs
    text = re.sub(r'[^a-z0-9\s-]', ' ', text)  # keep alphanumeric and hyphens
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_nlp_features(text: str) -> Dict[str, Any]:
    """
    Extract NLP features for a given text snippet.
    """
    cleaned = clean_text(text)
    tokens = cleaned.split()
    word_count = len(tokens)
    char_count = len(cleaned)

    pos_count = sum(1 for w in tokens if w in POSITIVE_WORDS)
    neg_count = sum(1 for w in tokens if w in NEGATIVE_WORDS)

    sentiment_score = float((pos_count - neg_count) / (pos_count + neg_count + 1.0))
    avg_word_length = float(np.mean([len(w) for w in tokens])) if tokens else 0.0

    return {
        "cleaned_text": cleaned,
        "word_count": word_count,
        "char_count": char_count,
        "positive_word_count": pos_count,
        "negative_word_count": neg_count,
        "sentiment_score": sentiment_score,
        "avg_word_length": avg_word_length
    }


def build_nlp_feature_store(catalog_path: Path = METADATA_DIR / "product_catalog.parquet") -> Path:
    """
    Build product-level NLP feature store across the entire product catalog.
    """
    logger.info(f"Building NLP Feature Store from {catalog_path}...")
    df = pd.read_parquet(catalog_path)

    word_counts = []
    sentiment_scores = []
    top_keywords_list = []

    # Fit TF-IDF to extract top 5 representative domain keywords per product
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    content_texts = df['content_text'].fillna("").apply(clean_text).tolist()
    tfidf_matrix = tfidf.fit_transform(content_texts)
    feature_names = np.array(tfidf.get_feature_names_out())

    logger.info("Extracting top keywords and NLP signals per product...")
    for idx in range(len(df)):
        feats = extract_nlp_features(content_texts[idx])
        word_counts.append(feats['word_count'])
        sentiment_scores.append(feats['sentiment_score'])

        # Top TF-IDF keywords for this item
        row_vec = tfidf_matrix[idx].toarray().ravel()
        top_k_indices = np.argsort(row_vec)[::-1][:5]
        top_words = [feature_names[i] for i in top_k_indices if row_vec[i] > 0]
        top_keywords_list.append(", ".join(top_words))

    df_nlp = pd.DataFrame({
        "item_idx": df['item_idx'],
        "parent_asin": df['parent_asin'],
        "word_count": word_counts,
        "sentiment_score": sentiment_scores,
        "top_keywords": top_keywords_list
    })

    output_dir = MODELS_DIR / "nlp"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "product_nlp_features.parquet"
    df_nlp.to_parquet(output_path, index=False)

    report = {
        "total_products_processed": len(df_nlp),
        "mean_word_count": float(np.mean(word_counts)),
        "mean_sentiment_score": float(np.mean(sentiment_scores)),
        "nlp_feature_columns": df_nlp.columns.tolist()
    }
    
    with open(REPORTS_DIR / "phase9_nlp_summary.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Phase 9 NLP Feature Store successfully created at {output_path}")
    return output_path


if __name__ == "__main__":
    build_nlp_feature_store()
