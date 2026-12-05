"""
Central configuration for Amazon Electronics Recommendation System.
Supports environment-based configuration for production deployments.
"""

import os
from pathlib import Path
from typing import List

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure required directories exist
for path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, METADATA_DIR, MODELS_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Default raw dataset location (checks environment variable, local raw folder, or user Downloads)
DOWNLOADS_DATASET = Path.home() / "Downloads" / "Electronics.csv"
LOCAL_RAW_DATASET = RAW_DATA_DIR / "Electronics.csv"

if os.getenv("RAW_DATA_PATH"):
    RAW_DATA_PATH = Path(os.getenv("RAW_DATA_PATH"))
elif LOCAL_RAW_DATASET.exists():
    RAW_DATA_PATH = LOCAL_RAW_DATASET
elif DOWNLOADS_DATASET.exists():
    RAW_DATA_PATH = DOWNLOADS_DATASET
else:
    RAW_DATA_PATH = LOCAL_RAW_DATASET

# Processing & Model Configuration
RANDOM_SEED = int(os.getenv("RANDOM_SEED", 42))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500_000))
POS_RATING_THRESHOLD = float(os.getenv("POS_RATING_THRESHOLD", 4.0))

# Evaluation Ks
EVAL_KS = [5, 10, 20, 50]

# Candidate retrieval & Hybrid parameters
CANDIDATE_POOL_SIZE = int(os.getenv("CANDIDATE_POOL_SIZE", 100))
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", 10))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", 50))

# Hybrid model default weights
DEFAULT_ALS_WEIGHT = float(os.getenv("DEFAULT_ALS_WEIGHT", 0.60))
DEFAULT_SEMANTIC_WEIGHT = float(os.getenv("DEFAULT_SEMANTIC_WEIGHT", 0.40))
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", 0.70))
NOVELTY_WEIGHT = float(os.getenv("NOVELTY_WEIGHT", 0.15))

# Production API Settings
API_TITLE = os.getenv("API_TITLE", "Amazon Electronics Recommendation API")
API_DESCRIPTION = (
    "Production-grade ML Recommendation Engine API powered by Hybrid Candidate Retrieval, "
    "Personalized Logistic Ranking, MMR Diversity Reranking, and Factual Explainability."
)
API_VERSION = os.getenv("API_VERSION", "2.1.0")
API_HOST = os.getenv("API_HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")
API_PORT = int(os.getenv("PORT", os.getenv("API_PORT", 8000)))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
FEEDBACK_DB_PATH = Path(os.getenv("FEEDBACK_DB_PATH", str(DATA_DIR / "user_feedback.db")))

# CORS Allowed Origins (strips trailing slashes to match browser Origin headers)
def get_cors_origins() -> List[str]:
    raw_origins = os.getenv("CORS_ORIGINS", "")
    if raw_origins:
        return [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]

CORS_ORIGINS = get_cors_origins()
