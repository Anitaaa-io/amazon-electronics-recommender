"""
Startup artifact synchronization script for production deployments (e.g., Hugging Face Spaces).
Downloads missing trained model files and precomputed catalog metadata from Hugging Face Hub
without modifying existing local artifacts or retraining models.
"""

import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("download_artifacts")

BASE_DIR = Path(__file__).resolve().parent.parent

REQUIRED_ARTIFACTS = [
    "models/cf/user_factors.npy",
    "models/cf/item_factors.npy",
    "models/cf/item_similarity.npz",
    "models/embeddings/product_embeddings.npy",
    "models/popularity/popular_items.parquet",
    "models/ranking/ranking_model.pkl",
    "models/ranking/normalization_params.npz",
    "models/ranking/feature_importance.json",
    "data/metadata/precomputed_features.pkl",
    "data/metadata/product_catalog.parquet",
    "data/metadata/user_mapping.parquet",
    "data/metadata/item_mapping.parquet",
]


def ensure_artifacts() -> None:
    missing = [rel for rel in REQUIRED_ARTIFACTS if not (BASE_DIR / rel).exists() or (BASE_DIR / rel).stat().st_size == 0]
    if not missing:
        logger.info("All %d required ML artifacts and metadata files are present locally.", len(REQUIRED_ARTIFACTS))
        return

    repo_id = os.getenv("HF_ARTIFACT_REPO", "").strip()
    repo_type = os.getenv("HF_ARTIFACT_REPO_TYPE", "dataset").strip() or "dataset"
    token = os.getenv("HF_TOKEN", "").strip() or None

    if not repo_id:
        logger.error(
            "Missing %d required artifact(s): %s. Set HF_ARTIFACT_REPO to download them automatically.",
            len(missing),
            ", ".join(missing),
        )
        sys.exit(1)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        logger.error("huggingface_hub is required to download artifacts: %s", exc)
        sys.exit(1)

    logger.info("Downloading %d missing artifacts from Hugging Face Hub (%s repo: %s)...", len(missing), repo_type, repo_id)
    for rel in missing:
        target_path = BASE_DIR / rel
        target_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching %s...", rel)
        hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=rel,
            local_dir=str(BASE_DIR),
            token=token,
        )

    logger.info("All required ML artifacts downloaded successfully.")


if __name__ == "__main__":
    ensure_artifacts()
