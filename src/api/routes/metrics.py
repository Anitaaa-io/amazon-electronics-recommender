"""
Offline evaluation metrics matrix endpoints.
"""

import json
from fastapi import APIRouter, HTTPException
from src.config import REPORTS_DIR

router = APIRouter(prefix="/metrics", tags=["Evaluation Metrics"])


@router.get(
    "",
    summary="Get Multi-Model Offline Evaluation Matrix",
    description="Returns precomputed offline benchmark metrics (Precision, Recall, NDCG, Novelty, Diversity)."
)
def get_metrics():
    matrix_path = REPORTS_DIR / "phase16_final_evaluation_matrix.json"
    if matrix_path.exists():
        with open(matrix_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Offline metrics report not found.")
