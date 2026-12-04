"""
Explainability Endpoints.
"""

from fastapi import APIRouter, Depends, Path
from src.schemas.recommendation import ExplanationResponse
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service

router = APIRouter(prefix="/explanation", tags=["Explainability"])


@router.get(
    "/{user_id}/{item_id}",
    response_model=ExplanationResponse,
    summary="Get Recommendation Explanation",
    description="Decompose prediction into factual signals: ALS latent factor score, semantic similarity, category affinity, and popularity."
)
def get_explanation(
    user_id: str = Path(..., description="Target user identifier or index"),
    item_id: str = Path(..., description="Target catalog item_idx or parent ASIN"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_explanation(
        user_id=user_id,
        item_id=item_id
    )
