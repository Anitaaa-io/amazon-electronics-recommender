"""
Personalized & Cold-Start Recommendation Endpoints.
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query, Path, status
from src.schemas.recommendation import (
    RecommendationRequest,
    RecommendationResponse,
)
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service
from src.config import DEFAULT_TOP_K, MAX_TOP_K

router = APIRouter(prefix="/recommend", tags=["Recommendations"])


@router.get(
    "/{user_id}",
    response_model=RecommendationResponse,
    summary="Get Personalized Recommendations for User",
    description="Retrieves multi-channel candidates (ALS + Item-CF + Dense Semantic), ranks via personalized ranker, and applies MMR diversity."
)
def get_user_recommendations(
    user_id: str = Path(..., description="Target user identifier (e.g. '100' or string ASIN user)"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K, description="Number of recommendations to return"),
    enable_diversity: bool = Query(True, description="Enable Maximal Marginal Relevance (MMR) diversity reranking"),
    category: Optional[str] = Query(None, description="Optional electronics category constraint"),
    min_price: Optional[float] = Query(None, ge=0.0, description="Minimum item price filter"),
    max_price: Optional[float] = Query(None, ge=0.0, description="Maximum item price filter"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    if min_price is not None and max_price is not None and min_price > max_price:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="min_price cannot exceed max_price"
        )

    return service.recommend_for_user(
        user_id=user_id,
        top_k=top_k,
        enable_diversity=enable_diversity,
        category_filter=category,
        min_price=min_price,
        max_price=max_price
    )


@router.post(
    "",
    response_model=RecommendationResponse,
    summary="Structured POST Recommendation Request",
    description="Accepts structured request body with user_id, top_k, diversity toggle, and pricing constraints."
)
def post_user_recommendations(
    req: RecommendationRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.recommend_for_user(
        user_id=req.user_id,
        top_k=req.top_k,
        enable_diversity=req.enable_diversity,
        category_filter=req.category_filter,
        min_price=req.min_price,
        max_price=req.max_price
    )
