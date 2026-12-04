"""
Trending and Discovery Endpoints.
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query
from src.schemas.recommendation import TrendingResponse
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service
from src.config import DEFAULT_TOP_K, MAX_TOP_K

router = APIRouter(prefix="/trending", tags=["Discovery"])


@router.get(
    "",
    response_model=TrendingResponse,
    summary="Get Trending Products",
    description="Retrieve high-velocity and top-rated products across the catalog or filtered by category."
)
def get_trending_items(
    category: Optional[str] = Query(None, description="Optional category filter (e.g. 'Audio & Headphones')"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K, description="Number of items to return"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_trending(
        category=category,
        top_k=top_k
    )
