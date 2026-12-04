"""
Item-to-Item Similarity Endpoints.
"""

from typing import Optional
from fastapi import APIRouter, Depends, Query, Path
from src.schemas.recommendation import SimilarItemsResponse
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service
from src.config import DEFAULT_TOP_K, MAX_TOP_K

router = APIRouter(prefix="/similar", tags=["Item Similarity"])


@router.get(
    "/{item_id}",
    response_model=SimilarItemsResponse,
    summary="Get Similar Products",
    description="Retrieve semantically and collaboratively similar products for a given catalog item or parent ASIN."
)
def get_similar_items(
    item_id: str = Path(..., description="Target parent_asin or catalog item_idx"),
    top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K, description="Number of similar items to return"),
    category: Optional[str] = Query(None, description="Optional category filter"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.recommend_for_item(
        item_id=item_id,
        top_k=top_k,
        category_filter=category
    )
