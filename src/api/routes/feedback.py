"""
User feedback and session interaction endpoints.
"""

from fastapi import APIRouter, Depends
from src.schemas.feedback import FeedbackRequest, FeedbackResponse
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service

router = APIRouter(prefix="/feedback", tags=["User Feedback"])


@router.post(
    "",
    response_model=FeedbackResponse,
    summary="Record User Feedback",
    description="Records user interaction events (like, unlike, click, bookmark, rate) to update session history."
)
def post_feedback(
    req: FeedbackRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.record_feedback(
        user_id=req.user_id,
        item_idx=req.item_idx,
        action=req.action,
        rating=req.rating
    )
