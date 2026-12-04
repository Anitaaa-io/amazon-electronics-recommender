"""
Conversational AI Shopping Assistant Endpoints.
"""

from fastapi import APIRouter, Depends
from src.schemas.chat import ChatRequest, ChatResponse
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service

router = APIRouter(prefix="/chat", tags=["AI Assistant"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Chat with AI Shopping Assistant",
    description="Natural language shopping assistant with currency-aware budget parsing (USD & INR) and category extraction."
)
def chat_with_assistant(
    req: ChatRequest,
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.chat(
        message=req.message,
        top_k=req.top_k,
        user_id=req.user_id
    )
