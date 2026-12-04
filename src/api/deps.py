"""
FastAPI Dependencies.
"""

from fastapi import HTTPException
from src.services.recommendation_service import RecommendationService


def get_recommendation_service() -> RecommendationService:
    """Dependency that supplies the initialized RecommendationService singleton."""
    service = RecommendationService.get_instance()
    if not service._is_initialized or service.engine is None or not service.engine.is_ready:
        raise HTTPException(
            status_code=503,
            detail="RecommendationEngine is initializing or unavailable. Please retry in a moment."
        )
    return service
