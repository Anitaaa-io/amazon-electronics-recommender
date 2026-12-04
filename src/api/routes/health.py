"""
Health check and system telemetry endpoints.
"""

from fastapi import APIRouter
from src.schemas.health import HealthResponse
from src.services.recommendation_service import RecommendationService
from src.config import API_TITLE, API_VERSION

router = APIRouter(tags=["System Telemetry"])


@router.get("/", summary="Root API Information")
def get_root():
    return {
        "service": API_TITLE,
        "version": API_VERSION,
        "status": "online",
        "docs": "/docs",
        "health": "/health"
    }


@router.get("/health", response_model=HealthResponse, summary="Engine Health & Dependencies")
def get_health():
    """Verify loaded ML artifacts, catalog indexes, and overall service readiness."""
    service = RecommendationService.get_instance()
    return service.check_health()
