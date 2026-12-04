"""
Central API Router uniting all endpoint modules.
"""

from fastapi import APIRouter

from src.api.routes import (
    health,
    recommendations,
    similarity,
    trending,
    explainability,
    catalog,
    chat,
    feedback,
    metrics,
)

api_router = APIRouter()

# Include all endpoint modules
api_router.include_router(health.router)
api_router.include_router(recommendations.router)
api_router.include_router(similarity.router)
api_router.include_router(trending.router)
api_router.include_router(explainability.router)
api_router.include_router(catalog.router)
api_router.include_router(chat.router)
api_router.include_router(feedback.router)
api_router.include_router(metrics.router)
