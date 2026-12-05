"""
Production FastAPI Application Entrypoint for Amazon Electronics Recommendation System.
Initializes the Canonical RecommendationService once at startup via asynchronous lifespan.
Exposes REST endpoints with CORS, structured validation, request logging, and OpenAPI docs.
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

# Constrain native BLAS/OpenMP thread pools before heavy scientific imports
# to prevent multi-hundred-MB thread arena allocations on low-RAM instances.
for _env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import (
    API_TITLE,
    API_DESCRIPTION,
    API_VERSION,
    API_HOST,
    API_PORT,
    CORS_ORIGINS,
    LOG_LEVEL,
)
from src.services.recommendation_service import RecommendationService
from src.api.router import api_router
from src.api.middleware import setup_middlewares, setup_exception_handlers

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Loads RecommendationEngine and ConversationalAgent artifacts once into memory at startup.
    Ensures zero model training during API requests.
    """
    logger.info("Starting FastAPI Application - Initializing RecommendationService...")
    service = RecommendationService.get_instance()
    try:
        service.initialize()
        logger.info("RecommendationService successfully loaded and ready for live traffic.")
    except Exception as e:
        logger.error(f"Critical error during RecommendationService startup: {e}")
        # Server still starts so health check can report the degraded status without crashing
    
    yield

    logger.info("FastAPI Application shutdown complete.")


def create_app() -> FastAPI:
    """FastAPI application factory with production middlewares and error handlers."""
    application = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # Setup CORS middleware for Next.js frontend and Streamlit dashboard
    allow_wildcard = "*" in CORS_ORIGINS
    application.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=not allow_wildcard,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Setup logging & process-time measurement
    setup_middlewares(application)

    # Setup global exception handlers
    setup_exception_handlers(application)

    # Mount central API router
    application.include_router(api_router)

    return application


# Global application instance
app = create_app()


# Backward-compatibility accessors for tests / scripts
def __getattr__(name):
    if name == "engine":
        return RecommendationService.get_instance().engine
    if name == "chat_agent":
        return RecommendationService.get_instance().chat_agent
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


if __name__ == "__main__":
    logger.info(f"Launching production server on {API_HOST}:{API_PORT}...")
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=False)
