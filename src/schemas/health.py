"""
Health check and system telemetry schemas.
"""

from typing import Dict, Optional
from pydantic import BaseModel, Field


class DependencyStatus(BaseModel):
    name: str = Field(..., description="Component or artifact name")
    loaded: bool = Field(..., description="Whether component is active and loaded in memory")
    details: Optional[str] = Field(None, description="Safe status summary without leaking private filesystem paths")


class HealthResponse(BaseModel):
    status: str = Field(..., description="'healthy', 'degraded', or 'initializing'")
    engine_ready: bool = Field(..., description="Whether RecommendationEngine is ready for live inference")
    version: str = Field(..., description="API Version")
    total_catalog_items: int = Field(0, description="Total indexed catalog products in memory")
    known_users: int = Field(0, description="Total users in historical interaction index")
    dependencies: Dict[str, bool] = Field(
        default_factory=dict,
        description="Health status of internal ML pipelines and artifacts"
    )
