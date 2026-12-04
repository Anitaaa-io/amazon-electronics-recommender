"""
Pydantic schemas for user feedback and interactions.
"""

from typing import Optional
from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    user_id: str = Field(..., description="Target User ID or session ID")
    item_idx: int = Field(..., ge=0, description="Catalog item index")
    action: str = Field("like", description="Interaction action: like, unlike, click, bookmark, rate")
    rating: Optional[int] = Field(None, ge=1, le=5, description="Optional rating (1 to 5 stars)")


class FeedbackResponse(BaseModel):
    status: str = Field("success", description="Feedback recording status")
    user_id: str = Field(..., description="Target User ID")
    item_idx: int = Field(..., description="Catalog item index")
    action: str = Field(..., description="Action recorded")
