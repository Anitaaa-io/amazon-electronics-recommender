"""
Pydantic schemas for AI Conversational Shopping Assistant.
"""

from typing import List, Optional, Union
from pydantic import BaseModel, Field
from src.schemas.recommendation import RecommendedItem


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500, description="Natural language shopping prompt")
    top_k: int = Field(5, ge=1, le=20, description="Number of items to recommend (1-20)")
    user_id: Optional[Union[str, int]] = Field(None, description="Optional user ID for personalized context")


class ParsedChatIntent(BaseModel):
    query_text: str = Field(..., description="Cleaned semantic search keywords")
    matched_categories: List[str] = Field(default_factory=list, description="Categories extracted from prompt")
    max_price: Optional[float] = Field(None, description="Price cap in catalog currency (USD)")
    raw_budget: Optional[float] = Field(None, description="Original numerical budget parsed")
    currency: str = Field("$", description="Detected currency symbol ('$' or '₹')")
    display_budget: Optional[str] = Field(None, description="Formatted budget with conversion if INR")


class ChatResponse(BaseModel):
    user_query: str = Field(..., description="Original user prompt")
    parsed_intent: ParsedChatIntent = Field(..., description="Structured extracted constraints")
    response_text: str = Field(..., description="Conversational explanation narrative")
    items: List[RecommendedItem] = Field(..., description="Real catalog electronics matching request")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
