"""
Pydantic schemas for Recommendations, Similarity, Trending, and Explainability.
"""

from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel, Field, model_validator


class RecommendationRequest(BaseModel):
    user_id: Union[str, int] = Field(..., description="Target user identifier (e.g. 100 or 'USER_ASIN')")
    top_k: int = Field(10, ge=1, le=50, description="Number of recommendations requested (1 to 50)")
    enable_diversity: bool = Field(True, description="Enable Maximal Marginal Relevance (MMR) diversity reranking")
    category_filter: Optional[str] = Field(None, description="Optional electronics category constraint")
    min_price: Optional[float] = Field(None, ge=0.0, description="Minimum price filter in USD")
    max_price: Optional[float] = Field(None, ge=0.0, description="Maximum price filter in USD")

    @model_validator(mode="after")
    def validate_price_range(self):
        if self.min_price is not None and self.max_price is not None:
            if self.min_price > self.max_price:
                raise ValueError("min_price cannot exceed max_price")
        return self


class ContributingSignals(BaseModel):
    als_collaborative_score: Optional[float] = Field(0.0, description="Implicit ALS latent factor dot product")
    semantic_content_score: Optional[float] = Field(0.0, description="Dense embedding cosine similarity")
    popularity_score: Optional[float] = Field(0.0, description="Smoothed Bayesian popularity velocity")
    user_category_affinity: Optional[bool] = Field(False, description="Matches user's top historical category")


class RecommendedItem(BaseModel):
    item_idx: int = Field(..., description="Canonical integer catalog index")
    asin: Optional[str] = Field(None, description="Amazon Parent ASIN")
    title: str = Field(..., description="Product title")
    category: str = Field(..., description="Electronics category")
    brand: str = Field(..., description="Manufacturer brand")
    price: float = Field(..., description="Product price in USD")
    explanation_text: str = Field(..., description="Factual model rationale")
    primary_driver: str = Field(..., description="Dominant recommendation factor (e.g. 'Collaborative Filtering')")
    contributing_signals: Dict[str, Any] = Field(..., description="Quantitative decomposed signals")


class RecommendationResponse(BaseModel):
    user_id: str = Field(..., description="Target user identifier")
    user_idx: Optional[int] = Field(None, description="Resolved integer index, or null if cold user")
    is_cold_user: bool = Field(..., description="True if fallback cold-start strategy was applied")
    strategy: str = Field(..., description="Recommendation pipeline strategy name")
    count: int = Field(..., description="Count of returned recommendations")
    recommendations: List[RecommendedItem] = Field(..., description="Ordered list of recommended products")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")


class SimilarItemsResponse(BaseModel):
    item_id: str = Field(..., description="Query item ID or ASIN")
    item_idx: Optional[int] = Field(None, description="Resolved integer catalog index")
    is_cold_item: bool = Field(..., description="True if query item was unknown and text-fallback was used")
    strategy: str = Field(..., description="Similarity algorithm applied")
    count: int = Field(..., description="Count of similar items found")
    similar_items: List[RecommendedItem] = Field(..., description="Semantically or collaboratively similar items")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")


class TrendingResponse(BaseModel):
    preferred_categories: List[str] = Field(default_factory=list, description="Categories explored")
    strategy: str = Field(..., description="Exploration strategy name")
    count: int = Field(..., description="Count of trending products returned")
    recommendations: List[RecommendedItem] = Field(..., description="Trending products")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")


class ExplanationResponse(BaseModel):
    item_idx: int = Field(..., description="Target item index")
    asin: Optional[str] = Field(None, description="Amazon Parent ASIN")
    title: str = Field(..., description="Product title")
    category: str = Field(..., description="Category")
    brand: str = Field(..., description="Brand")
    price: float = Field(..., description="Price in USD")
    explanation_text: str = Field(..., description="Human-interpretable factual explanation")
    primary_driver: str = Field(..., description="Primary recommendation factor")
    contributing_signals: Dict[str, Any] = Field(..., description="Exact signal breakdown")
