"""
Pydantic schemas for Catalog Browsing, Products, Categories, and User Profiles.
"""

from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


class CatalogProduct(BaseModel):
    item_idx: int = Field(..., description="Canonical integer index")
    parent_asin: str = Field(..., description="Amazon parent ASIN")
    title: str = Field(..., description="Product title")
    category: str = Field(..., description="Electronics category")
    brand: str = Field(..., description="Brand")
    price: float = Field(..., description="Price in USD")
    description: Optional[str] = Field("", description="Product description")
    features: Optional[str] = Field("", description="Raw technical specs and features")


class ProductsPageResponse(BaseModel):
    products: List[CatalogProduct] = Field(..., description="Page of products")
    total: int = Field(..., description="Total matching items in catalog")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Items per page")
    total_pages: int = Field(..., description="Total available pages")


class CategoryCount(BaseModel):
    category: str = Field(..., description="Category name")
    count: int = Field(..., description="Number of products in category")


class SampleUser(BaseModel):
    user_id: str = Field(..., description="User identifier")
    user_idx: Optional[int] = Field(None, description="Integer index or None for cold users")
    is_cold: bool = Field(..., description="Whether user has no prior history")
    interactions_count: int = Field(..., description="Number of historical positive interactions")
    top_category: str = Field(..., description="Top historical category affinity")
    label: str = Field(..., description="Descriptive display label")


class UserProfile(BaseModel):
    user_id: str = Field(..., description="User identifier")
    user_idx: Optional[int] = Field(None, description="Internal integer index")
    is_known_user: bool = Field(..., description="Whether user exists in historical index")
    history_count: int = Field(..., description="Total positive interactions")
    top_category: Optional[str] = Field(None, description="Primary historical category affinity")
    recent_positive_interactions: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description="Sample of recent interactions"
    )
