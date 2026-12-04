"""
Catalog Products, Browsing, Categories, and User Profiles.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, Query, Path
from src.schemas.catalog import (
    CatalogProduct,
    ProductsPageResponse,
    CategoryCount,
    SampleUser,
    UserProfile,
)
from src.services.recommendation_service import RecommendationService
from src.api.deps import get_recommendation_service

router = APIRouter(tags=["Catalog & Users"])


@router.get(
    "/products",
    response_model=ProductsPageResponse,
    summary="Browse and Search Catalog",
    description="Search, filter by category/brand/price, sort, and paginate through products without raw CSV scans."
)
def get_products(
    query: Optional[str] = Query(None, description="Search query string"),
    category: Optional[str] = Query(None, description="Filter by category"),
    brand: Optional[str] = Query(None, description="Filter by brand"),
    min_price: Optional[float] = Query(None, ge=0.0, description="Minimum price filter"),
    max_price: Optional[float] = Query(None, ge=0.0, description="Maximum price filter"),
    sort_by: str = Query("popular", description="Sorting criteria: popular, price_asc, price_desc, title"),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(12, ge=1, le=100, description="Page size (1-100)"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.browse_products(
        query=query,
        category=category,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        sort_by=sort_by,
        page=page,
        page_size=page_size
    )


@router.get(
    "/product/{item_id}",
    response_model=CatalogProduct,
    summary="Get Product Details",
    description="Retrieve catalog metadata, specs, and features for a product by item_idx or ASIN."
)
def get_product_details(
    item_id: str = Path(..., description="Target item_idx or parent ASIN"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_product_details(item_id=item_id)


@router.get(
    "/categories",
    response_model=List[CategoryCount],
    summary="List Product Categories",
    description="Retrieve available electronics categories with catalog product counts."
)
def get_categories(
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_categories()


@router.get(
    "/sample-users",
    response_model=List[SampleUser],
    summary="List Demo Personas",
    description="Retrieve sample known and cold users for quick interactive testing."
)
def get_sample_users(
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_sample_users()


@router.get(
    "/user/{user_id}",
    response_model=UserProfile,
    summary="Get User Profile",
    description="Retrieve user interaction history, activity count, and top category affinity."
)
def get_user_profile(
    user_id: str = Path(..., description="Target user identifier or index"),
    service: RecommendationService = Depends(get_recommendation_service)
):
    return service.get_user_profile(user_id=user_id)
