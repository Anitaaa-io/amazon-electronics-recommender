"""
Comprehensive Production Test Suite for FastAPI Recommendation Backend.
Validates:
- Health and model artifact loading
- Valid known user recommendations
- Cold-start unknown users
- Top-K boundaries and validation errors
- Pricing constraints and invalid ranges
- Similar items (known and cold items)
- Trending items (unfiltered and category-filtered)
- Factual explanations (valid and invalid pairs)
- Product catalog lookups (known and unknown 404s)
- Conversational chat with USD & INR budgets
- Feedback recording
- Duplicate item prevention
"""

import pytest
from fastapi.testclient import TestClient
from api import app
from src.services.recommendation_service import RecommendationService


@pytest.fixture(scope="module", autouse=True)
def client():
    """Module-level TestClient ensuring lifespan startup runs once."""
    with TestClient(app) as test_client:
        yield test_client


# 1. Health & Dependency Checks
def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["engine_ready"] is True
    assert data["total_catalog_items"] > 300_000
    assert data["known_users"] > 1_000_000
    assert data["dependencies"]["als_candidate_retriever"] is True
    assert data["dependencies"]["dense_semantic_embeddings"] is True
    assert data["dependencies"]["ranking_model"] is True
    assert data["dependencies"]["cold_start_engine"] is True
    assert data["dependencies"]["diversity_reranker"] is True
    assert data["dependencies"]["explainer_metadata"] is True
    assert data["dependencies"]["product_catalog"] is True


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "version" in data


# 2. Recommendations Tests
def test_recommend_known_user_get(client):
    response = client.get("/recommend/100?top_k=10&enable_diversity=true")
    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == "100"
    assert data["is_cold_user"] is False
    assert len(data["recommendations"]) == 10
    assert "Personalized" in data["strategy"]

    # Verify duplicate prevention: all recommended item_idx must be unique
    item_ids = [item["item_idx"] for item in data["recommendations"]]
    assert len(item_ids) == len(set(item_ids)), "Duplicate recommendations detected!"

    # Verify schema fields on recommendations
    first_item = data["recommendations"][0]
    assert "item_idx" in first_item
    assert "title" in first_item
    assert "category" in first_item
    assert "brand" in first_item
    assert "price" in first_item
    assert "explanation_text" in first_item
    assert "primary_driver" in first_item
    assert "contributing_signals" in first_item


def test_recommend_post_with_category_constraint(client):
    payload = {
        "user_id": 100,
        "top_k": 5,
        "enable_diversity": True,
        "category_filter": "Audio & Headphones"
    }
    response = client.post("/recommend", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 5
    for item in data["recommendations"]:
        assert item["category"] == "Audio & Headphones"


def test_recommend_unknown_user_cold_start(client):
    response = client.get("/recommend/COLD_STRANGER_99999?top_k=6")
    assert response.status_code == 200
    data = response.json()
    assert data["is_cold_user"] is True
    assert data["strategy"] == "Cold-Start Stratified Popularity"
    assert len(data["recommendations"]) == 6
    item_ids = [item["item_idx"] for item in data["recommendations"]]
    assert len(item_ids) == len(set(item_ids))


def test_recommend_top_k_boundaries(client):
    # k = 1
    r1 = client.get("/recommend/100?top_k=1")
    assert r1.status_code == 200
    assert len(r1.json()["recommendations"]) == 1

    # k = 50 (max allowed)
    r50 = client.get("/recommend/100?top_k=50")
    assert r50.status_code == 200
    assert len(r50.json()["recommendations"]) <= 50


def test_recommend_validation_errors(client):
    # k = 0 violates ge=1
    r_zero = client.get("/recommend/100?top_k=0")
    assert r_zero.status_code == 422

    # k = 100 violates le=50
    r_over = client.get("/recommend/100?top_k=100")
    assert r_over.status_code == 422

    # Negative price violates ge=0.0
    r_neg = client.get("/recommend/100?min_price=-5")
    assert r_neg.status_code == 422

    # min_price > max_price violates business logic
    r_inverted = client.get("/recommend/100?min_price=100&max_price=50")
    assert r_inverted.status_code == 400


# 3. Item-to-Item Similarity Tests
def test_similar_known_item(client):
    response = client.get("/similar/0?top_k=4")
    assert response.status_code == 200
    data = response.json()
    assert data["item_id"] == "0"
    assert data["is_cold_item"] is False
    assert len(data["similar_items"]) == 4
    for sim in data["similar_items"]:
        assert sim["item_idx"] != 0, "Query item should not be in its own similarity results"


def test_similar_unknown_cold_item(client):
    # Fallback to text query representation
    response = client.get("/similar/wireless_noise_canceling_earbuds_unknown?top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert data["is_cold_item"] is True
    assert len(data["similar_items"]) > 0


# 4. Trending & Discovery Tests
def test_trending_unconstrained(client):
    response = client.get("/trending?top_k=8")
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 8


def test_trending_with_category(client):
    response = client.get("/trending?category=Laptops%20%26%20Computers&top_k=4")
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) > 0
    for item in data["recommendations"]:
        assert item["category"] == "Laptops & Computers"


# 5. Factual Explainability Tests
def test_explanation_valid(client):
    response = client.get("/explanation/100/0")
    assert response.status_code == 200
    data = response.json()
    assert "explanation_text" in data
    assert len(data["explanation_text"]) > 10
    assert "primary_driver" in data
    assert "contributing_signals" in data
    signals = data["contributing_signals"]
    assert "als_collaborative_score" in signals
    assert "semantic_content_score" in signals
    assert "popularity_score" in signals
    assert "user_category_affinity" in signals


def test_explanation_invalid_item(client):
    response = client.get("/explanation/100/99999999")
    assert response.status_code == 404


# 6. Catalog Products & Lookups
def test_product_details_known(client):
    response = client.get("/product/0")
    assert response.status_code == 200
    data = response.json()
    assert data["item_idx"] == 0
    assert "Sony" in data["title"] or "headphones" in data["title"].lower()
    assert data["category"] == "Audio & Headphones"


def test_product_details_unknown(client):
    response = client.get("/product/99999999")
    assert response.status_code == 404


def test_products_browse_and_pagination(client):
    response = client.get("/products?category=Audio%20%26%20Headphones&page=1&page_size=6")
    assert response.status_code == 200
    data = response.json()
    assert len(data["products"]) == 6
    assert data["total"] > 0
    assert data["page"] == 1
    assert data["page_size"] == 6


def test_products_keyword_search(client):
    response = client.get("/products?query=Bluetooth&page_size=4")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] > 0
    assert len(data["products"]) <= 4


def test_categories_endpoint(client):
    response = client.get("/categories")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 7
    cat_names = [c["category"] for c in data]
    assert "Audio & Headphones" in cat_names
    assert "Laptops & Computers" in cat_names


def test_sample_users_endpoint(client):
    response = client.get("/sample-users")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 5
    cold = [u for u in data if u["is_cold"]]
    assert len(cold) >= 1


def test_user_profile_endpoint(client):
    # Known user
    r_known = client.get("/user/100")
    assert r_known.status_code == 200
    assert r_known.json()["is_known_user"] is True
    assert r_known.json()["history_count"] > 0

    # Cold user
    r_cold = client.get("/user/UNKNOWN_VISITOR_XYZ")
    assert r_cold.status_code == 200
    assert r_cold.json()["is_known_user"] is False
    assert r_cold.json()["history_count"] == 0


# 7. AI Conversational Assistant
def test_chat_assistant_inr_budget(client):
    payload = {
        "message": "Recommend wireless headphones under 5000 rs for travel",
        "top_k": 3
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "response_text" in data
    assert len(data["items"]) > 0
    assert data["parsed_intent"]["currency"] == "₹"
    assert "Audio & Headphones" in data["parsed_intent"]["matched_categories"]


def test_chat_assistant_usd_budget(client):
    payload = {
        "message": "Gaming mechanical keyboard under $75",
        "top_k": 2
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["items"]) > 0
    assert data["parsed_intent"]["currency"] == "$"


def test_chat_assistant_usd_with_rs_substring_word(client):
    payload = {
        "message": "Best 4K monitors for programming under $350",
        "top_k": 3
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["parsed_intent"]["currency"] == "$"
    assert data["parsed_intent"]["max_price"] == 350.0
    assert len(data["items"]) > 0
    assert all(item["price"] <= 350.0 for item in data["items"])


# 8. Feedback Logging
def test_feedback_logging(client):
    payload = {
        "user_id": "TEST_USER_999",
        "item_idx": 0,
        "action": "like",
        "rating": 5
    }
    response = client.post("/feedback", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["user_id"] == "TEST_USER_999"
    assert data["item_idx"] == 0

    svc = RecommendationService.get_instance()
    assert 0 in svc.feedback_manager.get_session_history("TEST_USER_999")


# 9. Offline Metrics
def test_offline_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "models_benchmarked" in data
    assert "metrics_table" in data
    assert len(data["metrics_table"]) >= 8
