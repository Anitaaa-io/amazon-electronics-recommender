"""
Unit and Integration Tests for Amazon Electronics Recommendation API & Engine.
"""

import pytest
from fastapi.testclient import TestClient
from api import app, engine
import api

@pytest.fixture(scope="module", autouse=True)
def setup_engine():
    """Ensure engine is loaded for tests."""
    with TestClient(app) as client:
        yield client

def test_api_root(setup_engine):
    client = setup_engine
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"

def test_api_health(setup_engine):
    client = setup_engine
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["engine_ready"] is True
    assert data["total_catalog_items"] > 0

def test_api_recommend_known_user(setup_engine):
    client = setup_engine
    response = client.get("/recommend/100?top_k=5&enable_diversity=true")
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert len(data["recommendations"]) == 5
    assert not data["is_cold_user"]
    assert "explanation_text" in data["recommendations"][0]

def test_api_recommend_cold_user(setup_engine):
    client = setup_engine
    response = client.get("/recommend/COLD_NEW_USER_XYZ?top_k=4")
    assert response.status_code == 200
    data = response.json()
    assert data["is_cold_user"] is True
    assert len(data["recommendations"]) == 4

def test_api_recommend_post(setup_engine):
    client = setup_engine
    payload = {
        "user_id": 100,
        "top_k": 3,
        "enable_diversity": True
    }
    response = client.post("/recommend", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 3

def test_api_similar_items(setup_engine):
    client = setup_engine
    response = client.get("/similar/0?top_k=3")
    assert response.status_code == 200
    data = response.json()
    assert "similar_items" in data
    assert len(data["similar_items"]) == 3

def test_api_trending(setup_engine):
    client = setup_engine
    response = client.get("/trending?top_k=4")
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 4

def test_api_explanation(setup_engine):
    client = setup_engine
    response = client.get("/explanation/100/0")
    assert response.status_code == 200
    data = response.json()
    assert "explanation_text" in data
    assert "contributing_signals" in data

def test_api_product_details(setup_engine):
    client = setup_engine
    response = client.get("/product/0")
    assert response.status_code == 200
    data = response.json()
    assert data["item_idx"] == 0
    assert "title" in data

def test_api_metrics(setup_engine):
    client = setup_engine
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "models_benchmarked" in data

def test_api_chat_assistant(setup_engine):
    client = setup_engine
    payload = {
        "message": "recommend wireless headphones under ₹5,000 for travel",
        "top_k": 5
    }
    response = client.post("/chat", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "response_text" in data
    assert "items" in data
    assert len(data["items"]) > 0
    assert "parsed_intent" in data
    assert data["parsed_intent"]["currency"] == "₹"
    assert data["parsed_intent"]["max_price"] <= 70.0

def test_api_products_discovery(setup_engine):
    client = setup_engine
    response = client.get("/products?category=Audio%20%26%20Headphones&page=1&page_size=6")
    assert response.status_code == 200
    data = response.json()
    assert "products" in data
    assert len(data["products"]) == 6
    assert data["total"] > 0
    assert data["total_pages"] > 1

def test_api_categories(setup_engine):
    client = setup_engine
    response = client.get("/categories")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 7
    cats = [c["category"] for c in data]
    assert "Audio & Headphones" in cats

def test_api_sample_users(setup_engine):
    client = setup_engine
    response = client.get("/sample-users")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 5
    cold_users = [u for u in data if u["is_cold"]]
    known_users = [u for u in data if not u["is_cold"]]
    assert len(cold_users) >= 1
    assert len(known_users) >= 4
