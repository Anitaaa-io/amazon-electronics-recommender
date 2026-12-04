import urllib.request
import json
import sys

def check_url(url, expected_snippets):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    html = urllib.request.urlopen(req).read().decode('utf-8', errors='ignore')
    for s in expected_snippets:
        if s.lower() not in html.lower():
            raise AssertionError(f"Snippet '{s}' not found in {url}")
    print(f"PASS: {url}")

print("=== 1. Testing Frontend HTML Routes on Port 3000 ===")
check_url('http://localhost:3000/', ['Next-Generation', 'Trending Across Amazon Electronics', 'Test Real Shopper Personas'])
check_url('http://localhost:3000/discover', ['Discover Electronics', 'Verified Amazon Electronics Catalog'])
check_url('http://localhost:3000/recommend', ['Recommended For You', 'Select Demo Shopper Persona'])
check_url('http://localhost:3000/trending', ['Trending Electronics', 'Catalog Velocity'])
check_url('http://localhost:3000/similar', ['Item-to-Item Similarity Engine'])
check_url('http://localhost:3000/assistant', ['AI Shopping Assistant', 'Natural Language Shopping'])
check_url('http://localhost:3000/about', ['Technical Architecture', 'Multi-Stage Inference Pipeline'])
check_url('http://localhost:3000/product/0', ['Amazon', 'Recs'])

print("\n=== 2. Testing FastAPI Engine Endpoints on Port 8000 ===")
# Health
h = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/health').read().decode())
assert h['engine_ready'] == True
print(f"PASS: /health (Catalog: {h['total_catalog_items']:,} items, Users: {h['known_users']:,})")

# Known User Recommendations
rec100 = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/recommend/100?top_k=5').read().decode())
assert len(rec100['recommendations']) == 5
assert 'explanation_text' in rec100['recommendations'][0]
print(f"PASS: /recommend/100 (Strategy: {rec100['strategy']}, Latency: {rec100['latency_ms']}ms)")

# Cold Start Recommendations
rec_cold = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/recommend/COLD_NEW_USER?top_k=5').read().decode())
assert rec_cold['is_cold_user'] == True
print(f"PASS: /recommend/COLD_NEW_USER (Strategy: {rec_cold['strategy']})")

# Similar Items
sim = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/similar/0?top_k=4').read().decode())
assert len(sim['similar_items']) == 4
print(f"PASS: /similar/0 (Strategy: {sim['strategy']}, Found: {len(sim['similar_items'])})")

# Factual Explanation
exp = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/explanation/100/0').read().decode())
assert 'contributing_signals' in exp
print(f"PASS: /explanation/100/0 (Primary driver: {exp['primary_driver']}, Signals: {list(exp['contributing_signals'].keys())})")

# AI Chat with INR budget query
chat_req = urllib.request.Request(
    'http://127.0.0.1:8000/chat',
    data=json.dumps({'message': 'Recommend wireless headphones under 5000 rs for travel', 'top_k': 3}).encode(),
    headers={'Content-Type': 'application/json'}
)
chat_res = json.loads(urllib.request.urlopen(chat_req).read().decode())
assert len(chat_res['items']) > 0
print(f"PASS: /chat (Items: {len(chat_res['items'])}, Matched: {chat_res['parsed_intent']['matched_categories']})")

# Products Catalog Filter
prod = json.loads(urllib.request.urlopen('http://127.0.0.1:8000/products?query=Sony&category=Audio%20%26%20Headphones&page=1&page_size=3').read().decode())
assert prod['total'] > 0
print(f"PASS: /products (Total Sony audio products: {prod['total']})")

print("\n>>> ALL TESTS PASSED SUCCESSFULLY! <<<")
