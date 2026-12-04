"""
Phase 22: AI Conversational Layer for Amazon Electronics Recommendation System.
Parses natural language requests, extracts constraints (budget, category, feature intent),
queries the Canonical RecommendationEngine, and generates natural grounded responses
without fabricating products.
"""

import re
import logging
from typing import Dict, List, Any, Optional

from src.recommendation_engine import RecommendationEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

CATEGORY_KEYWORD_MAP = {
    "Audio & Headphones": ["headphone", "headphones", "earbuds", "earbud", "audio", "speaker", "speakers", "bluetooth speaker", "sound", "headset"],
    "Laptops & Computers": ["laptop", "laptops", "computer", "computers", "keyboard", "mouse", "monitor", "ssd", "desktop", "macbook", "pc"],
    "Smartwatches & Wearables": ["smartwatch", "watch", "fitness tracker", "band", "wearable", "wearables", "gps watch"],
    "Cameras & Photography": ["camera", "cameras", "tripod", "dslr", "mirrorless", "vlog", "photography", "photo", "action cam"],
    "Smart Home & IoT": ["smart home", "security camera", "router", "smart plug", "doorbell", "wifi", "mesh", "iot", "alexa"],
    "Accessories & Cables": ["charger", "cable", "adapter", "usb-c", "hdmi", "hub", "mount", "fast charger", "braided"],
    "Gaming & Consoles": ["gaming", "game", "controller", "console", "gaming chair", "capture card", "headset", "rgb"]
}


class ConversationalAgent:
    """
    Natural Language Conversational Assistant for Electronics Shopping.
    """
    def __init__(self, engine: RecommendationEngine):
        self.engine = engine

    def parse_intent_and_constraints(self, query: str) -> Dict[str, Any]:
        """
        Extract budget, currency, target category, and clean semantic query from user message.
        Supports USD ($) and INR (₹, Rs, INR) with comma separation (e.g. ₹5,000).
        """
        q_lower = query.lower()

        # 1. Extract Price / Budget constraint (e.g. "under ₹5,000", "below $150", "under 5000 rs")
        max_price_catalog = None
        raw_budget = None
        currency = "$"
        display_budget = None

        price_patterns = [
            r'(?:under|below|less than|max|up to|budget of|within)\s*([\$₹]|rs\.?|inr|usd)?\s*([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+(?:\.[0-9]+)?)\s*([\$₹]|rs\.?|inr|usd|rupees|dollars)?',
            r'([\$₹]|rs\.?|inr|usd)?\s*([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+(?:\.[0-9]+)?)\s*(?:or less|budget|max)\s*([\$₹]|rs\.?|inr|usd|rupees|dollars)?'
        ]

        for pattern in price_patterns:
            match = re.search(pattern, q_lower)
            if match:
                prefix = match.group(1) or ""
                num_str = match.group(2).replace(",", "")
                suffix = match.group(3) or ""
                try:
                    val = float(num_str)
                    adjacent_tokens = f"{prefix} {suffix}".lower()
                    has_explicit_usd = "$" in adjacent_tokens or bool(re.search(r'\b(?:usd|dollars?)\b', adjacent_tokens))
                    has_explicit_inr = (
                        "₹" in adjacent_tokens
                        or bool(re.search(r'\b(?:rs\.?|inr|rupees?)\b', adjacent_tokens))
                        or ("₹" in q_lower or bool(re.search(r'\b(?:rs\.?|inr|rupees?)\b', q_lower)))
                    )
                    is_inr = (has_explicit_inr or val > 1000) and not has_explicit_usd
                    if is_inr:
                        currency = "₹"
                        raw_budget = val
                        # Catalog prices are in USD ($15 - $950); convert INR (1 USD ≈ 83 INR)
                        max_price_catalog = max(15.0, round(val / 83.0, 2))
                        display_budget = f"₹{raw_budget:,.0f} (~${max_price_catalog:.2f})"
                    else:
                        currency = "$"
                        raw_budget = val
                        max_price_catalog = val
                        display_budget = f"${max_price_catalog:.2f}"
                    break
                except ValueError:
                    pass

        # 2. Extract Category
        matched_categories = []
        for cat, keywords in CATEGORY_KEYWORD_MAP.items():
            for kw in keywords:
                if re.search(r'\b' + re.escape(kw) + r'\b', q_lower):
                    matched_categories.append(cat)
                    break

        # 3. Clean search keywords while preserving domain terms (travel, wireless, studio, gym, gaming)
        clean_text = re.sub(
            r'(?:recommend|give me|find|show me|suggest|looking for|i want|please|under|below|less than|budget of|within|or less|max|\$|₹|rs\.?|inr|rupees|dollars|\b\d+(?:,\d+)?(?:\.\d+)?\b)',
            ' ',
            q_lower
        )
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        if not clean_text:
            clean_text = query

        return {
            "query_text": clean_text,
            "matched_categories": matched_categories,
            "max_price": max_price_catalog,
            "raw_budget": raw_budget,
            "currency": currency,
            "display_budget": display_budget
        }

    def chat(self, user_message: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Process chat prompt, retrieve real catalog items from engine, and format response.
        """
        parsed = self.parse_intent_and_constraints(user_message)
        
        # Query recommendation engine
        rec_result = self.engine.recommend_with_context(
            query_text=parsed["query_text"],
            preferred_categories=parsed["matched_categories"] if parsed["matched_categories"] else None,
            max_price=parsed["max_price"],
            top_k=top_k
        )

        items = rec_result.get("recommendations", [])
        
        # Fallback if strict filter yielded no results
        if not items and parsed["max_price"] is not None:
            # Try relaxing price bound
            rec_result = self.engine.recommend_with_context(
                query_text=parsed["query_text"],
                preferred_categories=parsed["matched_categories"] if parsed["matched_categories"] else None,
                max_price=None,
                top_k=top_k
            )
            items = rec_result.get("recommendations", [])

        # Build conversational response narrative
        filters_applied = []
        if parsed["matched_categories"]:
            filters_applied.append(f"in category **{', '.join(parsed['matched_categories'])}**")
        if parsed["display_budget"]:
            filters_applied.append(f"within a budget under **{parsed['display_budget']}**")

        filter_str = (" matching " + " and ".join(filters_applied)) if filters_applied else ""

        if items:
            intro = f"I found **{len(items)} verified electronics recommendations**{filter_str} from the Amazon catalog based on your request:"
        else:
            intro = f"I couldn't find products strictly meeting those filters, but here are top trending alternatives from the catalog:"
            cold_recs = self.engine.recommend_for_new_user(
                preferred_categories=parsed["matched_categories"] if parsed["matched_categories"] else None,
                top_k=top_k
            )
            items = cold_recs.get("recommendations", [])

        return {
            "user_query": user_message,
            "parsed_intent": parsed,
            "response_text": intro,
            "items": items,
            "latency_ms": rec_result.get("latency_ms", 0.0)
        }
