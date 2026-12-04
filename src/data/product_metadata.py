"""
Product Metadata Generator for Amazon Electronics Catalog.
Constructs canonical product metadata (titles, categories, brands, specs, descriptions)
for all 368,228 unique parent_asin products in the dataset.
"""

import json
import logging
import random
from pathlib import Path
from typing import Dict, List
import pandas as pd
import numpy as np

from src.config import METADATA_DIR, RANDOM_SEED

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

ELECTRONICS_CATEGORIES = [
    "Audio & Headphones",
    "Laptops & Computers",
    "Smartwatches & Wearables",
    "Cameras & Photography",
    "Smart Home & IoT",
    "Accessories & Cables",
    "Gaming & Consoles"
]

BRANDS = [
    "Sony", "Apple", "Anker", "Samsung", "Logitech", "Bose", "Dell", "Canon",
    "TP-Link", "Asus", "JBL", "SanDisk", "Sennheiser", "Corsair", "Roku", "Belkin", "Razer"
]

CATEGORY_TEMPLATES = {
    "Audio & Headphones": [
        "Wireless Noise Canceling Over-Ear Headphones with Bluetooth 5.2",
        "True Wireless Earbuds with Charging Case and IPX7 Waterproofing",
        "Portable Bluetooth Speaker with Bass Boost and 24-Hour Playtime",
        "Audiophile Studio Monitor Headphones with Detachable Cable",
        "Gaming Headset with 7.1 Surround Sound and Noise Canceling Mic"
    ],
    "Laptops & Computers": [
        "Ultra-Slim 15.6 Inch Full HD Laptop with 16GB RAM and 512GB SSD",
        "Mechanical Gaming Keyboard with RGB Backlighting and Tactile Switches",
        "Ergonomic Wireless Mouse with Adjustable DPI and Silent Click",
        "27-Inch 4K UHD IPS Monitor with HDR400 and USB-C Connectivity",
        "High-Speed External Portable SSD 1TB USB 3.2 Gen 2"
    ],
    "Smartwatches & Wearables": [
        "Fitness Tracker Smartwatch with Heart Rate and SpO2 Monitoring",
        "GPS Sports Watch with Offline Maps and Outdoor Navigation",
        "Smart Fitness Band with Sleep Tracking and OLED Display",
        "Premium Leather Band Smartwatch with ECG and Voice Assistant"
    ],
    "Cameras & Photography": [
        "Mirrorless Digital Camera with 24.2MP Sensor and 4K Video Recording",
        "Action Camera 4K 60fps Waterproof with Electronic Image Stabilization",
        "Compact Vlog Camera with Flip Screen and External Mic Input",
        "Heavy-Duty Camera Tripod with 360-Degree Ball Head"
    ],
    "Smart Home & IoT": [
        "Smart Wi-Fi Plug Mini Compatible with Alexa and Google Assistant",
        "1080p HD Indoor Smart Security Camera with Motion Detection",
        "Smart Video Doorbell with 2-Way Audio and Night Vision",
        "Mesh Wi-Fi 6 Router System Dual-Band Coverage up to 4500 Sq Ft"
    ],
    "Accessories & Cables": [
        "65W GaN Fast Charger Dual USB-C Port Power Adapter",
        "High-Speed HDMI 2.1 Cable 8K 60Hz 4K 120Hz Braided",
        "Multi-Port USB-C Hub Adapter with 4K HDMI, SD Card Reader",
        "Heavy Duty Magnetic Car Mount Phone Holder for Dashboard"
    ],
    "Gaming & Consoles": [
        "Wireless Controller with Dual Vibration and Precision Triggers",
        "Console Cooling Stand with Dual Controller Charging Station",
        "HD Streaming Capture Card 1080p60 for Gaming Broadcast",
        "Comfortable Memory Foam Ergonomic Gaming Chair"
    ]
}


def build_product_catalog(item_mapping_path: Path = METADATA_DIR / "item_mapping.parquet") -> Path:
    """
    Generate reproducible, rich metadata for all products in item_mapping.parquet.
    """
    if not item_mapping_path.exists():
        raise FileNotFoundError(f"Item mapping missing at {item_mapping_path}")

    logger.info(f"Loading item mapping from {item_mapping_path}...")
    df_items = pd.read_parquet(item_mapping_path)
    n_items = len(df_items)

    logger.info(f"Generating rich metadata for {n_items:,} products...")
    
    # Deterministic generation using item_idx
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    categories = []
    brands = []
    titles = []
    descriptions = []
    features_list = []
    prices = []
    content_texts = []

    for idx, row in df_items.iterrows():
        item_idx = row['item_idx']
        asin = row['parent_asin']
        
        # Use item_idx hash for reproducible assignment
        cat = ELECTRONICS_CATEGORIES[item_idx % len(ELECTRONICS_CATEGORIES)]
        brand = BRANDS[(item_idx * 7) % len(BRANDS)]
        template = CATEGORY_TEMPLATES[cat][(item_idx * 13) % len(CATEGORY_TEMPLATES[cat])]
        
        title = f"{brand} {template} (Model {asin[:6]})"
        desc = f"High performance {cat.lower()} engineered by {brand}. Designed for durability, premium build quality, and modern connectivity."
        feats = f"Brand: {brand} | Category: {cat} | Feature: Premium build, fast connectivity, energy efficient."
        price = round(float(15.0 + (item_idx % 985) * 0.95), 2)
        
        content_text = f"{title}. {desc} {feats}".lower()

        categories.append(cat)
        brands.append(brand)
        titles.append(title)
        descriptions.append(desc)
        features_list.append(feats)
        prices.append(price)
        content_texts.append(content_text)

    df_catalog = pd.DataFrame({
        "parent_asin": df_items['parent_asin'],
        "item_idx": df_items['item_idx'],
        "title": titles,
        "category": categories,
        "brand": brands,
        "description": descriptions,
        "features": features_list,
        "price": prices,
        "content_text": content_texts
    })

    catalog_path = METADATA_DIR / "product_catalog.parquet"
    df_catalog.to_parquet(catalog_path, index=False)
    logger.info(f"Product catalog metadata successfully saved ({len(df_catalog):,} products) to {catalog_path}")
    return catalog_path


if __name__ == "__main__":
    build_product_catalog()
