import sqlite3
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.config import (
    DB_PATH, ELECTRONICS_CATEGORIES, RANDOM_SEED,
    NUM_USERS, NUM_ITEMS, NUM_INTERACTIONS, NUM_REVIEWS
)

# Product catalog templates per category
PRODUCT_TEMPLATES = {
    "Audio & Headphones": [
        ("SonicPro Wireless ANC Headphones", ["noise cancelling", "bluetooth 5.3", "over-ear", "40h battery", "hi-res audio"], 149.99, 299.99),
        ("AeroBuds True Wireless Earbuds", ["tws", "waterproof ipx7", "compact", "touch controls", "fast charging"], 49.99, 119.99),
        ("BassWave Portable Bluetooth Speaker", ["extra bass", "outdoor", "rgb lights", "waterproof", "12h playback"], 39.99, 89.99),
        ("StudioMaster Reference Monitor Headphones", ["open-back", "studio reference", "audiophile", "wired", "detachable cable"], 199.99, 449.99),
        ("SoundBar Ultra 5.1 Surround System", ["dolby atmos", "subwoofer", "hdmi earc", "wireless rear", "4k passthrough"], 249.99, 599.99),
    ],
    "Smartwatches & Wearables": [
        ("PulseFit Pro Smartwatch", ["heart rate monitor", "gps", "sp02", "amoled display", "sleep tracking"], 129.99, 249.99),
        ("Chronos Elite Luxury Smartwatch", ["titanium case", "sapphire glass", "cellular", "ecg", "always-on display"], 299.99, 699.99),
        ("ActiveBand Slim Fitness Tracker", ["lightweight", "7-day battery", "step counter", "swimproof"], 29.99, 69.99),
        ("VibeRing Smart Health Ring", ["continuous tracking", "lightweight", "sleep index", "skin temp"], 179.99, 299.99),
    ],
    "Laptops & Computers": [
        ("ZenBook Pro 15 OLED Laptop", ["intel i7", "16gb ram", "512gb ssd", "oled 4k", "slim aluminum"], 899.99, 1599.99),
        ("GamerX RTX 4070 Gaming Laptop", ["ryzen 9", "32gb ram", "1tb ssd", "rtx 4070", "240hz display"], 1299.99, 2199.99),
        ("CloudBook Ultra 13 Portable", ["snapdragon", "fanless", "20h battery", "1.1kg", "touchscreen"], 599.99, 899.99),
        ("DeskTower Station Creator PC", ["intel i9", "64gb ram", "2tb nvme", "liquid cooling", "workstation"], 1899.99, 3299.99),
    ],
    "Cameras & Photography": [
        ("CineMax 4K Mirrorless Camera", ["full frame", "24mp", "4k 60fps", "in-body stabilization", "dual card slots"], 1199.99, 2299.99),
        ("ActionCam Xtreme 5K", ["waterproof 10m", "5k video", "hyper smooth", "voice control", "dual screen"], 249.99, 449.99),
        ("VlogLite Pocket Camera", ["flip screen", "built-in mic", "1-inch sensor", "fast autofocus"], 499.99, 799.99),
        ("ProSight 85mm F1.4 Prime Lens", ["f/1.4 aperture", "bokeh", "portrait lens", "weather sealed"], 699.99, 1199.99),
    ],
    "Smart Home & IoT": [
        ("OmniHub Smart Display 10", ["alexa/google", "10-inch hd screen", "smart camera", "zigbee hub"], 119.99, 229.99),
        ("GuardCam Outdoor Solar Security", ["2k video", "color night vision", "solar panel", "pir motion"], 79.99, 159.99),
        ("SmartPlug Mini 4-Pack", ["wifi control", "energy monitoring", "schedule timer", "voice control"], 24.99, 49.99),
        ("LuminaRGB Smart LED Strip 10m", ["music sync", "16 million colors", "app control", "cuttable"], 19.99, 44.99),
    ],
    "Accessories & Cables": [
        ("PowerBank Ultra 25000mAh", ["100w pd fast charge", "triple port", "digital status display", "airline safe"], 59.99, 119.99),
        ("GaN Fast Charger 65W Dual USB-C", ["gan tech", "compact fold", "macbook compatible", "safety protection"], 29.99, 49.99),
        ("ArmorCable Braided USB-C to USB-C 2m", ["100w power delivery", "nylon braided", "10000+ bend lifespan"], 12.99, 24.99),
        ("ErgoStand Aluminum Laptop Riser", ["adjustable height", "heat dissipation", "non-slip silicone", "foldable"], 34.99, 59.99),
    ]
}

REVIEW_TEMPLATES = [
    (5, "Absolutely top tier quality! Exceeded my expectations in every aspect. Battery life and build quality are phenomenal."),
    (5, "Fantastic value for money. Easy setup and works flawlessly out of the box. Highly recommended!"),
    (4, "Great product overall. Minor issue with packaging, but the item itself works great and feels premium."),
    (4, "Solid performance and slick design. Features match the description accurately."),
    (3, "Decent performance for the price. Works okay, but software app could use some polishing."),
    (2, "Average product. Has some annoying quirks and battery doesn't last as long as advertised."),
    (1, "Disappointed. Stopped working properly after a few days. Customer support was unhelpful."),
]

def generate_synthetic_data(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)

    # 1. Generate Items
    items = []
    item_id_counter = 101

    for category, templates in PRODUCT_TEMPLATES.items():
        for base_title, tags, min_p, max_p in templates:
            # Create variations to hit NUM_ITEMS
            variations = ["Pro", "Max", "Lite", "Standard", "SE", "v2"]
            for var in variations:
                if item_id_counter > 100 + NUM_ITEMS:
                    break
                title = f"{base_title} ({var})" if var != "Standard" else base_title
                price = round(random.uniform(min_p, max_p), 2)
                tag_sample = list(set(tags + [category.lower().split()[0], var.lower()]))
                tags_str = ", ".join(tag_sample)
                description = f"High performance {title} in {category}. Key features include {tags_str}."
                avg_rating = round(random.uniform(3.2, 4.9), 2)
                num_ratings = random.randint(15, 350)

                items.append({
                    "item_id": item_id_counter,
                    "title": title,
                    "category": category,
                    "price": price,
                    "avg_rating": avg_rating,
                    "num_ratings": num_ratings,
                    "tags": tags_str,
                    "description": description,
                    "created_at": (datetime.now() - timedelta(days=random.randint(10, 300))).strftime("%Y-%m-%d")
                })
                item_id_counter += 1

    items_df = pd.DataFrame(items)

    # 2. Generate Users
    user_segments = ["Tech Enthusiast", "Casual Buyer", "Bargain Hunter", "Audiophile", "Gamer", "Smart Home Fan"]
    users = []
    start_date = datetime.now() - timedelta(days=365)

    for u_id in range(1, NUM_USERS + 1):
        num_pref = random.randint(1, 3)
        pref_cats = ", ".join(random.sample(ELECTRONICS_CATEGORIES, num_pref))
        segment = random.choice(user_segments)
        signup_days = random.randint(1, 350)
        users.append({
            "user_id": u_id,
            "username": f"user_{u_id}",
            "preferred_categories": pref_cats,
            "user_segment": segment,
            "signup_date": (start_date + timedelta(days=signup_days)).strftime("%Y-%m-%d")
        })

    users_df = pd.DataFrame(users)

    # 3. Generate Interactions (ratings, views, carts, purchases)
    interactions = []
    interaction_types = ["rating", "view", "cart", "purchase"]
    weights = [0.5, 0.25, 0.15, 0.10]

    # Add affinity bias so user interactions align somewhat with user preferences
    for _ in range(NUM_INTERACTIONS):
        user = users_df.sample(1).iloc[0]
        u_id = user["user_id"]
        pref_cats = [c.strip() for c in user["preferred_categories"].split(",")]

        # 70% chance to choose item from preferred category
        if random.random() < 0.7:
            cat_items = items_df[items_df["category"].isin(pref_cats)]
            if not cat_items.empty:
                item = cat_items.sample(1).iloc[0]
            else:
                item = items_df.sample(1).iloc[0]
        else:
            item = items_df.sample(1).iloc[0]

        itype = random.choices(interaction_types, weights=weights)[0]
        
        # Ratings concentrated around item's avg_rating with noise
        rating = int(np.clip(np.round(np.random.normal(item["avg_rating"], 0.8)), 1, 5))
        timestamp = (datetime.now() - timedelta(days=random.randint(0, 180), hours=random.randint(0, 23))).strftime("%Y-%m-%d %H:%M:%S")

        interactions.append({
            "user_id": u_id,
            "item_id": item["item_id"],
            "interaction_type": itype,
            "rating": rating if itype in ["rating", "purchase"] else None,
            "timestamp": timestamp
        })

    interactions_df = pd.DataFrame(interactions).drop_duplicates(subset=["user_id", "item_id", "interaction_type"])

    # 4. Generate Reviews
    reviews = []
    rating_interactions = interactions_df[interactions_df["rating"].notnull()].head(NUM_REVIEWS)

    for rev_id, row in enumerate(rating_interactions.itertuples(), start=1):
        r_val = int(row.rating)
        matching_templates = [t for t in REVIEW_TEMPLATES if abs(t[0] - r_val) <= 1]
        _, review_text = random.choice(matching_templates)
        # Simple rule-based sentiment score
        sentiment = (r_val - 3) / 2.0  # -1.0 to 1.0 scale

        reviews.append({
            "review_id": rev_id,
            "user_id": row.user_id,
            "item_id": row.item_id,
            "rating": r_val,
            "review_text": review_text,
            "sentiment_score": round(sentiment, 2),
            "timestamp": row.timestamp
        })

    reviews_df = pd.DataFrame(reviews)

    return items_df, users_df, interactions_df, reviews_df

def init_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create tables
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS items (
        item_id INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        category TEXT NOT NULL,
        price REAL NOT NULL,
        avg_rating REAL NOT NULL,
        num_ratings INTEGER NOT NULL,
        tags TEXT,
        description TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY,
        username TEXT NOT NULL,
        preferred_categories TEXT,
        user_segment TEXT,
        signup_date TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        item_id INTEGER NOT NULL,
        interaction_type TEXT NOT NULL,
        rating INTEGER,
        timestamp TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (user_id),
        FOREIGN KEY (item_id) REFERENCES items (item_id)
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reviews (
        review_id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        item_id INTEGER NOT NULL,
        rating INTEGER NOT NULL,
        review_text TEXT,
        sentiment_score REAL,
        timestamp TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        item_id INTEGER NOT NULL,
        action TEXT NOT NULL, -- 'like', 'dislike', 'rate', 'buy'
        rating INTEGER,
        timestamp TEXT NOT NULL
    )
    """)

    conn.commit()

    # Check if DB is already populated
    cursor.execute("SELECT COUNT(*) FROM items")
    count = cursor.fetchone()[0]
    if count == 0:
        print("Populating database with synthetic data...")
        items_df, users_df, interactions_df, reviews_df = generate_synthetic_data()
        items_df.to_sql("items", conn, if_exists="append", index=False)
        users_df.to_sql("users", conn, if_exists="append", index=False)
        interactions_df.to_sql("interactions", conn, if_exists="append", index=False)
        reviews_df.to_sql("reviews", conn, if_exists="append", index=False)
        print("Database populated successfully!")
    else:
        print(f"Database already contains {count} items.")

    conn.close()

if __name__ == "__main__":
    init_db()
