import sqlite3
import pandas as pd
from datetime import datetime
from src.config import DB_PATH
from src.data_generator import init_db

class DatabaseManager:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        # Ensure DB tables exist
        init_db(self.db_path)

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def get_items(self) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query("SELECT * FROM items", conn)

    def get_users(self) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query("SELECT * FROM users", conn)

    def get_interactions(self) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query("SELECT * FROM interactions", conn)

    def get_reviews(self) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query("SELECT * FROM reviews", conn)

    def get_user_feedback(self) -> pd.DataFrame:
        with self.get_connection() as conn:
            return pd.read_sql_query("SELECT * FROM user_feedback", conn)

    def log_feedback(self, user_id: int, item_id: int, action: str, rating: int = None):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO user_feedback (user_id, item_id, action, rating, timestamp) VALUES (?, ?, ?, ?, ?)",
                (user_id, item_id, action, rating, timestamp)
            )
            # Also log into interactions if action is rating or buy
            if action in ["rate", "buy", "like"]:
                itype = "rating" if action == "rate" else ("purchase" if action == "buy" else "view")
                cursor.execute(
                    "INSERT INTO interactions (user_id, item_id, interaction_type, rating, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (user_id, item_id, itype, rating or 5, timestamp)
                )
            conn.commit()
        return True

    def get_eda_stats(self):
        with self.get_connection() as conn:
            c = conn.cursor()
            num_users = c.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            num_items = c.execute("SELECT COUNT(*) FROM items").fetchone()[0]
            num_interactions = c.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
            num_reviews = c.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
            avg_rating = c.execute("SELECT AVG(avg_rating) FROM items").fetchone()[0]
            
            categories = pd.read_sql_query(
                "SELECT category, COUNT(*) as count FROM items GROUP BY category", conn
            ).to_dict(orient="records")

            return {
                "num_users": num_users,
                "num_items": num_items,
                "num_interactions": num_interactions,
                "num_reviews": num_reviews,
                "avg_rating": round(avg_rating or 0.0, 2),
                "categories": categories
            }
