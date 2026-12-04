"""
Phase 23: Advanced Feature - Live Session Feedback & Dynamic Profile Updating.
Records real-time clicks, likes, and purchases to adapt recommendation sessions dynamically.
"""

import sqlite3
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional

from src.config import FEEDBACK_DB_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class FeedbackManager:
    """
    Manages user session interactions and real-time preference updates.
    """
    def __init__(self, db_path: Path = FEEDBACK_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                item_idx INTEGER NOT NULL,
                action TEXT NOT NULL,
                rating INTEGER,
                timestamp TEXT NOT NULL
            )
            """)
            # Ensure rating column exists on older DB files
            cols = [row[1] for row in cursor.execute("PRAGMA table_info(feedback)").fetchall()]
            if "rating" not in cols:
                cursor.execute("ALTER TABLE feedback ADD COLUMN rating INTEGER")
            conn.commit()

    def record_feedback(self, user_id: str, item_idx: int, action: str = "like", rating: Optional[int] = None):
        """Record real-time user action (like, click, purchase, rate)."""
        ts = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO feedback (user_id, item_idx, action, rating, timestamp) VALUES (?, ?, ?, ?, ?)",
                (str(user_id), int(item_idx), str(action), rating, ts)
            )
            conn.commit()
        logger.info(f"Recorded feedback: User {user_id} -> Item {item_idx} ({action})")

    def get_session_history(self, user_id: str) -> List[int]:
        """Retrieve recent session interactions for dynamic reranking."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT item_idx FROM feedback WHERE user_id = ? ORDER BY id DESC LIMIT 20",
                (str(user_id),)
            )
            rows = cursor.fetchall()
            return [r[0] for r in rows]
