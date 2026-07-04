import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import HISTORY_DB_PATH


class HistoryDatabase:
    def __init__(self, db_path: str = str(HISTORY_DB_PATH)):
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    input_text TEXT NOT NULL,
                    predicted_emotion TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def add_prediction(self, input_text: str, predicted_emotion: str, confidence: float) -> Dict[str, object]:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.cursor()
            cursor.execute(
                "INSERT INTO predictions (input_text, predicted_emotion, confidence, timestamp) VALUES (?, ?, ?, ?)",
                (input_text, predicted_emotion, confidence, timestamp),
            )
            connection.commit()
            prediction_id = cursor.lastrowid
        return {"id": prediction_id, "input_text": input_text, "predicted_emotion": predicted_emotion, "confidence": confidence, "timestamp": timestamp}

    def get_history(self) -> List[Dict[str, object]]:
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            cursor = connection.cursor()
            cursor.execute("SELECT id, input_text, predicted_emotion, confidence, timestamp FROM predictions ORDER BY id DESC")
            rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def clear_history(self) -> None:
        with sqlite3.connect(self.db_path) as connection:
            cursor = connection.cursor()
            cursor.execute("DELETE FROM predictions")
            connection.commit()
