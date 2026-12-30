import os
import sqlite3
from contextlib import closing

DB_PATH = os.getenv("DB_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "postcare.db"))


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS checkins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            checkin_date TEXT DEFAULT CURRENT_TIMESTAMP,
            pain_lvl INTEGER,
            symptomps TEXT,
            medication_taken INTEGER,
            weight REAL,
            missed_reason TEXT
        )"""
    )
    return conn


def save_checkin(patient_id, pain_lvl, symptomps, medication_taken, weight, missed_reason):
    with closing(get_connection()) as conn:
        conn.execute(
            """INSERT INTO checkins (patient_id, pain_lvl, symptomps, medication_taken, weight, missed_reason)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (patient_id, pain_lvl, symptomps, medication_taken, weight, missed_reason),
        )
        conn.commit()


def fetch_history(patient_id):
    with closing(get_connection()) as conn:
        rows = conn.execute(
            """SELECT pain_lvl, symptomps, medication_taken, weight, missed_reason
            FROM checkins WHERE patient_id = ? ORDER BY id""",
            (patient_id,),
        ).fetchall()
    history = []
    for row in rows:
        item = dict(row)
        item["medication_taken"] = bool(item["medication_taken"])  # SQLite stores True/False as 1/0
        history.append(item)
    return history
