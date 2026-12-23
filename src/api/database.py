import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(os.getenv(
    "TICKET_DB_PATH",
    str(Path(__file__).resolve().parents[2] / "ticket_db.db")
))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY,
                ticket_text TEXT NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                explanation TEXT,
                customer_reply TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tickets_review_status
            ON tickets(review_status)
        """)

def save_ticket(ticket_id, ticket_text, category, confidence,
                explanation, customer_reply):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        conn.execute("""
            INSERT INTO tickets (
                ticket_id, ticket_text, category, confidence,
                explanation, customer_reply, review_status,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?)
        """, (ticket_id, ticket_text, category, confidence,
              explanation, customer_reply, now, now))

def update_review(ticket_id, decision, customer_reply):
    now = datetime.now(timezone.utc).isoformat()
    with connect() as conn:
        cursor = conn.execute("""
            UPDATE tickets
            SET review_status = ?, customer_reply = ?, updated_at = ?
            WHERE ticket_id = ?
        """, (decision, customer_reply, now, ticket_id))
        return cursor.rowcount > 0

def get_tickets():
    with connect() as conn:
        rows = conn.execute("""
            SELECT * FROM tickets ORDER BY created_at DESC
        """).fetchall()
        return [dict(row) for row in rows]


def get_analytics():
    from datetime import date, timedelta

    today = date.today()
    start = today - timedelta(days=6)

    with connect() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM tickets"
        ).fetchone()[0]

        rows = conn.execute("""
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS total
            FROM tickets
            WHERE substr(created_at, 1, 10) >= ?
            GROUP BY day
        """, (start.isoformat(),)).fetchall()

    counts = {row["day"]: row["total"] for row in rows}

    return {
        "total_tickets": total,
        "daily_trends": [
            {
                "date": (start + timedelta(days=i)).isoformat(),
                "tickets": counts.get(
                    (start + timedelta(days=i)).isoformat(), 0
                )
            }
            for i in range(7)
        ]
    }
