"""Add the selected Kaggle hotels to the booking database, so they can be searched and booked.

  python -m src.mcp_tools.load_hotels path/to/indian_hotels_with_policies.json

PRICES AND ROOM COUNTS ARE MADE UP (the dataset has none). A missing review score is
stored as 0 and shown as "not given". Safe to run twice. To undo: delete data/travel.db.
"""
import json
import sqlite3
import sys
import zlib
from pathlib import Path

from src.mcp_tools.database import DB_PATH, connect, init_db

FIRST_ID = 601  # our own 8 sample hotels use H101 to H501


def sample_price(name: str, stars: int) -> int:
    """A made-up but repeatable price: higher stars cost more."""
    return 900 + 700 * max(1, min(stars, 5)) + 100 * (zlib.crc32(name.encode("utf-8")) % 8)


def load(conn: sqlite3.Connection, hotels: list[dict]) -> int:
    added = 0
    for number, hotel in enumerate(hotels, start=FIRST_ID):
        name, city = " ".join(hotel["name"].split()), " ".join(hotel["city"].split())
        score = hotel.get("review_score")
        score = score if isinstance(score, (int, float)) and 0 < score <= 5 else 0
        stars = hotel.get("star_rating")
        stars = int(stars) if isinstance(stars, (int, float)) and stars == stars else 1
        cursor = conn.execute(
            "INSERT OR IGNORE INTO hotels VALUES (?, ?, ?, ?, ?, ?)",
            (f"H{number}", name, city, sample_price(name, stars), score, 5),
        )
        added += cursor.rowcount
    conn.commit()
    return added


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    conn = connect(DB_PATH)
    init_db(conn)
    print(f"Added {load(conn, data)} hotels with SAMPLE prices to {DB_PATH}")
