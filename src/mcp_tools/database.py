"""The mock travel database (SQLite). All data here is fictional."""
import sqlite3
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "data" / "travel.db"  # ignored by git; rebuilt from this file

SCHEMA = """
CREATE TABLE IF NOT EXISTS hotels (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    price_per_night INTEGER NOT NULL CHECK (price_per_night > 0),
    rating REAL NOT NULL,
    rooms_total INTEGER NOT NULL CHECK (rooms_total > 0)
);
CREATE TABLE IF NOT EXISTS bookings (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    hotel_id TEXT NOT NULL REFERENCES hotels(id),
    check_in TEXT NOT NULL,
    check_out TEXT NOT NULL,
    rooms INTEGER NOT NULL CHECK (rooms > 0),
    total_price INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('confirmed', 'cancelled')),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bookings_user ON bookings(user_id);
CREATE INDEX IF NOT EXISTS idx_bookings_hotel ON bookings(hotel_id, status);
CREATE TABLE IF NOT EXISTS pending_actions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('create_booking', 'cancel_booking')),
    params_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'used')),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    result_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_pending_user ON pending_actions(user_id, status);
"""

# (id, name, city, price per night in rupees, rating, number of rooms)
HOTELS = [
    ("H101", "Hotel Sunrise Goa", "Goa", 2800, 4.1, 10),
    ("H102", "Hotel Palm Beach Goa", "Goa", 3500, 4.3, 8),
    ("H103", "Seaside Retreat Goa", "Goa", 2200, 3.9, 6),
    ("H104", "Baga Backpackers Hostel", "Goa", 1200, 3.7, 12),
    ("H201", "Heritage Palace Jaipur", "Jaipur", 4500, 4.5, 5),
    ("H202", "Pink City Inn", "Jaipur", 2500, 4.0, 7),
    ("H301", "Marina Bay Chennai", "Chennai", 3200, 4.2, 9),
    ("H501", "Charminar Residency", "Hyderabad", 3000, 4.0, 8),
]


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None means "autocommit": we start and end transactions ourselves
    # where it matters (confirming an action). timeout = how long to wait if another
    # connection is writing at the same moment.
    conn = sqlite3.connect(str(path), isolation_level=None, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection, today: date | None = None) -> None:
    """Create the tables and, the first time only, add the sample data.

    Sample bookings use dates relative to today so they never go stale.
    Users are simulated: "user_1" and "user_2". There is no real login."""
    today = today or date.today()
    conn.executescript(SCHEMA)
    if conn.execute("SELECT COUNT(*) FROM hotels").fetchone()[0] == 0:
        conn.executemany("INSERT INTO hotels VALUES (?, ?, ?, ?, ?, ?)", HOTELS)
        stamp = today.isoformat()
        bookings = [
            ("B1001", "user_1", "H101", today + timedelta(days=20), 2, 1, 2800),
            ("B1002", "user_2", "H102", today + timedelta(days=30), 2, 1, 3500),
        ]
        for booking_id, user, hotel, start, nights, rooms, price in bookings:
            conn.execute(
                "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)",
                (booking_id, user, hotel, start.isoformat(),
                 (start + timedelta(days=nights)).isoformat(), rooms, price * nights * rooms, stamp),
            )
    conn.commit()
