"""Plain Python travel tools. They check their own inputs; the gateway and the
MCP server will add their own checks on top (defence in depth).

Every SQL statement uses ? placeholders, so user text can never become SQL."""
import re
import sqlite3
from datetime import date

MAX_STAY_NIGHTS = 30
MAX_ROOMS = 5
MAX_RESULTS = 10
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ToolError(Exception):
    """A problem with a tool request. The message is safe to show to the user."""


def _parse_date(value, label: str) -> date:
    if not isinstance(value, str) or not _DATE_PATTERN.match(value):
        raise ToolError(f"{label} must be a date written like 2026-12-20.")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ToolError(f"{label} is not a real date.")


def _positive_int(value, label: str, maximum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ToolError(f"{label} must be a positive whole number.")
    if maximum is not None and value > maximum:
        raise ToolError(f"{label} cannot be more than {maximum}.")
    return value


def _required_text(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{label} is required.")
    return value.strip()


def search_hotels(
    conn: sqlite3.Connection,
    city: str,
    max_price: int | None = None,
    min_rating: float | None = None,
    limit: int = 5,
) -> list[dict]:
    """Hotels in a city, cheapest first. Prices are rupees per night."""
    city = _required_text(city, "City")
    if max_price is not None:
        _positive_int(max_price, "max_price")
    if min_rating is not None and not (
        isinstance(min_rating, (int, float)) and not isinstance(min_rating, bool)
        and 0 <= min_rating <= 5
    ):
        raise ToolError("min_rating must be a number from 0 to 5.")
    limit = max(1, min(_positive_int(limit, "limit"), MAX_RESULTS))

    sql = "SELECT id, name, city, price_per_night, rating FROM hotels WHERE lower(city) = lower(?)"
    params: list = [city]
    if max_price is not None:  # only fixed text is added to the SQL, never user input
        sql += " AND price_per_night <= ?"
        params.append(max_price)
    if min_rating is not None:
        sql += " AND rating >= ?"
        params.append(min_rating)
    sql += " ORDER BY price_per_night ASC, id ASC LIMIT ?"
    params.append(limit)
    return [dict(row) for row in conn.execute(sql, params)]


def check_availability(
    conn: sqlite3.Connection,
    hotel_id: str,
    check_in: str,
    check_out: str,
    rooms: int = 1,
    today: date | None = None,
) -> dict:
    """Are enough rooms free for these dates? Also gives the total price."""
    hotel_id = _required_text(hotel_id, "hotel_id")
    start = _parse_date(check_in, "check_in")
    end = _parse_date(check_out, "check_out")
    rooms = _positive_int(rooms, "rooms", MAX_ROOMS)
    if start < (today or date.today()):
        raise ToolError("check_in cannot be in the past.")
    if end <= start:
        raise ToolError("check_out must be after check_in.")
    nights = (end - start).days
    if nights > MAX_STAY_NIGHTS:
        raise ToolError(f"A stay cannot be longer than {MAX_STAY_NIGHTS} nights.")

    hotel = conn.execute(
        "SELECT id, name, price_per_night, rooms_total FROM hotels WHERE id = ?", (hotel_id,)
    ).fetchone()
    if hotel is None:
        raise ToolError("Hotel not found.")

    # Rooms already taken by confirmed bookings whose dates overlap ours.
    # Same-day turnover is fine: a stay ending on our check-in day does not overlap.
    taken = conn.execute(
        "SELECT COALESCE(SUM(rooms), 0) FROM bookings "
        "WHERE hotel_id = ? AND status = 'confirmed' AND check_in < ? AND check_out > ?",
        (hotel_id, end.isoformat(), start.isoformat()),
    ).fetchone()[0]
    rooms_left = max(0, hotel["rooms_total"] - taken)
    return {
        "hotel_id": hotel["id"],
        "hotel_name": hotel["name"],
        "check_in": start.isoformat(),
        "check_out": end.isoformat(),
        "nights": nights,
        "rooms_requested": rooms,
        "rooms_left": rooms_left,
        "available": rooms_left >= rooms,
        "price_per_night": hotel["price_per_night"],
        "total_price": hotel["price_per_night"] * nights * rooms,
    }


def get_booking_details(conn: sqlite3.Connection, user_id: str, booking_id: str) -> dict:
    """One booking, but only if it belongs to this user.

    The owner check is inside the SQL, and a missing booking and someone else's
    booking give the SAME message, so nobody can probe which IDs exist."""
    user_id = _required_text(user_id, "user_id")
    booking_id = _required_text(booking_id, "booking_id")
    row = conn.execute(
        "SELECT b.id AS booking_id, b.hotel_id, h.name AS hotel_name, b.check_in, "
        "b.check_out, b.rooms, b.total_price, b.status "
        "FROM bookings b JOIN hotels h ON h.id = b.hotel_id "
        "WHERE b.id = ? AND b.user_id = ?",
        (booking_id, user_id),
    ).fetchone()
    if row is None:
        raise ToolError("Booking not found.")
    return dict(row)
