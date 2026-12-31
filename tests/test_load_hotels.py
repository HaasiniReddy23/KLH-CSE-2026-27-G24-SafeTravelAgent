from datetime import date, timedelta

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.gateway import Session, ToolGateway
from src.mcp_tools.load_hotels import load
from src.mcp_tools.travel_tools import search_hotels

HOTELS = [{"name": "Test Stay", "city": "Udaipur", "star_rating": 3, "review_score": float("nan")}]


def db():
    conn = connect(":memory:")
    init_db(conn)
    return conn


def test_loaded_hotels_can_be_searched_and_loading_twice_adds_nothing():
    conn = db()
    assert load(conn, HOTELS) == 1
    assert load(conn, HOTELS) == 0
    found = search_hotels(conn, "udaipur")
    assert [h["id"] for h in found] == ["H601"] and found[0]["rating"] == 0


def test_a_loaded_hotel_still_needs_confirmation():
    conn = db()
    load(conn, HOTELS)
    start = date.today() + timedelta(days=10)
    result = ToolGateway(conn).execute(
        Session.for_user("user_1"), "create_test_booking",
        {"hotel_id": "H601", "check_in": start.isoformat(), "check_out": (start + timedelta(days=2)).isoformat()},
        "book H601",
    )
    assert result.status == "needs_confirmation"
