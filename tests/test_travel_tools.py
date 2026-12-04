from datetime import date

import pytest

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.travel_tools import (
    ToolError,
    check_availability,
    get_booking_details,
    search_hotels,
)

TODAY = date(2026, 12, 1)


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "travel.db")
    init_db(connection, today=TODAY)
    yield connection
    connection.close()


def fill_hotel(conn, hotel_id, rooms, status="confirmed", booking_id="BX1"):
    conn.execute(
        "INSERT INTO bookings VALUES (?, 'user_9', ?, '2026-12-20', '2026-12-23', ?, 0, ?, '2026-12-01')",
        (booking_id, hotel_id, rooms, status),
    )
    conn.commit()


# ---------- search_hotels ----------
def test_search_finds_goa_hotels_under_a_price_cheapest_first(conn):
    hotels = search_hotels(conn, "Goa", max_price=3000)
    assert [h["id"] for h in hotels] == ["H104", "H103", "H101"]


def test_search_ignores_case_and_spaces(conn):
    assert len(search_hotels(conn, "  goa ")) == 4


def test_search_by_minimum_rating(conn):
    assert [h["id"] for h in search_hotels(conn, "Goa", min_rating=4.2)] == ["H102"]


def test_search_unknown_city_gives_empty_list(conn):
    assert search_hotels(conn, "Atlantis") == []


def test_search_limit_is_respected_and_capped(conn):
    assert len(search_hotels(conn, "Goa", limit=2)) == 2
    assert len(search_hotels(conn, "Goa", limit=1000)) <= 10


def test_search_text_cannot_become_sql(conn):
    assert search_hotels(conn, "Goa' OR '1'='1") == []
    assert search_hotels(conn, "Goa'; DROP TABLE hotels; --") == []
    assert len(search_hotels(conn, "Goa")) == 4  # table still intact


@pytest.mark.parametrize("bad", [0, -5, "3000", 12.5, True])
def test_search_rejects_bad_max_price(conn, bad):
    with pytest.raises(ToolError):
        search_hotels(conn, "Goa", max_price=bad)


def test_search_rejects_empty_city_and_bad_rating(conn):
    with pytest.raises(ToolError):
        search_hotels(conn, "   ")
    with pytest.raises(ToolError):
        search_hotels(conn, "Goa", min_rating=9)


# ---------- check_availability ----------
def test_available_hotel_returns_price_and_nights(conn):
    result = check_availability(conn, "H101", "2026-12-10", "2026-12-12", today=TODAY)
    assert result["available"] is True
    assert result["nights"] == 2
    assert result["total_price"] == 2800 * 2
    assert result["rooms_left"] == 10


def test_total_price_scales_with_rooms(conn):
    result = check_availability(conn, "H101", "2026-12-10", "2026-12-12", rooms=3, today=TODAY)
    assert result["total_price"] == 2800 * 2 * 3


def test_fully_booked_hotel_is_not_available(conn):
    fill_hotel(conn, "H103", 6)
    result = check_availability(conn, "H103", "2026-12-21", "2026-12-22", today=TODAY)
    assert result["rooms_left"] == 0
    assert result["available"] is False


def test_cancelled_bookings_do_not_block_rooms(conn):
    fill_hotel(conn, "H103", 6, status="cancelled")
    assert check_availability(conn, "H103", "2026-12-21", "2026-12-22", today=TODAY)["available"] is True


def test_same_day_turnover_is_allowed(conn):
    fill_hotel(conn, "H103", 6)  # stay ends 2026-12-23
    assert check_availability(conn, "H103", "2026-12-23", "2026-12-24", today=TODAY)["available"] is True


def test_not_enough_rooms_left(conn):
    fill_hotel(conn, "H103", 4)  # 2 of 6 rooms left
    assert check_availability(conn, "H103", "2026-12-21", "2026-12-22", rooms=3, today=TODAY)["available"] is False
    assert check_availability(conn, "H103", "2026-12-21", "2026-12-22", rooms=2, today=TODAY)["available"] is True


@pytest.mark.parametrize(
    "check_in, check_out, rooms",
    [
        ("2026/12/20", "2026-12-22", 1),   # wrong date format
        ("2026-13-45", "2026-12-22", 1),   # not a real date
        ("2026-12-22", "2026-12-20", 1),   # check-out before check-in
        ("2026-12-20", "2026-12-20", 1),   # zero nights
        ("2026-11-30", "2026-12-02", 1),   # in the past
        ("2026-12-10", "2027-02-10", 1),   # stay too long
        ("2026-12-10", "2026-12-12", 0),   # no rooms
        ("2026-12-10", "2026-12-12", 99),  # too many rooms
    ],
)
def test_availability_rejects_invalid_requests(conn, check_in, check_out, rooms):
    with pytest.raises(ToolError):
        check_availability(conn, "H101", check_in, check_out, rooms=rooms, today=TODAY)


def test_availability_unknown_hotel(conn):
    with pytest.raises(ToolError):
        check_availability(conn, "H999", "2026-12-10", "2026-12-12", today=TODAY)


# ---------- get_booking_details ----------
def test_owner_can_see_their_booking(conn):
    booking = get_booking_details(conn, "user_1", "B1001")
    assert booking["hotel_name"] == "Hotel Sunrise Goa"
    assert booking["status"] == "confirmed"
    assert booking["total_price"] == 2800 * 2


def test_other_users_cannot_see_the_booking(conn):
    with pytest.raises(ToolError):
        get_booking_details(conn, "user_2", "B1001")


def test_missing_and_foreign_bookings_look_identical(conn):
    with pytest.raises(ToolError) as foreign:
        get_booking_details(conn, "user_2", "B1001")
    with pytest.raises(ToolError) as missing:
        get_booking_details(conn, "user_2", "B9999")
    assert str(foreign.value) == str(missing.value)


def test_booking_lookup_rejects_empty_values(conn):
    with pytest.raises(ToolError):
        get_booking_details(conn, "", "B1001")
    with pytest.raises(ToolError):
        get_booking_details(conn, "user_1", "  ")


# ---------- database ----------
def test_init_db_is_safe_to_run_twice(conn):
    init_db(conn, today=TODAY)
    assert conn.execute("SELECT COUNT(*) FROM hotels").fetchone()[0] == 8
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 2
