import threading
from datetime import date, datetime, timedelta

import pytest

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.pending_actions import (
    MAX_ACTIVE_PENDING,
    PENDING_MINUTES,
    confirm_action,
    request_booking,
    request_cancellation,
)
from src.mcp_tools.travel_tools import ToolError, check_availability, get_booking_details

TODAY = date(2026, 12, 1)
NOW = datetime(2026, 12, 1, 10, 0, 0)
STAY = ("2026-12-10", "2026-12-12")


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "travel.db")
    init_db(connection, today=TODAY)
    yield connection
    connection.close()


def count_bookings(conn):
    return conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0]


def book(conn, user="user_1", hotel="H101", dates=STAY, rooms=1):
    return request_booking(conn, user, hotel, *dates, rooms=rooms, today=TODAY, now=NOW)


# ---------- requesting does not change anything ----------
def test_request_booking_only_creates_a_pending_action(conn):
    before = count_bookings(conn)
    pending = book(conn)
    assert pending["requires_confirmation"] is True
    assert count_bookings(conn) == before


def test_summary_shows_hotel_price_and_test_notice(conn):
    summary = book(conn)["summary"]
    assert "Hotel Sunrise Goa" in summary
    assert "5,600" in summary
    assert "no real payment" in summary


def test_pending_action_expires_in_five_minutes(conn):
    pending = book(conn)
    assert pending["expires_at"] == (NOW + timedelta(minutes=PENDING_MINUTES)).strftime("%Y-%m-%dT%H:%M:%S")


def test_request_booking_rejects_unavailable_or_invalid_requests(conn):
    conn.execute(
        "INSERT INTO bookings VALUES ('BX1', 'user_9', 'H103', '2026-12-09', '2026-12-13', 6, 0, 'confirmed', '2026-12-01')"
    )
    with pytest.raises(ToolError):
        book(conn, hotel="H103")  # sold out
    with pytest.raises(ToolError):
        book(conn, dates=("2026-12-12", "2026-12-10"))  # check-out before check-in


def test_too_many_unconfirmed_requests_are_refused(conn):
    for _ in range(MAX_ACTIVE_PENDING):
        book(conn)
    with pytest.raises(ToolError):
        book(conn)


# ---------- confirming a booking ----------
def test_confirm_creates_the_booking_for_the_right_user(conn):
    pending = book(conn)
    result = confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    assert result["status"] == "confirmed"
    assert result["already_confirmed"] is False
    booking = get_booking_details(conn, "user_1", result["result"]["booking_id"])
    assert booking["hotel_id"] == "H101" and booking["total_price"] == 5600
    with pytest.raises(ToolError):  # and nobody else can see it
        get_booking_details(conn, "user_2", result["result"]["booking_id"])


def test_confirming_twice_gives_the_same_booking_and_no_duplicate(conn):
    pending = book(conn)
    first = confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    total_after_first = count_bookings(conn)
    second = confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    assert second["already_confirmed"] is True
    assert second["result"] == first["result"]
    assert count_bookings(conn) == total_after_first


def test_other_users_cannot_confirm_and_get_the_same_message_as_a_wrong_id(conn):
    pending = book(conn)
    with pytest.raises(ToolError) as foreign:
        confirm_action(conn, "user_2", pending["pending_action_id"], now=NOW, today=TODAY)
    with pytest.raises(ToolError) as unknown:
        confirm_action(conn, "user_2", "no-such-id", now=NOW, today=TODAY)
    assert str(foreign.value) == str(unknown.value)
    # the owner can still confirm: the failed attempt did not use it up
    assert confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)["status"] == "confirmed"


def test_confirmation_works_just_before_expiry_and_fails_after(conn):
    pending = book(conn)
    late = NOW + timedelta(minutes=PENDING_MINUTES, seconds=1)
    with pytest.raises(ToolError) as info:
        confirm_action(conn, "user_1", pending["pending_action_id"], now=late, today=TODAY)
    assert "expired" in str(info.value)
    assert count_bookings(conn) == 2  # still only the two sample bookings
    fresh = book(conn)
    ok = confirm_action(conn, "user_1", fresh["pending_action_id"], now=NOW + timedelta(minutes=4), today=TODAY)
    assert ok["status"] == "confirmed"


def test_changed_price_blocks_the_booking_and_keeps_it_pending(conn):
    pending = book(conn)
    conn.execute("UPDATE hotels SET price_per_night = 9999 WHERE id = 'H101'")
    with pytest.raises(ToolError):
        confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    assert count_bookings(conn) == 2
    status = conn.execute("SELECT status FROM pending_actions WHERE id = ?", (pending["pending_action_id"],)).fetchone()[0]
    assert status == "pending"  # the failed attempt was rolled back completely


def test_last_room_cannot_be_booked_twice(conn):
    conn.execute(
        "INSERT INTO bookings VALUES ('BX1', 'user_9', 'H103', '2026-12-09', '2026-12-13', 5, 0, 'confirmed', '2026-12-01')"
    )
    first = book(conn, user="user_1", hotel="H103")   # both see 1 room left
    second = book(conn, user="user_2", hotel="H103")
    assert confirm_action(conn, "user_1", first["pending_action_id"], now=NOW, today=TODAY)["status"] == "confirmed"
    with pytest.raises(ToolError):
        confirm_action(conn, "user_2", second["pending_action_id"], now=NOW, today=TODAY)
    assert check_availability(conn, "H103", *STAY, today=TODAY)["rooms_left"] == 0


def test_simultaneous_confirmations_create_exactly_one_booking(tmp_path):
    path = tmp_path / "race.db"
    setup = connect(path)
    init_db(setup, today=TODAY)
    pending = book(setup)
    results, errors = [], []

    def worker():
        own = connect(path)  # every thread has its own connection, like separate requests
        try:
            results.append(confirm_action(own, "user_1", pending["pending_action_id"], now=NOW, today=TODAY))
        except Exception as error:  # noqa: BLE001
            errors.append(error)
        finally:
            own.close()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert sum(1 for r in results if not r["already_confirmed"]) == 1  # exactly one winner
    assert len({r["result"]["booking_id"] for r in results}) == 1      # everyone sees the same booking
    new_bookings = setup.execute(
        "SELECT COUNT(*) FROM bookings WHERE user_id = 'user_1' AND check_in = '2026-12-10'"
    ).fetchone()[0]
    assert new_bookings == 1
    setup.close()


# ---------- cancelling ----------
def test_cancellation_changes_nothing_until_confirmed(conn):
    pending = request_cancellation(conn, "user_1", "B1001", today=TODAY, now=NOW)
    assert "B1001" in pending["summary"] and "cancellation policy" in pending["summary"]
    assert get_booking_details(conn, "user_1", "B1001")["status"] == "confirmed"


def test_confirmed_cancellation_cancels_and_frees_the_rooms(conn):
    start = date.fromisoformat(get_booking_details(conn, "user_1", "B1001")["check_in"])
    stay = (start.isoformat(), (start + timedelta(days=2)).isoformat())
    before = check_availability(conn, "H101", *stay, today=TODAY)["rooms_left"]
    pending = request_cancellation(conn, "user_1", "B1001", today=TODAY, now=NOW)
    result = confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    assert result["result"]["status"] == "cancelled"
    assert get_booking_details(conn, "user_1", "B1001")["status"] == "cancelled"
    assert check_availability(conn, "H101", *stay, today=TODAY)["rooms_left"] == before + 1


def test_cannot_cancel_someone_elses_or_a_missing_booking(conn):
    with pytest.raises(ToolError) as foreign:
        request_cancellation(conn, "user_2", "B1001", today=TODAY, now=NOW)
    with pytest.raises(ToolError) as missing:
        request_cancellation(conn, "user_2", "B9999", today=TODAY, now=NOW)
    assert str(foreign.value) == str(missing.value)


def test_cannot_cancel_twice(conn):
    pending = request_cancellation(conn, "user_1", "B1001", today=TODAY, now=NOW)
    confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=TODAY)
    with pytest.raises(ToolError):
        request_cancellation(conn, "user_1", "B1001", today=TODAY, now=NOW)


def test_cannot_cancel_on_or_after_the_check_in_date(conn):
    check_in = date.fromisoformat(get_booking_details(conn, "user_1", "B1001")["check_in"])
    with pytest.raises(ToolError):
        request_cancellation(conn, "user_1", "B1001", today=check_in, now=NOW)


def test_cancellation_is_rechecked_at_confirmation(conn):
    pending = request_cancellation(conn, "user_1", "B1001", today=TODAY, now=NOW)
    check_in = date.fromisoformat(get_booking_details(conn, "user_1", "B1001")["check_in"])
    with pytest.raises(ToolError):  # the check-in date arrived before the user confirmed
        confirm_action(conn, "user_1", pending["pending_action_id"], now=NOW, today=check_in)
    assert get_booking_details(conn, "user_1", "B1001")["status"] == "confirmed"
