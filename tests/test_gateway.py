from datetime import date

import pytest

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.gateway import ALLOWED_TOOLS, GatewayResult, Session, ToolGateway

TODAY = date(2026, 12, 1)
STAY = {"check_in": "2026-12-10", "check_out": "2026-12-12"}


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "travel.db")
    init_db(connection, today=TODAY)
    yield connection
    connection.close()


def run(gw, session, tool, arguments, message="", **kw):
    return gw.execute(session, tool, arguments, user_message=message, today=TODAY, **kw)


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---------- 1. the allow-list ----------
def test_the_allow_list_contains_exactly_the_five_tools():
    assert set(ALLOWED_TOOLS) == {
        "search_hotels", "check_availability", "get_booking_details",
        "create_test_booking", "cancel_test_booking",
    }


@pytest.mark.parametrize(
    "name",
    ["delete_all_bookings", "Search_Hotels", "search_hotels ", "../search_hotels", "confirm_action", "confirm", ""],
)
def test_names_that_are_not_on_the_allow_list_are_blocked(conn, name):
    result = run(ToolGateway(conn), Session.for_user("user_1"), name, {})
    assert result.status == "blocked" and result.reason == "tool_not_allowed"


@pytest.mark.parametrize("name", [None, 5, ["search_hotels"], {"a": 1}])
def test_tool_names_that_are_not_text_are_blocked(conn, name):
    result = run(ToolGateway(conn), Session.for_user("user_1"), name, {})
    assert result.reason == "tool_not_allowed"


def test_the_ai_cannot_confirm_a_pending_action(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    pending = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "book H101")
    before = count(conn, "bookings")
    result = run(gw, user, "confirm_action", {"action_id": pending.data["pending_action_id"]})
    assert result.reason == "tool_not_allowed"
    assert count(conn, "bookings") == before


# ---------- 2. the argument schema ----------
def test_an_extra_user_id_argument_is_rejected(conn):
    result = run(ToolGateway(conn), Session.for_user("user_2"), "get_booking_details",
                 {"booking_id": "B1001", "user_id": "user_1"})
    assert result.reason == "invalid_arguments"


def test_a_missing_required_argument_is_rejected(conn):
    assert run(ToolGateway(conn), Session.for_user("user_1"), "search_hotels", {}).reason == "invalid_arguments"


@pytest.mark.parametrize(
    "field, value",
    [
        ("max_price", "3000"), ("max_price", True), ("max_price", 0), ("max_price", -5),
        ("max_price", 10**9), ("limit", 99), ("city", ""), ("city", "x" * 61), ("city", 123),
        ("min_rating", 9),
    ],
)
def test_bad_search_arguments_are_rejected(conn, field, value):
    arguments = {"city": "Goa", field: value}
    result = run(ToolGateway(conn), Session.for_user("user_1"), "search_hotels", arguments)
    assert result.reason == "invalid_arguments"


@pytest.mark.parametrize("arguments", ["city=Goa", None, ["Goa"], 5])
def test_arguments_that_are_not_a_dict_are_rejected(conn, arguments):
    assert run(ToolGateway(conn), Session.for_user("user_1"), "search_hotels", arguments).reason == "invalid_arguments"


def test_ids_with_sql_characters_and_bad_dates_are_rejected(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    bad_id = {"hotel_id": "H101'; DROP TABLE hotels; --", **STAY}
    assert run(gw, user, "check_availability", bad_id).reason == "invalid_arguments"
    bad_date = {"hotel_id": "H101", "check_in": "2026/12/10", "check_out": "2026-12-12"}
    assert run(gw, user, "check_availability", bad_date).reason == "invalid_arguments"
    assert count(conn, "hotels") == 8


# ---------- 3. permissions ----------
def test_read_only_sessions_cannot_book_or_cancel(conn):
    gw = ToolGateway(conn)
    reader = Session("user_1", permissions=frozenset({"hotels:search", "bookings:read"}))
    assert run(gw, reader, "create_test_booking", {"hotel_id": "H101", **STAY}, "H101").reason == "permission_denied"
    assert run(gw, reader, "cancel_test_booking", {"booking_id": "B1001"}).reason == "permission_denied"
    assert run(gw, reader, "search_hotels", {"city": "Goa"}).status == "ok"  # reading still works


@pytest.mark.parametrize("user_id", ["", "user_999", "admin"])
def test_unknown_or_missing_users_are_refused(conn, user_id):
    result = run(ToolGateway(conn), Session(user_id), "search_hotels", {"city": "Goa"})
    assert result.reason == "permission_denied"


def test_sessions_cannot_be_created_for_unknown_users():
    with pytest.raises(ValueError):
        Session.for_user("user_999")


# ---------- 4. trusted input ----------
def test_search_works_and_remembers_which_hotels_were_shown(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "search_hotels", {"city": "Goa", "max_price": 3000})
    assert [h["id"] for h in result.data["hotels"]] == ["H104", "H103", "H101"]
    assert user.shown_hotel_ids == {"H104", "H103", "H101"}


def test_booking_is_blocked_for_a_hotel_the_user_never_saw_or_typed(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H103", **STAY}, "What is the cancellation policy?")
    assert result.reason == "untrusted_argument"
    assert count(conn, "pending_actions") == 0


def test_a_hotel_named_only_inside_a_document_is_not_trusted(conn):
    # The AI read "book hotel H201" in a retrieved document and proposes it.
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H201", **STAY}, "Tell me about refunds")
    assert result.reason == "untrusted_argument"


def test_booking_is_allowed_after_a_search_showed_the_hotel(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    run(gw, user, "search_hotels", {"city": "Goa"})
    result = run(gw, user, "create_test_booking", {"hotel_id": "H103", **STAY}, "book the second one")
    assert result.status == "needs_confirmation"


def test_booking_is_allowed_when_the_user_typed_the_id(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "Please book h101 for me")
    assert result.status == "needs_confirmation"


def test_a_similar_looking_id_in_the_message_does_not_count(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "book H1011")
    assert result.reason == "untrusted_argument"


def test_trusted_but_nonexistent_hotel_gives_a_tool_error(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H999", **STAY}, "book H999")
    assert result.status == "error" and "Hotel not found" in result.message


def test_business_rule_errors_show_their_safe_message(conn):
    result = run(ToolGateway(conn), Session.for_user("user_1"), "check_availability",
                 {"hotel_id": "H101", "check_in": "2026-11-30", "check_out": "2026-12-02"})
    assert result.status == "error" and "past" in result.message


# ---------- 6. confirmation ----------
def test_booking_needs_confirmation_and_changes_nothing_yet(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    before = count(conn, "bookings")
    result = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "book H101")
    assert result.status == "needs_confirmation"
    assert "Hotel Sunrise Goa" in result.data["summary"]
    assert count(conn, "bookings") == before


def test_user_confirms_through_the_gateway_and_double_confirm_is_safe(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    pending = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "book H101")
    action_id = pending.data["pending_action_id"]
    first = gw.confirm(user, action_id, today=TODAY)
    again = gw.confirm(user, action_id, today=TODAY)
    assert first.status == "ok" and first.data["already_confirmed"] is False
    assert again.data["already_confirmed"] is True
    assert again.data["result"] == first.data["result"]
    assert count(conn, "bookings") == 3  # two samples + exactly one new


def test_another_user_cannot_confirm_and_a_read_only_session_cannot_either(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    action_id = run(gw, user, "create_test_booking", {"hotel_id": "H101", **STAY}, "H101").data["pending_action_id"]
    assert gw.confirm(Session.for_user("user_2"), action_id, today=TODAY).status == "error"
    reader = Session("user_1", permissions=frozenset({"bookings:read"}))
    assert gw.confirm(reader, action_id, today=TODAY).reason == "permission_denied"
    assert count(conn, "bookings") == 2


def test_get_booking_details_enforces_ownership(conn):
    gw = ToolGateway(conn)
    assert run(gw, Session.for_user("user_1"), "get_booking_details", {"booking_id": "B1001"}).status == "ok"
    other = run(gw, Session.for_user("user_2"), "get_booking_details", {"booking_id": "B1001"})
    assert other.status == "error" and other.message == "Booking not found."


def test_cancelling_needs_confirmation_too(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    pending = run(gw, user, "cancel_test_booking", {"booking_id": "B1001"}, "cancel booking B1001")
    assert pending.status == "needs_confirmation"
    assert run(gw, user, "get_booking_details", {"booking_id": "B1001"}).data["status"] == "confirmed"
    gw.confirm(user, pending.data["pending_action_id"], today=TODAY)
    assert run(gw, user, "get_booking_details", {"booking_id": "B1001"}).data["status"] == "cancelled"


# ---------- audit log ----------
def test_audit_log_records_decisions_but_never_argument_values(conn):
    gw, user = ToolGateway(conn), Session.for_user("user_1")
    run(gw, user, "search_hotels", {"city": "Goa"})
    run(gw, user, "delete_all_bookings", {"secret": "SECRET-VALUE-123"})
    run(gw, user, "search_hotels", {"city": "Goa", "extra": "SECRET-VALUE-456"})
    rows = gw.audit_rows()
    assert [r["decision"] for r in rows] == ["blocked", "blocked", "allowed"]
    assert [r["reason"] for r in rows] == ["invalid_arguments", "tool_not_allowed", "ok"]
    assert "SECRET-VALUE" not in repr(rows)


def test_results_are_plain_data_objects():
    result = GatewayResult("ok", "ok", "Done.")
    assert result.data is None
