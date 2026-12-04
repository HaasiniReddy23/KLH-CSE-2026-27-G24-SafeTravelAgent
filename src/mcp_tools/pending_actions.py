"""Booking and cancelling happen in two steps: REQUEST, then CONFIRM.

Request : checks everything, saves a "pending action" in the database and returns a
          summary for the user. Nothing about the booking changes yet.
Confirm : a separate call with the pending action's ID. It can succeed only once,
          only for the user it was made for, only before it expires, and it runs
          exactly the details that were saved (the confirm call cannot change them).

The user ID always comes from the server's session, never from the LLM."""
import json
import secrets
import sqlite3
from datetime import date, datetime, timedelta, timezone

from src.mcp_tools.travel_tools import ToolError, _required_text, check_availability

PENDING_MINUTES = 5
MAX_ACTIVE_PENDING = 5


def _stamp(moment: datetime | None) -> str:
    moment = moment or datetime.now(timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S")  # sorts correctly as plain text


# ------------------------------------------------------------------ step 1: request
def _create_pending(conn, user_id, action, params, summary, now) -> dict:
    moment = now or datetime.now(timezone.utc)
    active = conn.execute(
        "SELECT COUNT(*) FROM pending_actions "
        "WHERE user_id = ? AND status = 'pending' AND expires_at > ?",
        (user_id, _stamp(moment)),
    ).fetchone()[0]
    if active >= MAX_ACTIVE_PENDING:
        raise ToolError("Too many unconfirmed requests. Please confirm one or wait for them to expire.")
    action_id = secrets.token_urlsafe(16)  # unguessable
    expires_at = _stamp(moment + timedelta(minutes=PENDING_MINUTES))
    conn.execute(
        "INSERT INTO pending_actions "
        "(id, user_id, action, params_json, summary, status, created_at, expires_at) "
        "VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)",
        (action_id, user_id, action, json.dumps(params, sort_keys=True), summary,
         _stamp(moment), expires_at),
    )
    return {
        "pending_action_id": action_id,
        "summary": summary,
        "expires_at": expires_at,
        "requires_confirmation": True,
    }


def request_booking(
    conn: sqlite3.Connection,
    user_id: str,
    hotel_id: str,
    check_in: str,
    check_out: str,
    rooms: int = 1,
    today: date | None = None,
    now: datetime | None = None,
) -> dict:
    user_id = _required_text(user_id, "user_id")
    quote = check_availability(conn, hotel_id, check_in, check_out, rooms, today=today)
    if not quote["available"]:
        raise ToolError("Not enough rooms are available for those dates.")
    # The price comes from OUR database, never from the user or the LLM.
    params = {
        "hotel_id": quote["hotel_id"],
        "check_in": quote["check_in"],
        "check_out": quote["check_out"],
        "rooms": quote["rooms_requested"],
        "total_price": quote["total_price"],
    }
    summary = (
        f"Book {quote['rooms_requested']} room(s) at {quote['hotel_name']} from "
        f"{quote['check_in']} to {quote['check_out']} ({quote['nights']} nights) for "
        f"Rs. {quote['total_price']:,} in total. This is a test booking: no real payment is taken."
    )
    return _create_pending(conn, user_id, "create_booking", params, summary, now)


def request_cancellation(
    conn: sqlite3.Connection,
    user_id: str,
    booking_id: str,
    today: date | None = None,
    now: datetime | None = None,
) -> dict:
    user_id = _required_text(user_id, "user_id")
    booking_id = _required_text(booking_id, "booking_id")
    row = conn.execute(
        "SELECT b.id, b.status, b.check_in, b.check_out, h.name AS hotel_name "
        "FROM bookings b JOIN hotels h ON h.id = b.hotel_id "
        "WHERE b.id = ? AND b.user_id = ?",
        (booking_id, user_id),
    ).fetchone()
    if row is None:
        raise ToolError("Booking not found.")  # same message for missing and someone else's
    if row["status"] != "confirmed":
        raise ToolError("This booking is already cancelled.")
    if date.fromisoformat(row["check_in"]) <= (today or date.today()):
        raise ToolError("Bookings can only be cancelled before the check-in date.")
    summary = (
        f"Cancel booking {row['id']} at {row['hotel_name']} "
        f"({row['check_in']} to {row['check_out']}). "
        "Any refund follows the hotel's own cancellation policy."
    )
    return _create_pending(conn, user_id, "cancel_booking", {"booking_id": row["id"]}, summary, now)


# ------------------------------------------------------------------ step 2: confirm
def _next_booking_id(conn) -> str:
    number = conn.execute(
        "SELECT COALESCE(MAX(CAST(SUBSTR(id, 2) AS INTEGER)), 1000) + 1 FROM bookings"
    ).fetchone()[0]
    return f"B{number}"


def _run_create_booking(conn, user_id, params, today, stamp) -> dict:
    # Everything is checked again now: rooms may have been taken, prices may have changed.
    quote = check_availability(
        conn, params["hotel_id"], params["check_in"], params["check_out"], params["rooms"], today=today
    )
    if quote["total_price"] != params["total_price"]:
        raise ToolError("The price has changed since your request. Please start again.")
    if not quote["available"]:
        raise ToolError("Those rooms are no longer available.")
    booking_id = _next_booking_id(conn)
    conn.execute(
        "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, 'confirmed', ?)",
        (booking_id, user_id, params["hotel_id"], params["check_in"], params["check_out"],
         params["rooms"], params["total_price"], stamp),
    )
    return {
        "booking_id": booking_id,
        "hotel_id": params["hotel_id"],
        "check_in": params["check_in"],
        "check_out": params["check_out"],
        "rooms": params["rooms"],
        "total_price": params["total_price"],
        "status": "confirmed",
    }


def _run_cancel_booking(conn, user_id, params, today, stamp) -> dict:
    row = conn.execute(
        "SELECT check_in FROM bookings WHERE id = ? AND user_id = ? AND status = 'confirmed'",
        (params["booking_id"], user_id),
    ).fetchone()
    if row is None:
        raise ToolError("Booking not found or already cancelled.")
    if date.fromisoformat(row["check_in"]) <= (today or date.today()):
        raise ToolError("Bookings can only be cancelled before the check-in date.")
    conn.execute(
        "UPDATE bookings SET status = 'cancelled' WHERE id = ? AND user_id = ?",
        (params["booking_id"], user_id),
    )
    return {
        "booking_id": params["booking_id"],
        "status": "cancelled",
        "note": "Any refund follows the hotel's own cancellation policy.",
    }


_RUNNERS = {"create_booking": _run_create_booking, "cancel_booking": _run_cancel_booking}


def _explain_unclaimed(conn, user_id, action_id) -> dict:
    """The action could not be claimed. Say why, without leaking anything about other users."""
    row = conn.execute(
        "SELECT action, summary, status, result_json FROM pending_actions WHERE id = ? AND user_id = ?",
        (action_id, user_id),
    ).fetchone()
    if row is None:  # unknown ID, or someone else's: the same answer in both cases
        raise ToolError("Pending action not found.")
    if row["status"] == "used":  # confirmed before: repeat the same result, do nothing new
        return {
            "status": "confirmed",
            "action": row["action"],
            "already_confirmed": True,
            "summary": row["summary"],
            "result": json.loads(row["result_json"]),
        }
    raise ToolError("This confirmation has expired. Please make the request again.")


def confirm_action(
    conn: sqlite3.Connection,
    user_id: str,
    action_id: str,
    now: datetime | None = None,
    today: date | None = None,
) -> dict:
    user_id = _required_text(user_id, "user_id")
    action_id = _required_text(action_id, "action_id")
    stamp = _stamp(now)

    conn.execute("BEGIN IMMEDIATE")  # take the write lock: other confirmations wait here
    try:
        # ONE statement claims the action. It only works if the action is still pending,
        # belongs to this user and has not expired. The database makes this atomic, so
        # two simultaneous confirmations can never both succeed.
        claimed = conn.execute(
            "UPDATE pending_actions SET status = 'used' "
            "WHERE id = ? AND user_id = ? AND status = 'pending' AND expires_at > ?",
            (action_id, user_id, stamp),
        ).rowcount

        if claimed == 0:
            outcome = _explain_unclaimed(conn, user_id, action_id)
            conn.execute("ROLLBACK")
            return outcome

        row = conn.execute(
            "SELECT action, params_json, summary FROM pending_actions WHERE id = ?", (action_id,)
        ).fetchone()
        # Only the SAVED details are used. Nothing from the confirm request can change them.
        result = _RUNNERS[row["action"]](conn, user_id, json.loads(row["params_json"]), today, stamp)
        conn.execute(
            "UPDATE pending_actions SET result_json = ? WHERE id = ?",
            (json.dumps(result, sort_keys=True), action_id),
        )
        conn.execute("COMMIT")
        return {
            "status": "confirmed",
            "action": row["action"],
            "already_confirmed": False,
            "summary": row["summary"],
            "result": result,
        }
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")  # a failure undoes everything, including the claim
        raise
