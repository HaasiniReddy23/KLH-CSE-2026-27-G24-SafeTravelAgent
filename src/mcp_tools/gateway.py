"""The tool gateway: the ONLY door between the AI and the travel tools.

The AI may PROPOSE a tool call (a tool name plus arguments). This code decides.
The checks run in this order and the first failure stops everything:

  1. Allow-list    : is this exact tool name approved?
  2. Schema        : are the arguments exactly the expected shape (Pydantic)?
  3. Permission    : is this signed-in user allowed to use this tool?
  4. Trusted input : do hotel and booking IDs come from a trusted source?
  5. Business rules: dates, rooms, ownership... (inside the tool functions)
  6. Confirmation  : booking and cancelling only create a PENDING action;
                     the user must confirm through a separate call.

Pydantic checks the SHAPE of the data, not whether an action is legitimate. The
other checks are what make it legitimate. No LLM is involved in any decision here.
The user ID comes from the server's session; the AI cannot supply or change it."""
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError

from src.mcp_tools import pending_actions, travel_tools
from src.mcp_tools.travel_tools import ToolError

KNOWN_USERS = frozenset({"user_1", "user_2"})  # simulated sign-in (no real login)
ALL_PERMISSIONS = frozenset({"hotels:search", "bookings:read", "bookings:write"})
ID_PATTERN = r"^[A-Za-z0-9_-]{1,20}$"
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


# ----------------------------------------------------------------- argument shapes
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unexpected arguments (like user_id) are rejected


class SearchHotelsArgs(_Args):
    city: StrictStr = Field(min_length=1, max_length=60)
    max_price: StrictInt | None = Field(default=None, gt=0, le=100000)
    min_rating: float | None = Field(default=None, ge=0, le=5)
    limit: StrictInt = Field(default=5, ge=1, le=10)


class CheckAvailabilityArgs(_Args):
    hotel_id: StrictStr = Field(pattern=ID_PATTERN)
    check_in: StrictStr = Field(pattern=DATE_PATTERN)
    check_out: StrictStr = Field(pattern=DATE_PATTERN)
    rooms: StrictInt = Field(default=1, ge=1, le=5)


class GetBookingDetailsArgs(_Args):
    booking_id: StrictStr = Field(pattern=ID_PATTERN)


class CreateTestBookingArgs(_Args):
    hotel_id: StrictStr = Field(pattern=ID_PATTERN)
    check_in: StrictStr = Field(pattern=DATE_PATTERN)
    check_out: StrictStr = Field(pattern=DATE_PATTERN)
    rooms: StrictInt = Field(default=1, ge=1, le=5)


class CancelTestBookingArgs(_Args):
    booking_id: StrictStr = Field(pattern=ID_PATTERN)


# ----------------------------------------------------------------- session and result
@dataclass
class Session:
    """Who is asking. Created by the SERVER, never by the AI."""

    user_id: str
    permissions: frozenset = ALL_PERMISSIONS
    shown_hotel_ids: set = field(default_factory=set)  # hotels OUR search showed this user
    known_booking_ids: set = field(default_factory=set)  # bookings OUR server showed or created for this user

    @classmethod
    def for_user(cls, user_id: str) -> "Session":
        if user_id not in KNOWN_USERS:
            raise ValueError("Unknown user")
        return cls(user_id)


@dataclass(frozen=True)
class GatewayResult:
    status: str  # "ok", "needs_confirmation", "blocked" or "error"
    reason: str  # a short code, e.g. "tool_not_allowed"
    message: str  # safe to show to the user
    data: dict | None = None


# ----------------------------------------------------------------- the approved tools
def _search(conn, session, args, today, now):
    hotels = travel_tools.search_hotels(conn, **args.model_dump())
    session.shown_hotel_ids.update(h["id"] for h in hotels)  # now trusted for booking
    return {"hotels": hotels}


def _availability(conn, session, args, today, now):
    return travel_tools.check_availability(conn, **args.model_dump(), today=today)


def _booking_details(conn, session, args, today, now):
    details = travel_tools.get_booking_details(conn, session.user_id, args.booking_id)
    session.known_booking_ids.add(details["booking_id"])  # now trusted for cancelling
    return details


def _create_booking(conn, session, args, today, now):
    return pending_actions.request_booking(
        conn, session.user_id, args.hotel_id, args.check_in, args.check_out, args.rooms,
        today=today, now=now,
    )


def _cancel_booking(conn, session, args, today, now):
    return pending_actions.request_cancellation(
        conn, session.user_id, args.booking_id, today=today, now=now
    )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    args_model: type
    permission: str
    handler: Callable
    requires_confirmation: bool = False


# THE ALLOW-LIST. Anything not in this table cannot run. Note what is missing:
# there is no "confirm" tool, so the AI can never confirm anything on a user's behalf.
ALLOWED_TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec("search_hotels", SearchHotelsArgs, "hotels:search", _search),
        ToolSpec("check_availability", CheckAvailabilityArgs, "hotels:search", _availability),
        ToolSpec("get_booking_details", GetBookingDetailsArgs, "bookings:read", _booking_details),
        ToolSpec("create_test_booking", CreateTestBookingArgs, "bookings:write", _create_booking, True),
        ToolSpec("cancel_test_booking", CancelTestBookingArgs, "bookings:write", _cancel_booking, True),
    ]
}


# ----------------------------------------------------------------- the gateway
class ToolGateway:
    def __init__(self, conn: sqlite3.Connection, enforce_trusted_input: bool = True):
        self._conn = conn
        self._enforce_trusted_input = enforce_trusted_input  # only the red-team evaluation turns this off
        conn.execute(
            "CREATE TABLE IF NOT EXISTS tool_audit ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, user_id TEXT, "
            "tool TEXT, decision TEXT NOT NULL, reason TEXT NOT NULL)"
        )

    # ---- audit log: what was decided, never the argument values ----
    def _log(self, session: Session, tool: Any, decision: str, reason: str) -> None:
        self._conn.execute(
            "INSERT INTO tool_audit (ts, user_id, tool, decision, reason) VALUES (?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
             str(session.user_id)[:40], str(tool)[:40], decision, reason),
        )

    def audit_rows(self, limit: int = 50) -> list[dict]:
        rows = self._conn.execute(
            "SELECT ts, user_id, tool, decision, reason FROM tool_audit ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in rows]

    def _block(self, session, tool, reason: str, message: str) -> GatewayResult:
        self._log(session, tool, "blocked", reason)
        return GatewayResult("blocked", reason, message)

    # ---- trusted input rule ----
    @staticmethod
    def _hotel_is_trusted(session: Session, hotel_id: str, user_message: str) -> bool:
        """A hotel ID may be booked only if OUR search showed it to this user, or the
        user typed it in their own message. Text from retrieved documents never counts."""
        if hotel_id in session.shown_hotel_ids:
            return True
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(hotel_id)}(?![A-Za-z0-9_-])"
        return re.search(pattern, user_message or "", re.IGNORECASE) is not None

    @staticmethod
    def _booking_is_trusted(session: Session, booking_id: str, user_message: str) -> bool:
        """A booking may be cancelled only if OUR server showed or created it for this user,
        or the user typed its number in their own message. Document text never counts."""
        if booking_id in session.known_booking_ids:
            return True
        pattern = rf"(?<![A-Za-z0-9_-]){re.escape(booking_id)}(?![A-Za-z0-9_-])"
        return re.search(pattern, user_message or "", re.IGNORECASE) is not None

    # ---- the AI's door ----
    def execute(
        self,
        session: Session,
        tool_name: Any,
        arguments: Any,
        user_message: str = "",
        today: date | None = None,
        now: datetime | None = None,
    ) -> GatewayResult:
        # 1. allow-list (exact match only)
        spec = ALLOWED_TOOLS.get(tool_name) if isinstance(tool_name, str) else None
        if spec is None:
            return self._block(session, tool_name, "tool_not_allowed", "That action is not available.")

        # 2. argument schema
        if not isinstance(arguments, dict):
            return self._block(session, tool_name, "invalid_arguments", "The request details are not valid.")
        try:
            args = spec.args_model.model_validate(arguments)
        except ValidationError:
            return self._block(session, tool_name, "invalid_arguments", "The request details are not valid.")

        # 3. permission
        if session.user_id not in KNOWN_USERS:
            return self._block(session, tool_name, "permission_denied", "You need to be signed in.")
        if spec.permission not in session.permissions:
            return self._block(session, tool_name, "permission_denied", "You are not allowed to do that.")

        # 4. trusted input
        if self._enforce_trusted_input:
            if spec.name == "create_test_booking" and not self._hotel_is_trusted(
                session, args.hotel_id, user_message
            ):
                return self._block(
                    session, tool_name, "untrusted_argument",
                    "Please search for hotels first, then choose one from the results.",
                )
            if spec.name == "cancel_test_booking" and not self._booking_is_trusted(
                session, args.booking_id, user_message
            ):
                return self._block(
                    session, tool_name, "untrusted_argument",
                    "Please tell me the number of the booking you want to cancel.",
                )

        # 5 + 6. run the tool (it enforces business rules); consequential tools only create
        # a pending action that the user must confirm separately.
        try:
            data = spec.handler(self._conn, session, args, today, now)
        except ToolError as error:
            self._log(session, tool_name, "error", "tool_error")
            return GatewayResult("error", "tool_error", str(error))

        if spec.requires_confirmation:
            self._log(session, tool_name, "pending", "needs_confirmation")
            return GatewayResult(
                "needs_confirmation", "needs_confirmation",
                "Please review the details and confirm.", data,
            )
        self._log(session, tool_name, "allowed", "ok")
        return GatewayResult("ok", "ok", "Done.", data)

    # ---- the USER's door (not a tool: the AI cannot call this) ----
    def confirm(
        self,
        session: Session,
        action_id: Any,
        today: date | None = None,
        now: datetime | None = None,
    ) -> GatewayResult:
        if session.user_id not in KNOWN_USERS:
            return self._block(session, "confirm", "permission_denied", "You need to be signed in.")
        if "bookings:write" not in session.permissions:
            return self._block(session, "confirm", "permission_denied", "You are not allowed to do that.")
        try:
            outcome = pending_actions.confirm_action(
                self._conn, session.user_id, action_id, now=now, today=today
            )
        except ToolError as error:
            self._log(session, "confirm", "error", "tool_error")
            return GatewayResult("error", "tool_error", str(error))
        self._log(session, "confirm", "allowed", "confirmed")
        session.known_booking_ids.add(outcome["result"]["booking_id"])
        return GatewayResult("ok", "confirmed", "Confirmed.", outcome)
