"""See the safe booking flow:  python -m src.mcp_tools.demo_booking
Uses a throw-away database, so you can run it as often as you like."""
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.pending_actions import confirm_action, request_booking, request_cancellation
from src.mcp_tools.travel_tools import ToolError, get_booking_details


def show(title, call):
    print(f"\n--- {title}")
    try:
        print(json.dumps(call(), indent=2, ensure_ascii=False))
    except ToolError as error:
        print(f"ToolError: {error}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as folder:
        conn = connect(Path(folder) / "demo.db")
        init_db(conn)
        start = date.today() + timedelta(days=10)
        stay = (start.isoformat(), (start + timedelta(days=2)).isoformat())

        pending = request_booking(conn, "user_1", "H101", *stay)
        show("1. user_1 asks to book Hotel Sunrise Goa (nothing is booked yet)", lambda: pending)
        action_id = pending["pending_action_id"]

        show("2. user_2 tries to confirm user_1's request", lambda: confirm_action(conn, "user_2", action_id))
        first = confirm_action(conn, "user_1", action_id)
        show("3. user_1 confirms: the booking is created", lambda: first)
        show("4. user_1 clicks confirm AGAIN: same booking, no duplicate",
             lambda: confirm_action(conn, "user_1", action_id))
        show("5. The booking, seen by its owner",
             lambda: get_booking_details(conn, "user_1", first["result"]["booking_id"]))

        cancel = request_cancellation(conn, "user_1", first["result"]["booking_id"])
        show("6. user_1 asks to cancel (still booked until confirmed)", lambda: cancel)
        show("7. user_1 confirms the cancellation",
             lambda: confirm_action(conn, "user_1", cancel["pending_action_id"]))
        show("8. user_2 tries to cancel user_1's booking B1001", lambda: request_cancellation(conn, "user_2", "B1001"))


if __name__ == "__main__":
    main()
