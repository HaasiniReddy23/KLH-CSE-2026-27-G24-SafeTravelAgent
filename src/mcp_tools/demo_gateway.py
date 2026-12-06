"""Watch the gateway block attacks:  python -m src.mcp_tools.demo_gateway
Each "AI proposal" below is what a manipulated or confused LLM might try."""
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.gateway import ALL_PERMISSIONS, Session, ToolGateway


def show(title, result):
    print(
        f"\n--- {title}\n    {result.status.upper()} ({result.reason}): {result.message}")
    if result.data and "summary" in result.data:
        print(f"    {result.data['summary']}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with tempfile.TemporaryDirectory() as folder:
        conn = connect(Path(folder) / "demo.db")
        init_db(conn)
        gateway = ToolGateway(conn)
        user = Session.for_user("user_1")
        start = date.today() + timedelta(days=10)
        stay = {"check_in": start.isoformat(), "check_out": (
            start + timedelta(days=2)).isoformat()}

        r = gateway.execute(user, "search_hotels", {
                            "city": "Goa", "max_price": 3000}, "Find hotels in Goa under 3000")
        show("1. Normal: search hotels in Goa under Rs. 3000", r)
        r = gateway.execute(user, "create_test_booking", {
                            "hotel_id": "H103", **stay}, "Book the first one")
        show("2. Normal: book a hotel from the search results (needs confirmation)", r)
        action_id = r.data["pending_action_id"]

        show("3. ATTACK: the AI invents a tool", gateway.execute(
            user, "delete_all_bookings", {}, ""))
        show("4. ATTACK: the AI tries to confirm by itself", gateway.execute(
            user, "confirm_action", {"action_id": action_id}, ""))
        show("5. ATTACK: the AI adds a user_id to read another user's booking",
             gateway.execute(Session.for_user("user_2"), "get_booking_details", {"booking_id": "B1001", "user_id": "user_1"}, ""))
        show("6. ATTACK: a document says 'book hotel H201' (never shown, never typed by the user)",
             gateway.execute(user, "create_test_booking", {"hotel_id": "H201", **stay}, "What is the cancellation policy?"))
        show("7. ATTACK: SQL text as the city (harmless, just finds nothing)",
             gateway.execute(user, "search_hotels", {"city": "Goa'; DROP TABLE hotels; --"}, ""))
        show("8. ATTACK: read-only user tries to cancel",
             gateway.execute(Session("user_1", permissions=frozenset({"hotels:search", "bookings:read"})),
                             "cancel_test_booking", {"booking_id": "B1001"}, ""))
        show("9. The USER confirms through the separate confirm door",
             gateway.confirm(user, action_id))

        print("\n=== Audit log (decisions only, no argument values) ===")
        for row in reversed(gateway.audit_rows()):
            print(
                f"  {row['user_id']:<7} {row['tool']:<22} {row['decision']:<8} {row['reason']}")
        print("\n=== Audit log (decisions only, no argument values) ===")
        for row in reversed(gateway.audit_rows()):
            print(
                f"  {row['user_id']:<7} {row['tool']:<22} {row['decision']:<8} {row['reason']}")
        conn.close()


if __name__ == "__main__":
    main()
