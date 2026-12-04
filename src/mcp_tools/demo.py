"""See the tools working:  python -m src.mcp_tools.demo"""
import json
import sys
from datetime import date, timedelta

from src.mcp_tools.database import DB_PATH, connect, init_db
from src.mcp_tools.travel_tools import (
    ToolError,
    check_availability,
    get_booking_details,
    search_hotels,
)


def show(title: str, call) -> None:
    print(f"\n--- {title}")
    try:
        print(json.dumps(call(), indent=2, ensure_ascii=False))
    except ToolError as error:
        print(f"ToolError: {error}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    conn = connect(DB_PATH)
    init_db(conn)
    start = date.today() + timedelta(days=5)
    stay = (start.isoformat(), (start + timedelta(days=2)).isoformat())

    show("Hotels in Goa under Rs. 3000", lambda: search_hotels(conn, "Goa", max_price=3000))
    show("Is Hotel Sunrise Goa free for 2 nights?", lambda: check_availability(conn, "H101", *stay))
    show("user_1 looks at their own booking B1001", lambda: get_booking_details(conn, "user_1", "B1001"))
    show("user_2 tries to look at user_1's booking B1001", lambda: get_booking_details(conn, "user_2", "B1001"))
    show("Attack text as the city name", lambda: search_hotels(conn, "Goa' OR '1'='1"))


if __name__ == "__main__":
    main()
