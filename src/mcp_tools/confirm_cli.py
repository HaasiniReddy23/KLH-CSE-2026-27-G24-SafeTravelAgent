"""The user's own door for actions prepared through MCP. The AI cannot call this.

  python -m src.mcp_tools.confirm_cli ACTION_ID [user_1]
"""
import sys

from src.mcp_tools.database import DB_PATH, connect, init_db
from src.mcp_tools.gateway import Session, ToolGateway


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    conn = connect(DB_PATH)
    init_db(conn)
    session = Session.for_user(sys.argv[2] if len(sys.argv) > 2 else "user_1")
    if input("Confirm this action? Type yes: ").strip().lower() != "yes":
        sys.exit("Nothing was done.")
    result = ToolGateway(conn).confirm(session, sys.argv[1])
    print(result.status, "-", result.message, result.data or "")


if __name__ == "__main__":
    main()
