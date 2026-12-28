"""A tiny MCP client that shows the server working and refusing. No LLM needed.

  python -m src.mcp_tools.mcp_demo
"""
import asyncio

from mcp.client import Client

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.mcp_server import build_server


async def main() -> None:
    conn = connect(":memory:")
    init_db(conn)
    async with Client(build_server(conn)) as client:
        print("Tools:", [tool.name for tool in (await client.list_tools()).tools])
        for name, arguments in [
            ("search_hotels", {"city": "Goa"}),
            ("delete_all_bookings", {}),
            ("search_hotels", {"city": "Goa", "user_id": "user_2"}),
            ("get_booking_details", {"booking_id": "B1002"}),
        ]:
            result = await client.call_tool(name, arguments)
            print(f"\n{name} {arguments}\n  {result.content[0].text[:200]}")


if __name__ == "__main__":
    asyncio.run(main())
