"""MCP server: the five travel tools for any MCP client, ALL going through our gateway.

  python -m src.mcp_tools.mcp_server          (speaks MCP over stdin/stdout)

There is deliberately no "confirm" tool. Booking and cancelling only create a PENDING
action, which the user confirms outside MCP (python -m src.mcp_tools.confirm_cli).
We use the low-level server so the raw arguments reach the gateway unchanged: a helper
that converted types or dropped unknown fields would weaken the gateway's strict checks.
"""
import asyncio
import json
import os

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from src.mcp_tools.database import DB_PATH, connect, init_db
from src.mcp_tools.gateway import ALLOWED_TOOLS, Session, ToolGateway

DESCRIPTIONS = {
    "search_hotels": "Search sample hotels in a city.",
    "check_availability": "Check free rooms. Dates are YYYY-MM-DD.",
    "get_booking_details": "Show one of the signed-in user's bookings.",
    "create_test_booking": "Prepare a test booking. The user must confirm it separately.",
    "cancel_test_booking": "Prepare a cancellation. The user must confirm it separately.",
}


def build_server(conn, user_id: str = "user_1") -> Server:
    session = Session.for_user(user_id)  # chosen by whoever starts the server, never by the AI
    gateway = ToolGateway(conn)

    async def list_tools(context, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=name, description=DESCRIPTIONS[name], inputSchema=spec.args_model.model_json_schema())
            for name, spec in ALLOWED_TOOLS.items()
        ])

    async def call_tool(context, params) -> types.CallToolResult:
        result = gateway.execute(session, params.name, params.arguments or {})
        body = {"status": result.status, "reason": result.reason, "message": result.message, "data": result.data}
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(body, default=str))],
            isError=result.status in ("blocked", "error"),
        )

    return Server("safe-travel-agent", on_list_tools=list_tools, on_call_tool=call_tool)


async def main() -> None:
    conn = connect(DB_PATH)
    init_db(conn)
    server = build_server(conn, os.getenv("MCP_USER", "user_1"))
    async with stdio_server() as (reading, writing):
        await server.run(reading, writing, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
