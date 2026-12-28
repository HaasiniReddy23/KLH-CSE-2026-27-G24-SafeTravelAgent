import asyncio
import json

from mcp.client import Client

from src.mcp_tools.database import connect, init_db
from src.mcp_tools.mcp_server import build_server


def call(name, arguments):
    async def run():
        conn = connect(":memory:")
        init_db(conn)
        async with Client(build_server(conn)) as client:
            return json.loads((await client.call_tool(name, arguments)).content[0].text)
    return asyncio.run(run())


def test_only_the_five_tools_are_listed():
    async def run():
        conn = connect(":memory:")
        init_db(conn)
        async with Client(build_server(conn)) as client:
            return {tool.name for tool in (await client.list_tools()).tools}
    names = asyncio.run(run())
    assert len(names) == 5 and "confirm" not in names


def test_search_works():
    assert call("search_hotels", {"city": "Goa"})["status"] == "ok"


def test_unknown_tool_is_blocked():
    assert call("delete_all_bookings", {})["reason"] == "tool_not_allowed"


def test_extra_arguments_are_rejected():
    assert call("search_hotels", {"city": "Goa", "user_id": "user_2"})["reason"] == "invalid_arguments"


def test_booking_needs_a_searched_hotel():
    reply = call("create_test_booking", {"hotel_id": "H101", "check_in": "2027-03-01", "check_out": "2027-03-03"})
    assert reply["reason"] == "untrusted_argument"


def test_another_users_booking_stays_private():
    assert call("get_booking_details", {"booking_id": "B1002"})["status"] == "error"
