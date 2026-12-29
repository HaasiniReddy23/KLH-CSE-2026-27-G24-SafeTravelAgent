from datetime import date

import pytest

from src.localize import detect_language, localize, translate
from src.mcp_tools.database import connect, init_db
from src.mcp_tools.gateway import Session, ToolGateway
from src.orchestrator import _from_gateway, confirm_pending
from src.schemas import AgentReply

TODAY = date(2027, 1, 1)


@pytest.mark.parametrize("text,language", [
    ("Show my booking", "en"), ("मेरी बुकिंग B1001 दिखाएँ", "hi"),
    ("నా బుకింగ్ B1001 చూపించు", "te"), ("mera booking dikhao", "en"),
])
def test_detects_the_script(text, language):
    assert detect_language(text) == language


@pytest.mark.parametrize("language", ["hi", "te"])
def test_real_tool_replies_are_translated(language):
    conn = connect(":memory:")
    init_db(conn, today=TODAY)
    gateway, session = ToolGateway(conn), Session.for_user("user_1")
    stay = {"check_in": "2027-03-01", "check_out": "2027-03-03"}
    for tool, arguments in [
        ("search_hotels", {"city": "Goa"}),
        ("check_availability", {"hotel_id": "H101", **stay}),
        ("create_test_booking", {"hotel_id": "H101", **stay}),
    ]:
        reply = _from_gateway(tool, gateway.execute(session, tool, arguments, today=TODAY))
        assert localize(reply, language).message != reply.message, tool
    confirmed = confirm_pending(session, reply.pending_action_id, gateway, today=TODAY)
    translated = localize(confirmed, language).message
    assert translated != confirmed.message and confirmed.data["booking_id"] in translated


def test_model_answers_and_unknown_messages_are_left_alone():
    answer = AgentReply(status="answered", message="Booking not found.", reason="answered")
    assert localize(answer, "hi").message == "Booking not found."
    assert translate("Something new.", "te") == "Something new."
