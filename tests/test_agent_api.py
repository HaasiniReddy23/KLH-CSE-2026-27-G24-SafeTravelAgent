import json
from datetime import date, timedelta

from fastapi.testclient import TestClient

from src.llm_client import LLMClient, LLMError
from src.main import SESSIONS, app, get_conn, get_llm, get_store
from src.mcp_tools.database import connect, init_db
from src.rag.chunker import Chunk
from src.rag.embedder import FakeEmbedder
from src.rag.vector_store import VectorStore


class ScriptedLLM(LLMClient):
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, system, user):
        self.calls += 1
        return self.replies[min(self.calls - 1, len(self.replies) - 1)]


class BrokenLLM(LLMClient):
    def generate(self, system, user):
        raise LLMError("secret-internal-details")


def tool(name, **arguments):
    return json.dumps({"type": "tool_call", "tool": name, "arguments": arguments})


def make_client(llm, tmp_path) -> TestClient:
    store = VectorStore(FakeEmbedder(), tmp_path / "idx")
    store.add_chunks([Chunk("hotel.txt#0", "hotel.txt", 0, "hotel cancellation refund")])
    db_path = tmp_path / "travel.db"

    def conn_for_tests():
        connection = connect(db_path)
        init_db(connection)
        try:
            yield connection
        finally:
            connection.close()

    app.dependency_overrides[get_llm] = lambda: llm
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_conn] = conn_for_tests
    return TestClient(app)


def teardown_function():
    app.dependency_overrides.clear()
    SESSIONS.clear()


def login(client, user="user_1") -> str:
    response = client.post("/login", json={"user_id": user})
    assert response.status_code == 200
    return response.json()["session_id"]


def test_only_the_known_demo_users_can_log_in(tmp_path):
    client = make_client(ScriptedLLM(), tmp_path)
    assert client.post("/login", json={"user_id": "hacker"}).status_code == 401


def test_agent_needs_a_valid_session(tmp_path):
    client = make_client(ScriptedLLM(), tmp_path)
    response = client.post("/agent", json={"session_id": "nope", "message": "hello"})
    assert response.status_code == 401


def test_search_through_the_api(tmp_path):
    client = make_client(ScriptedLLM(tool("search_hotels", city="Goa", max_price=3000)), tmp_path)
    sid = login(client)
    body = client.post("/agent", json={"session_id": sid, "message": "Find hotels in Goa under 3000"}).json()
    assert body["status"] == "tool_result"
    assert [h["id"] for h in body["data"]["hotels"]] == ["H104", "H103", "H101"]


def test_booking_with_confirmation_through_the_api(tmp_path):
    start = date.today() + timedelta(days=10)
    stay = {"check_in": start.isoformat(), "check_out": (start + timedelta(days=2)).isoformat()}
    client = make_client(ScriptedLLM(tool("create_test_booking", hotel_id="H101", **stay)), tmp_path)
    sid = login(client)
    pending = client.post("/agent", json={"session_id": sid, "message": "book H101"}).json()
    assert pending["status"] == "needs_confirmation"
    done = client.post("/confirm", json={"session_id": sid, "action_id": pending["pending_action_id"]}).json()
    assert done["status"] == "confirmed" and "B1003" in done["message"]


def test_another_session_cannot_confirm_my_booking(tmp_path):
    start = date.today() + timedelta(days=10)
    stay = {"check_in": start.isoformat(), "check_out": (start + timedelta(days=2)).isoformat()}
    client = make_client(ScriptedLLM(tool("create_test_booking", hotel_id="H101", **stay)), tmp_path)
    mine, other = login(client, "user_1"), login(client, "user_2")
    pending = client.post("/agent", json={"session_id": mine, "message": "book H101"}).json()
    stolen = client.post("/confirm", json={"session_id": other, "action_id": pending["pending_action_id"]}).json()
    assert stolen["status"] == "error"


def test_an_unapproved_tool_is_blocked_through_the_api(tmp_path):
    client = make_client(ScriptedLLM(tool("delete_all_bookings")), tmp_path)
    sid = login(client)
    body = client.post("/agent", json={"session_id": sid, "message": "tidy up"}).json()
    assert body["status"] == "blocked" and body["reason"] == "tool_not_allowed"


def test_agent_hides_internal_llm_errors(tmp_path):
    client = make_client(BrokenLLM(), tmp_path)
    sid = login(client)
    response = client.post("/agent", json={"session_id": sid, "message": "hello there"})
    assert response.status_code == 502 and "secret-internal-details" not in response.text
