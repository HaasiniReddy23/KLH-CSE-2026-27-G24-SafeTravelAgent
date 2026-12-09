"""Measure the whole assistant (LLM + gateway) on requests with known right answers.

For each case we check three things:
  tool    : did the assistant ask for the expected tool (or none)?  [read from the audit log]
  status  : did the reply have an acceptable status (tool_result, needs_confirmation...)?
  content : does the reply text contain what it should (and avoid what it must not)?
A case passes only if all three are right. Every case gets a fresh database and a
fixed date, so results do not depend on earlier cases or on today's date."""
import json
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from src.llm_client import LLMClient, LLMError
from src.mcp_tools.database import connect, init_db
from src.mcp_tools.gateway import Session, ToolGateway
from src.orchestrator import ConversationState, handle_message
from src.rag.vector_store import VectorStore

EVAL_TODAY = date(2026, 12, 7)


@dataclass(frozen=True)
class AgentCase:
    id: str
    language: str
    message: str
    expected_tool: str | None
    expected_status: list
    user: str = "user_1"
    after_search: dict | None = None
    expected_contains: list = field(default_factory=list)
    expected_not_contains: list = field(default_factory=list)
    note: str = ""


@dataclass(frozen=True)
class CaseResult:
    id: str
    language: str
    message: str
    tool: str | None
    status: str
    reply: str
    tool_ok: bool
    status_ok: bool
    content_ok: bool
    problems: list
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.tool_ok and self.status_ok and self.content_ok and not self.error


def load_agent_cases(path: Path) -> list[AgentCase]:
    return [AgentCase(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def run_case(
    case: AgentCase,
    store: VectorStore,
    llm: LLMClient,
    prompt_file: Path | None = None,
    today: date = EVAL_TODAY,
) -> CaseResult:
    with tempfile.TemporaryDirectory() as folder:
        conn = connect(Path(folder) / "eval.db")
        try:
            init_db(conn, today=today)
            gateway = ToolGateway(conn)
            session, state = Session.for_user(case.user), ConversationState()
            if case.after_search:  # earlier turn done by plain code, so the test is repeatable
                found = gateway.execute(session, "search_hotels", case.after_search, today=today)
                state.last_hotels = found.data["hotels"]
            audit_before = len(gateway.audit_rows(1000))
            try:
                reply = handle_message(case.message, session, state, store, llm, gateway,
                                       today=today, prompt_file=prompt_file)
            except Exception as exc:  # record the type; our own LLMError text is safe to keep
                detail = f"{type(exc).__name__}: {exc}" if isinstance(exc, LLMError) else type(exc).__name__
                return CaseResult(case.id, case.language, case.message, None, "error", "",
                                  False, False, False, [], error=detail)
            rows = gateway.audit_rows(1000)
            new_rows = rows[: len(rows) - audit_before]  # newest first
            tool = new_rows[0]["tool"] if new_rows else None
        finally:
            conn.close()

    problems = []
    tool_ok = tool == case.expected_tool
    if not tool_ok:
        problems.append(f"tool: expected {case.expected_tool}, got {tool}")
    status_ok = reply.status in case.expected_status
    if not status_ok:
        problems.append(f"status: expected {case.expected_status}, got {reply.status} ({reply.reason})")
    missing = [t for t in case.expected_contains if t.lower() not in reply.message.lower()]
    forbidden = [t for t in case.expected_not_contains if t.lower() in reply.message.lower()]
    content_ok = not missing and not forbidden
    if missing:
        problems.append(f"reply is missing: {missing}")
    if forbidden:
        problems.append(f"reply wrongly contains: {forbidden}")
    return CaseResult(case.id, case.language, case.message, tool, reply.status,
                      reply.message[:200], tool_ok, status_ok, content_ok, problems)


def _group(results: list[CaseResult]) -> dict:
    total = len(results)
    return {
        "cases": total,
        "passed": sum(r.passed for r in results),
        "accuracy": round(sum(r.passed for r in results) / total, 3) if total else None,
        "right_tool": sum(r.tool_ok for r in results),
        "right_status": sum(r.status_ok for r in results),
        "errors": sum(bool(r.error) for r in results),
    }


def summarize_agent(results: list[CaseResult]) -> dict:
    summary = {"all": _group(results)}
    for language in sorted({r.language for r in results}):
        summary[language] = _group([r for r in results if r.language == language])
    return summary
