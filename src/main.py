import secrets
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from src.config import get_settings
from src.localize import detect_language, localize
from src.llm_client import LLMClient, LLMError, get_llm_client
from src.mcp_tools.database import DB_PATH, connect, init_db
from src.mcp_tools.gateway import KNOWN_USERS, Session, ToolGateway
from src.orchestrator import ConversationState, confirm_pending, handle_message
from src.rag.answerer import answer_question
from src.rag.embedder import E5Embedder
from src.rag.search_cli import INDEX_FOLDER, build_index
from src.rag.vector_store import VectorStore
from src.schemas import (
    AgentReply,
    AgentRequest,
    ChatRequest,
    ChatResponse,
    ConfirmRequest,
    HealthResponse,
    LoginRequest,
    LoginResponse,
    RAGAnswer,
)

SYSTEM_PROMPT = "You are a helpful travel assistant. Keep answers short and clear."

app = FastAPI(title="Safe Multilingual Travel Assistant")

# Server-side sessions. The AI never sees or chooses these. Sign-in is SIMULATED for the
# project (no passwords): only the fixed demo users can log in.
SESSIONS: dict[str, tuple[Session, ConversationState]] = {}


@lru_cache
def get_llm() -> LLMClient:
    settings = get_settings()
    return get_llm_client(
        settings.llm_provider, settings.gemini_api_key, settings.gemini_model
    )


@lru_cache
def get_store() -> VectorStore:
    store = VectorStore(E5Embedder(), INDEX_FOLDER)
    if store.count() == 0:
        build_index(store)
    return store


def get_conn():
    """One database connection per request (SQLite connections cannot be shared between threads)."""
    conn = connect(DB_PATH)
    init_db(conn)
    try:
        yield conn
    finally:
        conn.close()


def _session_for(session_id: str) -> tuple[Session, ConversationState]:
    if session_id not in SESSIONS:
        raise HTTPException(status_code=401, detail="Please log in first.")
    return SESSIONS[session_id]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, llm: LLMClient = Depends(get_llm)) -> ChatResponse:
    try:
        reply = llm.generate(SYSTEM_PROMPT, request.message)
    except LLMError:
        raise HTTPException(status_code=502, detail="The language model is unavailable.")
    return ChatResponse(reply=reply)


@app.post("/ask", response_model=RAGAnswer)
def ask(
    request: ChatRequest,
    llm: LLMClient = Depends(get_llm),
    store: VectorStore = Depends(get_store),
) -> RAGAnswer:
    try:
        return answer_question(request.message, store, llm)
    except LLMError:
        raise HTTPException(status_code=502, detail="The language model is unavailable.")


@app.post("/login", response_model=LoginResponse)
def login(request: LoginRequest) -> LoginResponse:
    if request.user_id not in KNOWN_USERS:
        raise HTTPException(status_code=401, detail="Unknown user.")
    session_id = secrets.token_urlsafe(16)
    SESSIONS[session_id] = (Session.for_user(request.user_id), ConversationState())
    return LoginResponse(session_id=session_id, user_id=request.user_id)


@app.post("/agent", response_model=AgentReply)
def agent(
    request: AgentRequest,
    llm: LLMClient = Depends(get_llm),
    store: VectorStore = Depends(get_store),
    conn=Depends(get_conn),
) -> AgentReply:
    session, state = _session_for(request.session_id)
    try:
        reply = handle_message(request.message, session, state, store, llm, ToolGateway(conn))
        state.language = detect_language(request.message)
        return localize(reply, state.language)
    except LLMError:
        raise HTTPException(status_code=502, detail="The language model is unavailable.")


@app.post("/confirm", response_model=AgentReply)
def confirm(request: ConfirmRequest, conn=Depends(get_conn)) -> AgentReply:
    session, state = _session_for(request.session_id)
    return localize(confirm_pending(session, request.action_id, ToolGateway(conn)), state.language)
