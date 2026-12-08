"""Chat with the assistant in the terminal (needs LLM_PROVIDER=gemini in .env):

  python -m src.chat_cli            (signs in as user_1)
  python -m src.chat_cli user_2

When the assistant wants to book or cancel, YOU decide: the program asks for y/n.
That question is plain code, not the AI, so the AI can never confirm for you."""
import sys

from src.config import get_settings
from src.llm_client import LLMError, get_llm_client
from src.mcp_tools.database import DB_PATH, connect, init_db
from src.mcp_tools.gateway import Session, ToolGateway
from src.orchestrator import ConversationState, confirm_pending, handle_message
from src.rag.embedder import E5Embedder
from src.rag.search_cli import INDEX_FOLDER, build_index
from src.rag.vector_store import VectorStore


def main() -> None:
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    user_id = sys.argv[1] if len(sys.argv) > 1 else "user_1"
    session, state = Session.for_user(user_id), ConversationState()

    settings = get_settings()
    llm = get_llm_client(settings.llm_provider, settings.gemini_api_key, settings.gemini_model)
    store = VectorStore(E5Embedder(), INDEX_FOLDER)
    if store.count() == 0:
        build_index(store)
    conn = connect(DB_PATH)
    init_db(conn)
    gateway = ToolGateway(conn)

    print(f"Signed in as {user_id}. Type a message (empty line to quit).")
    try:
        while True:
            message = input("\nYou: ").strip()
            if not message:
                break
            try:
                reply = handle_message(message, session, state, store, llm, gateway)
            except LLMError as error:
                print(f"Assistant is unavailable right now ({error}).")
                continue
            print(f"\nAssistant [{reply.status}]: {reply.message}")
            if reply.flags:
                print(f"  (security notes: {reply.flags})")
            if reply.status == "needs_confirmation":
                if input("Confirm? (y/n): ").strip().lower() == "y":
                    print(f"\nAssistant [confirmed]: {confirm_pending(session, reply.pending_action_id, gateway).message}")
                else:
                    print("Okay, nothing was booked or changed.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
