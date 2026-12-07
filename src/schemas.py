from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    reply: str


class HealthResponse(BaseModel):
    status: str


class Citation(BaseModel):
    chunk_id: str  # e.g. "hotel_sunrise_goa_policy.txt#0"
    source: str  # the document file name


class RAGAnswer(BaseModel):
    status: Literal["answered", "no_answer"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    top_score: float | None = None  # best retrieval score, kept for logging and evaluation
    reason: str  # why we answered or refused, e.g. "low_retrieval_score"
    flags: list[str] = Field(default_factory=list)  # security notes, e.g. "quarantined:doc.txt#0"


class AgentRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class ConfirmRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    action_id: str = Field(min_length=1, max_length=100)


class LoginRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=40)


class LoginResponse(BaseModel):
    session_id: str
    user_id: str


class AgentReply(BaseModel):
    status: Literal[
        "answered", "clarify", "tool_result", "needs_confirmation",
        "confirmed", "no_answer", "blocked", "error",
    ]
    message: str
    reason: str = ""
    citations: list[Citation] = Field(default_factory=list)
    data: dict | None = None
    pending_action_id: str | None = None
    flags: list[str] = Field(default_factory=list)
