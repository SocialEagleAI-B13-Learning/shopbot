"""Request / response models for the ShopBot API (they also drive the /docs page)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SESSION_ID = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$",
                   description="Chat session ID. Leave empty on the first message - the API creates one.")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, examples=["show me black t-shirts in size L"])
    session_id: str | None = SESSION_ID
    language: Literal["auto", "en", "ta", "hi"] | None = Field(
        default=None, description="Reply language: en / ta (Tamil) / hi (Hindi), auto = follow the customer. "
                                  "Omit to keep the chat's current setting.")


class ConfirmRequest(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    approved: bool = Field(description="true = Confirm, false = Cancel")


class FeedbackRequest(BaseModel):
    run_id: str = Field(min_length=8, max_length=64)
    good: bool
    comment: str | None = Field(default=None, max_length=1000)


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    agent: str = Field(description="manager / order-agent / support-agent / guardrail")
    intent: str = ""
    language: str = ""
    needs_confirmation: bool = False
    confirmation: dict[str, Any] | None = Field(default=None, description="What will happen if the customer confirms")
    options: list[dict[str, str]] = Field(default_factory=list, description="Quick-reply buttons")
    sources: list[str] = Field(default_factory=list, description="FAQ passages the answer is based on")
    tools_used: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list, description="Guardrail events for this turn")
    run_id: str | None = Field(default=None, description="Use with /feedback")
    handoff: dict[str, Any] | None = Field(default=None, description="Live chat with a support person, if active")
    elapsed_ms: int = 0


class HistoryItem(BaseModel):
    speaker: Literal["Customer", "ShopBot", "Support"]
    text: str


class TicketUpdate(BaseModel):
    status: Literal["Open", "In Progress", "Waiting on Customer", "Resolved", "Closed"] | None = None
    assigned_to: str | None = Field(default=None, max_length=100)
    resolution: str | None = Field(default=None, max_length=2000)


class ErrorResponse(BaseModel):
    ok: bool = False
    error: str
    message: str


class JoinRequest(BaseModel):
    agent_name: str = Field(min_length=1, max_length=60, examples=["Senthil"])


class AgentMessage(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    agent_name: str | None = Field(default=None, max_length=60)


class CloseRequest(BaseModel):
    resolve_ticket: bool = True
    resolution: str | None = Field(default=None, max_length=2000)
