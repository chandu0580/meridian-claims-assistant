"""Chat API contract models + an automatic tool-call tracer.

Wrap every tool (including retrieval) with @traced_tool("<exact name from the brief>") and the
call is recorded into the current turn's trace automatically. Don't hand-write trace entries.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

Route = Literal["rag", "tool", "workflow", "clarify", "refuse", "smalltalk"]


class ChatRequest(BaseModel):
    session_id: str
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    source: str  # base file name exactly as shipped, e.g. "CA_Auto_2026.pdf"
    page: Optional[int] = None  # 1-indexed
    section: Optional[str] = None
    chunk_id: Optional[str] = None


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    status: Literal["ok", "error"] = "ok"


class PendingAction(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    reply: str
    route: Route
    citations: list[Citation] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_action: Optional[PendingAction] = None
    state: dict[str, Any] = Field(default_factory=dict)


# ----------------------------------------------------------------------------- tracing
_current_trace: contextvars.ContextVar[Optional[list[ToolCall]]] = contextvars.ContextVar("trace", default=None)


def start_trace() -> list[ToolCall]:
    trace: list[ToolCall] = []
    _current_trace.set(trace)
    return trace


def _truncate(value: Any, limit: int = 2000) -> Any:
    try:
        s = json.dumps(value, default=str)
    except Exception:  # noqa: BLE001
        s = str(value)
    return value if len(s) <= limit else s[:limit] + "...<truncated>"


def traced_tool(name: str):
    """Decorator that records a tool call (sync or async) into the active turn's trace."""

    def deco(fn):
        sig = inspect.signature(fn)

        def _args(*a, **kw):
            bound = sig.bind_partial(*a, **kw)
            return {k: v for k, v in bound.arguments.items() if k != "self"}

        def _record(args, result, status):
            trace = _current_trace.get()
            if trace is not None:
                trace.append(ToolCall(name=name, args=_truncate(args), result=_truncate(result), status=status))

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*a, **kw):
                args = _args(*a, **kw)
                try:
                    out = await fn(*a, **kw)
                except Exception as e:
                    _record(args, str(e), "error")
                    raise
                _record(args, out, "ok")
                return out
            return awrapper

        @functools.wraps(fn)
        def wrapper(*a, **kw):
            args = _args(*a, **kw)
            try:
                out = fn(*a, **kw)
            except Exception as e:
                _record(args, str(e), "error")
                raise
            _record(args, out, "ok")
            return out
        return wrapper

    return deco
