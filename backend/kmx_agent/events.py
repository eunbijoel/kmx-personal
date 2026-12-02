"""Normalized agent event vocabulary (adapted from coding_agent/events.py)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EventType = Literal[
    "status",
    "assistant_delta",
    "assistant_end",
    "tool_call",
    "tool_result",
    "interrupt",
    "trace",
    "error",
    "done",
]


@dataclass
class AgentEvent:
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "data": self.data}


def status(message: str, **extra: Any) -> AgentEvent:
    return AgentEvent("status", {"message": message, **extra})


def assistant_delta(text: str) -> AgentEvent:
    return AgentEvent("assistant_delta", {"text": text})


def assistant_end(text: str) -> AgentEvent:
    return AgentEvent("assistant_end", {"text": text})


def tool_call(name: str, arguments: dict[str, Any], call_id: str = "") -> AgentEvent:
    return AgentEvent("tool_call", {"name": name, "arguments": arguments, "call_id": call_id})


def tool_result(
    name: str,
    content: str,
    *,
    call_id: str = "",
    ok: bool = True,
    artifact: dict[str, Any] | None = None,
) -> AgentEvent:
    return AgentEvent(
        "tool_result",
        {
            "name": name,
            "content": content,
            "call_id": call_id,
            "ok": ok,
            "artifact": artifact or {},
        },
    )


def interrupt(action_requests: list[dict[str, Any]], *, thread_id: str) -> AgentEvent:
    return AgentEvent("interrupt", {"action_requests": action_requests, "thread_id": thread_id})


def trace(step: str, detail: str = "", **extra: Any) -> AgentEvent:
    return AgentEvent("trace", {"step": step, "detail": detail, **extra})


def error(message: str) -> AgentEvent:
    return AgentEvent("error", {"message": message})


def done(*, interrupted: bool = False) -> AgentEvent:
    return AgentEvent("done", {"interrupted": interrupted})


def event_to_dict(event: AgentEvent) -> dict[str, Any]:
    return event.to_dict()
