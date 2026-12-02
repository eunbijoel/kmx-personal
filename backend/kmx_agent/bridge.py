"""KMX Deep Agents bridge — adapted from coding_agent DeepAgentsBridge (no Streamlit/shell)."""

from __future__ import annotations

import os
import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from deepagents_code.agent import create_cli_agent

from kmx_agent import events as ev
from kmx_agent.domain.profiles import get_domain_profile
from kmx_agent.events import AgentEvent
from kmx_agent.tools.registry import build_langchain_tools
from manufacturing_agent.llm import configured_ollama_model

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "agent_runtime"
DEFAULT_CWD = DEFAULT_DATA_DIR / "workspace"


def normalize_model(model: str | None = None) -> str:
    name = (model or os.getenv("OLLAMA_MODEL") or configured_ollama_model()).strip()
    if ":" in name and name.split(":", 1)[0] in {
        "ollama",
        "openai",
        "anthropic",
        "google_genai",
        "bedrock",
        "groq",
        "fireworks",
    }:
        return name
    return f"ollama:{name}"


SYSTEM_PROMPT = """You are the KMX Manufacturing Agentic Layer assistant.
Use only the provided KMX tools. Do not invent catalog entries or file paths.
Prefer tools over guessing. Reply in the user's language.
For dataset paths, prefer sample filenames such as workbench_bms.json or semi_ald_chamber.json when the user does not specify a path.
Never claim K-EDC, official KSA certification, or external enterprise connectors were called unless a tool result explicitly says so.
"""


class KmxDeepAgentsBridge:
    """Single-agent + KMX tools runtime with checkpointing."""

    def __init__(
        self,
        *,
        domain_id: str = "general_manufacturing",
        model: str | None = None,
        data_dir: Path | str | None = None,
        auto_approve: bool = True,
    ) -> None:
        self.domain_id = domain_id
        self.profile = get_domain_profile(domain_id)
        self.model = normalize_model(model or (self.profile.get("ai_models") or [None])[0])
        self.data_dir = Path(data_dir or DEFAULT_DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cwd = DEFAULT_CWD
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.auto_approve = auto_approve
        self._conn = sqlite3.connect(str(self.data_dir / "checkpoints.sqlite"), check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)
        self._agent = None

    @property
    def agent(self):
        if self._agent is None:
            tools = build_langchain_tools(self.domain_id)
            self._agent, _ = create_cli_agent(
                self.model,
                f"kmx-agentic-{self.domain_id}",
                tools=tools,
                system_prompt=SYSTEM_PROMPT
                + f"\nActive domain profile: {self.domain_id} ({self.profile.get('title')})."
                + f"\nAllowed tools: {[t.name for t in tools]}.",
                interactive=False,
                auto_approve=self.auto_approve,
                enable_ask_user=False,
                enable_memory=False,
                enable_skills=False,
                enable_shell=False,
                checkpointer=self._checkpointer,
                cwd=str(self.cwd),
            )
        return self._agent

    def reset_agent(self) -> None:
        self._agent = None

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    def _pending_interrupt(self, thread_id: str) -> list[dict[str, Any]] | None:
        state = self.agent.get_state(self._config(thread_id))
        if not state.next:
            return None
        requests: list[dict[str, Any]] = []
        for task in state.tasks or ():
            for intr in getattr(task, "interrupts", ()) or ():
                value = getattr(intr, "value", intr)
                if isinstance(value, dict) and value.get("action_requests"):
                    for ar in value["action_requests"]:
                        requests.append(
                            {
                                "name": ar.get("name"),
                                "args": ar.get("args") or {},
                                "description": ar.get("description") or "",
                            }
                        )
                elif isinstance(value, dict):
                    requests.append(value)
        return requests or None

    def _map_stream(self, stream_input: Any, *, thread_id: str) -> Iterator[AgentEvent]:
        final_text = ""
        config = self._config(thread_id)
        try:
            for chunk in self.agent.stream(stream_input, stream_mode="updates", config=config):
                if not isinstance(chunk, dict):
                    continue
                for node, update in chunk.items():
                    if update is None or not isinstance(update, dict):
                        continue
                    if node == "model":
                        for m in update.get("messages") or []:
                            if not isinstance(m, AIMessage):
                                continue
                            tool_calls = list(m.tool_calls or [])
                            text = _content_text(m.content).strip()
                            for tc in tool_calls:
                                name = tc.get("name") or ""
                                args = tc.get("args") or {}
                                call_id = str(tc.get("id") or "")
                                yield ev.tool_call(
                                    name,
                                    args if isinstance(args, dict) else {"_raw": args},
                                    call_id=call_id,
                                )
                                yield ev.trace("tool_call", name, arguments=args)
                            if text and not tool_calls:
                                final_text = text
                                yield ev.assistant_delta(text)
                                yield ev.assistant_end(text)
                            elif text and tool_calls:
                                yield ev.assistant_delta(text)
                    elif node == "tools":
                        for m in update.get("messages") or []:
                            if not isinstance(m, ToolMessage):
                                continue
                            content = _content_text(m.content)
                            name = getattr(m, "name", None) or "tool"
                            call_id = str(getattr(m, "tool_call_id", "") or "")
                            ok = not content.lower().startswith("error")
                            yield ev.tool_result(name, content[:12000], call_id=call_id, ok=ok)
                            yield ev.trace("tool_result", name, ok=ok)
        except Exception as exc:  # noqa: BLE001
            yield ev.error(str(exc))
            yield ev.done(interrupted=False)
            return

        pending = self._pending_interrupt(thread_id)
        if pending:
            yield ev.interrupt(pending, thread_id=thread_id)
            yield ev.done(interrupted=True)
            return
        if final_text:
            yield ev.trace("final", final_text[:500])
        yield ev.done(interrupted=False)

    def run(self, prompt: str, *, thread_id: str | None = None) -> tuple[str, list[dict[str, Any]]]:
        tid = thread_id or f"kmx-{uuid.uuid4().hex[:12]}"
        events: list[dict[str, Any]] = []
        yield_status = ev.status(f"Running domain={self.domain_id} model={self.model}")
        events.append(yield_status.to_dict())
        for event in self._map_stream(
            {"messages": [HumanMessage(content=prompt)]},
            thread_id=tid,
        ):
            events.append(event.to_dict())
        return tid, events

    def resume(self, thread_id: str, decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [ev.status("Resuming after HITL").to_dict()]
        for event in self._map_stream(Command(resume={"decisions": decisions}), thread_id=thread_id):
            events.append(event.to_dict())
        return events


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)
