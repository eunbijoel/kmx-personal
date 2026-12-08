"""KMX Deep Agents bridge — adapted from coding_agent DeepAgentsBridge (no Streamlit/shell)."""

from __future__ import annotations

import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import deepagents_code.agent as _deepagents_agent
from deepagents_code.agent import _add_interrupt_on, create_cli_agent

from kmx_agent import events as ev
from kmx_agent.domain.profiles import get_domain_profile
from kmx_agent.domain.prompt import render_domain_rules
from kmx_agent.evaluation.metrics import tool_content_ok
from kmx_agent.events import AgentEvent
from kmx_agent.fallback_runtime import run_fallback
from kmx_agent.tools.registry import TOOL_SPECS, build_langchain_tools
from manufacturing_agent.llm import configured_ollama_model

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "agent_runtime"
DEFAULT_CWD = DEFAULT_DATA_DIR / "workspace"
DEFAULT_TIMEOUT_S = float(os.getenv("KMX_AGENT_TIMEOUT_S", "300"))
# deepagents requires read_file (offloaded large tool results); write/edit/delete/ls/glob/grep/execute stay off.
FS_TOOLS_ALLOWLIST = ["read_file"]
_PENDING_FALLBACK: dict[str, dict[str, Any]] = {}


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
If a human reviewer rejects a tool call, do not request that tool again, or another tool for the same step, in this turn.
Tell the user which step was not executed and do not report results for it.
"""

DEFAULT_REJECT_MESSAGE = (
    "Human reviewer rejected this action, so it was not executed. Do not retry it; "
    "tell the user this step was not performed."
)


class KmxDeepAgentsBridge:
    """Single-agent + KMX tools runtime with checkpointing."""

    def __init__(
        self,
        *,
        domain_id: str = "general_manufacturing",
        model: str | None = None,
        data_dir: Path | str | None = None,
        auto_approve: bool = True,
        allow_fallback: bool = True,
        timeout_s: float | None = None,
        rules_prompt_domain_id: str | None = None,
        visible_tools: list[str] | None = None,
        enforce_path_gate: bool = True,
        seed: int | None = None,
    ) -> None:
        """``domain_id`` binds tool behaviour, default tool visibility and the path gate.

        ``rules_prompt_domain_id`` replaces the profile line of the system prompt with the
        rendered domain-rules block of that domain; ``visible_tools`` / ``enforce_path_gate``
        override registration and the in-tool path gate; ``seed`` is passed to Ollama.
        """
        self.domain_id = domain_id
        self.profile = get_domain_profile(domain_id)
        self.model = normalize_model(model or (self.profile.get("ai_models") or [None])[0])
        self.rules_prompt_domain_id = rules_prompt_domain_id
        self.visible_tools = visible_tools
        self.enforce_path_gate = enforce_path_gate
        self.seed = seed
        self.data_dir = Path(data_dir or DEFAULT_DATA_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cwd = DEFAULT_CWD
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.auto_approve = auto_approve
        self.allow_fallback = allow_fallback
        self.timeout_s = DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s
        self._conn = sqlite3.connect(str(self.data_dir / "checkpoints.sqlite"), check_same_thread=False)
        self._checkpointer = SqliteSaver(self._conn)
        self._agent = None

    def build_tools(self):
        return build_langchain_tools(
            self.domain_id,
            visible_tools=self.visible_tools,
            enforce_path_gate=self.enforce_path_gate,
        )

    def system_prompt(self, tools) -> str:
        if self.rules_prompt_domain_id:
            return SYSTEM_PROMPT + "\n" + render_domain_rules(self.rules_prompt_domain_id)
        return (
            SYSTEM_PROMPT
            + f"\nActive domain profile: {self.domain_id} ({self.profile.get('title')})."
            + f"\nAllowed tools: {[t.name for t in tools]}."
        )

    def _model_for_agent(self):
        if self.seed is None:
            return self.model
        resolved = _deepagents_agent._resolve_retry_owned_model(self.model, None)
        if resolved is None:
            raise RuntimeError(f"Cannot resolve model {self.model} to apply seed")
        return resolved.model_copy(update={"seed": self.seed})

    @property
    def agent(self):
        if self._agent is None:
            tools = self.build_tools()
            # Extend deepagents HITL map so KMX custom tools can interrupt when
            # auto_approve=False (stock map only covers shell/file/web tools).
            original = _deepagents_agent._add_interrupt_on

            def _kmx_interrupt_on(**kwargs):  # type: ignore[no-untyped-def]
                mapping = dict(original(**kwargs))
                sample = next(iter(mapping.values()), None)
                when = sample.get("when") if isinstance(sample, dict) else None
                for name in TOOL_SPECS:
                    cfg: dict[str, Any] = {
                        "allowed_decisions": ["approve", "reject"],
                        "description": f"Approve KMX tool `{name}`",
                    }
                    if when is not None:
                        cfg["when"] = when
                    mapping[name] = cfg
                return mapping

            _deepagents_agent._add_interrupt_on = _kmx_interrupt_on  # type: ignore[assignment]
            try:
                self._agent, _ = create_cli_agent(
                    self._model_for_agent(),
                    f"kmx-agentic-{self.domain_id}",
                    tools=tools,
                    system_prompt=self.system_prompt(tools),
                    interactive=False,
                    auto_approve=self.auto_approve,
                    enable_ask_user=False,
                    enable_memory=False,
                    enable_skills=False,
                    enable_shell=False,
                    fs_tools=list(FS_TOOLS_ALLOWLIST),
                    checkpointer=self._checkpointer,
                    cwd=str(self.cwd),
                )
            finally:
                _deepagents_agent._add_interrupt_on = original  # type: ignore[assignment]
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
        started = time.perf_counter()
        try:
            for chunk in self.agent.stream(stream_input, stream_mode="updates", config=config):
                elapsed = time.perf_counter() - started
                if self.timeout_s and elapsed > self.timeout_s:
                    yield ev.trace("timeout", f"{elapsed:.1f}s", timeout_s=self.timeout_s)
                    yield ev.error(f"Agent run timed out after {elapsed:.1f}s (limit {self.timeout_s:.0f}s)")
                    yield ev.done(interrupted=False)
                    return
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
                            parsed_ok = tool_content_ok(content)
                            ok = parsed_ok if parsed_ok is not None else not content.lower().startswith("error")
                            yield ev.tool_result(name, content[:12000], call_id=call_id, ok=ok)
                            yield ev.trace("tool_result", name, ok=ok)
                    else:
                        # Middleware-synthesized ToolMessages (e.g. HITL reject) mean the tool did not run.
                        for m in update.get("messages") or []:
                            if not isinstance(m, ToolMessage):
                                continue
                            yield ev.trace(
                                "tool_not_executed",
                                getattr(m, "name", None) or "tool",
                                node=node,
                                call_id=str(getattr(m, "tool_call_id", "") or ""),
                                reason=_content_text(m.content)[:500],
                            )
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
        events.append(
            ev.trace(
                "execution_path",
                "native_attempt",
                engine="deepagents-code",
                allow_fallback=self.allow_fallback,
            ).to_dict()
        )
        for event in self._map_stream(
            {"messages": [HumanMessage(content=prompt)]},
            thread_id=tid,
        ):
            events.append(event.to_dict())

        err_text = " ".join(
            str((e.get("data") or {}).get("message") or "")
            for e in events
            if e.get("type") == "error"
        )
        native_tools_unsupported = (
            "does not support tools" in err_text.lower() or "support tools" in err_text.lower()
        )
        has_native_tools = any(e.get("type") == "tool_call" for e in events) and not native_tools_unsupported

        if has_native_tools:
            events.append(
                ev.trace("execution_path", "native", engine="deepagents-code", model=self.model).to_dict()
            )
            return tid, events

        if native_tools_unsupported or any(e.get("type") == "error" for e in events):
            events.append(
                ev.trace(
                    "native_tool_calling",
                    "failed",
                    model=self.model,
                    error=err_text[:500] or "native agent error",
                ).to_dict()
            )
            if not self.allow_fallback:
                events.append(
                    ev.trace(
                        "execution_path",
                        "native_failed",
                        engine="deepagents-code",
                        fallback="disabled",
                    ).to_dict()
                )
                return tid, events
            events.append(
                ev.trace(
                    "fallback",
                    "Native Deep Agents tool-calling unsupported or failed; using KMX tool router",
                    model=self.model,
                ).to_dict()
            )
            fb_tid, fb_events, plan = run_fallback(
                prompt,
                domain_id=self.domain_id,
                auto_approve=self.auto_approve,
            )
            if plan.get("pending_actions"):
                _PENDING_FALLBACK[fb_tid] = {
                    "prompt": prompt,
                    "domain_id": self.domain_id,
                    "actions": plan["pending_actions"],
                }
            return fb_tid, events + fb_events

        events.append(
            ev.trace("execution_path", "native", engine="deepagents-code", model=self.model).to_dict()
        )
        return tid, events

    def resume(self, thread_id: str, decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [ev.status("Resuming after HITL").to_dict()]
        pending = _PENDING_FALLBACK.pop(thread_id, None)
        if pending is not None:
            approved = [d for d in decisions if (d.get("type") or "").lower() == "approve"]
            if not approved:
                events.append(ev.error("All actions rejected by human").to_dict())
                events.append(ev.done(interrupted=False).to_dict())
                return events
            _fb_tid, fb_events, _plan = run_fallback(
                pending["prompt"],
                domain_id=pending["domain_id"],
                auto_approve=True,
                pending_actions=pending["actions"],
            )
            # Drop the interrupt/done from a fresh plan; execute approved actions only.
            return events + [e for e in fb_events if e.get("type") != "status"]

        decisions = [
            {**d, "message": DEFAULT_REJECT_MESSAGE}
            if (d.get("type") or "").lower() == "reject" and not d.get("message")
            else d
            for d in decisions
        ]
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
