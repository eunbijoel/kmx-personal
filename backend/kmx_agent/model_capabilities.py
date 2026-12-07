"""Probe Ollama models for native tool-calling support.

Does not download models. Reports installed capabilities and live /api/chat probes.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import os

from manufacturing_agent.llm import configured_ollama_model


def ollama_base_url() -> str:
    raw = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    if "/api/" in raw:
        return raw.split("/api/", 1)[0]
    return raw.rstrip("/")


def _get_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_installed_models(*, base_url: str | None = None) -> list[dict[str, Any]]:
    base = (base_url or ollama_base_url()).rstrip("/")
    payload = _get_json(f"{base}/api/tags")
    models = []
    for row in payload.get("models") or []:
        details = row.get("details") or {}
        caps = row.get("capabilities") or details.get("capabilities") or []
        models.append(
            {
                "name": row.get("name") or row.get("model"),
                "size": row.get("size"),
                "digest": row.get("digest"),
                "family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "capabilities": list(caps) if isinstance(caps, list) else [],
                "tags_declare_tools": "tools" in [str(c).lower() for c in (caps or [])],
            }
        )
    return models


def probe_chat_tools(model: str, *, base_url: str | None = None, timeout: float = 600.0) -> dict[str, Any]:
    """Live /api/chat call with a trivial tool schema."""
    base = (base_url or ollama_base_url()).rstrip("/")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Call the ping tool with message hi"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping",
                    "description": "Health check tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"message": {"type": "string"}},
                        "required": ["message"],
                    },
                },
            }
        ],
        "stream": False,
        # Keep probes bounded — large CPU models otherwise time out before first token.
        "options": {"num_predict": 128, "num_ctx": 2048, "temperature": 0},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        message = payload.get("message") or {}
        tool_calls = message.get("tool_calls") or []
        return {
            "model": model,
            "http_ok": True,
            "supports_tools": True,
            "tool_calls_returned": len(tool_calls) > 0,
            "tool_calls": tool_calls,
            "error": None,
            "raw_message_keys": sorted(message.keys()),
        }
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            err_body = str(exc)
        parsed = {}
        try:
            parsed = json.loads(err_body) if err_body else {}
        except json.JSONDecodeError:
            parsed = {"error": err_body}
        msg = str(parsed.get("error") or err_body or exc)
        unsupported = "does not support tools" in msg.lower() or "support tools" in msg.lower()
        return {
            "model": model,
            "http_ok": False,
            "supports_tools": False,
            "tool_calls_returned": False,
            "tool_calls": [],
            "error": msg,
            "unsupported_tools_error": unsupported,
            "http_status": getattr(exc, "code", None),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "model": model,
            "http_ok": False,
            "supports_tools": False,
            "tool_calls_returned": False,
            "tool_calls": [],
            "error": str(exc),
            "unsupported_tools_error": False,
        }


def probe_installed_models(
    *,
    base_url: str | None = None,
    only_models: list[str] | None = None,
) -> dict[str, Any]:
    """Probe installed models; ``only_models`` limits live probes (each one loads the model)."""
    base = (base_url or ollama_base_url()).rstrip("/")
    preferred = configured_ollama_model()
    try:
        installed = list_installed_models(base_url=base)
    except Exception as exc:  # noqa: BLE001
        return {
            "ollama_reachable": False,
            "preferred_model": preferred,
            "models": [],
            "error": str(exc),
            "tools_capable_models": [],
            "download_required_for_native": True,
            "note": "Ollama unreachable; no model download attempted.",
        }

    if only_models:
        wanted = set(only_models)
        installed = [row for row in installed if str(row.get("name") or "") in wanted]

    probes = []
    for row in installed:
        name = str(row.get("name") or "")
        live = probe_chat_tools(name, base_url=base)
        declared = bool(row.get("tags_declare_tools"))
        live_ok = bool(live.get("supports_tools"))
        timed_out = "timed out" in str(live.get("error") or "").lower()
        probes.append(
            {
                **row,
                "live_probe": live,
                "native_tool_calling": live_ok,
                "tools_declared_in_tags": declared,
                "live_probe_inconclusive": declared and timed_out and not live_ok,
            }
        )

    capable = [p["name"] for p in probes if p.get("native_tool_calling")]
    declared_only = [
        p["name"]
        for p in probes
        if p.get("tools_declared_in_tags") and not p.get("native_tool_calling")
    ]
    return {
        "ollama_reachable": True,
        "preferred_model": preferred,
        "models": probes,
        "error": None,
        "tools_capable_models": capable,
        "tools_declared_but_live_unproven": declared_only,
        "download_required_for_native": len(capable) == 0 and len(declared_only) == 0,
        "note": (
            "At least one installed model accepted /api/chat tools."
            if capable
            else (
                "Tags declare tools but live probe did not confirm (often CPU timeout on large models)."
                if declared_only
                else "No tools-capable model installed; native Deep Agents tool loop is N/A until a "
                "compatible model is approved for download."
            )
        ),
        # Candidates only — never auto-pulled.
        "suggested_models_for_download_after_approval": [
            "gemma4:31b",
            "qwen2.5:7b",
            "qwen2.5:14b",
            "llama3.1:8b",
        ],
    }
