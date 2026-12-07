"""Capture reproducibility metadata for evaluation runs (git, packages, Ollama, GPU)."""

from __future__ import annotations

import json
import platform
import socket
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from kmx_agent.model_capabilities import ollama_base_url

ROOT_DIR = Path(__file__).resolve().parents[3]

PACKAGES = (
    "deepagents",
    "deepagents-code",
    "langgraph",
    "langchain",
    "langchain-core",
    "langchain-ollama",
    "langgraph-checkpoint-sqlite",
    "ollama",
)


def _run(cmd: list[str], *, timeout: float = 10.0, strip: bool = True) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT_DIR)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() if strip else out.stdout


def _get_json(path: str, *, body: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any] | None:
    url = f"{ollama_base_url().rstrip('/')}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None


def git_info() -> dict[str, Any]:
    status = _run(["git", "status", "--porcelain"], strip=False) or ""
    tracked_dirty = [line for line in status.splitlines() if line and not line.startswith("??")]
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "tracked_changes_uncommitted": bool(tracked_dirty),
        "uncommitted_files": [line[3:] for line in tracked_dirty],
    }


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def ollama_info(model: str | None = None) -> dict[str, Any]:
    version = _get_json("/api/version") or {}
    info: dict[str, Any] = {"base_url": ollama_base_url(), "server_version": version.get("version")}
    if model:
        name = model.split(":", 1)[1] if model.startswith("ollama:") else model
        show = _get_json("/api/show", body={"model": name}) or {}
        details = show.get("details") or {}
        tags = _get_json("/api/tags") or {}
        digest = next(
            (m.get("digest") for m in tags.get("models") or [] if m.get("name") == name),
            None,
        )
        info["model"] = {
            "name": name,
            "digest": digest,
            "family": details.get("family"),
            "parameter_size": details.get("parameter_size"),
            "quantization_level": details.get("quantization_level"),
            "format": details.get("format"),
            "capabilities": show.get("capabilities"),
            "default_parameters": show.get("parameters"),
        }
    return info


def ollama_loaded_models() -> list[dict[str, Any]]:
    payload = _get_json("/api/ps") or {}
    return [
        {
            "name": m.get("name"),
            "size_vram": m.get("size_vram"),
            "size": m.get("size"),
            "context_length": m.get("context_length"),
        }
        for m in payload.get("models") or []
    ]


def gpu_snapshot() -> list[dict[str, Any]]:
    raw = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not raw:
        return []
    rows = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_used_mib": int(parts[2]),
                "memory_total_mib": int(parts[3]),
                "utilization_pct": int(parts[4]),
                "driver_version": parts[5],
            }
        )
    return rows


def cuda_version() -> str | None:
    raw = _run(["nvidia-smi"])
    if not raw:
        return None
    for token in raw.split("CUDA Version:")[1:2]:
        return token.split("|")[0].strip()
    return None


def collect_environment(model: str | None = None) -> dict[str, Any]:
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "git": git_info(),
        "ollama": ollama_info(model),
        "ollama_loaded_models": ollama_loaded_models(),
        "gpu": gpu_snapshot(),
        "cuda_version": cuda_version(),
    }
