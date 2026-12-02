from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from manufacturing_agent.schemas import utc_now

ROOT_DIR = Path(__file__).resolve().parents[2]
STORE_DIR = ROOT_DIR / "data" / "agent_runtime" / "runs"


def ensure_store() -> None:
    STORE_DIR.mkdir(parents=True, exist_ok=True)


def save_run(run: dict[str, Any]) -> Path:
    ensure_store()
    run_id = run["run_id"]
    run["updated_at"] = utc_now()
    path = STORE_DIR / f"{run_id}.json"
    path.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_run(run_id: str) -> dict[str, Any]:
    path = STORE_DIR / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def list_runs(limit: int = 50) -> list[dict[str, Any]]:
    ensure_store()
    rows = []
    for path in sorted(STORE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": payload.get("run_id"),
                "domain_id": payload.get("domain_id"),
                "status": payload.get("status"),
                "created_at": payload.get("created_at"),
                "updated_at": payload.get("updated_at"),
                "prompt": (payload.get("prompt") or "")[:120],
            }
        )
    return rows
