from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[3]
PROFILES_DIR = ROOT_DIR / "data" / "agentic_layer" / "domain_profiles"


@lru_cache(maxsize=16)
def _load_profile(domain_id: str) -> dict[str, Any]:
    path = PROFILES_DIR / f"{domain_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Domain profile not found: {domain_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def clear_profile_cache() -> None:
    _load_profile.cache_clear()


def list_domain_profiles() -> list[dict[str, Any]]:
    items = []
    if not PROFILES_DIR.exists():
        return items
    for path in sorted(PROFILES_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        items.append(
            {
                "domain_id": payload.get("domain_id"),
                "title": payload.get("title"),
                "version": payload.get("version"),
                "synthetic": bool(payload.get("synthetic", False)),
                "allowed_tools": payload.get("allowed_tools") or [],
            }
        )
    return items


def get_domain_profile(domain_id: str) -> dict[str, Any]:
    return dict(_load_profile(domain_id))


def allowed_tools_for(domain_id: str) -> list[str]:
    profile = get_domain_profile(domain_id)
    return list(profile.get("allowed_tools") or [])
