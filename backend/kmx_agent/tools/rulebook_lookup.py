"""Thin wrapper over manufacturing_agent RulebookAdapter.search — real lookup only."""

from __future__ import annotations

import time
from typing import Any

from kmx_agent.domain.adaptation import rulebook_for_domain
from kmx_agent.tools.common import tool_result
from manufacturing_agent.rulebook.factory import get_rulebook_adapter


def rulebook_lookup(query: str, *, domain_id: str = "general_manufacturing", limit: int = 5) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        info = rulebook_for_domain(domain_id)
        adapter = get_rulebook_adapter(info["rulebook_source"])
        hits = adapter.search(query or "", limit=max(1, min(int(limit), 20)))
        return tool_result(
            tool="rulebook_lookup",
            ok=True,
            data={
                "query": query,
                "count": len(hits),
                "hits": hits,
                "rulebook": {
                    "source": info["rulebook_source"],
                    "adapter_class": info["adapter_class"],
                    "metadata": info.get("metadata") or {},
                },
            },
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[f"rulebook:{info['rulebook_source']}"],
            used_models=[],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="rulebook_lookup",
            ok=False,
            error=str(exc),
            started=started,
            read_only=True,
            requires_approval=False,
        )
