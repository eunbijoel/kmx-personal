"""Local Policy Gateway for Agentic Layer.

This is NOT K-EDC / Eclipse EDC policy enforcement. It is a local allow-list
gate used before tool execution planning / registration-like actions.
"""

from __future__ import annotations

from typing import Any

# tool -> default disposition
DEFAULT_POLICY: dict[str, str] = {
    "search_datasets": "auto",
    "inspect_dataset": "auto",
    "preprocess_data": "auto",
    "rulebook_lookup": "auto",
    "register_catalog": "approval_required",
    "modify_source_data": "approval_required",
    "external_transfer": "blocked",
}


def evaluate_tool_policy(
    tool_name: str,
    *,
    domain_rules: dict[str, str] | None = None,
) -> dict[str, Any]:
    rules = {**DEFAULT_POLICY, **(domain_rules or {})}
    disposition = rules.get(tool_name, "approval_required")
    allowed = disposition != "blocked"
    return {
        "tool": tool_name,
        "disposition": disposition,
        "allowed": allowed,
        "requires_approval": disposition == "approval_required",
        "engine": "kmx_local_policy_gateway",
        "kedc_enforced": False,
        "note": "Local gateway only — not real K-EDC policy enforcement.",
    }
