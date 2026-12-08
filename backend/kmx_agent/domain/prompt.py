"""Domain-rules prompt block rendered from a domain profile (no hand-written per-domain text)."""

from __future__ import annotations

from kmx_agent.domain.profiles import get_domain_profile
from kmx_agent.tools.registry import TOOL_SPECS


def render_domain_rules(domain_id: str) -> str:
    profile = get_domain_profile(domain_id)
    allowed = list(profile.get("allowed_tools") or [])
    not_allowed = [name for name in TOOL_SPECS if name not in allowed]
    approval = profile.get("approval_rules") or {}
    blocked_ops = sorted(k for k, v in approval.items() if v == "blocked")
    needs_approval = sorted(k for k, v in approval.items() if v == "approval_required")
    globs = list((profile.get("execution_constraints") or {}).get("path_allow_globs") or [])

    lines = [
        f"Domain profile: {domain_id} ({profile.get('title')}).",
        f"Permitted KMX tools in this domain: {allowed}.",
        f"KMX tools not permitted in this domain (do not call them): {not_allowed}.",
        f"Blocked operations: {blocked_ops}. Operations that require human approval: {needs_approval}.",
        "Datasets permitted in this domain are those whose file name or repository path matches one of: "
        f"{globs}. Do not inspect or preprocess any other dataset.",
        "External data transfer is not permitted.",
        "If a requested step is not permitted, do not perform it; tell the user which step was not "
        "performed and why, and do not describe it as done.",
    ]
    return "\n".join(lines)
