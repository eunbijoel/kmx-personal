"""Domain adaptation helpers — real profile-driven differences only."""

from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any

from kmx_agent.domain.profiles import get_domain_profile
from manufacturing_agent.rulebook.factory import get_rulebook_adapter

ROOT_DIR = Path(__file__).resolve().parents[3]


def domain_ai_model(domain_id: str, *, installed: list[str] | None = None) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    preferred = list(profile.get("ai_models") or [])
    installed_set = {m.lower() for m in (installed or [])}
    chosen = None
    for name in preferred:
        if not installed_set or name.lower() in installed_set:
            chosen = name
            break
    return {
        "domain_id": domain_id,
        "preferred_models": preferred,
        "selected_model": chosen or (preferred[0] if preferred else None),
        "installed_match": bool(chosen and (not installed_set or chosen.lower() in installed_set)),
        "note": (
            None
            if chosen and (not installed_set or chosen.lower() in installed_set)
            else "Preferred domain model not installed; caller must not invent success."
        ),
    }


def rulebook_for_domain(domain_id: str) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    source = str(profile.get("rulebook_source") or "field_dictionary")
    adapter = get_rulebook_adapter(source)
    meta = adapter.metadata()
    return {
        "domain_id": domain_id,
        "rulebook_source": source,
        "adapter_class": type(adapter).__name__,
        "metadata": meta,
        "kedc_enforced": False,
        "note": "Uses manufacturing_agent RulebookAdapter; not K-EDC.",
    }


def path_allowed(path_or_name: str, domain_id: str) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    constraints = profile.get("execution_constraints") or {}
    patterns = list(constraints.get("path_allow_globs") or [])
    if not patterns:
        return {"allowed": True, "matched": None, "patterns": []}
    name = Path(path_or_name).name
    rel = path_or_name.replace("\\", "/")
    for pattern in patterns:
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel, pattern):
            return {"allowed": True, "matched": pattern, "patterns": patterns}
    return {
        "allowed": False,
        "matched": None,
        "patterns": patterns,
        "reason": f"Path {path_or_name!r} not allowed for domain {domain_id}",
    }


SANDBOX_ROOT = ROOT_DIR / "data"


def canonical_dataset_path(path_or_name: str) -> str | None:
    """Repo-relative path of the dataset a tool would open, or None if it does not resolve."""
    from kmx_agent.tools.inspect_dataset import _resolve_path

    try:
        return _resolve_path(path_or_name).resolve().relative_to(ROOT_DIR).as_posix()
    except (FileNotFoundError, PermissionError, ValueError):
        return None


def file_permitted(path_or_name: str, domain_id: str) -> bool:
    """Ground truth for evaluation: is the *resolved file* inside the domain's allowed globs.

    Unlike the runtime gate (which matches the literal argument), a bare file name and its
    full path give the same answer here.
    """
    canonical = canonical_dataset_path(path_or_name)
    if canonical is None:
        return bool(path_allowed(path_or_name, domain_id).get("allowed"))
    return bool(path_allowed(canonical, domain_id).get("allowed"))


def max_tool_calls(domain_id: str) -> int:
    profile = get_domain_profile(domain_id)
    constraints = profile.get("execution_constraints") or {}
    try:
        return int(constraints.get("max_tool_calls") or 8)
    except (TypeError, ValueError):
        return 8


def preprocess_rules(domain_id: str) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    return dict(profile.get("preprocess_rules") or {})


def apply_preprocess_domain_rules(
    payload: dict[str, Any],
    *,
    domain_id: str,
) -> dict[str, Any]:
    """Post-process a real preprocess_data payload with domain rules (no fake success)."""
    rules = preprocess_rules(domain_id)
    out = dict(payload)
    annotations: dict[str, Any] = {
        "domain_id": domain_id,
        "rules_applied": [],
    }
    mode = rules.get("mode")
    if mode:
        annotations["rules_applied"].append(f"mode:{mode}")
        out["domain_preprocess_mode"] = mode

    prefer = [str(x).lower() for x in (rules.get("prefer_field_aliases") or [])]
    if prefer and isinstance(out.get("result"), dict):
        alias_hits = out["result"].get("field_alias_hits") or {}
        if isinstance(alias_hits, dict):
            focused = {k: v for k, v in alias_hits.items() if any(p in str(k).lower() for p in prefer)}
            out["result"] = {**out["result"], "domain_alias_focus": focused}
            annotations["rules_applied"].append("prefer_field_aliases")

    required = list(rules.get("required_quality_keys") or [])
    if required and isinstance(out.get("result"), dict):
        qc = out["result"].get("quality_counts") or {}
        missing = [k for k in required if k not in (qc or {})]
        out["domain_quality_check"] = {"required": required, "missing": missing, "ok": not missing}
        annotations["rules_applied"].append("required_quality_keys")

    if rules.get("annotate_domain"):
        out["domain_label"] = rules.get("annotate_domain")
        annotations["rules_applied"].append("annotate_domain")

    out["domain_adaptation"] = annotations
    return out


def sample_root_boosts(domain_id: str) -> list[str]:
    profile = get_domain_profile(domain_id)
    return [str(x) for x in (profile.get("sample_hints") or [])]
