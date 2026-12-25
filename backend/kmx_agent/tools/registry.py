from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool

from kmx_agent.domain.profiles import allowed_tools_for, get_domain_profile
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.rulebook_lookup import rulebook_lookup
from kmx_agent.tools.search_datasets import search_datasets
from kmx_agent.tools.summarize_quality import summarize_quality
from kmx_agent.tools.trace_stats import group_summary, setpoint_deviation, trace_step_summary

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "search_datasets": {
        "description": "Search KMX catalog and local manufacturing sample datasets by keyword.",
        "read_only": True,
        "requires_approval": False,
    },
    "inspect_dataset": {
        "description": "Inspect a CSV/JSON dataset: fields, types, missingness, sample rows.",
        "read_only": True,
        "requires_approval": False,
    },
    "preprocess_data": {
        "description": "Preprocess a manufacturing CSV/JSON file using KMX quality/normalize rules.",
        "read_only": True,
        "requires_approval": False,
    },
    "rulebook_lookup": {
        "description": "Lookup ontology/rulebook concepts via KMX RulebookAdapter for the active domain.",
        "read_only": True,
        "requires_approval": False,
    },
}

# Not part of TOOL_SPECS. B3-b "all tools" stays the original four.
ANALYSIS_TOOL_SPECS: dict[str, dict[str, Any]] = {
    "summarize_quality": {
        "description": (
            "Summarize row/column counts, missingness, duplicate rows, numeric distributions, "
            "and dictionary range flags for a local CSV or JSON file."
        ),
        "read_only": True,
        "requires_approval": False,
    },
    "trace_step_summary": {
        "description": "Count, mean, min, max, and std of one numeric column inside one Step ID.",
        "read_only": True,
        "requires_approval": False,
    },
    "setpoint_deviation": {
        "description": (
            "TempAct versus TempSet signed/absolute deviation for one zone inside one Step ID. "
            "Optional abs_threshold uses an experimental_rule count only."
        ),
        "read_only": True,
        "requires_approval": False,
    },
    "group_summary": {
        "description": (
            "Count rows for each label of one named column. "
            "If value_column is given, also return count, mean, min, max, and std of that numeric column inside each label. "
            "The caller must supply the column names."
        ),
        "read_only": True,
        "requires_approval": False,
    },
}


def _as_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def build_langchain_tools(
    domain_id: str = "general_manufacturing",
    *,
    visible_tools: list[str] | None = None,
    enforce_path_gate: bool = True,
    rulebook_hit_filter: Any | None = None,
) -> list[StructuredTool]:
    """KMX tools bound to ``domain_id`` behaviour (search keywords, preprocess rules, rulebook).

    ``visible_tools`` overrides which tools are registered (default: the domain allow-list);
    ``enforce_path_gate=False`` disables the domain path globs inside inspect/preprocess.
    """
    profile = get_domain_profile(domain_id)
    allowed = set(visible_tools if visible_tools is not None else allowed_tools_for(domain_id))
    keywords = list(profile.get("catalog_keywords") or [])

    tools: list[StructuredTool] = []

    if "search_datasets" in allowed:

        def _search(query: str) -> str:
            return _as_json(search_datasets(query, domain_keywords=keywords))

        tools.append(
            StructuredTool.from_function(
                func=_search,
                name="search_datasets",
                description=TOOL_SPECS["search_datasets"]["description"],
            )
        )

    if "inspect_dataset" in allowed:

        def _inspect(path_or_name: str) -> str:
            return _as_json(inspect_dataset(path_or_name, domain_id=domain_id, enforce_path_gate=enforce_path_gate))

        tools.append(
            StructuredTool.from_function(
                func=_inspect,
                name="inspect_dataset",
                description=TOOL_SPECS["inspect_dataset"]["description"],
            )
        )

    if "preprocess_data" in allowed:

        def _preprocess(path_or_name: str) -> str:
            return _as_json(preprocess_data(path_or_name, domain_id=domain_id, enforce_path_gate=enforce_path_gate))

        tools.append(
            StructuredTool.from_function(
                func=_preprocess,
                name="preprocess_data",
                description=TOOL_SPECS["preprocess_data"]["description"],
            )
        )

    if "rulebook_lookup" in allowed:

        def _rulebook(query: str) -> str:
            payload = rulebook_lookup(query, domain_id=domain_id)
            hits = (payload.get("data") or {}).get("hits")
            if rulebook_hit_filter is not None and isinstance(hits, list):
                payload["data"]["hits"] = rulebook_hit_filter(hits)
                payload["data"]["count"] = len(payload["data"]["hits"])
            return _as_json(payload)

        tools.append(
            StructuredTool.from_function(
                func=_rulebook,
                name="rulebook_lookup",
                description=TOOL_SPECS["rulebook_lookup"]["description"],
            )
        )

    if "summarize_quality" in allowed:

        def _quality(path_or_name: str) -> str:
            return _as_json(summarize_quality(path_or_name))

        tools.append(
            StructuredTool.from_function(
                func=_quality,
                name="summarize_quality",
                description=ANALYSIS_TOOL_SPECS["summarize_quality"]["description"],
            )
        )

    if "trace_step_summary" in allowed:

        def _trace(path_or_name: str, step_id: str, column: str) -> str:
            return _as_json(trace_step_summary(path_or_name, step_id, column))

        tools.append(
            StructuredTool.from_function(
                func=_trace,
                name="trace_step_summary",
                description=ANALYSIS_TOOL_SPECS["trace_step_summary"]["description"],
            )
        )

    if "setpoint_deviation" in allowed:

        def _deviation(path_or_name: str, step_id: str, zone: str, abs_threshold: float | None = None) -> str:
            return _as_json(setpoint_deviation(path_or_name, step_id, zone, abs_threshold=abs_threshold))

        tools.append(
            StructuredTool.from_function(
                func=_deviation,
                name="setpoint_deviation",
                description=ANALYSIS_TOOL_SPECS["setpoint_deviation"]["description"],
            )
        )

    if "group_summary" in allowed:

        def _group(path_or_name: str, group_column: str, value_column: str | None = None) -> str:
            return _as_json(group_summary(path_or_name, group_column, value_column))

        tools.append(
            StructuredTool.from_function(
                func=_group,
                name="group_summary",
                description=ANALYSIS_TOOL_SPECS["group_summary"]["description"],
            )
        )

    return tools


def list_tool_registry(domain_id: str | None = None) -> list[dict[str, Any]]:
    allowed = set(allowed_tools_for(domain_id)) if domain_id else set(TOOL_SPECS)
    return [
        {"name": name, **spec, "enabled_for_domain": name in allowed if domain_id else True}
        for name, spec in TOOL_SPECS.items()
        if (name in allowed if domain_id else True)
    ]
