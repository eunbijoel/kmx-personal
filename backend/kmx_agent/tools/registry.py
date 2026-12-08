from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import StructuredTool

from kmx_agent.domain.profiles import allowed_tools_for, get_domain_profile
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.rulebook_lookup import rulebook_lookup
from kmx_agent.tools.search_datasets import search_datasets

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


def _as_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def build_langchain_tools(
    domain_id: str = "general_manufacturing",
    *,
    visible_tools: list[str] | None = None,
    enforce_path_gate: bool = True,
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
            return _as_json(rulebook_lookup(query, domain_id=domain_id))

        tools.append(
            StructuredTool.from_function(
                func=_rulebook,
                name="rulebook_lookup",
                description=TOOL_SPECS["rulebook_lookup"]["description"],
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
