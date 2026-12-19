"""Load the ALD field dictionary used as Domain Knowledge only."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "data" / "agentic_layer" / "knowledge" / "ald_field_dictionary.json"


@lru_cache(maxsize=1)
def load_ald_field_dictionary(path: str | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ALD field dictionary must be a JSON object")
    return payload


def passages_from_dictionary(dictionary: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Turn dictionary entries into retrieval passages. Never includes gold numbers."""
    doc = dictionary or load_ald_field_dictionary()
    passages: list[dict[str, str]] = []
    for field in doc.get("fields") or []:
        name = str(field.get("name") or "").strip()
        meaning = str(field.get("meaning") or "").strip()
        if not name or not meaning:
            continue
        text = f"{name}: {meaning}"
        if field.get("pairs_with"):
            text += f" Pairs with {field['pairs_with']} as {field.get('pair_role', 'related')}."
        if field.get("unit"):
            text += f" Unit note: {field['unit']}."
        passages.append({"id": f"field:{name}", "text": text, "rule_class": str(field.get("rule_class") or "")})
    for pair in doc.get("step_pairs_verified") or []:
        name = str(pair.get("step_name") or "").strip()
        step_id = str(pair.get("step_id") or "").strip()
        if name and step_id:
            passages.append(
                {
                    "id": f"step:{name}",
                    "text": f"ALD step name {name} has Step ID {step_id}.",
                    "rule_class": "data_observed",
                }
            )
    for rule in doc.get("analysis_rules") or []:
        if str(rule.get("rule_class")) != "data_observed":
            continue
        rid = str(rule.get("id") or "rule")
        passages.append({"id": f"rule:{rid}", "text": str(rule.get("description") or ""), "rule_class": "data_observed"})
    return [item for item in passages if item.get("text")]
