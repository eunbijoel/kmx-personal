"""Load the steel field dictionary. Passages carry meanings, not computed gold."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "data" / "agentic_layer" / "knowledge" / "steel_field_dictionary.json"


@lru_cache(maxsize=1)
def load_steel_field_dictionary(path: str | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("steel field dictionary must be a JSON object")
    return payload


def passages_from_steel_dictionary(dictionary: dict[str, Any] | None = None) -> list[dict[str, str]]:
    doc = dictionary or load_steel_field_dictionary()
    passages: list[dict[str, str]] = []
    for field in doc.get("fields") or []:
        name = str(field.get("name") or "").strip()
        description = str(field.get("official_description") or "").strip()
        if not name or not description:
            continue
        text = f"{name}: {description}."
        if field.get("unit"):
            text += f" Official unit: {field['unit']}."
        if field.get("unit_note"):
            text += f" {field['unit_note']}"
        labels = field.get("file_labels_observed") or []
        if labels:
            text += " Labels stored in the downloaded file: " + ", ".join(str(item) for item in labels) + "."
        aliases = [str(item) for item in field.get("aliases") or []]
        passages.append(
            {
                "id": f"steel:{name}",
                "text": text,
                "aliases": aliases,
                "rule_class": str(field.get("rule_class") or ""),
            }
        )
    return passages
