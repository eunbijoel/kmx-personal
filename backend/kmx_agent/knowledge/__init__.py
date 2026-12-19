"""Domain knowledge loaders for the Agentic Layer (separate from evaluation gold)."""

from kmx_agent.knowledge.ald_field_dictionary import load_ald_field_dictionary, passages_from_dictionary

__all__ = ["load_ald_field_dictionary", "passages_from_dictionary"]
