# Tool Registry

| Tool | Read-only | Approval | Implementation |
|---|---|---|---|
| `search_datasets` | yes | auto | Catalog JSON + sample files |
| `inspect_dataset` | yes | auto | CSV/JSON field profiling |
| `preprocess_data` | yes | auto | `manufacturing.preprocess_bytes` |

Common result envelope: `tool`, `ok`, `data`, `error`, `elapsed_ms`, `read_only`, `requires_approval`, `used_data`, `used_models`.

Follow-on tools (not yet wired as LangChain tools): retrieve_ontology, map_semantic_fields, generate_aas_draft, validate_mapping, generate_dcat_metadata, invoke_ai_model, register_catalog.
