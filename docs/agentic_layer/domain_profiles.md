# Domain Profiles

Location: `data/agentic_layer/domain_profiles/*.json`  
Loader: `kmx_agent.domain.profiles`  
Adaptation helpers: `kmx_agent.domain.adaptation`

## Profiles (v1.1)

| domain_id | Tools | Rulebook | Notes |
|---|---|---|---|
| `general_manufacturing` | search, inspect, preprocess, rulebook_lookup | field_dictionary | Broad path globs |
| `semiconductor_ald` | search, inspect, rulebook_lookup | mock (synthetic) | No preprocess; ALD path allowlist; prefers qwen2.5 if installed |
| `automotive` | search, inspect, preprocess | field_dictionary | BMS-focused preprocess rules; preprocess approval_required |

## Adaptation knobs

- `allowed_tools` — registry / LangChain tool build filter
- `preprocess_rules` — post-process real `preprocess_data` output (no fake success)
- `ai_models` — preferred Ollama models per domain
- `rulebook_source` — `field_dictionary` | `mock` via `get_rulebook_adapter`
- `execution_constraints.max_tool_calls` / `path_allow_globs` — runtime gates

See also: [native_domain_eval_report.md](./native_domain_eval_report.md)
