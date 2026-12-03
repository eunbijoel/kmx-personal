# Native Tool Calling & Domain Adaptation Report

**Branch:** `feature/kmx-agentic-layer`  
**Date (UTC):** 2026-12-02  
**Artifacts:** `data/agentic_layer/eval_results/`

| Artifact | Run ID |
|---|---|
| Comparative summary | `eval-compare-b114a272ce` |
| Model probe | `eval-model-probe-e0ba373a2d` |
| Keyword router | `eval-keyword-router-314e050803` |
| LLM router + fallback | `eval-live-046469f657` |
| Native smoke (allow_fallback=false) | see compare `deep_agents_native.smoke_failure_run_id` |

Unit tests: **41 passed** (`pytest -m "not integration"`). No push/PR.

---

## 1. 모델별 Native Tool Calling 성공 여부

Installed Ollama models (live `/api/tags` + `/api/chat` tools probe):

| Model | Tag capabilities | Live tools probe | Native tool calling |
|---|---|---|---|
| `gemma3:12b` | `completion`, `vision` | HTTP 400: `does not support tools` | **FAIL** |

`tools_capable_models`: **[]**

다운로드는 수행하지 않음. Native Deep Agents loop를 열려면 사용자 승인 후 예: `qwen2.5:7b` / `qwen2.5:14b` / `llama3.1:8b` pull 필요.

---

## 2. Native / Fallback 실행 결과

지표는 **분리** 기록됨. Fallback e2e 성공 ≠ Native 성공.

| Condition | Status | Native success rate | Fallback recovery | E2E completion | Tool calls | Mean ms |
|---|---|---:|---:|---:|---:|---:|
| Keyword Router | executed | N/A (no native) | 0.83 | **1.00** | 14 | ~0.4 |
| LLM Router + Fallback | executed | **0.00** | 0.875 | **0.92** | 10 | ~466 |
| Deep Agents Native | **N/A** (+ smoke fail) | **0.00** | N/A | **0.00** | 0 | ~615 |
| Domain-Adaptive Native | **N/A** | N/A | N/A | N/A | — | — |

Smoke (`allow_fallback=false`, T2 / general): native fails with tools-unsupported error; **no fallback credit**.

API run status now distinguishes `completed_via_fallback` vs native `completed` / `error`.

---

## 3. Domain Profile에 따른 실제 행동 차이

Profiles bumped to **v1.1.0**.

| Aspect | General | Semiconductor ALD | Automotive |
|---|---|---|---|
| Allowed tools | search, inspect, preprocess, **rulebook_lookup** | search, inspect, **rulebook_lookup** (**no preprocess**) | search, inspect, preprocess |
| Rulebook | `field_dictionary` → `FieldDictionaryRulebookAdapter` | `mock` → `JsonRulebookAdapter` | `field_dictionary` |
| AI models (preferred) | `gemma3:12b` | `qwen2.5:14b`, `qwen2.5:7b`, `gemma3:12b` | `gemma3:12b` |
| Selected installed model | gemma3:12b | gemma3:12b (preferred qwen **not installed**) | gemma3:12b |
| Path constraints | `*.json`/`*.csv` | `semi_ald*` / ald samples only | BMS/workbench/auto globs |
| max_tool_calls | 6 | 3 | 4 |
| Preprocess rules | manufacturing_default + quality keys | disabled (tool absent) | automotive_bms + BMS alias focus |
| Approval | preprocess auto | preprocess **blocked** | preprocess **approval_required** |

Verified behaviors (unit + live):

- Semiconductor rejects `inspect_dataset("workbench_bms.json")` via path gate; ALD sample allowed.
- Automotive preprocess returns `domain_label=automotive` and domain adaptation annotations.
- Semiconductor `rulebook_lookup` uses mock adapter metadata.
- Tool registry / LangChain tool lists differ per domain.

---

## 4. 테스트 결과

- Non-integration: **41 passed**, 5 integration deselected.
- Comparative harness executed Keyword + LLM/Fallback; Native / Domain-Adaptive Native marked **N/A** (no tools-capable model).
- HITL path from prior work remains via fallback when `auto_approve=false`.

---

## 5. 신규 구현 vs 재사용

**New**

- `kmx_agent/model_capabilities.py` — install list + live tools probe (no auto-download)
- `kmx_agent/domain/adaptation.py` — path gates, preprocess domain rules, rulebook/model helpers
- `kmx_agent/tools/rulebook_lookup.py` — real `RulebookAdapter.search` wrapper
- Harness: native/fallback split metrics, keyword router, comparative eval, model probe
- Bridge: `allow_fallback`, `execution_path` traces; never credit fallback as native
- Domain profile v1.1 fields: `execution_constraints`, `preprocess_rules`, differentiated `allowed_tools` / `ai_models` / `rulebook_source`

**Reused**

- `deepagents-code` create_cli_agent loop
- Existing KMX tools `search_datasets` / `inspect_dataset` / `preprocess_data` (+ manufacturing `preprocess_bytes`)
- `manufacturing_agent.rulebook` adapters (`field_dictionary`, `mock`)
- Local policy gateway (not K-EDC)
- Prior evaluation task suite & store/UI routes

---

## 6. 아직 해결되지 않은 문제

1. **No tools-capable Ollama model installed** → Deep Agents Native Tool Loop and Domain-Adaptive Native remain **N/A**.
2. Preferred semiconductor models (`qwen2.5:*`) are not local; runtime falls back to `gemma3:12b`.
3. LLM Router + Fallback E2E ~0.92 on the reduced live subset (not 1.0) — remaining misses are domain-constraint / empty-expected edge cases, not silent fake success.
4. True native HITL via Deep Agents `interrupt_on` still unproven until a tools-capable model is available.

**Next action requiring your approval:** download a tools-capable model, e.g. `ollama pull qwen2.5:7b` (or 14b), then re-run `python scripts/run_agentic_eval.py --compare-only`.
