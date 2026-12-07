# Agentic Layer — Development Log

## Session 2026-12-02

### Git baseline
- Branch created: `feature/kmx-agentic-layer` from `main` @ `42a946e`
- Remote push/PR: **not performed** (per task instructions)
- Baseline pytest: 31 passed (`-m "not integration"`)

### Phase 0
- Analyzed kmx-personal, coding_agent (gh + shallow `_ref` clone, gitignored), eunbi-catena local tree
- Installed `deepagents-code[ollama]==0.1.88` in backend venv
- Smoke: `create_cli_agent` returns `CompiledStateGraph`
- Wrote `docs/agentic_layer/baseline.md`

### Phase 1–5 (first slice)
- Added `backend/kmx_agent/` Deep Agents bridge + events + store
- Tools: `search_datasets`, `inspect_dataset`, `preprocess_data`
- Domain profiles: general / semiconductor_ald (synthetic) / automotive
- Local policy gateway (explicitly not K-EDC)
- Task classification orchestration starter
- UI `/agentic-layer`, API `/ui/api/agentic/*`
- Tests: `tests/test_agentic_layer.py`
- Regression: `pytest -m "not integration"` → **36 passed**
- Live Deep Agents `@integration` test present but optional
- No remote push/PR

### Evaluation / Live E2E (same day)
- Ollama model: `gemma3:12b` only; **native tool-calling unsupported** (HTTP 400)
- Added `fallback_runtime` + bridge recovery; HITL interrupt/resume via fallback
- Harness metrics + keyword vs LLM selection + 3-domain live suite
- Artifacts: `eval-full-fe70572fa8`, `eval-select-f579f192df`, `eval-live-b8c56b755d`, `eval-hitl-0f98772cd5`
- Report: `docs/agentic_layer/evaluation_report.md`
- Pytest `-m "not integration"`: **39 passed**
- Remote push/PR: **not performed**

### Native probe + Domain adaptation (same day)
- Live model probe: only `gemma3:12b`; tools unsupported → Native / Domain-Adaptive Native = **N/A**
- Native vs Fallback metrics separated (`native_tool_calling_success_rate` ≠ fallback e2e)
- Domain profiles v1.1: differentiated tools, preprocess rules, rulebook, path gates, ai_models
- New: `rulebook_lookup`, `model_capabilities`, comparative harness
- Compare artifact: `eval-compare-b114a272ce`; report: `docs/agentic_layer/native_domain_eval_report.md`
- Pytest `-m "not integration"`: **41 passed**
- No model download (awaiting user approval); no push/PR
