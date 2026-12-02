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
