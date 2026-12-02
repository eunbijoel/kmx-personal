# Agentic Layer Architecture

## Runtime

- Engine: `deepagents-code` (`create_cli_agent`) → LangGraph compiled graph
- Bridge: `backend/kmx_agent/bridge.py` (adapted from coding_agent; shell/skills/memory off)
- LLM: Ollama via `ollama:<model>` (default `OLLAMA_MODEL` / `gemma3:12b`)
- Checkpoints: SQLite under `data/agent_runtime/checkpoints.sqlite`

## Surfaces

| Surface | Path |
|---|---|
| UI | `/agentic-layer` |
| API | `/ui/api/agentic/*` |
| Existing Workbench (preserved) | `/agent-workbench` |

## Separation of concerns

| Layer | Owner |
|---|---|
| Tool-calling loop | Deep Agents / LangGraph |
| Domain allow-list + task classification | KMX `orchestration.py` + domain profiles |
| Local policy dispositions | KMX `policy.py` (**not** K-EDC) |
| Mapping HITL/Evidence product flow | Existing `manufacturing_agent` Workbench |

## Phase coverage (this branch)

1. Common runtime — implemented
2. Tools search/inspect/preprocess — implemented
3. Domain profiles — implemented (3 profiles)
4. Dynamic orchestration — starter (classification + allow-list)
5. Policy-aware HITL — local gateway + Workbench reuse; mid-tool interrupt supported by Bridge when `auto_approve=False`
6. Evaluation harness — pending
7. Industrial adapters — interface notes only
