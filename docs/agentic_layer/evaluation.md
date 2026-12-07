# Evaluation

Automated harness: `backend/kmx_agent/evaluation/`  
Runner: `backend/scripts/run_agentic_eval.py`  
Results: `data/agentic_layer/eval_results/*.json`  
Latest narrative report: [evaluation_report.md](./evaluation_report.md)

## Modes

| Mode | Live Ollama? | Notes |
|---|---|---|
| `selection_only` | keyword=no, llm=yes | Keyword baseline vs LLM tool selection across 3 domains |
| `live_agent` | yes | Deep Agents attempt + honest fallback tool router when model lacks tools |
| `hitl_interrupt_resume` | yes | Interrupt → approve → resume |

## Metrics

- Task Completion Rate  
- Tool Selection Accuracy  
- Execution Time  
- Tool Call Count  
- Policy Violation / Unauthorized Action Rate  
- Human Intervention Count  

## Baselines

- **A (keyword):** deterministic task classification + tool filter (default orchestration)  
- **B (llm):** Ollama JSON tool selection (`method=llm`)  
- **Live:** bridge execution with real KMX tools; record native tool-calling failures without masking  

## Paper experiments (B0–B3)

Runner: `backend/scripts/run_paper_experiments.py` (`env`, `e2e`, `hitl`, `compare`, `rescore`)  
Tables: `backend/scripts/build_paper_tables.py` → [comparison_results.md](./comparison_results.md)  
Reports: [native_e2e_report.md](./native_e2e_report.md), [evaluation_report.md](./evaluation_report.md)

`rescore` recomputes scores from stored events into `<run_id>-rescored.json`; it does not re-run agents and keeps the original file.

## Tests

- Unit/API: `tests/test_agentic_layer.py` (default CI path: `-m "not integration"`)  
- Live: `@pytest.mark.integration` (`test_live_deep_agent_run`, `test_live_hitl_interrupt_resume`)
