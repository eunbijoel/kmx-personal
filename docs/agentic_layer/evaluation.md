# Evaluation

Phase 6 harness not fully automated yet.

Planned comparisons:
- Baseline A: direct KMX API/tools
- Baseline B: single agent fixed tools
- Proposed: domain-adaptive + orchestration (+ policy)

Current automated checks: `tests/test_agentic_layer.py` (unit) and optional `@pytest.mark.integration` live Deep Agents run.
