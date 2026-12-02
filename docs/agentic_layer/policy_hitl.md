# Policy & HITL

## Local Policy Gateway (`kmx_agent/policy.py`)
- Dispositions: `auto` / `approval_required` / `blocked`
- Explicitly `kedc_enforced=false`
- Does **not** replace Eclipse EDC / K-EDC

## Deep Agents mid-tool HITL
- Bridge supports interrupt/resume when `auto_approve=False`
- UI currently defaults to auto-approve for Phase 1 demos

## Existing Workbench HITL/Evidence
- Mapping approval with DID/VC roles remains at `/agent-workbench`
- Agentic runs store event traces + evidence summary under `data/agent_runtime/runs/`
