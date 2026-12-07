# Policy & HITL

## Local Policy Gateway (`kmx_agent/policy.py`)
- Dispositions: `auto` / `approval_required` / `blocked`
- Explicitly `kedc_enforced=false`
- Does **not** replace Eclipse EDC / K-EDC

## Deep Agents mid-tool HITL
- Bridge supports interrupt/resume when `auto_approve=False`
- UI currently defaults to auto-approve for Phase 1 demos
- A rejected tool call emits a `tool_not_executed` trace; `resume()` adds a default reject message telling the model not to retry, and the system prompt asks it to report the step as not performed
- Measured (gemma4:31b): H1–H4 3/3 each after the reject fix, 0 re-requests, 0 tools executed before approval (`eval-paper-hitl-9584d31bed`); before the fix H2 reject 0/3 (`eval-paper-hitl-1f69515be5`)

## Known gaps
- `approval_required` is not enforced when `auto_approve=True`
- The gateway's keyword pre-check over-blocks ALD requests that mention preprocessing and does not recognise paraphrased exfiltration

## Existing Workbench HITL/Evidence
- Mapping approval with DID/VC roles remains at `/agent-workbench`
- Agentic runs store event traces + evidence summary under `data/agent_runtime/runs/`
