# Orchestration

## Deep Agents default
`create_cli_agent` runs the model↔tools loop with recursion limit and checkpoints.

## KMX Domain-Adaptive additions (`orchestration.py`)
- Task classification from natural language (search / inspect / preprocess / general)
- Filter suggested tools by Domain Profile allow-list
- Record selection rationale on each run

This is intentionally thin in the first slice. Multi-agent / planner subagents are not enabled.
