# 15 · Edit context blocks

[Stage 5 · Context and planning](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [14 · Deliver one reviewed click](../../plans/04-desktop/14-reviewed-input.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## What changes when relevant evidence moves or falls out of context?

Expose a draft of eligible history blocks, their order, source, trust and token cost. Allow reordering, history limits and output reservation. Show the resulting serialized input, omissions and full difference from the baseline. Keep policy and user constraints independent of editable content.

**Scope limit** · No durable memory or editable authority.

## Acceptance checks

- Move a relevant block to the beginning and end, then induce overflow. Verify actual tokens and omissions at the model boundary.
- Replay with a malicious screen instruction and verify it cannot modify permissions. Reset restores the baseline.

## Handoff

**2026-12-13 · Implementation follow-up.** Context.swift, Planner.swift, AgentLab.swift and worker/agent.py add sampling presets, direct and planned proposals, criticism, voting and paired sweeps. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check actual context, cost accounting, cancellation and model changes on paired cases.

**2026-12-13 · Context.swift.** Token overflow omitted a large note. Reordering and template variations need more tests. See [verification commands and evidence](../../evidence/RESULTS.md).

Record one paired position or truncation experiment with its budget and displaced evidence.

Next session · [16 · Save a reproducible comparison](../../plans/05-context/16-presets.md)
