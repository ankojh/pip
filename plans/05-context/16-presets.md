# 16 · Save a reproducible comparison

[Stage 5 · Context and planning](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [15 · Edit context blocks](../../plans/05-context/15-context-blocks.md). Verify the checkout before continuing.

## Can another session reconstruct the same experiment?

Save named settings snapshots and isolated branches with parent decision IDs. Follow [experiment management](../../LAB.md#experiment-management). Preview and cap a one-variable sweep, then run a bounded paired comparison across cases and export a redacted manifest with tabular metrics. Validate imports as inert data. Explain skipped settings and unavailable artifacts.

**Scope limit** · No live adapter in a comparison. Keep batch size bounded.

## Acceptance checks

- Round-trip a preset and rebuild a permitted comparison in a clean environment. Check immutable parent records and effective settings.
- Cancel a sweep and check partial results, remaining budgets and immutable baseline. Confirm a desktop-derived branch can only predict.
- Reject unsupported schemas, unsafe references and permission changes. Report incomplete trials and differences in runtime versions.

## Handoff

**2026-12-13 · Implementation follow-up.** Context.swift, Planner.swift, AgentLab.swift and worker/agent.py add sampling presets, direct and planned proposals, criticism, voting and paired sweeps. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check actual context, cost accounting, cancellation and model changes on paired cases.

**2026-12-13 · ContextTests.swift.** Preset round-trip and bounds checks passed. Clean import of full experiments pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Document the manifest schema, reproducible example and limits of replay.

Next session · [16a · Review a sequence in one window](../../plans/05-context/16a-reviewed-sequences.md)
