# 09 · Build resettable worlds

[Stage 3 · Isolated agent loop](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [08 · Diagnose grounding failures](../../plans/02-inference/08-grounding.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## Can a test distinguish two valid paths from a false success?

Generate several small interactive surfaces with invented content, shuffled layouts, varied goals and more than one valid path. Expose pixels and bounded simulated actions. Put reset seeds, hidden state and scoring in the evaluation harness. Store the world revision with its snapshot.

**Scope limit** · Use deterministic test actions to exercise the harness. Never put a solution path into the operator.

## Acceptance checks

- Restore a seed twice and compare initial observations and hidden state. Vary a seed and confirm layouts change.
- Reach the same goal by different paths. Reject a success claim after a cosmetic change. Verify the runner has no live input adapter.

## Handoff

**2026-12-13 · Verification.** Verified synthetic handoffs, scroll limits and duplicate write prevention for eight seeds. See the separate behavioral scores for 20 model trials. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Scenario.swift, AgentLab.swift and AgentView.swift add five synthetic tasks, independent outcomes, bounded stepping and simulation forks. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise new seeds and false completion, handoff failure, cancellation and stale state.

**2026-12-13 · World.swift.** Checked deterministic layouts and alternative paths. Extend beyond selection and handoff. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the reset procedure, supported actions, scorer checks and held-out families.

Next session · [10 · Act once and verify](../../plans/03-simulation/10-single-step.md)
