# 10 · Act once and verify

[Stage 3 · Isolated agent loop](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [09 · Build resettable worlds](../../plans/03-simulation/09-worlds.md). Verify the checkout before continuing.

## Which evidence distinguishes a transition from a completed operation?

Connect the real predictor to one simulated action under Swift control. Record intent before dispatch and acquire a fresh observation afterward. Show before and after images with separate delivery, transition, operation and goal assessments. Pause before a second decision.

**Scope limit** · Keep live permissions absent and multi-step autonomy disabled.

## Acceptance checks

- Check an accepted action, stale target, unchanged state and delayed effect. Ensure a single step can emit at most one action.
- Include a case where a visible response leaves the goal incomplete. Compare the operator assessment with hidden state after the run.

## Handoff

**2026-12-13 · Implementation follow-up.** Scenario.swift, AgentLab.swift and AgentView.swift add five synthetic tasks, independent outcomes, bounded stepping and simulation forks. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise new seeds and false completion, handoff failure, cancellation and stale state.

**2026-12-13 · WorldTests.swift.** Simulated actions, delayed observations and false claims tested. Expand verification ladder. See [verification commands and evidence](../../evidence/RESULTS.md).

Document one disagreement between visible evidence and ground truth, or the cases checked if none occurred.

Next session · [11 · Run, stop and recover](../../plans/03-simulation/11-bounded-loop.md)
