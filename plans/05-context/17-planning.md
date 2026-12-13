# 17 · Compare planning strategies

[Stage 5 · Context and planning](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [16b · Review a cross-app handoff](../../plans/05-context/16b-cross-app.md). Verify the checkout before continuing.

## Does an explicit plan improve verified outcomes under the same budget?

Compare one-step decisions with a short revisable plan on resettable tasks. Share the verifier, model, actions and total budgets. Label planning tokens and replan triggers. Remove the plan in a paired ablation.

Use the [reasoning experiments](../../LEARNING.md#reasoning) to inspect the first decision where the two strategies disagree. Record each proposed action, observable prerequisite and expected effect. Test one new strategy at a time.

**Scope limit** · Run comparisons in simulation only. Keep the simpler strategy if additional planning has no demonstrated advantage.

## Acceptance checks

- Confirm that separate reviews in 16a and 16b passed, including refusal of an unauthorized destination. Exclude assisted handoffs from autonomous success counts.
- Freeze the primary metric and families before running. Include interrupted and impossible goals.
- Report paired completion, false claims, unnecessary actions and time. Check a plan cannot preapprove future actions.

## Handoff

**2026-12-13 · Verification.** The paired trials on seeds 31 and 32 scored 7/10 in each mode. Planning consumed 19 calls versus 36 direct. Preserve both as experimental controls. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Context.swift, Planner.swift, AgentLab.swift and worker/agent.py add sampling presets, direct and planned proposals, criticism, voting and paired sweeps. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check actual context, cost accounting, cancellation and model changes on paired cases.

**2026-12-13 · ContextTests.swift.** Direct planning comparison finished. Short plan showed no advantage. Desktop dependency remains open. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the decision on planning defaults, uncertainty and examples worth studying with memory.

**Stage review** · A learner can inspect a context change, restore a preset and compare planning strategies in simulation. Separate desktop checks demonstrate reviewed sequences and handoffs without carrying approvals between windows.

After review · [18 · Review a remembered preference](../../plans/06-memory/18-preferences.md)
