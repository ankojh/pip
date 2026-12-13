# 23 · Bound a longer run

[Stage 7 · Long-running tasks](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Planned

Read the handoff from [22 · Reconcile before resuming](../../plans/07-long-runs/22-reconcile.md). Verify the checkout before continuing.

## When is extra inference or another model worth the delay?

Add visible remaining time, action limits and a bounded replanning policy. Test a deliberate model change at a paused boundary. Rebuild model-specific context, invalidate incompatible caches and show the effective diff. Evaluate revocable autonomy in simulation before any authorized disposable desktop trial.

**Scope limit** · Keep one input owner and one loaded model. Defer parallel desktop sessions.

## Acceptance checks

- Compare staying with one model against switching under the same total budget. Include reload time, peak memory and lost context.
- Stop on takeover, expiry, unclear consequences or scope change. Confirm no preset or model can raise limits or authorize consequential actions.

## Handoff

Record the measured switching tradeoff, allowed operating scope and any unverified live behavior.

**Stage review** · A person can inspect progress, interrupt a run and reconcile it after restart without duplicating an effect. Budgets and authority remain enforceable.

After review · [24 · Establish a reference pass](../../plans/08-research/24-reference.md)
