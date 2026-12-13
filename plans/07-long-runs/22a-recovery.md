# 22a · Rehearse recovery across applications

[Stage 7 · Long-running tasks](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Blocked

Read the handoff from [22 · Reconcile before resuming](../../plans/07-long-runs/22-reconcile.md). Verify the checkout before continuing.

## When is it safe to continue after the screen changes?

Start with the reviewed handoff from Session 16b. In simulation inject delayed updates, moved controls, changed focus, user intervention, permission loss and a restart with an uncertain effect. Pair each disruption with a clean run. Observe again, reconcile evidence and preserve remaining limits. Replan only from confirmed conditions.

Repeat supported cases on authorized disposable windows with per-action review. Restore the goal, never an old approval. Require a new target check after every handoff. When evidence cannot settle an effect, block repetition and hand back.

**Scope limit** · Do not enable autonomous Mac input. A new process, model or plan cannot clear an unresolved effect.

## Acceptance checks

- Include one completed but unacknowledged action and one genuinely failed action. Skip the former and require fresh review for a changed proposal after the latter.
- Compare verified recovery, correct handback, false completion, duplicate effects, latency and intervention counts by family against predeclared limits.
- Stop during each recovery state and verify no later dispatch. Block any untested or failing scope from Session 23 autonomy.

## Handoff

**2026-12-13 · Implementation follow-up.** Journal.swift, Rehearsal.swift, RehearsalView.swift and SurfaceApp.swift add redacted receipts and per-effect review of helper clicks, bounded scroll, approved text and manual transfers. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Live verification remains blocked on disposable Mac review. Check lock, field identity, stale approvals, takeover and crash recovery. Keep autonomy disabled.

**2026-12-13 · HandoffTests.swift.** Simulated interruption and double-write prevention passed. Real interruption matrix awaits earlier reviews. See [verification commands and evidence](../../evidence/RESULTS.md).

List evidence for each recovered or blocked case and the precise scopes eligible for further testing.

Next session · [23 · Bound a longer run](../../plans/07-long-runs/23-budgets.md)
