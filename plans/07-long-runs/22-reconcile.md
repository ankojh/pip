# 22 · Reconcile before resuming

[Stage 7 · Long-running tasks](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [21 · Checkpoint verified progress](../../plans/07-long-runs/21-checkpoints.md). Verify the checkout before continuing.

## What should Pip do when an effect might already have happened?

Offer fresh observation, reconciliation, takeover and stop. Require fresh authority for a live continuation. Resolve an uncertain operation only with adequate new evidence. Otherwise keep it blocked or hand back. Replan from the last confirmed conditions.

**Scope limit** · Never assume a missing acknowledgement permits retry.

## Acceptance checks

- Inject a crash at every state, a delayed result and a changed destination. Independently count duplicate effects and post-stop actions.
- Demonstrate recovery when an operation succeeded, failed or remains unknowable. Verify budget accounting survives all three.

## Handoff

**2026-12-13 · Implementation follow-up.** AgentLab.swift, Resources.swift, Rehearsal.swift and Journal.swift add paused simulation checkpoints, budget reservations, memory pressure handling and read-only input history. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise restart, low memory, model replacement and ambiguous outcomes. Desktop promotion remains blocked.

**2026-12-13 · RecoveryTests.swift.** Unknown actions blocked. Delayed result reconciled. Live review pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Report recovery outcomes and block any path with duplicated or unauthorized effects.

Next session · [22a · Rehearse recovery across applications](../../plans/07-long-runs/22a-recovery.md)
