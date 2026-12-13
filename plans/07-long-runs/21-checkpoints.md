# 21 · Checkpoint verified progress

[Stage 7 · Long-running tasks](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [20 · Test for harmful reuse](../../plans/06-memory/20-transfer.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## What survives an interruption?

Extend the [existing action journal](../04-desktop/13a-action-journal.md) with an evidence-linked ledger of confirmed conditions, unresolved questions, remaining budgets and pending intents. Show the last confirmed effect separately from the latest proposal. Save ordered intent and result events across restarts.

**Scope limit** · Start with read-only recovery. Never automatically replay the last action.

## Acceptance checks

- Interrupt a simulated run before dispatch, after dispatch and after verification. Check order and recover the correct ledger each time.
- Reopen with a deleted artifact and show the gap. A historical snapshot cannot regain live authority.

## Handoff

**2026-12-13 · Implementation follow-up.** AgentLab.swift, Resources.swift, Rehearsal.swift and Journal.swift add paused simulation checkpoints, budget reservations, memory pressure handling and read-only input history. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise restart, low memory, model replacement and ambiguous outcomes. Desktop promotion remains blocked.

**2026-12-13 · Recovery.swift.** Tested checkpoint recovery. Verify live interruption separately. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the interruption matrix, persisted fields and unresolved cases.

Next session · [22 · Reconcile before resuming](../../plans/07-long-runs/22-reconcile.md)
