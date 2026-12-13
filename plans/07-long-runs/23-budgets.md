# 23 · Bound a longer run

[Stage 7 · Long-running tasks](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [22a · Rehearse recovery across applications](../../plans/07-long-runs/22a-recovery.md). Verify the checkout before continuing.

## When is extra inference or another model worth the delay?

Add visible remaining time, action limits and a bounded replanning policy. Test a deliberate model change at a paused boundary. Rebuild model-specific context, invalidate incompatible caches and show the effective diff. Follow the [model lifecycle](../../LAB.md#model-management) and [resource limits](../../LAB.md#resource-management). Test explicit download, verification, registration and removal independently of the run.

Freeze [release criteria](../../PLAN.md#release-decisions) on development data. Evaluate bounded autonomy on unseen simulation families. Require a passing 22a recovery review and passing simulation results before a supervised disposable desktop trial with separate consent. Restrict the trial to tested low-impact actions in one named window with visible stop, time and action caps. Keep application switches user-mediated. Require independent outcome checks on the Mac before offering that scope again.

**Scope limit** · Keep one input owner and one loaded model. Defer parallel desktop sessions.

## Acceptance checks

- Check cumulative limits after restart and model changes. Simulate a failed download, pressure and a failed switch. Preserve the baseline and leave execution paused.
- Compare staying with one model against switching under the same total budget. Include reload time, peak memory and lost context.
- Verify missing thresholds, failed recovery, untested actions and expired consent each block autonomous entry. Report held-out results separately from assisted trials.
- Stop on takeover, expiry, unclear consequences or scope change. Confirm no preset or model can raise limits or authorize consequential actions.

## Handoff

**2026-12-13 · Implementation follow-up.** AgentLab.swift, Resources.swift, Rehearsal.swift and Journal.swift add paused simulation checkpoints, budget reservations, memory pressure handling and read-only input history. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Exercise restart, low memory, model replacement and ambiguous outcomes. Desktop promotion remains blocked.

**2026-12-13 · Models.swift, Recovery.swift.** Verified cache hashes and budget expiry. Acquisition, pressure and matched model switching remain. Autonomy disabled. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the measured switching tradeoff, allowed operating scope and any unverified live behavior.

**Stage review** · A person can reconcile interrupted work without duplicating effects. Recovery tests cover cross-app handoffs. Limits survive restart, and untested or failing scopes stay in review mode.

After review · [24 · Establish a reference pass](../../plans/08-research/24-reference.md)
