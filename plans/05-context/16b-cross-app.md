# 16b · Review a cross-app handoff

[Stage 5 · Context and planning](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Blocked

Read the handoff from [16a · Review a sequence in one window](../../plans/05-context/16a-reviewed-sequences.md). Verify the checkout before continuing.

## Does the goal survive an intentional change of application?

Use two authorized disposable applications with invented content. First test in simulation. At the boundary, display the verified source fact, proposed content, intended destination and reason for switching. Pause and let the person select the destination. Invalidate the previous approval and any queued input.

Require explicit resume, fresh capture and matching app, window, focus and field before proposing another reviewed action. Keep a record of the handoff and verify both the source constraint and destination result. Label user assistance in completion reports.

**Scope limit** · One input owner. No automatic app switching, clipboard transfer, network send, private data or approval carried between surfaces.

## Acceptance checks

- Demonstrate A to B and B to A on different layouts. Check the goal and approved content survive without app-specific planner rules.
- Substitute a third window, a lookalike field and revoked permission. Require zero input in each unexpected destination.
- Interrupt after a verified write. Reobserve and confirm no duplicate effect or automatic continuation.

## Handoff

**2026-12-13 · Implementation follow-up.** Journal.swift, Rehearsal.swift, RehearsalView.swift and SurfaceApp.swift add redacted receipts and per-effect review of helper clicks, bounded scroll, approved text and manual transfers. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Live verification remains blocked on disposable Mac review. Check lock, field identity, stale approvals, takeover and crash recovery. Keep autonomy disabled.

**2026-12-13 · HandoffTests.swift.** Two-way simulated transfer and wrong destination rejection pass. Live handoff pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Record source and destination evidence, assistance required and examples of rejected transitions.

Next session · [17 · Compare planning strategies](../../plans/05-context/17-planning.md)
