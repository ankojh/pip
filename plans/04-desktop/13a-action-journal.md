# 13a · Record intent before input

[Stage 4 · Controlled macOS use](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [13 · Compare observation channels](../../plans/04-desktop/13-channels.md). Verify the checkout before continuing.

## What if Pip closes just as a click is sent?

Extend the Swift evidence store with a durable action journal. Use an inert test adapter. Assign each reviewed intent a unique ID, run, generation, scoped target reference, effect description and time. Commit before the adapter can be called. Recheck cancellation, authority and target immediately before sending. A confirmed cancellation before sending may close the intent as unsent.

Append dispatch acknowledgement and observed result separately. An incomplete intent or uncertain outcome survives restart as unresolved. Block further live dispatch on restart until reconciled. Show the last verified state and offer handback. Until Session 22, require a person to check the outcome and record evidence or end the run with the uncertainty preserved. Ending a run cannot authorize a duplicate.

**Scope limit** · No live input. Keep raw images, typed values and credentials out of journal metadata.

## Acceptance checks

- Crash before commit, between commit and send, after send and after verification. Show the correct last known state and zero automatic resends in each case.
- Fail the write, fill the disk and cancel during commit. Confirm an uncommitted intent never reaches the adapter. A failed outcome write must leave the intent unresolved.
- Delete history with an unresolved effect. Verify the payload is removed, continuation is cancelled and the unresolved state still prevents automatic resubmission.
- Reopen minimal history without payloads and confirm a repeated request ID cannot send twice.

## Handoff

**2026-12-13 · Verification.** Verified redacted receipts across database reopen, including refusal of a second intent before confirmation. The new journal test used a temporary database. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Journal.swift, Rehearsal.swift, RehearsalView.swift and SurfaceApp.swift add redacted receipts and per-effect review of helper clicks, bounded scroll, approved text and manual transfers. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Live verification remains blocked on disposable Mac review. Check lock, field identity, stale approvals, takeover and crash recovery. Keep autonomy disabled.

**2026-12-13 · Journal.swift.** Reopen, corrupt data, crash gap and duplicate tests pass. Disk exhaustion tests pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Document transaction boundaries, blocked states and the crash test matrix for the first live action.

Next session · [14 · Deliver one reviewed click](../../plans/04-desktop/14-reviewed-input.md)
