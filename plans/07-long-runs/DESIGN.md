# Stage 7 · Long-running tasks

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## What happens if Pip stops halfway through?

Pip was organizing a set of trip photos when it was interrupted. It recorded the click on the June 18 heart, but missed the result.

### What you see

The last screen is marked historical. Earlier confirmed steps have checks. The missing result has a question mark. The next click is blocked because clicking twice could un-favorite the photo.

### What you do

Choose **Check current state**. Under fresh permission the photo appears in Favorites. Pip records the existing result and skips the duplicate click. The remaining work stays paused for review.

### What you can inspect

Open the checkpoint to compare the earlier intent, fresh evidence, remaining time and actions. Any model or permission change is visible before continuation.

### Technical details · Recovery ledger

Put persisted intent and observed result on separate rows with timestamps. Match each event to its dispatch ID and cancellation generation. Mark the first missing result. Show historical and fresh observations side by side, the reconciliation rule, remaining budgets and whether another dispatch is allowed.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If a new screen cannot settle what happened, keep the duplicate click blocked. Offer handback and stop. A missing acknowledgement alone never justifies a retry.

### What this teaches

Resuming safely means finding out what already happened before deciding what to do next.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

### Recovery across windows

At an interrupted handoff show the previous destination beside the current one, the last verified change and remaining limits. Offer **Resume review** only after reconciliation. When evidence is incomplete, explain what the person needs to check.

## Build sessions

- [21 · Checkpoint verified progress](./21-checkpoints.md)
- [22 · Reconcile before resuming](./22-reconcile.md)
- [22a · Rehearse recovery across applications](./22a-recovery.md)
- [23 · Bound a longer run](./23-budgets.md)
