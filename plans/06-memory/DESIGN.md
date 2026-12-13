# Stage 6 · Experience and memory

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## What should Pip remember next time?

You correct Pip after it uses an import date. You mean the day a photo was taken whenever you refer to a photo by date.

### What you see

Pip offers a draft preference in ordinary language. Source, scope and expiry are visible. It has no effect until you save it.

### What you do

Choose **Save preference**, then open a new example with the capture and import dates reversed. The saved rule favors the June 18 capture. **Forget** removes the rule and shows what Pip would need to ask again.

### What you can inspect

Inspect why the item was retrieved, the text it added and which evidence it displaced. A learned multi-step procedure takes a separate path through changed-layout and mismatch tests before reuse.

### Technical details · Retrieval and reuse

Compare the candidate set before and after filtering. Show scope, source, expiry, match reason and rank where available. Highlight the exact inserted block, its token cost and any displaced input. Compare no-memory, relevant-memory and stale-memory outcomes. Deletion must invalidate derived retrieval entries and mark replay gaps.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If the user explicitly asks for an import date, that request wins. If the capture date is missing, ask. A repeatedly misleading procedure goes into quarantine.

### What this teaches

A preference can help on a fresh run. It never gives Pip permission to click.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

## Build sessions

- [18 · Review a remembered preference](./18-preferences.md)
- [19 · Validate a reusable procedure](./19-procedures.md)
- [20 · Test for harmful reuse](./20-transfer.md)
