# Stage 4 · Controlled macOS use

[Roadmap](../../PLAN.md#11-delivery) / [Shared visual language](../../PLAN.md#visual-direction)

## What does Pip look like on my Mac?

You are working in a disposable photo window. You ask Pip to favorite the June 18 sunset. The photo window stays in front.

### What you see

Pip's compact strip expands for review. The request stays visible above “I found your sunset.” A thin cyan line beside “Ready for review · No changes yet” marks the current state. The chosen photo has a bright outline and a label. Under the other two photos, show the mismatches in plain language. **Stop** stays available.

### What you do

The review names the window, date and exact control. Choose **Add to Favorites** to approve one click or take over. When the heart fills, Pip says what changed and what it still needs to verify. A separate observation can confirm the saved item. Collapse to the strip without losing status.

### What you can inspect

Choose **Why this photo?** to compare the June 18 date and sunset against the alternatives. Inspect the captured window without Pip's overlays, the target at native scale and the current focus check. An isolated copy can compare pixels with Accessibility information.

### Technical details · Capture and dispatch

Overlay the model point on the masked capture. Trace the conversion to window and display points with scale, offset and capture time. Show which observation channels were available. Place the approval scope beside the final focus and freshness checks. Show a committed intent separately from evidence that the action was sent. A rejected proposal has no sent event.

Use the [shared inspector](../../PLAN.md#technical-inspector) for this step.

### If it goes wrong

If focus moves while review is open, invalidate approval. Say “The window changed. I did not click.” Offer **Observe again**. If permission is denied, keep offline Lab available.

### What this teaches

You control when the pointer moves. Reviewing a saved decision cannot operate the current desktop.

*The photo library is an invented example. Its labels, dates and results belong in design and test fixtures only. The operator must work without prior knowledge of this task.*

### Interrupted action

While checking, show the last confirmed effect and any pending intent separately. On restart an unresolved intent blocks input. Offer **Check outcome** or **Take over**. A saved record can never send another click.

## Build sessions

- [12 · Observe a selected surface](./12-observe.md)
- [13 · Compare observation channels](./13-channels.md)
- [13a · Record intent before input](./13a-action-journal.md)
- [14 · Deliver one reviewed click](./14-reviewed-input.md)
