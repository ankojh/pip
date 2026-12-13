# 13 · Compare observation channels

[Stage 4 · Controlled macOS use](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [12 · Observe a selected surface](../../plans/04-desktop/12-observe.md). Verify the checkout before continuing.

## Which decisions benefit from structure?

Collect matched, authorized snapshots of pixels and available Accessibility data on disposable surfaces. Compare vision only, structure only and both with identical goals and budgets. Keep vision as the default. Label the source and age of every block.

**Scope limit** · Keep the comparison prediction-only. Do not add app-specific selectors or automatic fallback.

## Acceptance checks

- Verify the vision condition receives no structural content and the structure condition receives no image. Exclude mismatched timestamps with a recorded reason.
- Report validity, target accuracy, missing structure, context cost and latency on the same cases. Confirm access denial leaves vision usable.

## Handoff

**2026-12-13 · Channels.swift.** Synthetic three-channel separation passed. Verify live Accessibility scope and timing. See [verification commands and evidence](../../evidence/RESULTS.md).

Document where each channel helped or failed and which conditions have comparable coverage.

Next session · [13a · Record intent before input](../../plans/04-desktop/13a-action-journal.md)
