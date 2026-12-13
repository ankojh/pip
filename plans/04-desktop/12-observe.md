# 12 · Observe a selected surface

[Stage 4 · Controlled macOS use](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [11 · Run, stop and recover](../../plans/03-simulation/11-bounded-loop.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## What differs between a screenshot and the pixels under a real pointer?

Add opt-in ScreenCaptureKit observation and the compact strip. Exclude Pip windows, apply masks and expose capture age, display scale and coordinates. Let a person compare a predicted point with a visible target while input remains disabled.

**Scope limit** · Request capture only when a person chooses it. No simulated input or clipboard writes.

## Acceptance checks

- Test transforms for multiple scales, offset displays and window moves using fixtures. Reject stale, masked or blank captures.
- During authorized manual review, verify overlay exclusion, permission denial and revocation. Offline Lab must stay available.

## Handoff

**2026-12-13 · Implementation follow-up.** Desktop.swift and Guide.swift add user-triggered recapture with read-only guidance. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check masking, window changes and cancellation with an authorized disposable capture.

**2026-12-13 · Desktop.swift.** Built selected window capture and masking. Real permission and display checks pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Record supported coordinate mappings and any display configurations still awaiting manual review.

Next session · [13 · Compare observation channels](../../plans/04-desktop/13-channels.md)
