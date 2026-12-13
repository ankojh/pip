# 04 · Compare two resolutions

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [03 · Make one real local prediction](../../plans/01-first-decision/03-local-prediction.md). Verify the checkout before continuing.

## Does changing image size change what the model can use?

Add one keyboard-accessible resolution control with two supported settings. Keep the source image, goal, model, template, decoding policy and output budget fixed. Build each variant from the original. Expose requested and effective sizes, visual grid, token counts where available and a hash of the actual processed input.

Display the two previews at matching scale. Compare points in original coordinates, latency and memory. Explain derived changes. Reset must restore the original settings and recorded result without another inference.

**Scope limit** · Keep the comparison in memory. Defer saved presets, sweeps and durable history.

## Acceptance checks

- On a suitable image, prove that different input tensors reach the real model. An identical proposed action is a valid result.
- When two requests round to the same effective size, identify the duplicate condition. Check padding, aspect ratio and downscaling.
- Switch variants, cancel a rerun and reset. Verify the baseline remains intact and no prediction includes an overlay.

## Handoff

**2026-12-13 · Implementation follow-up.** Scoring.swift, Screen.swift and History.swift add independent rectangles, valid deferrals, simulated proposals, paired instructions and saved learning notes. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check multiple regions, missing labels and direct versus indirect goals on unseen layouts.

**2026-12-13 · Comparison.swift.** Paired tensors differ and reset restores the original. Check extreme aspect ratios. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the two effective conditions, controlled fields, derived changes and any unavailable metrics.

Next session · [05 · Evaluate First Decision](../../plans/01-first-decision/05-first-review.md)
