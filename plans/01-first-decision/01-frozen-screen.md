# 01 · Inspect a frozen screen

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Start from the documentation-only checkout. Verify the checkout before continuing.

## Can a learner tell exactly which pixels belong to a decision?

Build a single SwiftUI Lab window with a local image picker, a practice image with invented content, a goal field and an image inspector. Display source dimensions, fit scale and the selected source pixel. Freeze an in-memory copy of the goal and decoded image when the learner starts inspection. Editing creates a draft. Reset returns to the frozen pair.

Accept local PNG and JPEG files. Decode and orient once before inspection. Enable **Inspect** only for a valid image and nonblank goal. Freeze a new pair on explicit inspection. Flag later edits as a draft until inspected. **Reset** discards the draft and clears selection while keeping the frozen pair. Cancel or decode failure leaves the current pair intact. Closing the window discards the session.

Define the image convention once. Use the upright image, origin at top left, x increasing right and y down. Measure the fitted content rectangle in view points. Reject positions outside its half-open bounds. Subtract the fitted origin, divide by points per source pixel and round down to a zero-based pixel index. Map back through the pixel center. Exclude letterboxing from hit testing. Make selection possible with the keyboard. Keep the baseline free of annotation pixels.

**Scope limit** · Stop at offline inspection. No worker, model, scoring, database, desktop overlay or macOS permissions.

## Acceptance checks

- Open two unrelated images with different aspect ratios. Resize the window and confirm the four corners and center round-trip to within one source pixel.
- Reject unreadable files and clicks in the margins. Replacing the source file on disk must leave the frozen image unchanged.
- Check orientation metadata, blank goals, draft replacement, picker cancellation, reset and close. Confirm no image, path or goal is persisted by Pip.
- Review keyboard focus, empty states, light and dark appearance. Record clean setup, launch and test commands in AGENTS.md.

## Handoff

**2026-12-13 · Screen.swift.** Fit, orientation and frozen bytes passed. Verify keyboard and picker manually. See [verification commands and evidence](../../evidence/RESULTS.md).

Document the image coordinate convention and how the next session can read a frozen decision.

Next session · [02 · Score one proposal independently](../../plans/01-first-decision/02-independent-scoring.md)
