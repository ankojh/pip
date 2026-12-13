# 01 · Inspect a frozen screen

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Planned

Start from the documentation-only checkout. Verify the checkout before continuing.

## Can a learner tell exactly which pixels belong to a decision?

Build a single SwiftUI Lab window with a local image picker, a practice image with invented content, a goal field and an image inspector. Display source dimensions, fit scale and the selected source pixel. Freeze an in-memory copy of the goal and decoded image when the learner starts inspection. Editing creates a draft. Reset returns to the frozen pair.

Define the image convention once. Use the upright image, origin at top left, x increasing right and y down. Exclude letterboxing from hit testing. Make selection possible with the keyboard. Keep the baseline free of annotation pixels.

**Scope limit** · Stop at offline inspection. No worker, model, scoring, database, overlay or macOS permissions.

## Acceptance checks

- Open two unrelated images with different aspect ratios. Resize the window and confirm the four corners and center round-trip to within one source pixel.
- Reject unreadable files and clicks in the margins. Replacing the source file on disk must leave the frozen image unchanged.
- Review keyboard focus, empty states, light and dark appearance. Record clean setup, launch and test commands in AGENTS.md.

## Handoff

Document the image coordinate convention and how the next session can read a frozen decision.

Next session · [02 · Score one proposal independently](../../plans/01-first-decision/02-independent-scoring.md)
