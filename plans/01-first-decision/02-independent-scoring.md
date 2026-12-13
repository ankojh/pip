# 02 · Score one proposal independently

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [01 · Inspect a frozen screen](../../plans/01-first-decision/01-frozen-screen.md). Verify the checkout before continuing.

## How can the same goal admit multiple correct answers?

Define a small versioned decision format for a frozen goal, observation, settings and a proposed point, request for clarification or stop. Distinguish invalid output from a deliberate refusal to act. Supply a visibly simulated predictor for development.

Create invented screenshots with varied layouts, text, icons and ambiguous or absent targets. For each case, keep accepted regions or allowed responses in a separate offline scorer. Send the operator only the image and goal. Apply the [dataset rules](../../LAB.md#dataset-management) and test that related variants cannot cross splits. Freeze the split by layout and goal family before tuning. Reserve unseen families for the stage review.

**Scope limit** · Use static cases. Leave world simulation and executed outcomes for Stage 3.

## Acceptance checks

- Accept two different valid points and reject an out-of-bounds point, a plausible wrong target and an unwarranted success claim.
- Confirm malformed responses count as failures. A missing label makes a case unscored.
- Inspect the serialized operator input for labels, revealing filenames, hidden IDs or expected steps. Keep release answers out of development output.

## Handoff

**2026-12-13 · Implementation follow-up.** Scoring.swift, Screen.swift and History.swift add independent rectangles, valid deferrals, simulated proposals, paired instructions and saved learning notes. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check multiple regions, missing labels and direct versus indirect goals on unseen layouts.

**2026-12-13 · worker/dataset.py.** Scored regions and rejected split leaks. The simulated predictor UI remains open. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the scorer version, split manifest identifier, accepted answer rules and development examples.

Next session · [03 · Make one real local prediction](../../plans/01-first-decision/03-local-prediction.md)
