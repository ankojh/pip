# 05 · Evaluate First Decision

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · Provisional

Read the handoff from [04 · Compare two resolutions](../../plans/01-first-decision/04-resolution.md). Verify the checkout before continuing.

## When does extra visual detail justify its cost?

Use the development baseline to record the [release criteria](../../PLAN.md#release-decisions). Before opening the held-out set, record the hypothesis that higher resolution improves small-target grounding. Define the small-target group from source dimensions, both settings, trial order, scoring rules and warm-up. Run each case at both settings. Keep timeouts and invalid responses in the denominator.

Use correct points divided by all attempted labeled grounding cases as the primary measure. Pair results by case and show gains, losses, ties and group sizes. Report goal-only next-action validity, appropriate deferral, latency and memory separately. Ask a new learner to load another image, predict, inspect, compare and reset without coaching.

**Scope limit** · A null result is useful. Do not tune against the release cases or describe these trials as completed desktop tasks.

## Acceptance checks

- Verify the sealed split and scorer version match the predeclared comparison. Reproduce one score from the source region and mapped point.
- Report cold and warm timings separately. Document limitations, uncertainty and any controls the learner could not find.
- Confirm real inference and no host input. If only the independent walkthrough is pending, perform and document an internal walkthrough. A passing internal walkthrough and all technical checks permit **Provisional** status and Session 06. Record the outstanding review. Require an independent pass before marking Complete or claiming usability. A failed review requires correction and retest.

## Handoff

**2026-12-13 · worker/evaluate.py.** Internal prediction, inspection, comparison and reset exercised. Independent learner walkthrough pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Summarize the paired evidence, learner feedback and the most informative follow-up experiment.

**Stage review** · A learner can predict on an unfamiliar image with a real local model, inspect both inputs, vary resolution, compare independent scores and reset. The Mac receives no automated input.

After review · [06 · Reopen a decision](../../plans/02-inference/06-evidence.md)
