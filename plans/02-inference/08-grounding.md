# 08 · Diagnose grounding failures

[Stage 2 · Inference and grounding](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [07 · Explore tokenization and decoding](../../plans/02-inference/07-tokens.md). Verify the checkout before continuing.

## Can the model find a named target yet choose the wrong next action?

Pair target descriptions and goal-only instructions on fresh screens. Include small icons, repeated text and different scales. Use the same checkpoint and decoding settings. Compare mapped points, valid next actions and deferrals by family.

**Scope limit** · Do not infer multi-step competence from single decisions.

## Acceptance checks

- Validate that each trial receives only its assigned instruction. Keep paired answers outside the predictor.
- Report paired disagreements, invalid outputs and timing. Check whether a mapping bug explains apparent misses before attributing them to the model.

## Handoff

**2026-12-13 · Implementation follow-up.** Scoring.swift, Screen.swift and History.swift add independent rectangles, valid deferrals, simulated proposals, paired instructions and saved learning notes. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check multiple regions, missing labels and direct versus indirect goals on unseen layouts.

**2026-12-13 · worker/fresh.py.** Compared direct, indirect and missing targets. More families required. See [verification commands and evidence](../../evidence/RESULTS.md).

Preserve representative failure categories and the baseline for evaluating the isolated loop.

**Stage review** · A learner can trace a change from a real control to model input and measured behavior, reopen permitted evidence and distinguish grounding errors from action choices.

After review · [09 · Build resettable worlds](../../plans/03-simulation/09-worlds.md)
