# 26 · Test a causal hypothesis

[Stage 8 · Model research](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [25 · Follow one token through the model](../../plans/08-research/25-internals.md). Verify the checkout before continuing.

## Does changing one activation alter the decision?

On a frozen investigation, compare a clean run, no-op, selected intervention and matched control. Patch or suppress one supported activation. Inspect logit differences and parsed actions separately. Restore the clean state and repeat across permitted cases.

**Scope limit** · Keep weights unchanged. Training needs a separate dataset, budget and evaluation proposal.

## Acceptance checks

- Verify isolation from live input, cache invalidation and baseline restoration. Include an intervention that leaves the action unchanged.
- Export and reproduce a redacted comparison in a clean environment. Ask a learner to explain the evidence and limitations.

## Handoff

**2026-12-13 · worker/test_research.py.** Suppression, control and restore passed. Export reproduction and learner explanation pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Summarize evidence, uncertainty, reproducibility gaps and the next research question.

**Stage review** · A learner can reproduce a reference computation, run a controlled intervention, restore the baseline and share a permitted experiment with its limitations.

Return to the [research questions](../../PLAN.md#07-learning) to choose the next experiment.
