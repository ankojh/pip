# 24 · Establish a reference pass

[Stage 8 · Model research](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [23 · Bound a longer run](../../plans/07-long-runs/23-budgets.md). Confirm the preceding stage passed its review. Verify the checkout before continuing.

## How closely can a local implementation reproduce a known computation?

Choose a small instrumentable checkpoint with a PyTorch and Transformers reference. Freeze a permitted input and record revisions, token IDs, dtype and numerical tolerances before comparison. Compare a matched pass and greedy output. Label any substitute model as a separate investigation.

**Scope limit** · A quantized and full-precision pair is a precision experiment, not a parity check.

## Acceptance checks

- Verify token IDs, selected logits and greedy output against the reference. Fail visibly on a deliberately incompatible template.
- Confirm a no-op hook stays within tolerance. Record memory limits and refuse oversized recordings.

## Handoff

**2026-12-13 · worker/research.py.** GPT-2 reference matched within 0.002. Template and resource fault tests pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the supported checkpoint, tolerance rationale, observed discrepancies and reproducible baseline.

Next session · [25 · Follow one token through the model](../../plans/08-research/25-internals.md)
