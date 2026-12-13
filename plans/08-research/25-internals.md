# 25 · Follow one token through the model

[Stage 8 · Model research](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [24 · Establish a reference pass](../../plans/08-research/24-reference.md). Verify the checkout before continuing.

## How do earlier positions influence the current representation?

Link one decision to a selected token or patch, embedding, residual stream, normalization, attention and feed-forward updates in architecture order. Show head, position, shapes and dtype. Reconstruct one query using scores, mask, normalized weights and weighted values.

**Scope limit** · Keep collection selective. Attention patterns alone cannot establish causality.

## Acceptance checks

- Compare the reconstructed value with the recorded head output within tolerance. Verify masked positions and label approximations.
- Change selection, hit the recording cap and test keyboard access and a text equivalent for each view.

## Handoff

**2026-12-13 · Implementation follow-up.** Instruments.swift, Research.swift and worker/research.py expose tokenizer comparisons, head matrices, layer projections, MLP suppression and donor interventions. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify reference tolerances, donor alignment, matched controls and exact restoration.

**2026-12-13 · Research.swift.** Reconstructed a masked attention head. Review accessibility and trace limit behavior. See [verification commands and evidence](../../evidence/RESULTS.md).

Record a worked example, unavailable activations and actual storage cost.

Next session · [26 · Test a causal hypothesis](../../plans/08-research/26-intervention.md)
