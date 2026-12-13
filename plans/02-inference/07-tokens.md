# 07 · Explore tokenization and decoding

[Stage 2 · Inference and grounding](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [06 · Reopen a decision](../../plans/02-inference/06-evidence.md). Verify the checkout before continuing.

## Where does variation in a proposed action enter?

Show prompt blocks, tokenizer boundaries and visual token use for one decision. Expose output budget and supported greedy or sampled decoding. Keep unavailable probabilities visibly absent. Compare repeated proposals on one input and distinguish token frequencies from complete action frequencies.

**Scope limit** · No model switching or claims of action confidence from one token.

## Acceptance checks

- Verify a changed output limit reaches inference and truncated proposals are classified correctly.
- Check that greedy mode disables irrelevant controls. Reset, reopen and compare the effective settings.

## Handoff

**2026-12-13 · Verification.** Verified sampling traces with model-backed vote and critic runs. Each retained position had five probabilities with bounded total mass. Full distribution calibration remains open. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Decision.swift, SignalPath.swift, Sampling.swift and worker/vision.py expose sampling controls, pre-grammar probabilities, input shapes and timing. Local loading accepts indexed shards. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify token alignment and distributions with the selected checkpoint. Check a missing shard.

**2026-12-13 · History.swift.** Inspected real token IDs and constrained action decoding. Probability inspection remains open. See [verification commands and evidence](../../evidence/RESULTS.md).

Record one example where a token change did or did not affect the parsed action.

Next session · [08 · Diagnose grounding failures](../../plans/02-inference/08-grounding.md)
