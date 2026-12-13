# 06 · Reopen a decision

[Stage 2 · Inference and grounding](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [05 · Evaluate First Decision](../../plans/01-first-decision/05-first-review.md). Confirm Session 05 is Complete or meets the documented Provisional criteria. Carry any pending independent learner review forward. Verify the checkout before continuing.

## What can be reconstructed from a saved run?

Add a Swift-owned SQLite index and private artifact directory. Offer minimal and opt-in inspection recording. Separate redacted metadata from sensitive payloads. Reopen a decision without loading a model. Enable reruns only when required inputs and compatible versions are available.

**Scope limit** · Keep research tensors and long-term memory out of this store for now.

## Acceptance checks

- Reopen both recording depths after restart. Identify missing or changed artifacts and show the reason a rerun is unavailable.
- Delete a run and verify removal of its unshared images, thumbnails and index entries. Review must work offline.

## Handoff

**2026-12-13 · Implementation follow-up.** Decision.swift, SignalPath.swift, Sampling.swift and worker/vision.py expose sampling controls, pre-grammar probabilities, input shapes and timing. Local loading accepts indexed shards. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify token alignment and distributions with the selected checkpoint. Check a missing shard.

**2026-12-13 · Vault.swift, History.swift.** SQLite inspection reopened and source deletion tested. Verify history migration and expiry. See [verification commands and evidence](../../evidence/RESULTS.md).

Record schema version, retention behavior and one reproducible review procedure.

Next session · [07 · Explore tokenization and decoding](../../plans/02-inference/07-tokens.md)
