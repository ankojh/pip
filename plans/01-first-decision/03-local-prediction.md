# 03 · Make one real local prediction

[Stage 1 · First Decision](DESIGN.md) / [Roadmap](../../PLAN.md#11-delivery) / [Working instructions](../../AGENTS.md)

**Status** · In progress

Read the handoff from [02 · Score one proposal independently](../../plans/01-first-decision/02-independent-scoring.md). Verify the checkout before continuing.

## What reaches the vision model and what comes back?

Connect Swift to one Python worker over private pipes. Pin the environment, model and processor. Use the candidate in [Architecture](../../PLAN.md#04-architecture) with explicitly provisioned local weights. Follow [model management](../../LAB.md#model-management) and [resource measurement](../../LAB.md#resource-management). Report unavailable weights clearly. Implement the smallest request and response needed for one decision.

Show the processed image preview, available token counts and grid, raw response, parsed proposal and a mapped point or deferral. Expose the serialized prompt, tokenizer revision and actual input and generated token IDs where accessible. Show effective settings and label approximations. Name missing capabilities explicitly. Session 07 adds interactive decoding. Record cold load, preprocessing, generation, total time and available peak memory with units and measurement scope.

**Scope limit** · Predict only. No automatic model download, cloud fallback, live input or second backend.

## Acceptance checks

- Run the real model on two unfamiliar development images with different dimensions. Verify the inspector refers to the matching request and image.
- Match one displayed token ID to worker output or verify an explicit unavailable reason. Reject incomplete local weights without network access.
- Round-trip one shared example through Swift and Python. Reject an invalid version, stale generation, invalid point and malformed response.
- Cancel during inference and terminate a test worker. Neither late output nor a restarted worker may replace the selected decision.

## Handoff

**2026-12-13 · Implementation follow-up.** Decision.swift, SignalPath.swift, Sampling.swift and worker/vision.py expose sampling controls, pre-grammar probabilities, input shapes and timing. Local loading accepts indexed shards. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify token alignment and distributions with the selected checkpoint. Check a missing shard.

**2026-12-13 · Bridge.swift, worker/vision.py.** Verified MLX inference, cancellation and restart. Cached Qwen3.5 used. Check additional checkpoint formats. See [verification commands and evidence](../../evidence/RESULTS.md).

Record runtime revisions, real measurements, missing diagnostics and verified launch and failure behavior.

Next session · [04 · Compare two resolutions](../../plans/01-first-decision/04-resolution.md)
