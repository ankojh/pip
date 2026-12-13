# T2 · Train a tiny transformer

[Delivery](../../PLAN.md#training-exercises) / [Training guide](../../LEARNING.md#7-training-from-scratch) / [T1](T1-one-update.md) / [Session 08](08-grounding.md)

**Status** · In progress

## Why does lower training loss sometimes fail to transfer?

Build a small causal transformer from scratch using tensor operations and automatic differentiation. Implement embeddings, position handling, masked multi-head attention, feed-forward blocks, residual paths, normalization, output projection, loss and the training loop. Initialize fresh weights. Train on invented text describing varied observations and choices. Mark it as a text-only teaching model. Split by generator family before preprocessing. Show one sequence as text, IDs, shifted targets and loss mask. Start with one batch, then compare train and validation curves on a bounded dataset.

Let the learner step, pause, checkpoint and restore. First vary learning rate at fixed initialization, order and supervised token budget. Show a single gradient and parameter update alongside the aggregate norms. Offer one architecture comparison only after the training baseline works. Reinitialize compatible models and report parameter counts and compute.

**Scope limit** · Keep the experiment local with explicit limits on tokens, updates, wall time and memory. Run one model at a time. Keep operator checkpoints and evaluator answers out of the dataset.

## Acceptance checks

- Trace a token through each block and compare one attention calculation and gradient with a hand-sized reference.
- Check causal masking, shifted targets, padding and loss denominators. A future answer must not affect earlier predictions.
- Demonstrate a one-batch overfit check and compare training with held-out loss. Retain divergence and failed runs.
- Resume a checkpoint with the same next batch, optimizer state and scheduler. Compare against uninterrupted training within declared tolerances.
- Restore a baseline and explain whether a change improved unseen predictions or only training fit.

## Handoff

**2026-12-13 · Implementation follow-up.** Research.swift, Instruments.swift, worker/research.py and worker/alignment.py add architecture, optimization, adapter rank and preference experiments. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check checkpoint continuity and removal of teaching adapters. Operator adaptation still lacks eligible data and a measured feasibility run.

**2026-12-13 · worker/research.py.** Causal masking and checkpoint continuation passed. More hardware profiles needed. See [verification commands and evidence](../../evidence/RESULTS.md).

Record dataset lineage, configuration, peak memory, learning curves, failed trials and a question for the next comparison. Return to [Session 09](../03-simulation/09-worlds.md) if the isolated loop is next.
