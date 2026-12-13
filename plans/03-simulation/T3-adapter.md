# T3 · Evaluate a reversible adapter

[Delivery](../../PLAN.md#training-exercises) / [Adaptation guide](../../LEARNING.md#8-adaptation-and-post-training) / [Prerequisite · Session 11](11-bounded-loop.md)

**Status** · Blocked

## Does training fix a repeated error on unfamiliar tasks?

Start with a reproducible failure in a real model. Document the strongest change tried without training. Check perception, coordinate transforms, context and verification first. If evidence points to a system defect, return to that component.

Choose a supported model and inspect the target modules. Prepare approved, disjoint examples and corrections. Keep release cases and their relatives out of training and validation. Inspect the prompt and loss mask for one example. Freeze base weights, fit a separate low-rank adapter and record rank, scale, module set, data revision, precision, batch, rate, seed, clipping, steps and resource caps.

Use validation data to select the checkpoint. Compare base, inference-only improvement and adapter on paired unseen worlds. Hold the evaluator and action budget fixed. When measuring the adapter's contribution, match the inference configuration with the inference-only arm.

**Scope limit** · No live desktop, automatic promotion, training on private runs by default or changes to the original weights. If the adapter is unsupported or a measured forward, backward and update step exceeds the budget, record the limitation and stop.

## Acceptance checks

- Verify the base weights stay frozen. Switch the adapter off, reload the baseline and reproduce the original result within tolerance.
- Report valid proposals, target hits, independently verified completion, false completion, deferral, cost and regressions on unrelated tasks.
- Confirm the candidate does not gain evaluator access or additional authority. Record negative results. A lower training loss cannot pass the task evaluation by itself.

## Handoff

**2026-12-13 · Implementation follow-up.** Research.swift, Instruments.swift, worker/research.py and worker/alignment.py add architecture, optimization, adapter rank and preference experiments. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Check checkpoint continuity and removal of teaching adapters. Operator adaptation still lacks eligible data and a measured feasibility run.

**2026-12-13 · worker/research.py.** Rank-2 adapter tested on teaching model only. Operator adaptation awaits eligible corrections and feasibility tests. See [verification commands and evidence](../../evidence/RESULTS.md).

Keep a redacted experiment manifest, comparison, rollback procedure and explicit recommendation to retain or discard the candidate. Continue the main plan with [desktop observation](../04-desktop/12-observe.md) when its prerequisites are met.
