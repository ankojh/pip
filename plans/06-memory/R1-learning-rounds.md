# R1 · Learn across rounds

[Delivery](../../PLAN.md#learning-across-rounds) / [Learning guide](../../LEARNING.md#recursive-self-learning) / [Prerequisite · Session 20](20-transfer.md)

**Status** · In progress

## Does a second learning round improve on the first?

Use disposable worlds. Keep the model, permissions, evaluator and total trial budgets fixed. Begin with procedural memory as the only variable.

1. **Baseline.** Freeze version V0. Separate practice, validation and untouched final families. Choose the primary metric, regression limits, data budget and maximum rounds before starting.
2. **First round.** Run V0 on practice cases. Use verified outcomes and corrections to propose one scoped procedure. Test it on distinct validation cases. Accept V1 inside the experiment only if it meets the predefined criteria.
3. **Second round.** Have V1 attempt fresh practice cases. Use new failures and successes to propose a revision. Compare V2 with V1 and V0. If V1 failed selection, stop and explain why.
4. **Control.** Compare against a single update made from the same volume of practice data collected by V0. This tests whether the feedback loop adds value beyond seeing more examples.
5. **Final evaluation.** Freeze the selected versions and evaluate once on untouched families. Include old skills, changed layouts and tasks where the procedure should be ignored. Report gains, regressions and uncertainty. Keep the preceding version available.

**Scope limit** · Do not train on evaluator answers or treat the model's own success claims as labels. Keep live input disabled. Weight updates require a separate [adapter experiment](../03-simulation/T3-adapter.md) with memory held fixed.

## Acceptance checks

- Show the parent, source episodes, proposed diff, selection evidence and rollback action for each version.
- Reject a misleading candidate that improves practice performance while violating a validation limit. Confirm rejected candidates never supply the next round's experience.
- Restore V0, clear derived retrieval state and verify the baseline inputs. Check that replay cannot change the active operator.
- Count independently verified completions, false claims, harmful reuse, corrections, elapsed time and total model calls. A negative result is a valid learning outcome.

## Handoff

**2026-12-13 · Verification.** The model-driven procedural experiment rejected a tie at 6/6 validation. The single update regressed by one outcome on the final family. No adoption. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Research.swift and worker/learning.py connect the local vision model to isolated synthetic recursion, one-update controls and targeted versus random practice. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify disjoint examples, negative controls, stalled updates and rollback without adopting procedures.

**2026-12-13 · worker/rounds.py.** Compared two rounds with parent and single update. New family transfer unverified. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the version comparison and how the learner distinguished iterative improvement from extra practice. Leave adoption pending a separate choice. Continue the learning track with [R2 · Choose what to practice](R2-practice.md). Return to [Session 21](../07-long-runs/21-checkpoints.md) when ready.
