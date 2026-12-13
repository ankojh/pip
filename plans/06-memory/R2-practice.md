# R2 · Choose what to practice

[Delivery](../../PLAN.md#learning-across-rounds) / [Learning guide](../../LEARNING.md#recursive-self-learning) / [Prerequisite · R1](R1-learning-rounds.md)

**Status** · In progress

## Can Pip choose practice that improves future performance?

Start with the same frozen parent for two isolated branches. Set maximum rounds, practice cases, model calls, elapsed time, memory and candidate updates. Reserve fresh validation and final families for this experiment. Lock the generator version, allowed transformations, outcome checks, update mechanism and retention policy before either branch starts.

1. **Diagnose.** Group verified practice errors by the first failing step, such as missed target, invalid action, stale context or premature completion. Show counts, denominators, ambiguous cases and counterexamples. Require repeated evidence before targeting a weakness.
2. **Generate.** Create fresh disposable tasks from eligible practice templates. Vary independently checkable features such as scale, timing and distractors. Exclude duplicates, relatives of held-out cases, rejected sources and tasks without an independent success check. Keep labels outside the operator.
3. **Compare.** One branch chooses cases targeting its recurring errors. The other samples randomly from the same eligible generator under matching budgets. Include diagnostic and generation costs. Keep the update rule identical. Use independently verified outcomes or approved corrections to produce a candidate procedure and reviewed example pairs.
4. **Iterate.** Allow automatic proposals, tests and selection within the bounded experiment. Advance only candidates meeting predefined validation and regression limits. Log rejected versions. Stop on exhaustion, stalled progress, invalid data or regression. A separate, explicitly enabled [T3](../03-simulation/T3-adapter.md) run may fit an isolated adapter from approved examples with memory fixed and a dedicated training budget.
5. **Evaluate.** Freeze both selected versions. Compare them and the parent once on untouched families. Report verified completions, false claims, harmful reuse, old-skill regressions, cost and uncertainty by family. A tie or loss is a valid result.

**Scope limit** · No desktop input adapter, self-modifying application code, edits to evaluation or permissions, or automatic promotion to everyday use. Show the precise diff, evidence, risks and rollback target before an explicit adoption choice.

## Acceptance checks

- Seed one recurring failure and one isolated error. Inspect the chosen practice distribution and compare it with random selection.
- Reject a leaked relative, a revoked example, a self-reported success without evidence and a candidate that regresses on old skills.
- Exhaust a budget mid-round. Confirm no further work starts and the live operator is unchanged.
- Restore the parent and check candidate retrieval state and adapter settings are absent. Verify adoption cannot grant any new authority.

## Handoff

**2026-12-13 · Verification.** The diagnostic run had no recurrent failures, so both arms used the same random selection. The experiment verified fallback and retention. A real targeting advantage remains untested. [Commands, results and outstanding checks](../../evidence/RESULTS.md#verification-follow-up--13-december-2026).

**2026-12-13 · Implementation follow-up.** Research.swift and worker/learning.py connect the local vision model to isolated synthetic recursion, one-update controls and targeted versus random practice. [Build commands and results](../../evidence/RESULTS.md#implementation-follow-up--13-december-2026) cover compilation and packaging only. Tests deferred. Verify disjoint examples, negative controls, stalled updates and rollback without adopting procedures.

**2026-12-13 · worker/test_rounds.py.** Compared adaptive and random practice on fresh draws. Full experience-derived learning on unfamiliar families remains open. See [verification commands and evidence](../../evidence/RESULTS.md).

Record the matched budgets, version tree, selection evidence, final comparison, rollback check and any untested hypothesis. Return to [Session 21](../07-long-runs/21-checkpoints.md) if it is next.
