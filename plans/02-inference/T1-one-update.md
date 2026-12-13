# T1 · Follow one weight update

[Delivery](../../PLAN.md#training-exercises) / [Worked example](../../LEARNING.md#one-decision-forward-and-backward) / [Prerequisite · Session 07](07-tokens.md)

**Status** · In progress

## Can the model learn while its visible answer stays the same?

Open a separate teaching example with three possible outputs. Show scores, probabilities, the target and loss. Ask the learner to predict which value will change. Allow a sample at a different temperature, then restore the original distribution. Show that the parameters did not move.

Enable one SGD update to the output biases. Reveal the derivative, learning rate, old value, update and new value for each choice. Recompute the loss and greedy choice. Let the learner reset and try a different label or rate without editing code.

**Scope limit** · This trains a real, tiny output layer on invented data. It has no desktop access or path to the operator checkpoint.

## Acceptance checks

- Reproduce the guide's forward and backward example using an independent scalar calculation and automatic differentiation. Check a finite difference away from a degenerate point.
- At zero learning rate, weights remain identical. At the worked rate, correct-label probability rises while the greedy choice stays unchanged.
- Reset restores the original parameters and clears optimizer state. Explain why one example cannot demonstrate generalization.

## Handoff

**2026-12-13 · worker/test_research.py.** Gradient and zero rate checked. Learner assessment pending. See [verification commands and evidence](../../evidence/RESULTS.md).

Record numerical tolerances, actual before and after values and what a learner could explain. Continue to [T2](T2-tiny-transformer.md) once Session 08 is complete, or return to the main delivery plan.
