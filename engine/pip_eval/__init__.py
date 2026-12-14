"""Pip evaluation sandbox: synthetic worlds, generator, evaluator and splits.

The operator-facing contract is :mod:`pip_eval.worlds`. The generator,
independent evaluator and split manager carry hidden ground truth and are used
only by experiment harnesses and tests; no operator input payload may import or
receive their records.

At M0.2 this package is a working synthetic evaluation sandbox: deterministic
resettable worlds, six task families, a graded prompt-injection corpus, an
independent final-state evaluator and a zero-leakage split firewall. It touches
no live desktop or macOS permission.
"""

from __future__ import annotations

__all__: list[str] = []
