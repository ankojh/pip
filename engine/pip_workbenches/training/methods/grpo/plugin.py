"""Public plugin seam for the M8·3 GRPO training method.

Kept in its own module so callers can import the registered ``grpo`` plugin
surface without pulling lesson code. All registration flows through the M8·1
``register_training_method`` public API; no M8·1 file is edited.
"""

from __future__ import annotations

from pip_workbenches.training.methods.grpo.trainer import (
    GRPOMethodRequest,
    GRPOTrainingMethod,
    build_grpo_training_method,
    register_grpo_method,
)

__all__ = [
    "GRPOMethodRequest",
    "GRPOTrainingMethod",
    "build_grpo_training_method",
    "register_grpo_method",
]
