"""Resolve catalog capability gates against an empirical probe report.

The M1·2 probe report is the only authority: a control is enabled only when the
exact backend/checkpoint/dtype proved the operation it needs. Nothing here trusts
an advertised claim, and an unavailable gate always yields a concrete
:class:`~pip_core.schemas.AbsentReason` plus a plain-language detail.

Requirement vocabulary used by :mod:`pip_core.catalog.controls`:

``vision_max_resolution``
    The probed vision input limit. Satisfied only when vision itself was proven
    and the limit is exposed; the numeric limit caps ``input_resolution``.
``sampling_control``
    A controlled decoding path. Satisfied when the probe proved deterministic
    greedy repeat or exposed probabilities; otherwise temperature/top-p cannot be
    shown to affect generation and stay disabled.
Any :class:`~pip_core.models.capabilities.CapabilityFlag` value
    A proven boolean capability (grammar, logprobs, thinking, KV cache, ...).
"""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from pip_core.models.capabilities import CapabilityFlag, CapabilityProbeReport, ProbeStatus
from pip_core.schemas import AbsentField, AbsentReason, StrictModel

VISION_MAX_RESOLUTION = "vision_max_resolution"
SAMPLING_CONTROL = "sampling_control"

KNOWN_REQUIREMENTS: frozenset[str] = frozenset(
    {VISION_MAX_RESOLUTION, SAMPLING_CONTROL}
    | {flag.value for flag in CapabilityFlag}
)
"""Every capability gate the catalog may name."""


class RequirementOutcome(StrictModel):
    """One gate's verdict for one probed report."""

    requirement: str = Field(min_length=1, max_length=64)
    satisfied: bool
    detail: str = Field(min_length=1, max_length=400)
    absent_reason: AbsentReason | None = None
    limit_long_edge_px: int | None = Field(default=None, ge=1, le=20_000)

    @model_validator(mode="after")
    def _verdict_is_explained(self) -> Self:
        if self.satisfied and self.absent_reason is not None:
            raise ValueError("a satisfied requirement cannot carry an absent_reason")
        if not self.satisfied and self.absent_reason is None:
            raise ValueError("an unsatisfied requirement must explain why")
        if self.limit_long_edge_px is not None and not self.satisfied:
            raise ValueError("only a satisfied vision gate reports a limit")
        return self


def _vision_outcome(report: CapabilityProbeReport) -> RequirementOutcome:
    capabilities = report.capabilities
    if not capabilities.supports_vision:
        vision = report.check("vision")
        return RequirementOutcome(
            requirement=VISION_MAX_RESOLUTION,
            satisfied=False,
            detail="the probe did not prove a working vision path",
            absent_reason=vision.absent_reason or AbsentReason.UNSUPPORTED_CAPABILITY,
        )
    limit = capabilities.vision_max_resolution
    if isinstance(limit, AbsentField):
        return RequirementOutcome(
            requirement=VISION_MAX_RESOLUTION,
            satisfied=False,
            detail="the backend exposes no vision input limit to resolve against",
            absent_reason=limit.absent_reason,
        )
    return RequirementOutcome(
        requirement=VISION_MAX_RESOLUTION,
        satisfied=True,
        detail=f"probed vision limit is {limit.long_edge_px} px on the long edge",
        limit_long_edge_px=limit.long_edge_px,
    )


def _sampling_outcome(report: CapabilityProbeReport) -> RequirementOutcome:
    capabilities = report.capabilities
    if capabilities.flag(CapabilityFlag.DETERMINISTIC_REPEAT):
        return RequirementOutcome(
            requirement=SAMPLING_CONTROL,
            satisfied=True,
            detail="the probe proved repeatable greedy decoding",
        )
    if capabilities.flag(CapabilityFlag.EXPOSED_LOGPROBS):
        return RequirementOutcome(
            requirement=SAMPLING_CONTROL,
            satisfied=True,
            detail="the probe proved an exposed decoding distribution",
        )
    reason = capabilities.reason_for(
        CapabilityFlag.DETERMINISTIC_REPEAT
    ) or capabilities.reason_for(CapabilityFlag.EXPOSED_LOGPROBS)
    return RequirementOutcome(
        requirement=SAMPLING_CONTROL,
        satisfied=False,
        detail=(
            "the probe proved neither deterministic greedy repeat nor exposed "
            "probabilities, so a sampling change cannot be shown to affect output"
        ),
        absent_reason=reason or AbsentReason.NOT_EXPOSED,
    )


def evaluate_requirement(
    requirement: str, report: CapabilityProbeReport
) -> RequirementOutcome:
    """Resolve one gate name against one probed report."""

    if report.status is not ProbeStatus.PROBED:
        return RequirementOutcome(
            requirement=requirement,
            satisfied=False,
            detail=(
                "the adapter probe could not run, so no capability can be assumed"
            ),
            absent_reason=AbsentReason.MISSING_ARTIFACT
            if report.failure_code == "missing_weights"
            else AbsentReason.UNSUPPORTED_CAPABILITY,
        )
    if requirement == VISION_MAX_RESOLUTION:
        return _vision_outcome(report)
    if requirement == SAMPLING_CONTROL:
        return _sampling_outcome(report)
    try:
        flag = CapabilityFlag(requirement)
    except ValueError as exc:
        raise ValueError(f"unknown capability requirement {requirement!r}") from exc
    capabilities = report.capabilities
    proven = capabilities.flag(flag)
    if proven:
        return RequirementOutcome(
            requirement=requirement,
            satisfied=True,
            detail=f"the probe proved {requirement}",
        )
    return RequirementOutcome(
        requirement=requirement,
        satisfied=False,
        detail=f"the probe did not prove {requirement}",
        absent_reason=capabilities.reason_for(flag)
        or AbsentReason.UNSUPPORTED_CAPABILITY,
    )


def evaluate_requirements(
    requirements: tuple[str, ...], report: CapabilityProbeReport
) -> tuple[RequirementOutcome, ...]:
    """Resolve every gate of one control, preserving declaration order."""

    return tuple(evaluate_requirement(requirement, report) for requirement in requirements)


__all__ = [
    "KNOWN_REQUIREMENTS",
    "SAMPLING_CONTROL",
    "VISION_MAX_RESOLUTION",
    "RequirementOutcome",
    "evaluate_requirement",
    "evaluate_requirements",
]
