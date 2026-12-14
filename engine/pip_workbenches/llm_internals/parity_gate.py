"""Reference parity and no-op gate for LLM internals operations (M7·1).

Before enabling any internals panel on a checkpoint, the gate verifies the M5·3
capability probes (exact token IDs, raw logits, activation tap, activation edit,
backward gradient and baseline reset), cached-vs-uncached forward parity, greedy
prediction match against fresh uncached forward passes, and exact no-op hook
identity (``Δ == 0`` within the declared dtype tolerance). Unsupported or
remote/closed checkpoints cleanly disable every local-only panel with concrete
reasons, and an optional isolated comparison on a compatible local reference
model always carries the M5·3 :class:`CrossModelDisclosure` naming both models.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Literal

import numpy as np
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import (
    CrossModelDisclosure,
    EvidenceClass,
    ResearchDtype,
    ResearchModelIdentity,
)
from pip_workbenches.session.parity import (
    PARITY_TOLERANCES,
    NoopParityReport,
    ParityResult,
    ParityTolerance,
    compare_arrays,
    run_cached_vs_uncached_parity,
    run_noop_intervention_parity,
    tolerance_for,
)
from pip_workbenches.session.probes import (
    CapabilityProbeOutcome,
    CapabilityProbeReport,
    CapabilityProbeSuite,
    CapabilityStatus,
    ResearchCapability,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    activatable_sites,
)

PARITY_GATE_API_VERSION: Final = "m7.1.internals-parity-gate.v1"

REQUIRED_GATE_CAPABILITIES: tuple[ResearchCapability, ...] = (
    ResearchCapability.EXACT_TOKEN_IDS,
    ResearchCapability.RAW_LOGITS,
    ResearchCapability.ACTIVATION_TAP,
    ResearchCapability.ACTIVATION_EDIT,
    ResearchCapability.BACKWARD_GRADIENT,
    ResearchCapability.BASELINE_RESET,
)


class InternalsPanel(StrEnum):
    """L4 LLM internals panels governed by the parity gate."""

    PROMPT_TEMPLATE = "prompt_template"
    TOKENIZER_EMBEDDING = "tokenizer_embedding"
    FORWARD_INSPECTION = "forward_inspection"
    LOGIT_LENS = "logit_lens"
    GRADIENTS = "gradients"
    ACTIVATION_SURGERY = "activation_surgery"


PANEL_ORDER: tuple[InternalsPanel, ...] = tuple(InternalsPanel)
PANEL_CAPABILITY_REQUIREMENTS: dict[InternalsPanel, tuple[ResearchCapability, ...]] = {
    InternalsPanel.PROMPT_TEMPLATE: (ResearchCapability.EXACT_TOKEN_IDS,),
    InternalsPanel.TOKENIZER_EMBEDDING: (
        ResearchCapability.EXACT_TOKEN_IDS,
        ResearchCapability.RAW_LOGITS,
        ResearchCapability.ACTIVATION_TAP,
        ResearchCapability.ACTIVATION_EDIT,
    ),
    InternalsPanel.FORWARD_INSPECTION: (
        ResearchCapability.RAW_LOGITS,
        ResearchCapability.ACTIVATION_TAP,
    ),
    InternalsPanel.LOGIT_LENS: (
        ResearchCapability.RAW_LOGITS,
        ResearchCapability.ACTIVATION_TAP,
    ),
    InternalsPanel.GRADIENTS: (
        ResearchCapability.BACKWARD_GRADIENT,
        ResearchCapability.RAW_LOGITS,
    ),
    InternalsPanel.ACTIVATION_SURGERY: (
        ResearchCapability.RAW_LOGITS,
        ResearchCapability.ACTIVATION_TAP,
        ResearchCapability.ACTIVATION_EDIT,
        ResearchCapability.BASELINE_RESET,
    ),
}


class ParityGateError(RuntimeError):
    """An internals operation was attempted without passing the parity gate."""

    code: str = "parity_gate_blocked"

    def __init__(
        self,
        message: str,
        *,
        report: ParityGateReport | None = None,
        panel: InternalsPanel | None = None,
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.report = report
        self.panel = panel
        self.reason = reason or message

    def to_dict(self) -> dict[str, object]:
        return {
            "error_code": self.code,
            "panel": self.panel.value if self.panel is not None else None,
            "reason": self.reason,
            "message": str(self),
        }


class PanelAvailability(StrictModel):
    """Availability of one panel with an exact concrete reason when disabled."""

    panel: InternalsPanel
    available: bool
    reason: str = Field(min_length=1, max_length=1_200)
    missing_capabilities: tuple[ResearchCapability, ...] = Field(
        default_factory=tuple, max_length=32
    )
    failed_checks: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    def descriptor(self) -> dict[str, object]:
        return {
            "panel": self.panel.value,
            "available": self.available,
            "reason": self.reason,
            "missing_capabilities": [
                capability.value for capability in self.missing_capabilities
            ],
            "failed_checks": list(self.failed_checks),
        }


class NoopHookSiteCheck(StrictModel):
    """Exact no-op activation edit identity check at one named site."""

    site: str = Field(min_length=1, max_length=128)
    passed: bool
    max_abs_delta: float = Field(ge=0.0)
    max_rel_delta: float = Field(ge=0.0)
    tolerance: ParityTolerance
    detail: str = Field(min_length=1, max_length=1_000)

    def descriptor(self) -> dict[str, object]:
        return {
            "site": self.site,
            "passed": self.passed,
            "max_abs_delta": self.max_abs_delta,
            "max_rel_delta": self.max_rel_delta,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "detail": self.detail,
        }


class NoopHookIdentityReport(StrictModel):
    """No-op hook identity report across every named activation site."""

    passed: bool
    dtype: ResearchDtype
    tolerance: ParityTolerance
    baseline_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_abs_delta: float = Field(ge=0.0)
    sites: tuple[NoopHookSiteCheck, ...] = Field(default_factory=tuple, max_length=512)
    detail: str = Field(min_length=1, max_length=1_000)

    def descriptor(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "dtype": self.dtype.value,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "baseline_weights_sha256": self.baseline_weights_sha256,
            "max_abs_delta": self.max_abs_delta,
            "sites": [site.descriptor() for site in self.sites],
            "detail": self.detail,
        }


class GreedyPredictionMatch(StrictModel):
    """Cached greedy continuation compared with fresh uncached forward passes."""

    passed: bool
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int = Field(ge=1, le=128)
    cached_generated: tuple[int, ...] = ()
    uncached_generated: tuple[int, ...] = ()
    detail: str = Field(min_length=1, max_length=1_000)

    def descriptor(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "prompt_token_ids": list(self.prompt_token_ids),
            "max_new_tokens": self.max_new_tokens,
            "cached_generated": list(self.cached_generated),
            "uncached_generated": list(self.uncached_generated),
            "detail": self.detail,
        }


class ParityGateReport(StrictModel):
    """Self-contained parity/no-op gate evidence and panel availability map."""

    api_version: str = PARITY_GATE_API_VERSION
    backend_id: str = Field(min_length=1, max_length=200)
    identity: ResearchModelIdentity | None = None
    evidence_class: EvidenceClass
    probe_report: CapabilityProbeReport | None = None
    required_capabilities: tuple[ResearchCapability, ...] = REQUIRED_GATE_CAPABILITIES
    capability_outcomes: tuple[CapabilityProbeOutcome, ...] = Field(
        default_factory=tuple, max_length=64
    )
    capability_failures: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    cached_vs_uncached_parity: ParityResult | None = None
    greedy_prediction_match: GreedyPredictionMatch | None = None
    noop_hook_identity: NoopHookIdentityReport | None = None
    noop_intervention_parity: NoopParityReport | None = None
    panels: tuple[PanelAvailability, ...] = Field(min_length=6, max_length=6)
    enabled: bool
    disabled_reason: str | None = Field(default=None, max_length=1_200)
    cross_model_disclosure: CrossModelDisclosure | None = None
    local_reference_reveals_closed_internals: Literal[False] = False
    notes: tuple[str, ...] = Field(default_factory=tuple, max_length=32)

    @model_validator(mode="after")
    def _panels_cover_all_once(self) -> ParityGateReport:
        panels = [panel.panel for panel in self.panels]
        if len(set(panels)) != len(panels):
            raise ValueError("parity gate report contains duplicate panel entries")
        if set(panels) != set(PANEL_ORDER):
            raise ValueError("parity gate report must cover every internals panel")
        if self.enabled and any(not panel.available for panel in self.panels):
            raise ValueError("an enabled parity gate cannot contain unavailable panels")
        return self

    def panel(self, panel: InternalsPanel) -> PanelAvailability:
        """Availability record for one panel (always present by validation)."""

        for item in self.panels:
            if item.panel is panel:
                return item
        raise KeyError(panel)  # pragma: no cover - validated complete

    def is_available(self, panel: InternalsPanel) -> bool:
        """True only when the gate enabled and the panel passed availability."""

        return self.enabled and self.panel(panel).available

    def require_enabled(self) -> None:
        """Raise :class:`ParityGateError` unless the complete gate passed."""

        if not self.enabled:
            reason = self.disabled_reason or "parity gate is disabled"
            raise ParityGateError(
                f"LLM internals parity gate is disabled: {reason}",
                report=self,
                reason=reason,
            )

    def require_panel(self, panel: InternalsPanel) -> None:
        """Raise :class:`ParityGateError` unless ``panel`` may be enabled."""

        availability = self.panel(panel)
        if not self.enabled or not availability.available:
            raise ParityGateError(
                f"internals panel {panel.value!r} is disabled: {availability.reason}",
                report=self,
                panel=panel,
                reason=availability.reason,
            )

    def descriptor(self) -> dict[str, object]:
        """JSON-safe gate report descriptor for UI and evidence."""

        return dict(self.model_dump(mode="json"))


class IsolatedLocalComparison(StrictModel):
    """Closed/remote model vs an optional isolated local reference-model comparison."""

    api_version: str = PARITY_GATE_API_VERSION
    closed_model_label: str = Field(min_length=1, max_length=400)
    closed_model_report: ParityGateReport
    local_reference_report: ParityGateReport
    cross_model_disclosure: CrossModelDisclosure
    statement: str = Field(min_length=1, max_length=1_200)
    reveals_closed_model_internals: Literal[False] = False
    misleading_cross_model_claims_allowed: Literal[False] = False
    notes: tuple[str, ...] = (
        "the local reference model is inspected in isolation; its weights, activations, "
        "gradients and logits do not reveal the closed/remote model's hidden internals",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "closed_model_label": self.closed_model_label,
            "closed_model_report": self.closed_model_report.descriptor(),
            "local_reference_report": self.local_reference_report.descriptor(),
            "cross_model_disclosure": self.cross_model_disclosure.descriptor(),
            "statement": self.statement,
            "reveals_closed_model_internals": self.reveals_closed_model_internals,
            "misleading_cross_model_claims_allowed": (
                self.misleading_cross_model_claims_allowed
            ),
            "notes": list(self.notes),
        }


def _default_sample_ids(backend: ReferenceTransformer) -> tuple[int, ...]:
    raw = backend.tokenizer.encode("Pip internals parity check")
    if len(raw) > backend.config.max_seq_len:
        raw = raw[: backend.config.max_seq_len]
    if len(raw) < 2:
        raw = (1, 2, 3, 4)[: max(2, len(raw))]
    return tuple(int(token) for token in raw)


def _normalize_sample_ids(
    backend: ReferenceTransformer | None,
    sample_token_ids: Sequence[int] | None,
    *,
    dtype: ResearchDtype,
) -> tuple[int, ...]:
    if sample_token_ids is None:
        if backend is not None:
            return _default_sample_ids(backend)
        return (1, 2, 3, 4)
    ids = tuple(int(token) for token in sample_token_ids)
    if len(ids) < 2:
        raise ValueError("sample_token_ids must contain at least two tokens")
    if backend is not None:
        if any(token < 0 or token >= backend.config.vocab_size for token in ids):
            raise ValueError("sample token id outside backend vocabulary")
        if len(ids) > backend.config.max_seq_len:
            raise ValueError("sample token ids exceed max_seq_len")
    _ = dtype
    return ids


def _failed_parity_result(
    dtype: ResearchDtype, reason: str
) -> ParityResult:
    detail = reason[:1_000] if reason.strip() else "parity check did not run"
    return ParityResult(
        passed=False,
        dtype=dtype,
        tolerance=tolerance_for(dtype),
        compared_positions=(),
        logits_max_abs_error=0.0,
        logits_max_rel_error=0.0,
        amplification_errors={},
        worst_site="unavailable",
        detail=detail,
    )


def _greedy_prediction_match(
    backend: ReferenceTransformer,
    prompt_token_ids: tuple[int, ...],
    *,
    max_new_tokens: int = 3,
) -> GreedyPredictionMatch:
    try:
        cached = backend.generate_greedy(
            prompt_token_ids, max_new_tokens, stop_on_eos=False
        )
        generated_uncached: list[int] = []
        prefix = list(prompt_token_ids)
        for step in range(max_new_tokens):
            forward = backend.forward(tuple(prefix))
            next_token = int(np.argmax(forward.raw_logits[0, -1]))
            generated_uncached.append(next_token)
            prefix.append(next_token)
            if step + 1 < max_new_tokens and len(prefix) >= backend.config.max_seq_len:
                break
        cached_ids = tuple(int(token) for token in cached.generated_token_ids)
        uncached_ids = tuple(generated_uncached)
        passed = cached_ids == uncached_ids
        detail = (
            f"cached greedy generation matched fresh uncached forward passes: "
            f"tokens={list(cached_ids)}"
            if passed
            else (
                f"cached greedy tokens {list(cached_ids)} differ from fresh uncached "
                f"forward tokens {list(uncached_ids)}"
            )
        )
        return GreedyPredictionMatch(
            passed=passed,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=max_new_tokens,
            cached_generated=cached_ids,
            uncached_generated=uncached_ids,
            detail=detail,
        )
    except Exception as exc:
        return GreedyPredictionMatch(
            passed=False,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=max_new_tokens,
            detail=f"greedy parity check failed to run: {type(exc).__name__}: {exc}"[:1_000],
        )


def _noop_hook_identity(
    backend: ReferenceTransformer,
    sample_token_ids: tuple[int, ...],
) -> NoopHookIdentityReport:
    config = backend.config
    tolerance = tolerance_for(config.dtype)
    baseline = backend.forward(sample_token_ids).raw_logits
    checks: list[NoopHookSiteCheck] = []
    overall_max = 0.0
    allowed_sites = activatable_sites(config)
    for index, site in enumerate(allowed_sites):
        try:
            candidate = backend.forward(
                sample_token_ids, edits=(ActivationEdit.noop(site),)
            ).raw_logits
            comparison = compare_arrays(candidate, baseline, tolerance)
            overall_max = max(overall_max, comparison.max_abs_error)
            checks.append(
                NoopHookSiteCheck(
                    site=site,
                    passed=comparison.passed,
                    max_abs_delta=comparison.max_abs_error,
                    max_rel_delta=comparison.max_rel_error,
                    tolerance=tolerance,
                    detail=(
                        f"no-op hook at {site!r}: max_abs_delta="
                        f"{comparison.max_abs_error:.3e} max_rel_delta="
                        f"{comparison.max_rel_error:.3e} within dtype tolerance "
                        f"(atol={tolerance.max_abs_error}, rtol={tolerance.max_rel_error})"
                    ),
                )
            )
        except Exception as exc:
            checks.append(
                NoopHookSiteCheck(
                    site=site,
                    passed=False,
                    max_abs_delta=0.0,
                    max_rel_delta=0.0,
                    tolerance=tolerance,
                    detail=f"no-op hook at {site!r} failed: {type(exc).__name__}: {exc}"[
                        :1_000
                    ],
                )
            )
        _ = index
    passed = bool(checks) and all(check.passed for check in checks)
    failed = [check.site for check in checks if not check.passed]
    detail = (
        f"all {len(checks)} named no-op hooks preserved logits within tolerance "
        f"(max_abs_delta={overall_max:.3e})"
        if passed
        else f"no-op hook identity failed at sites {failed!r}"
    )
    return NoopHookIdentityReport(
        passed=passed,
        dtype=config.dtype,
        tolerance=tolerance,
        baseline_weights_sha256=backend.base_weights_sha256,
        max_abs_delta=max(0.0, overall_max),
        sites=tuple(checks),
        detail=detail,
    )


def _failed_noop_report(
    dtype: ResearchDtype, reason: str
) -> NoopHookIdentityReport:
    tolerance = tolerance_for(dtype)
    return NoopHookIdentityReport(
        passed=False,
        dtype=dtype,
        tolerance=tolerance,
        baseline_weights_sha256="0" * 64,
        max_abs_delta=0.0,
        sites=(),
        detail=reason[:1_000],
    )


def _build_panels(
    *,
    probe_report: CapabilityProbeReport | None,
    overall_failures: Sequence[str],
    extra_panel_failures: dict[InternalsPanel, tuple[str, ...]] | None = None,
) -> tuple[tuple[PanelAvailability, ...], bool, str | None]:
    failures = [failure for failure in overall_failures if failure.strip()]
    panels: list[PanelAvailability] = []
    for panel in PANEL_ORDER:
        requirements = PANEL_CAPABILITY_REQUIREMENTS[panel]
        missing: list[ResearchCapability] = []
        panel_failures: list[str] = []
        for capability in requirements:
            if probe_report is None or not probe_report.is_enabled(capability):
                missing.append(capability)
                if probe_report is not None:
                    outcome = probe_report.outcome(capability)
                    reason = outcome.reason.strip() or f"status={outcome.status.value}"
                    panel_failures.append(f"{capability.value}: {reason}")
                else:
                    panel_failures.append(
                        f"{capability.value}: not exposed by this checkpoint/API"
                    )
        if extra_panel_failures and panel in extra_panel_failures:
            panel_failures.extend(extra_panel_failures[panel])
        # Gate-wide failures also disable every panel, with the concrete failure
        # reasons preserved (deduplicated, deterministic order).
        for failure in failures:
            if failure not in panel_failures:
                panel_failures.append(failure)
        available = not panel_failures and probe_report is not None
        reason = (
            "all required probes and parity checks passed for this panel"
            if available
            else "unavailable: " + ("; ".join(panel_failures)[:1_150] or "gate disabled")
        )
        panels.append(
            PanelAvailability(
                panel=panel,
                available=available,
                reason=reason,
                missing_capabilities=tuple(missing),
                failed_checks=tuple(
                    item for item in panel_failures if not item.startswith("=")
                )[:32],
            )
        )
    enabled = probe_report is not None and not failures and all(
        panel.available for panel in panels
    )
    disabled_reason = None if enabled else ("; ".join(failures)[:1_200] or "gate disabled")
    return tuple(panels), enabled, disabled_reason


class ReferenceParityGate:
    """Evaluates the parity/no-op gate and panel availability per checkpoint."""

    @classmethod
    def evaluate(
        cls,
        backend: ReferenceTransformer,
        *,
        sample_token_ids: Sequence[int] | None = None,
        probe_report: CapabilityProbeReport | None = None,
        probe_suite: CapabilityProbeSuite | None = None,
        taps: Sequence[str] | None = None,
        run_full_noop_parity: bool = True,
        cross_model_disclosure: CrossModelDisclosure | None = None,
    ) -> ParityGateReport:
        """Verify capability probes plus cached/greedy/no-op parity on a backend."""

        report = (
            probe_report
            if probe_report is not None
            else (probe_suite if probe_suite is not None else CapabilityProbeSuite()).run(
                backend
            )
        )
        identity = report.identity
        dtype = identity.dtype if identity is not None else backend.config.dtype
        ids = _normalize_sample_ids(backend, sample_token_ids, dtype=dtype)
        failures: list[str] = []
        capability_outcomes: list[CapabilityProbeOutcome] = []
        for capability in REQUIRED_GATE_CAPABILITIES:
            outcome = report.outcome(capability)
            capability_outcomes.append(outcome)
            if outcome.status is not CapabilityStatus.SUPPORTED:
                reason = outcome.reason.strip() or f"status={outcome.status.value}"
                failures.append(
                    f"capability {capability.value} is {outcome.status.value}: {reason}"
                )
        if identity is None:
            failures.append(
                "no pinned model identity: "
                + (report.unavailable_reason or "capability report has no identity")
            )
        backend_identity = backend.identity
        if identity is not None and not identity.matches_checkpoint(backend_identity):
            failures.append(
                "capability report identity does not match this backend checkpoint"
            )
        profile_taps = (
            tuple(dict.fromkeys(str(site) for site in taps))
            if taps is not None
            else ("embedding", "blocks.0.resid_pre", "ln_final")
        )
        cached: ParityResult
        greedy: GreedyPredictionMatch
        noop_identity: NoopHookIdentityReport
        noop_parity: NoopParityReport | None = None
        if failures:
            reason_prefix = "not run: " + "; ".join(failures)[:850]
            cached = _failed_parity_result(dtype, reason_prefix)
            greedy = GreedyPredictionMatch(
                passed=False,
                prompt_token_ids=ids,
                max_new_tokens=3,
                detail=reason_prefix[:1_000],
            )
            noop_identity = _failed_noop_report(dtype, reason_prefix)
        else:
            try:
                cached = run_cached_vs_uncached_parity(
                    backend,
                    ids,
                    prefix_len=max(1, len(ids) // 2),
                    taps=profile_taps,
                )
            except Exception as exc:
                cached = _failed_parity_result(
                    dtype,
                    f"cached-vs-uncached parity failed to run: {type(exc).__name__}: {exc}",
                )
            if not cached.passed:
                failures.append(f"cached-vs-uncached parity failed: {cached.detail}")
            greedy = _greedy_prediction_match(backend, ids)
            if not greedy.passed:
                failures.append(f"greedy prediction parity failed: {greedy.detail}")
            noop_identity = _noop_hook_identity(backend, ids)
            if not noop_identity.passed:
                failures.append(f"no-op hook identity failed: {noop_identity.detail}")
            if run_full_noop_parity:
                try:
                    noop_parity = run_noop_intervention_parity(
                        backend, ids, taps=profile_taps
                    )
                    if not noop_parity.passed:
                        failures.append(
                            "M5·3 no-op/restoration parity failed: " + noop_parity.detail
                        )
                except Exception as exc:
                    failures.append(
                        f"M5·3 no-op/restoration parity failed to run: "
                        f"{type(exc).__name__}: {exc}"
                    )
        panels, enabled, disabled_reason = _build_panels(
            probe_report=report if identity is not None else None,
            overall_failures=failures,
        )
        notes: list[str] = [
            "no-op hook identity uses declared dtype tolerance, never impossible "
            "cross-backend bit equality",
        ]
        if cross_model_disclosure is not None:
            notes.append(cross_model_disclosure.statement)
        return ParityGateReport(
            backend_id=report.backend_id,
            identity=identity,
            evidence_class=report.evidence_class,
            probe_report=report,
            capability_outcomes=tuple(capability_outcomes),
            capability_failures=tuple(failures),
            cached_vs_uncached_parity=cached,
            greedy_prediction_match=greedy,
            noop_hook_identity=noop_identity,
            noop_intervention_parity=noop_parity,
            panels=panels,
            enabled=enabled,
            disabled_reason=disabled_reason,
            cross_model_disclosure=cross_model_disclosure,
            notes=tuple(notes),
        )

    @classmethod
    def evaluate_probe_report(
        cls,
        report: CapabilityProbeReport,
        *,
        backend: ReferenceTransformer | None = None,
        sample_token_ids: Sequence[int] | None = None,
        taps: Sequence[str] | None = None,
        run_full_noop_parity: bool = True,
        cross_model_disclosure: CrossModelDisclosure | None = None,
    ) -> ParityGateReport:
        """Gate an arbitrary checkpoint from its M5·3 capability report."""

        if backend is not None:
            required_supported = all(
                report.is_enabled(capability)
                for capability in REQUIRED_GATE_CAPABILITIES
            )
            if required_supported and report.identity is not None:
                return cls.evaluate(
                    backend,
                    sample_token_ids=sample_token_ids,
                    probe_report=report,
                    taps=taps,
                    run_full_noop_parity=run_full_noop_parity,
                    cross_model_disclosure=cross_model_disclosure,
                )
        failures: list[str] = []
        capability_outcomes: list[CapabilityProbeOutcome] = []
        for capability in REQUIRED_GATE_CAPABILITIES:
            outcome = report.outcome(capability)
            capability_outcomes.append(outcome)
            if outcome.status is not CapabilityStatus.SUPPORTED:
                failures.append(
                    f"capability {capability.value} is {outcome.status.value}: "
                    f"{outcome.reason.strip() or outcome.status.value}"
                )
        if report.identity is None:
            failures.append(
                "no pinned model identity: "
                + (report.unavailable_reason or "capability report has no identity")
            )
        elif not failures:
            if report.unavailable_reason:
                failures.append(report.unavailable_reason)
            elif backend is None:
                failures.append(
                    "no local compatible backend was supplied, so cached/greedy/no-op "
                    "parity checks could not execute on this checkpoint"
                )
        dtype = report.identity.dtype if report.identity is not None else ResearchDtype.FLOAT16
        ids = _normalize_sample_ids(backend, sample_token_ids, dtype=dtype)
        reason_prefix = "not run: " + "; ".join(failures)[:850]
        panels, enabled, disabled_reason = _build_panels(
            probe_report=report,
            overall_failures=failures,
        )
        if not enabled:
            # Panels are already disabled with concrete reasons; attach stub parity
            # records so every report field carries an explicit status.
            cached = _failed_parity_result(dtype, reason_prefix)
            greedy = GreedyPredictionMatch(
                passed=False,
                prompt_token_ids=ids,
                max_new_tokens=3,
                detail=reason_prefix[:1_000],
            )
            noop_identity = _failed_noop_report(dtype, reason_prefix)
        else:
            cached = _failed_parity_result(dtype, "not run")
            greedy = GreedyPredictionMatch(
                passed=False,
                prompt_token_ids=ids,
                max_new_tokens=3,
                detail="not run",
            )
            noop_identity = _failed_noop_report(dtype, "not run")
        notes: list[str] = [
            "panel availability is scoped to this exact checkpoint capability report",
        ]
        if cross_model_disclosure is not None:
            notes.append(cross_model_disclosure.statement)
        return ParityGateReport(
            backend_id=report.backend_id,
            identity=report.identity,
            evidence_class=report.evidence_class,
            probe_report=report,
            capability_outcomes=tuple(capability_outcomes),
            capability_failures=tuple(failures),
            cached_vs_uncached_parity=cached,
            greedy_prediction_match=greedy,
            noop_hook_identity=noop_identity,
            noop_intervention_parity=None,
            panels=panels,
            enabled=enabled,
            disabled_reason=disabled_reason,
            cross_model_disclosure=cross_model_disclosure,
            notes=tuple(notes),
        )

    @classmethod
    def evaluate_closed_or_remote(
        cls,
        model_label: str,
        *,
        reason: str | None = None,
    ) -> ParityGateReport:
        """Cleanly disable every local-only panel for a remote/closed API model."""

        label = model_label.strip() or "remote/closed API model"
        base_reason = (
            f"remote/closed API {label!r} exposes no local weights, activations, "
            "gradients, tokenizer internals or bounded tensor handles; local-only "
            "LLM internals panels are disabled."
        )
        if reason is not None and reason.strip():
            base_reason = f"{base_reason} {reason.strip()}"
        base_reason = base_reason[:1_200]
        panels = tuple(
            PanelAvailability(
                panel=panel,
                available=False,
                reason=base_reason,
                missing_capabilities=PANEL_CAPABILITY_REQUIREMENTS[panel],
                failed_checks=(base_reason[:500],),
            )
            for panel in PANEL_ORDER
        )
        return ParityGateReport(
            backend_id=f"remote_or_closed:{label}"[:200],
            identity=None,
            evidence_class=EvidenceClass.UNSUPPORTED,
            probe_report=None,
            capability_outcomes=(),
            capability_failures=(base_reason,),
            cached_vs_uncached_parity=None,
            greedy_prediction_match=None,
            noop_hook_identity=None,
            noop_intervention_parity=None,
            panels=panels,
            enabled=False,
            disabled_reason=base_reason,
            notes=(
                "closed/remote API hidden internals are never fabricated; an optional "
                "isolated comparison runs only on a compatible local reference model",
            ),
        )


def build_isolated_local_comparison(
    closed_model_label: str,
    *,
    reference_backend: ReferenceTransformer | None = None,
    reason: str | None = None,
    sample_token_ids: Sequence[int] | None = None,
) -> IsolatedLocalComparison:
    """Optional isolated side-by-side comparison with standing cross-model notice."""

    label = closed_model_label.strip() or "remote/closed API model"
    backend = (
        reference_backend
        if reference_backend is not None
        else ReferenceTransformer(ReferenceTransformerConfig())
    )
    local_report = ReferenceParityGate.evaluate(
        backend, sample_token_ids=sample_token_ids
    )
    local_identity = backend.identity
    local_label = (
        f"research model {local_identity.label} ({local_identity.evidence_class.value})"
    )
    closed_label = f"closed/remote model {label}"
    statement = (
        f"Inspecting or editing {local_label} exposes only that local model's own "
        f"weights, activations, logits and KV cache. It does not reveal {closed_label}'s "
        f"hidden internals, and results measured on {local_label} are never evidence "
        f"about {closed_label}."
    )
    disclosure = CrossModelDisclosure(
        research_model=local_label,
        everyday_model=closed_label,
        statement=statement[:1_200],
        research_identity=local_identity,
        everyday_vlm=None,
    )
    local_with_notice = local_report.model_copy(
        update={"cross_model_disclosure": disclosure}
    )
    closed_report = ReferenceParityGate.evaluate_closed_or_remote(label, reason=reason)
    return IsolatedLocalComparison(
        closed_model_label=label,
        closed_model_report=closed_report,
        local_reference_report=local_with_notice,
        cross_model_disclosure=disclosure,
        statement=statement[:1_200],
    )


def parity_tolerances() -> dict[ResearchDtype, ParityTolerance]:
    """Expose the M5·3 declared dtype tolerance table for UI/evidence."""

    return dict(PARITY_TOLERANCES)


__all__ = [
    "PANEL_CAPABILITY_REQUIREMENTS",
    "PANEL_ORDER",
    "PARITY_GATE_API_VERSION",
    "REQUIRED_GATE_CAPABILITIES",
    "GreedyPredictionMatch",
    "InternalsPanel",
    "IsolatedLocalComparison",
    "NoopHookIdentityReport",
    "NoopHookSiteCheck",
    "PanelAvailability",
    "ParityGateError",
    "ParityGateReport",
    "ReferenceParityGate",
    "build_isolated_local_comparison",
    "parity_tolerances",
]
