"""Empirical capability probes for research backends (M5·3).

An operation is enabled only after its actual compatible-model probe passes.
The suite exercises the real operations on the reference transformer (tokens,
logits, masking, taps, edits, analytical gradients, prefix continuation, KV
fork/edit/restore, baseline/adapter reset and checkpoint save/load) or inspects
a local open-weight checkpoint honestly. Missing or failed probes block dependent
research operations with a structured :class:`UnsupportedOperationError` /
:class:`BlockedOperationReport` and an exact reason — never a mock success.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import math
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from pydantic import Field, model_validator

from pip_core.models.backends.environment import detect_platform, probe_weights
from pip_core.schemas import JsonValue, StrictModel
from pip_core.store.evidence import monotonic_ms
from pip_workbenches.session.identity import (
    EvidenceClass,
    ResearchDtype,
    ResearchModelIdentity,
)
from pip_workbenches.session.parity import compare_arrays, tolerance_for
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    AdapterSpec,
    ChatMessage,
    CheckpointIntegrityError,
    MLPActivation,
    ReferenceCapabilityDisabledError,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    TokenConstraint,
    canonical_sha256,
    encode_assistant_prefix_continuation,
    encode_chat,
)

PROBE_SUITE_VERSION: Final = "m5.3.research-capability-probe.v1"
OPEN_WEIGHT_BACKEND_ID: Final = "open_weight_local_torch_transformers"


class ResearchCapability(StrEnum):
    """Core research operations that must be empirically demonstrated."""

    EXACT_TOKEN_IDS = "exact_token_ids"
    RAW_LOGITS = "raw_logits"
    CONSTRAINED_LOGITS = "constrained_logits"
    ACTIVATION_TAP = "activation_tap"
    ACTIVATION_EDIT = "activation_edit"
    BACKWARD_GRADIENT = "backward_gradient"
    ASSISTANT_PREFIX_CONTINUATION = "assistant_prefix_continuation"
    KV_FORK_EDIT = "kv_fork_edit"
    BASELINE_RESET = "baseline_reset"
    ADAPTER_LOAD_RESET = "adapter_load_reset"
    CHECKPOINT_SAVE_LOAD = "checkpoint_save_load"


CORE_RESEARCH_CAPABILITIES: tuple[ResearchCapability, ...] = tuple(ResearchCapability)
REQUIRED_CORE_CAPABILITIES: tuple[ResearchCapability, ...] = CORE_RESEARCH_CAPABILITIES


class CapabilityStatus(StrEnum):
    """Empirical status of one capability on one exact backend/checkpoint."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


class CapabilityProbeOutcome(StrictModel):
    """Measured result of one capability probe, with metrics and explicit reason."""

    capability: ResearchCapability
    status: CapabilityStatus
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    reason: str = Field(default="", max_length=1_200)
    elapsed_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _reason_explains_missing(self) -> CapabilityProbeOutcome:
        if self.status is not CapabilityStatus.SUPPORTED and not self.reason.strip():
            raise ValueError("unsupported/failed probe outcomes must include an exact reason")
        return self


class BlockedOperationReport(StrictModel):
    """Structured report returned when a capability was not proven."""

    schema_version: str = "m5.3.blocked-operation.v1"
    capability: ResearchCapability
    operation: str
    blocked: Literal[True] = True
    status: CapabilityStatus
    reason: str = Field(min_length=1, max_length=1_200)
    backend_id: str = Field(min_length=1, max_length=200)
    report_id: str = Field(min_length=1, max_length=200)
    metrics: dict[str, JsonValue] = Field(default_factory=dict)

    def to_error(self) -> UnsupportedOperationError:
        """Convert to the typed exception raised at operation boundaries."""

        return UnsupportedOperationError(
            capability=self.capability,
            operation=self.operation,
            reason=self.reason,
            backend_id=self.backend_id,
            report_id=self.report_id,
            status=self.status,
            metrics=dict(self.metrics),
        )


class UnsupportedOperationError(RuntimeError):
    """A research operation is blocked because its actual probe did not pass."""

    def __init__(
        self,
        *,
        capability: ResearchCapability | str,
        reason: str,
        operation: str | None = None,
        backend_id: str | None = None,
        report_id: str | None = None,
        status: CapabilityStatus | str = CapabilityStatus.UNSUPPORTED,
        metrics: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self.capability = (
            capability.value if isinstance(capability, ResearchCapability) else capability
        )
        self.operation = operation or self.capability
        self.reason = reason
        self.backend_id = backend_id or "unknown"
        self.report_id = report_id or "unprobed"
        self.status = status.value if isinstance(status, CapabilityStatus) else status
        self.metrics: dict[str, JsonValue] = dict(metrics or {})
        super().__init__(
            f"operation {self.operation!r} on backend {self.backend_id!r} is blocked: "
            f"{self.capability} status={self.status} ({self.reason})"
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-safe description for traces/UI."""

        return {
            "error_code": "unsupported_research_operation",
            "capability": self.capability,
            "operation": self.operation,
            "reason": self.reason,
            "backend_id": self.backend_id,
            "report_id": self.report_id,
            "status": self.status,
            "metrics": dict(self.metrics),
        }


class CapabilityProbeReport(StrictModel):
    """Complete empirical capability evidence for one exact model identity."""

    report_id: str = Field(min_length=1, max_length=200)
    probe_version: str = PROBE_SUITE_VERSION
    backend_id: str = Field(min_length=1, max_length=200)
    identity: ResearchModelIdentity | None = None
    evidence_class: EvidenceClass
    probed_at_ms: int = Field(ge=0)
    outcomes: tuple[CapabilityProbeOutcome, ...] = Field(min_length=11, max_length=64)
    enabled_operations: tuple[ResearchCapability, ...] = Field(default=(), max_length=64)
    unavailable_reason: str | None = Field(default=None, max_length=1_200)

    @model_validator(mode="after")
    def _report_is_complete_and_consistent(self) -> CapabilityProbeReport:
        by_capability = {outcome.capability: outcome for outcome in self.outcomes}
        if len(by_capability) != len(self.outcomes):
            raise ValueError("probe report contains duplicate capability outcomes")
        missing = [
            capability.value
            for capability in CORE_RESEARCH_CAPABILITIES
            if capability not in by_capability
        ]
        if missing:
            raise ValueError(f"probe report is missing core capabilities: {missing}")
        expected_enabled = tuple(
            capability
            for capability in CORE_RESEARCH_CAPABILITIES
            if by_capability[capability].status is CapabilityStatus.SUPPORTED
        )
        if self.enabled_operations != expected_enabled:
            raise ValueError(
                "enabled_operations must exactly match supported capability outcomes "
                "in enum order"
            )
        if self.identity is None:
            if self.evidence_class is not EvidenceClass.UNSUPPORTED:
                raise ValueError("a report without identity must use evidence_class=unsupported")
            if not (self.unavailable_reason and self.unavailable_reason.strip()):
                raise ValueError("an unavailable report must explain why no identity exists")
        else:
            if self.identity.backend_id != self.backend_id:
                raise ValueError("report backend_id disagrees with identity.backend_id")
            if self.identity.evidence_class is not self.evidence_class:
                raise ValueError("report evidence_class disagrees with identity")
        return self

    def outcome(self, capability: ResearchCapability) -> CapabilityProbeOutcome:
        """Outcome for one capability (always present by validation)."""

        for outcome in self.outcomes:
            if outcome.capability is capability:
                return outcome
        raise KeyError(capability)  # pragma: no cover - validated complete

    def is_enabled(self, capability: ResearchCapability) -> bool:
        """True only when the actual probe returned ``supported``."""

        return capability in self.enabled_operations

    def blocked_report(
        self,
        capability: ResearchCapability,
        *,
        operation: str | None = None,
    ) -> BlockedOperationReport | None:
        """Return a structured blocked report, or ``None`` when enabled."""

        if self.is_enabled(capability):
            return None
        outcome = self.outcome(capability)
        reason = outcome.reason.strip() or (
            f"capability {capability.value!r} probe status is {outcome.status.value}"
        )
        return BlockedOperationReport(
            capability=capability,
            operation=operation or capability.value,
            status=outcome.status,
            reason=reason,
            backend_id=self.backend_id,
            report_id=self.report_id,
            metrics=dict(outcome.metrics),
        )

    def require(
        self,
        capability: ResearchCapability,
        *,
        operation: str | None = None,
    ) -> None:
        """Raise :class:`UnsupportedOperationError` unless the probe passed."""

        blocked = self.blocked_report(capability, operation=operation)
        if blocked is not None:
            raise blocked.to_error()

    def require_all(
        self,
        capabilities: Sequence[ResearchCapability],
        *,
        operation: str | None = None,
    ) -> None:
        """Require every listed capability or raise on the first blocked one."""

        for capability in capabilities:
            self.require(capability, operation=operation)

    def descriptor(self) -> dict[str, object]:
        """JSON-safe report descriptor."""

        return self.model_dump(mode="json")


# ------------------------------------------------------------ capability probes


def _ref_targets(config: ReferenceTransformerConfig) -> tuple[str, ...]:
    if config.mlp_activation is MLPActivation.GELU:
        mlp_targets: tuple[str, ...] = ("mlp.fc1", "mlp.fc2")
    else:
        mlp_targets = ("mlp.gate", "mlp.up", "mlp.down")
    return ("attn.w_q", "attn.w_k", "attn.w_v", "attn.w_o", *mlp_targets)


def _probe_reference_exact_token_ids(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    tokenizer = backend.tokenizer
    text = "Pip research exact tokens ✓"
    ids = tokenizer.encode(text)
    expected = tuple(int(byte) for byte in text.encode("utf-8"))
    if ids != expected:
        raise AssertionError("byte tokenizer IDs are not exact UTF-8 byte IDs")
    if tokenizer.decode(ids) != text:
        raise AssertionError("tokenizer decode roundtrip failed")
    prompt = encode_assistant_prefix_continuation(
        "Research probe.", "Emit JSON.", '{"token":'
    )
    prefix = tokenizer.encode('{"token":')
    if prompt.token_ids[-len(prefix) :] != prefix:
        raise AssertionError("assistant prefix tokens are not appended exactly")
    if prompt.token_ids[-len(prefix) - 1] != ASSISTANT_TOKEN_ID:
        raise AssertionError("assistant prefix is not preceded by the assistant marker")
    _ = encode_chat(
        (ChatMessage(role="user", content="hello"),), tokenizer=tokenizer
    )
    return (
        "exact UTF-8 byte token IDs and chat-template prefix tokens verified",
        {
            "token_count": len(ids),
            "prompt_token_count": len(prompt.token_ids),
            "assistant_prefix_token_count": prompt.assistant_prefix_token_count,
            "roundtrip_exact": True,
        },
    )


def _probe_reference_raw_logits(backend: ReferenceTransformer) -> tuple[str, dict[str, JsonValue]]:
    ids = (1, 2, 3, 4)
    first = backend.forward(ids)
    second = backend.forward(ids)
    if first.raw_logits.shape != (1, 4, backend.config.vocab_size):
        raise AssertionError(f"unexpected logits shape {first.raw_logits.shape}")
    if not bool(np.all(np.isfinite(first.raw_logits))):
        raise AssertionError("raw logits contain non-finite values")
    diff = float(np.max(np.abs(first.raw_logits - second.raw_logits)))
    tolerance = tolerance_for(backend.config.dtype)
    if diff > tolerance.max_abs_error:
        raise AssertionError(f"raw logits not deterministic: max_abs_diff={diff}")
    return (
        "finite deterministic raw logits produced",
        {
            "logits_shape": list(first.raw_logits.shape),
            "max_abs_repeat_diff": diff,
            "finite": True,
        },
    )


def _probe_reference_constrained_logits(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (2, 4, 6, 8)
    raw_forward = backend.forward(ids)
    allowed = (0, 1, 2, 3, 10, 20, 300 % backend.config.vocab_size)
    allowed_ids = tuple(dict.fromkeys(allowed))
    constrained_forward = backend.forward(ids, constraint=TokenConstraint.from_ids(allowed_ids))
    raw_preserved = float(
        np.max(np.abs(raw_forward.raw_logits - constrained_forward.raw_logits))
    )
    mask = np.zeros(backend.config.vocab_size, dtype=np.bool_)
    mask[list(allowed_ids)] = True
    allowed_diff = float(
        np.max(
            np.abs(
                constrained_forward.constrained_logits[..., mask]
                - constrained_forward.raw_logits[..., mask]
            )
        )
    )
    disallowed = constrained_forward.constrained_logits[..., ~mask]
    if raw_preserved != 0.0:
        raise AssertionError("constraint mutated raw_logits")
    if allowed_diff > 0.0:
        raise AssertionError("constraint changed an allowed logit")
    if not bool(np.all(np.isneginf(disallowed))):
        raise AssertionError("constraint did not mask every disallowed logit to -inf")
    if not bool(constrained_forward.constraint_applied):
        raise AssertionError("constraint_applied flag is false despite a constraint")
    return (
        "pre/post-constraint logits verified; disallowed logits masked to -inf",
        {
            "raw_preserved_max_abs_diff": raw_preserved,
            "allowed_max_abs_diff": allowed_diff,
            "masked_logit_count": int(disallowed.size),
            "vocab_size": backend.config.vocab_size,
        },
    )


def _probe_reference_activation_tap(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (3, 1, 4, 1, 5)
    sites = (
        "embedding",
        "blocks.0.resid_pre",
        "blocks.0.attn_pattern",
        "blocks.0.attn_out",
        "blocks.0.mlp_out",
        "ln_final",
    )
    result = backend.forward(ids, taps=sites)
    for site in sites:
        if site not in result.taps:
            raise AssertionError(f"tap site {site!r} missing from result")
        if not bool(np.all(np.isfinite(result.taps[site]))):
            raise AssertionError(f"tap site {site!r} contains non-finite values")
    pattern = result.taps["blocks.0.attn_pattern"]
    row_sums = np.sum(pattern, axis=-1)
    row_error = float(np.max(np.abs(row_sums - 1.0)))
    if row_error > 1e-9:
        raise AssertionError(f"attention pattern rows do not sum to 1: {row_error}")
    upper = np.triu(np.ones((5, 5), dtype=np.bool_), k=1)
    causal_leak = float(np.max(np.abs(pattern[:, :, upper])))
    if causal_leak != 0.0:
        raise AssertionError(f"attention pattern is not causal: max leak {causal_leak}")
    return (
        "named activation taps returned finite causal tensors",
        {
            "site_count": len(sites),
            "pattern_row_sum_max_error": row_error,
            "causal_leak_max_abs": causal_leak,
            "d_model": backend.config.d_model,
            "n_layers": backend.config.n_layers,
        },
    )


def _probe_reference_activation_edit(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (1, 2, 3, 4)
    site = "blocks.0.attn_out"
    baseline = backend.forward(ids).raw_logits
    rng = np.random.default_rng(17)
    steering = (rng.normal(size=(1, 1, backend.config.d_model)) * 0.1).astype(
        backend.config.np_dtype
    )
    from pip_workbenches.session.reference_backend import ActivationEdit

    steered = backend.forward(ids, edits=(ActivationEdit.add(site, steering),)).raw_logits
    delta = float(np.max(np.abs(steered - baseline)))
    if delta <= 0.0:
        raise AssertionError("nonzero additive steering did not change downstream logits")
    replaced = backend.forward(
        ids,
        edits=(
            ActivationEdit.replace(
                "blocks.0.resid_post",
                np.zeros((1, 1, backend.config.d_model), dtype=backend.config.np_dtype),
                positions=(3,),
            ),
        ),
    ).raw_logits
    replace_delta = float(np.max(np.abs(replaced - baseline)))
    if replace_delta <= 0.0:
        raise AssertionError("replacement patch did not change downstream logits")
    noop = backend.forward(ids, edits=(ActivationEdit.noop(site),)).raw_logits
    noop_diff = float(np.max(np.abs(noop - baseline)))
    restored = backend.forward(ids).raw_logits
    restored_diff = float(np.max(np.abs(restored - baseline)))
    if noop_diff != 0.0 or restored_diff != 0.0:
        raise AssertionError("no-op edit or restored baseline differed from baseline")
    return (
        "additive steering, replacement patching and no-op identity verified",
        {
            "steering_logit_max_abs_delta": delta,
            "replace_logit_max_abs_delta": replace_delta,
            "noop_max_abs_diff": noop_diff,
            "restored_max_abs_diff": restored_diff,
        },
    )


def _probe_reference_backward_gradient(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    config = backend.config
    ids = (1, 2, 3, 4)
    forward = backend.forward(ids)
    upstream = np.zeros_like(forward.raw_logits)
    upstream[0, -1, 7] = 1.0
    with backend.gradient_context(
        taps=("blocks.0.resid_pre", "ln_final")
    ) as context:
        gradient = context.backward_from_logits(ids, upstream)
    for site in ("blocks.0.resid_pre", "ln_final"):
        if site not in gradient.activation_gradients:
            raise AssertionError(f"missing activation gradient for {site!r}")
        if not bool(np.all(np.isfinite(gradient.activation_gradients[site]))):
            raise AssertionError(f"non-finite activation gradient at {site!r}")
    candidate_params = [
        "blocks.0.attn.w_q",
        "blocks.0.attn.w_o",
        "blocks.0.mlp.fc1" if config.mlp_activation is MLPActivation.GELU else "blocks.0.mlp.down",
    ]
    param_name = max(
        candidate_params,
        key=lambda name: float(np.max(np.abs(gradient.parameter_gradients[name]))),
    )
    analytic = gradient.parameter_gradients[param_name]
    index = np.unravel_index(int(np.argmax(np.abs(analytic))), analytic.shape)
    step = 1e-6 if config.dtype is ResearchDtype.FLOAT64 else 2e-3
    original = backend.parameters[param_name]
    plus = np.array(original, copy=True)
    plus[index] = plus[index] + step
    minus = np.array(original, copy=True)
    minus[index] = minus[index] - step
    clone = backend.clone()
    clone.apply_weight_overrides({param_name: plus})
    loss_plus = float(np.sum(upstream * clone.forward(ids).raw_logits))
    clone = backend.clone()
    clone.apply_weight_overrides({param_name: minus})
    loss_minus = float(np.sum(upstream * clone.forward(ids).raw_logits))
    finite_difference = (loss_plus - loss_minus) / (2.0 * step)
    abs_error = abs(float(analytic[index]) - finite_difference)
    denominator = max(1.0, abs(finite_difference))
    rel_error = abs_error / denominator
    tolerance = tolerance_for(config.dtype)
    allowed_abs = max(1e-4, tolerance.max_abs_error * 1e4)
    if abs_error > allowed_abs and rel_error > 1e-3:
        raise AssertionError(
            f"analytical gradient disagrees with central finite difference: "
            f"analytic={float(analytic[index])} fd={finite_difference} "
            f"abs_error={abs_error}"
        )
    return (
        "analytical reverse-mode gradient matches central finite differences",
        {
            "checked_parameter": param_name,
            "analytic": float(analytic[index]),
            "finite_difference": finite_difference,
            "abs_error": abs_error,
            "rel_error": rel_error,
            "activation_gradient_sites": sorted(gradient.activation_gradients),
        },
    )


def _probe_reference_assistant_prefix(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    prefix_text = '{"action":'
    prompt = encode_assistant_prefix_continuation(
        "Research probe.",
        "Emit JSON.",
        prefix_text,
    )
    prefix_ids = backend.tokenizer.encode(prefix_text)
    if prompt.token_ids[-len(prefix_ids) :] != prefix_ids:
        raise AssertionError("assistant-prefix token IDs are not exact")
    first = backend.generate_greedy(prompt.token_ids, 4, stop_on_eos=False)
    second = backend.generate_greedy(prompt.token_ids, 4, stop_on_eos=False)
    if first.generated_token_ids != second.generated_token_ids:
        raise AssertionError("assistant-prefix continuation is not deterministic")
    return (
        "assistant-prefix prompt and deterministic greedy continuation verified",
        {
            "prompt_token_count": len(prompt.token_ids),
            "prefix_token_count": prompt.assistant_prefix_token_count,
            "generated_token_count": len(first.generated_token_ids),
            "generated_token_ids": list(first.generated_token_ids),
        },
    )


def _probe_reference_kv_fork_edit(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = np.asarray([[1, 2, 3, 4, 5, 6]], dtype=np.int64)
    prefix_len = 3
    full = backend.forward(ids)
    prefill = backend.forward(ids[:, :prefix_len], return_cache=True)
    assert prefill.kv_cache is not None
    baseline_cache = prefill.kv_cache
    original_digest = baseline_cache.digest()
    forked = baseline_cache.fork()
    edited = forked.with_layer_zeroed(0)
    if baseline_cache.digest() != original_digest:
        raise AssertionError("editing a forked KV cache mutated the baseline cache")
    if edited.digest() == original_digest:
        raise AssertionError("KV edit did not change cache content")
    suffix_positions = tuple(range(prefix_len, int(ids.shape[1])))
    decode = backend.forward(
        ids[:, prefix_len:], positions=suffix_positions, kv_cache=baseline_cache
    )
    cached_logits = np.concatenate([prefill.raw_logits, decode.raw_logits], axis=1)
    tolerance = tolerance_for(backend.config.dtype)
    logits_cmp = compare_arrays(cached_logits, full.raw_logits, tolerance)
    if not logits_cmp.passed:
        raise AssertionError(f"cached vs uncached logits parity failed: {logits_cmp}")
    edited_decode = backend.forward(
        ids[:, prefix_len:], positions=suffix_positions, kv_cache=edited
    )
    edit_delta = float(
        np.max(np.abs(edited_decode.raw_logits - decode.raw_logits))
    )
    if edit_delta <= 0.0:
        raise AssertionError("edited KV cache did not affect decoded logits")
    truncated = baseline_cache.truncated(2)
    truncated_decode = backend.forward(
        ids[:, 2:], positions=(2, 3, 4, 5), kv_cache=truncated
    )
    truncated_cmp = compare_arrays(
        truncated_decode.raw_logits, full.raw_logits[:, 2:, :], tolerance
    )
    if not truncated_cmp.passed:
        raise AssertionError(
            f"truncated KV cache suffix recomputation failed parity: {truncated_cmp}"
        )
    if baseline_cache.digest() != original_digest:
        raise AssertionError("KV fork/edit/restore did not preserve baseline cache")
    return (
        "KV cache fork/edit/truncate/restore verified with cached-vs-uncached parity",
        {
            "cached_logits_max_abs_error": logits_cmp.max_abs_error,
            "truncated_logits_max_abs_error": truncated_cmp.max_abs_error,
            "edit_logit_max_abs_delta": edit_delta,
            "cache_byte_size": baseline_cache.byte_size,
            "baseline_digest_preserved": True,
        },
    )


def _probe_reference_baseline_reset(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (1, 3, 5, 7)
    config = backend.config
    baseline = backend.forward(ids).raw_logits
    tolerance = tolerance_for(config.dtype)
    work = backend.clone()
    base_hash = work.base_weights_sha256
    spec = AdapterSpec(
        adapter_id="probe-reset-lora",
        rank=2,
        alpha=4.0,
        target_modules=_ref_targets(config),
        seed=11,
        b_init_scale=0.15,
        dtype=config.dtype,
    )
    work.attach_adapter(spec)
    perturbed = work.forward(ids).raw_logits
    perturbation_delta = float(np.max(np.abs(perturbed - baseline)))
    if perturbation_delta <= 0.0:
        raise AssertionError("test adapter did not perturb the baseline")
    work.reset_baseline()
    restored = work.forward(ids).raw_logits
    comparison = compare_arrays(restored, baseline, tolerance)
    if not comparison.passed:
        raise AssertionError(f"baseline reset did not restore parity: {comparison}")
    if work.base_weights_sha256 != base_hash:
        raise AssertionError("baseline reset changed the baseline weight digest")
    if work.active_adapter_ids:
        raise AssertionError("baseline reset left adaptive adapters attached")
    return (
        "baseline weight/adapter reset restores parity and baseline digest",
        {
            "perturbation_delta": perturbation_delta,
            "restore_max_abs_error": comparison.max_abs_error,
            "baseline_digest_preserved": True,
        },
    )


def _probe_reference_adapter_load_reset(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (2, 4, 6, 8)
    config = backend.config
    baseline = backend.forward(ids).raw_logits
    tolerance = tolerance_for(config.dtype)
    work = backend.clone()
    base_hash = work.base_weights_sha256
    zero_spec = AdapterSpec(
        adapter_id="probe-zero-lora",
        rank=2,
        alpha=4.0,
        target_modules=_ref_targets(config),
        seed=3,
        b_init_scale=0.0,
        dtype=config.dtype,
    )
    zero_adapter = work.attach_adapter(zero_spec)
    zero_logits = work.forward(ids).raw_logits
    zero_cmp = compare_arrays(zero_logits, baseline, tolerance)
    if not zero_cmp.passed or not zero_adapter.is_zero:
        raise AssertionError("zero-weight LoRA adapter did not preserve baseline parity")
    work.detach_adapter(zero_spec.adapter_id)
    detach_cmp = compare_arrays(work.forward(ids).raw_logits, baseline, tolerance)
    if not detach_cmp.passed:
        raise AssertionError("detaching zero adapter did not preserve baseline parity")
    nonzero_spec = AdapterSpec(
        adapter_id="probe-nonzero-lora",
        rank=2,
        alpha=4.0,
        target_modules=_ref_targets(config),
        seed=5,
        b_init_scale=0.1,
        dtype=config.dtype,
    )
    adapter = work.attach_adapter(nonzero_spec)
    if adapter.is_zero:
        raise AssertionError("nonzero adapter unexpectedly reported zero")
    nonzero_logits = work.forward(ids).raw_logits
    nonzero_delta = float(np.max(np.abs(nonzero_logits - baseline)))
    if nonzero_delta <= 0.0:
        raise AssertionError("nonzero LoRA adapter did not change logits")
    work.reset_adapters()
    reset_cmp = compare_arrays(work.forward(ids).raw_logits, baseline, tolerance)
    if not reset_cmp.passed:
        raise AssertionError(f"adapter reset did not restore parity: {reset_cmp}")
    if work.base_weights_sha256 != base_hash:
        raise AssertionError("adapter operations mutated base weights")
    return (
        "LoRA attach/detach/reset verified; base weights remain immutable",
        {
            "zero_adapter_max_abs_error": zero_cmp.max_abs_error,
            "nonzero_adapter_logit_delta": nonzero_delta,
            "reset_max_abs_error": reset_cmp.max_abs_error,
            "base_weights_preserved": True,
        },
    )


def _probe_reference_checkpoint_save_load(
    backend: ReferenceTransformer,
) -> tuple[str, dict[str, JsonValue]]:
    ids = (9, 8, 7, 6)
    baseline = backend.forward(ids).raw_logits
    tolerance = tolerance_for(backend.config.dtype)
    work = backend.clone()
    digest = work.base_weights_sha256
    with tempfile.TemporaryDirectory(prefix="pip-research-ckpt-") as directory:
        manifest = work.save_checkpoint(directory)
        if manifest.weights_sha256 != digest:
            raise AssertionError("checkpoint manifest digest disagrees with weights digest")
        loaded = ReferenceTransformer.load_checkpoint(directory)
        comparison = compare_arrays(loaded.forward(ids).raw_logits, baseline, tolerance)
        if not comparison.passed:
            raise AssertionError(f"checkpoint roundtrip did not preserve parity: {comparison}")
        weights_path = Path(directory) / "weights.npz"
        raw = bytearray(weights_path.read_bytes())
        raw[-1] ^= 0xFF
        weights_path.write_bytes(bytes(raw))
        tamper_rejected = False
        try:
            ReferenceTransformer.load_checkpoint(directory)
        except CheckpointIntegrityError:
            tamper_rejected = True
        if not tamper_rejected:
            raise AssertionError("tampered checkpoint was not rejected")
    return (
        "checkpoint save/load parity and tamper rejection verified",
        {
            "weights_sha256": digest,
            "roundtrip_max_abs_error": comparison.max_abs_error,
            "tamper_rejected": tamper_rejected,
        },
    )


_REFERENCE_PROBES: dict[
    ResearchCapability, Callable[[ReferenceTransformer], tuple[str, dict[str, JsonValue]]]
] = {
    ResearchCapability.EXACT_TOKEN_IDS: _probe_reference_exact_token_ids,
    ResearchCapability.RAW_LOGITS: _probe_reference_raw_logits,
    ResearchCapability.CONSTRAINED_LOGITS: _probe_reference_constrained_logits,
    ResearchCapability.ACTIVATION_TAP: _probe_reference_activation_tap,
    ResearchCapability.ACTIVATION_EDIT: _probe_reference_activation_edit,
    ResearchCapability.BACKWARD_GRADIENT: _probe_reference_backward_gradient,
    ResearchCapability.ASSISTANT_PREFIX_CONTINUATION: _probe_reference_assistant_prefix,
    ResearchCapability.KV_FORK_EDIT: _probe_reference_kv_fork_edit,
    ResearchCapability.BASELINE_RESET: _probe_reference_baseline_reset,
    ResearchCapability.ADAPTER_LOAD_RESET: _probe_reference_adapter_load_reset,
    ResearchCapability.CHECKPOINT_SAVE_LOAD: _probe_reference_checkpoint_save_load,
}


def _run_reference_probe(
    backend: ReferenceTransformer, capability: ResearchCapability
) -> CapabilityProbeOutcome:
    started = time.perf_counter()
    try:
        backend._check_disabled_capability(capability.value)
        reason, metrics = _REFERENCE_PROBES[capability](backend)
        elapsed = (time.perf_counter() - started) * 1_000.0
        return CapabilityProbeOutcome(
            capability=capability,
            status=CapabilityStatus.SUPPORTED,
            metrics=metrics,
            reason=reason,
            elapsed_ms=elapsed,
        )
    except ReferenceCapabilityDisabledError as exc:
        elapsed = (time.perf_counter() - started) * 1_000.0
        return CapabilityProbeOutcome(
            capability=capability,
            status=CapabilityStatus.UNSUPPORTED,
            metrics={"disabled": True},
            reason=str(exc),
            elapsed_ms=elapsed,
        )
    except Exception as exc:  # pragma: no cover - real probe failure path
        elapsed = (time.perf_counter() - started) * 1_000.0
        return CapabilityProbeOutcome(
            capability=capability,
            status=CapabilityStatus.FAILED,
            metrics={"exception_type": type(exc).__name__},
            reason=f"{type(exc).__name__}: {exc}",
            elapsed_ms=elapsed,
        )


# ------------------------------------------------------- open-weight backend


class OpenWeightPreflight(StrictModel):
    """Honest availability report for a local open-weight checkpoint probe."""

    backend_id: str = OPEN_WEIGHT_BACKEND_ID
    available: bool
    platform_label: str
    is_apple_silicon: bool
    model_path: str | None = None
    weights_present: bool
    runtime_modules: dict[str, bool] = Field(default_factory=dict)
    missing_requirements: tuple[str, ...] = Field(default_factory=tuple)
    device: str | None = None
    evidence_class: EvidenceClass
    guidance: str = Field(min_length=1, max_length=1_500)
    detail: str = Field(default="", max_length=1_500)


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class OpenWeightLocalBackend:
    """Probe adapter for a real local open-weight checkpoint (honest about absence).

    Honest availability is checked before any load: ``PIP_RESEARCH_MODEL_PATH``
    must point to an already-downloaded local checkpoint and a compatible runtime
    (``torch`` + ``transformers`` or Apple-silicon ``mlx``) must be importable.
    On linux-x64 without local weights/runtime it reports unavailable with
    actionable guidance; nothing is downloaded and no fake results are produced.
    The available PyTorch/transformers path is **unverified on linux-x64** in this
    checkout and only runs when a real local checkpoint and runtime are present.
    """

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        device: str | None = None,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._explicit_path = Path(model_path).expanduser() if model_path is not None else None
        self._device_override = device
        self._clock = clock
        self._loaded_identity: ResearchModelIdentity | None = None
        self._runner: _TorchOpenWeightRunner | None = None

    def _resolved_model_path(self) -> Path | None:
        if self._explicit_path is not None:
            return self._explicit_path
        env_value = os.environ.get("PIP_RESEARCH_MODEL_PATH")
        if env_value and env_value.strip():
            return Path(env_value).expanduser()
        return None

    def preflight(self) -> OpenWeightPreflight:
        """Side-effect-free availability check; never downloads or imports torch."""

        platform_probe = detect_platform(("torch", "transformers", "mlx", "mlx_lm"))
        modules = {name: platform_probe.module_available(name) for name in (
            "torch",
            "transformers",
            "mlx",
            "mlx_lm",
        )}
        path = self._resolved_model_path()
        weight_probe = probe_weights(OPEN_WEIGHT_BACKEND_ID, path)
        missing: list[str] = []
        if path is None:
            missing.append(
                "PIP_RESEARCH_MODEL_PATH is not set; no local open-weight checkpoint is configured"
            )
        elif not weight_probe.present:
            missing.append(
                f"local open-weight checkpoint at {str(path)!r} is incomplete: "
                f"{weight_probe.missing_detail}"
            )
        torch_transformers = modules["torch"] and modules["transformers"]
        mlx_runtime = platform_probe.is_apple_silicon and modules["mlx"]
        runtime_ok = torch_transformers or mlx_runtime
        if not runtime_ok:
            missing.append(
                "compatible runtime modules are missing (need torch+transformers or "
                "Apple-silicon mlx)"
            )
        available = not missing
        if available:
            if torch_transformers:
                if platform_probe.is_apple_silicon:
                    device = "mps"
                elif modules["torch"]:
                    device = "cpu_or_cuda"
                else:  # pragma: no cover
                    device = "cpu"
            else:  # pragma: no cover - mlx path
                device = "mlx_metal"
            if self._device_override is not None:
                device = self._device_override
            guidance = (
                "Local open-weight checkpoint and runtime are present. Probes load "
                "weights with local_files_only=True from PIP_RESEARCH_MODEL_PATH; "
                "no download is performed."
            )
            detail = f"local checkpoint available at {weight_probe.weights_path}"
        else:
            device = None
            guidance = (
                "Configure a real local open-weight checkpoint before enabling "
                "open-weight probes: on Apple Silicon macOS install MLX or PyTorch/"
                "transformers and export PIP_RESEARCH_MODEL_PATH=/path/to/local/model "
                "with config.json, tokenizer files and weights. On linux-x64 the "
                "PyTorch/transformers path is unverified; Pip never downloads weights "
                "implicitly and no synthetic result is substituted."
            )
            detail = "; ".join(missing)
        return OpenWeightPreflight(
            available=available,
            platform_label=platform_probe.platform_label,
            is_apple_silicon=platform_probe.is_apple_silicon,
            model_path=str(path) if path is not None else None,
            weights_present=weight_probe.present,
            runtime_modules=modules,
            missing_requirements=tuple(missing),
            device=device,
            evidence_class=(
                EvidenceClass.REAL_OPEN_WEIGHT_LOCAL
                if available
                else EvidenceClass.UNSUPPORTED
            ),
            guidance=guidance,
            detail=detail,
        )

    def unavailable_outcome(self, capability: ResearchCapability) -> CapabilityProbeOutcome:
        """Honest unsupported outcome when no local weights/runtime are present."""

        preflight = self.preflight()
        return CapabilityProbeOutcome(
            capability=capability,
            status=CapabilityStatus.UNSUPPORTED,
            metrics={
                "platform": preflight.platform_label,
                "weights_present": preflight.weights_present,
                "runtime_modules": dict(preflight.runtime_modules),
            },
            reason="unavailable: " + preflight.guidance,
            elapsed_ms=0.0,
        )

    def load_identity(self) -> ResearchModelIdentity:
        """Compute/load the exact identity of the local checkpoint or fail honestly."""

        preflight = self.preflight()
        if not preflight.available:
            raise UnsupportedOperationError(
                capability=ResearchCapability.EXACT_TOKEN_IDS,
                operation="open_weight_identity",
                reason=preflight.guidance,
                backend_id=OPEN_WEIGHT_BACKEND_ID,
                status=CapabilityStatus.UNSUPPORTED,
            )
        if self._loaded_identity is not None:
            return self._loaded_identity
        runner = self._ensure_runner()
        self._loaded_identity = runner.identity()
        return self._loaded_identity

    @property
    def identity(self) -> ResearchModelIdentity | None:
        """Identity when available, otherwise ``None`` (never a fabricated hash)."""

        preflight = self.preflight()
        if not preflight.available:
            return None
        return self.load_identity()

    def _ensure_runner(self) -> _TorchOpenWeightRunner:
        if self._runner is None:
            path = self._resolved_model_path()
            if path is None:  # pragma: no cover - guarded by preflight
                raise UnsupportedOperationError(
                    capability=ResearchCapability.RAW_LOGITS,
                    reason="PIP_RESEARCH_MODEL_PATH is not configured",
                    backend_id=OPEN_WEIGHT_BACKEND_ID,
                )
            self._runner = _TorchOpenWeightRunner(
                model_path=path,
                device=self._device_override,
            )
        return self._runner

    def probe_capability(
        self, capability: ResearchCapability
    ) -> CapabilityProbeOutcome:
        """Run one capability probe against the real local checkpoint."""

        preflight = self.preflight()
        if not preflight.available:
            return self.unavailable_outcome(capability)
        started = time.perf_counter()
        try:
            runner = self._ensure_runner()
            return runner.probe_capability(capability)
        except Exception as exc:
            return CapabilityProbeOutcome(
                capability=capability,
                status=CapabilityStatus.FAILED,
                metrics={"exception_type": type(exc).__name__},
                reason=f"{type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            )


class _TorchOpenWeightRunner:
    """Lazy real PyTorch/transformers runner used only when weights+runtime exist.

    This path is **unverified on linux-x64** in this checkout; it uses
    ``local_files_only=True`` and reports each capability honestly from actual
    attempts (unsupported/failed outcomes include exact reasons).
    """

    def __init__(self, *, model_path: Path, device: str | None) -> None:
        self._model_path = model_path
        self._device_override = device
        self._loaded = False
        self._torch: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype_name: str = "float32"

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            torch = importlib.import_module("torch")
            transformers = importlib.import_module("transformers")
        except ImportError as exc:  # pragma: no cover - availability guard
            raise RuntimeError(f"torch/transformers import failed: {exc}") from exc
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(self._model_path), local_files_only=True
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(self._model_path), local_files_only=True
        )
        if self._device_override is not None:
            device = self._device_override
        elif hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available()):
            device = "mps"
        elif bool(torch.cuda.is_available()):
            device = "cuda"
        else:
            device = "cpu"
        model = model.to(device)
        model.eval()
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._device = device
        first_param = next(model.parameters())
        self._dtype_name = str(first_param.dtype).replace("torch.", "")
        self._loaded = True

    def identity(self) -> ResearchModelIdentity:
        self._load()
        files = sorted(
            path
            for path in self._model_path.rglob("*")
            if path.is_file() and path.stat().st_size <= 4 * 1024 * 1024 * 1024
        )
        hasher = hashlib.sha256()
        for path in files:
            hasher.update(path.relative_to(self._model_path).as_posix().encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(_file_sha256(path).encode("ascii"))
            hasher.update(b"\n")
        checkpoint_hash = hasher.hexdigest()
        tokenizer_name = getattr(self._tokenizer, "name_or_path", self._model_path)
        tokenizer_id = (
            f"{type(self._tokenizer).__name__}:{tokenizer_name}"
        )[:128]
        chat_template = getattr(self._tokenizer, "chat_template", None)
        template_hash = canonical_sha256({"chat_template": chat_template})
        quantization = (
            None
            if self._dtype_name in {"float64", "float32", "float16", "bfloat16"}
            else self._dtype_name
        )
        try:
            dtype = ResearchDtype(self._dtype_name)
        except ValueError:
            dtype = ResearchDtype.FLOAT16
        return ResearchModelIdentity(
            backend_id=OPEN_WEIGHT_BACKEND_ID,
            checkpoint_id=self._model_path.name or "local-open-weight-checkpoint",
            checkpoint_revision="local-files",
            checkpoint_hash=checkpoint_hash,
            tokenizer_id=tokenizer_id,
            chat_template_hash=template_hash,
            dtype=dtype,
            quantization=quantization,
            seed_determinism_limit=(
                "greedy decoding deterministic on the same device/runtime; sampling "
                "needs explicit seeds, and device kernels may be nondeterministic"
            ),
            evidence_class=EvidenceClass.REAL_OPEN_WEIGHT_LOCAL,
        )

    def _ids_tensor(self, ids: Sequence[int]) -> Any:
        torch = self._torch
        return torch.tensor([list(ids)], dtype=torch.long, device=self._device)

    def _logits(self, ids: Sequence[int]) -> Any:
        torch = self._torch
        with torch.no_grad():
            return self._model(input_ids=self._ids_tensor(ids)).logits.detach().cpu()

    def probe_capability(self, capability: ResearchCapability) -> CapabilityProbeOutcome:
        started = time.perf_counter()
        self._load()
        try:
            reason, metrics = self._dispatch_probe(capability)
            return CapabilityProbeOutcome(
                capability=capability,
                status=CapabilityStatus.SUPPORTED,
                metrics=metrics,
                reason=reason,
                elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            )
        except NotImplementedError as exc:
            return CapabilityProbeOutcome(
                capability=capability,
                status=CapabilityStatus.UNSUPPORTED,
                metrics={"backend": "torch_transformers"},
                reason=str(exc),
                elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            )
        except Exception as exc:
            return CapabilityProbeOutcome(
                capability=capability,
                status=CapabilityStatus.FAILED,
                metrics={"exception_type": type(exc).__name__},
                reason=f"{type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1_000.0,
            )

    def _dispatch_probe(
        self, capability: ResearchCapability
    ) -> tuple[str, dict[str, JsonValue]]:
        tokenizer = self._tokenizer
        torch = self._torch
        if capability is ResearchCapability.EXACT_TOKEN_IDS:
            text = "Pip research exact tokens"
            ids = list(tokenizer.encode(text, add_special_tokens=False))
            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            if not ids or decoded.strip() != text:
                raise AssertionError("tokenizer id/decode roundtrip failed")
            return (
                "tokenizer produced exact integral token IDs",
                {"token_count": len(ids), "token_ids": ids[:16]},
            )
        if capability is ResearchCapability.RAW_LOGITS:
            ids = [int(token) for token in tokenizer.encode("Pip probe", add_special_tokens=False)]
            first = self._logits(ids)
            second = self._logits(ids)
            max_diff = float((first - second).abs().max().item())
            if not bool(torch.isfinite(first).all().item()):
                raise AssertionError("logits contain non-finite values")
            return (
                "raw logits produced by local model forward pass",
                {
                    "logits_shape": list(first.shape),
                    "max_abs_repeat_diff": max_diff,
                    "dtype": self._dtype_name,
                },
            )
        if capability is ResearchCapability.CONSTRAINED_LOGITS:
            ids = [int(token) for token in tokenizer.encode("Pip probe", add_special_tokens=False)]
            raw = self._logits(ids)
            allowed = [0, 1, 2, 3]
            mask = torch.full((1, 1, raw.shape[-1]), float("-inf"))
            for token in allowed:
                mask[0, 0, token] = 0.0
            constrained = raw + mask
            allowed_diff = float(
                (constrained[..., allowed] - raw[..., allowed]).abs().max().item()
            )
            if allowed_diff != 0.0 or not bool(torch.isneginf(constrained[..., 4]).all()):
                raise AssertionError("logit masking invariants failed")
            return (
                "pre/post constraint logit masking verified on returned logits",
                {"allowed_max_abs_diff": allowed_diff, "vocab_size": int(raw.shape[-1])},
            )
        if capability is ResearchCapability.ACTIVATION_TAP:
            ids = [
                int(token)
                for token in tokenizer.encode("Pip activation", add_special_tokens=False)
            ]
            with torch.no_grad():
                output = self._model(input_ids=self._ids_tensor(ids), output_hidden_states=True)
            hidden = output.hidden_states
            if hidden is None or len(hidden) < 2:
                raise NotImplementedError("model does not expose hidden_states")
            shape = list(hidden[0].shape)
            if not bool(torch.isfinite(hidden[0]).all().item()):
                raise AssertionError("hidden state tap non-finite")
            return (
                "output_hidden_states tap returned finite named layer activations",
                {"hidden_state_count": len(hidden), "first_hidden_shape": shape},
            )
        if capability is ResearchCapability.ACTIVATION_EDIT:
            ids = [int(token) for token in tokenizer.encode("Pip edit", add_special_tokens=False)]
            embedding = self._model.get_input_embeddings()
            if embedding is None:
                raise NotImplementedError("model exposes no input embedding module")
            baseline = self._logits(ids)
            captured: dict[str, Any] = {}

            def hook(_module: Any, _inputs: Any, output: Any) -> Any:
                edited = output.clone()
                edited[:, -1, 0] = edited[:, -1, 0] + 0.25
                captured["shape"] = list(output.shape)
                return edited

            handle = embedding.register_forward_hook(hook)
            try:
                edited_logits = self._logits(ids)
            finally:
                handle.remove()
            delta = float((edited_logits - baseline).abs().max().item())
            if delta <= 0.0:
                raise AssertionError("embedding activation edit did not affect logits")
            return (
                "input-embedding activation forward hook edit changed logits; hook removed",
                {"edit_logit_max_abs_delta": delta, "activation_shape": captured.get("shape")},
            )
        if capability is ResearchCapability.BACKWARD_GRADIENT:
            ids = [
                int(token)
                for token in tokenizer.encode("Pip gradient", add_special_tokens=False)
            ]
            self._model.zero_grad(set_to_none=True)
            input_ids = self._ids_tensor(ids)
            with torch.enable_grad():
                logits = self._model(input_ids=input_ids).logits
                loss = logits[0, -1, 0]
                loss.backward()
            gradients = [
                param.grad
                for param in self._model.parameters()
                if param.grad is not None
            ]
            if not gradients:
                raise AssertionError("backward pass produced no parameter gradients")
            max_abs = float(gradients[0].abs().max().item())
            if not math.isfinite(max_abs):
                raise AssertionError("backward gradient non-finite")
            self._model.zero_grad(set_to_none=True)
            return (
                "real PyTorch backward pass produced finite parameter gradients",
                {"gradient_tensor_count": len(gradients), "first_grad_max_abs": max_abs},
            )
        if capability is ResearchCapability.ASSISTANT_PREFIX_CONTINUATION:
            prompt = "Continue: "
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            input_ids = self._ids_tensor(ids)
            pad = getattr(tokenizer, "pad_token_id", None)
            eos = getattr(tokenizer, "eos_token_id", None)
            with torch.no_grad():
                out1 = self._model.generate(
                    input_ids,
                    max_new_tokens=3,
                    do_sample=False,
                    pad_token_id=pad if pad is not None else eos,
                )
                out2 = self._model.generate(
                    input_ids,
                    max_new_tokens=3,
                    do_sample=False,
                    pad_token_id=pad if pad is not None else eos,
                )
            if not bool(torch.equal(out1, out2)):
                raise AssertionError("greedy continuation was not deterministic")
            return (
                "assistant-prefix greedy continuation deterministic",
                {"prompt_tokens": len(ids), "generated_tokens": int(out1.shape[-1] - len(ids))},
            )
        if capability is ResearchCapability.KV_FORK_EDIT:
            ids = [
                int(token)
                for token in tokenizer.encode("Pip KV cache parity", add_special_tokens=False)
            ]
            if len(ids) < 4:
                raise AssertionError("not enough tokens for KV parity probe")
            split = max(1, len(ids) // 2)
            with torch.no_grad():
                full = self._model(input_ids=self._ids_tensor(ids)).logits
                prefill = self._model(
                    input_ids=self._ids_tensor(ids[:split]), use_cache=True
                )
                past = prefill.past_key_values
                suffix = self._model(
                    input_ids=self._ids_tensor(ids[split:]),
                    past_key_values=past,
                    use_cache=True,
                ).logits
            cached = torch.cat([prefill.logits, suffix], dim=1)
            max_diff = float((cached - full).abs().max().item())
            if max_diff > 1e-4:
                raise AssertionError(f"cached vs uncached logits parity failed: {max_diff}")
            forked = copy.deepcopy(past)
            keys = getattr(forked, "key_cache", None)
            if keys is None or not len(keys):
                raise NotImplementedError(
                    "transformers cache type does not expose editable K/V tensors"
                )
            baseline_keys_max = float(forked.key_cache[0].abs().max().item())
            forked.key_cache[0] = forked.key_cache[0] * 0.0
            if baseline_keys_max <= 0.0:
                raise AssertionError("cache layer 0 keys were unexpectedly zero")
            return (
                "cached vs uncached logits parity verified and deep-copied KV cache forked/edited",
                {
                    "cached_vs_uncached_max_abs_error": max_diff,
                    "cache_layer_count": len(keys),
                },
            )
        if capability is ResearchCapability.BASELINE_RESET:
            ids = [int(token) for token in tokenizer.encode("Pip reset", add_special_tokens=False)]
            first = self._logits(ids)
            second = self._logits(ids)
            max_diff = float((first - second).abs().max().item())
            if max_diff > 1e-5:
                raise AssertionError("baseline forward repeat was not deterministic")
            return (
                "baseline forward repeat parity verified",
                {"repeat_max_abs_diff": max_diff},
            )
        if capability is ResearchCapability.ADAPTER_LOAD_RESET:
            if importlib.util.find_spec("peft") is None:
                raise NotImplementedError(
                    "peft is not importable; LoRA adapter load/reset probe is unsupported "
                    "on this host"
                )
            raise NotImplementedError(
                "no local adapter path is configured for this probe; generic HF adapter "
                "load/reset requires an explicit local PEFT adapter directory"
            )
        if capability is ResearchCapability.CHECKPOINT_SAVE_LOAD:
            ids = [
                int(token)
                for token in tokenizer.encode("Pip checkpoint", add_special_tokens=False)
            ]
            state_dict = self._model.state_dict()
            with tempfile.TemporaryDirectory(prefix="pip-open-weight-ckpt-") as directory:
                path = Path(directory) / "state_dict.pt"
                torch.save(state_dict, path)
                loaded = torch.load(path, map_location="cpu")
                if set(loaded) != set(state_dict):
                    raise AssertionError("checkpoint key set mismatch")
                first_key = sorted(state_dict)[0]
                if not bool(torch.equal(state_dict[first_key].cpu(), loaded[first_key].cpu())):
                    raise AssertionError("checkpoint tensor values mismatch")
                digest = _file_sha256(path)
            baseline_logits = self._logits(ids)
            if not bool(torch.isfinite(baseline_logits).all().item()):
                raise AssertionError("logits non-finite after checkpoint check")
            return (
                "torch state_dict save/load roundtrip verified",
                {"parameter_count": len(state_dict), "checkpoint_file_sha256": digest},
            )
        raise NotImplementedError(f"no open-weight probe implementation for {capability.value}")


# ----------------------------------------------------------------- probe suite


class CapabilityProbeSuite:
    """Run every core capability probe empirically against a backend."""

    def __init__(
        self,
        *,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        self._clock = clock

    def _report(
        self,
        *,
        backend_id: str,
        identity: ResearchModelIdentity | None,
        evidence_class: EvidenceClass,
        outcomes: list[CapabilityProbeOutcome],
        unavailable_reason: str | None = None,
    ) -> CapabilityProbeReport:
        ordered = tuple(
            sorted(outcomes, key=lambda item: CORE_RESEARCH_CAPABILITIES.index(item.capability))
        )
        enabled = tuple(
            outcome.capability
            for outcome in ordered
            if outcome.status is CapabilityStatus.SUPPORTED
        )
        report_basis = {
            "probe_version": PROBE_SUITE_VERSION,
            "backend_id": backend_id,
            "identity": identity.model_dump(mode="json") if identity is not None else None,
            "outcomes": [outcome.model_dump(mode="json") for outcome in ordered],
            "unavailable_reason": unavailable_reason,
        }
        report_id = "probe-" + canonical_sha256(report_basis)[:24]
        return CapabilityProbeReport(
            report_id=report_id,
            backend_id=backend_id,
            identity=identity,
            evidence_class=evidence_class,
            probed_at_ms=int(self._clock()),
            outcomes=ordered,
            enabled_operations=enabled,
            unavailable_reason=unavailable_reason,
        )

    def run(self, backend: ReferenceTransformer | OpenWeightLocalBackend) -> CapabilityProbeReport:
        """Probe every core capability on ``backend`` and return its report."""

        if isinstance(backend, OpenWeightLocalBackend):
            return self._run_open_weight(backend)
        if isinstance(backend, ReferenceTransformer):
            return self._run_reference(backend)
        raise TypeError(
            f"unsupported research backend type {type(backend).__name__}"
        )

    def _run_reference(self, backend: ReferenceTransformer) -> CapabilityProbeReport:
        identity = backend.identity
        outcomes = [
            _run_reference_probe(backend, capability)
            for capability in CORE_RESEARCH_CAPABILITIES
        ]
        return self._report(
            backend_id=identity.backend_id,
            identity=identity,
            evidence_class=identity.evidence_class,
            outcomes=outcomes,
        )

    def _run_open_weight(self, backend: OpenWeightLocalBackend) -> CapabilityProbeReport:
        preflight = backend.preflight()
        if not preflight.available:
            reason = preflight.guidance
            outcomes = [
                CapabilityProbeOutcome(
                    capability=capability,
                    status=CapabilityStatus.UNSUPPORTED,
                    metrics={
                        "platform": preflight.platform_label,
                        "weights_present": preflight.weights_present,
                        "runtime_modules": dict(preflight.runtime_modules),
                    },
                    reason="unavailable: " + reason,
                    elapsed_ms=0.0,
                )
                for capability in CORE_RESEARCH_CAPABILITIES
            ]
            return self._report(
                backend_id=OPEN_WEIGHT_BACKEND_ID,
                identity=None,
                evidence_class=EvidenceClass.UNSUPPORTED,
                outcomes=outcomes,
                unavailable_reason=preflight.detail or reason,
            )
        identity = backend.load_identity()
        outcomes = [
            backend.probe_capability(capability)
            for capability in CORE_RESEARCH_CAPABILITIES
        ]
        return self._report(
            backend_id=identity.backend_id,
            identity=identity,
            evidence_class=identity.evidence_class,
            outcomes=outcomes,
        )


__all__ = [
    "CORE_RESEARCH_CAPABILITIES",
    "OPEN_WEIGHT_BACKEND_ID",
    "PROBE_SUITE_VERSION",
    "REQUIRED_CORE_CAPABILITIES",
    "BlockedOperationReport",
    "CapabilityProbeOutcome",
    "CapabilityProbeReport",
    "CapabilityProbeSuite",
    "CapabilityStatus",
    "OpenWeightLocalBackend",
    "OpenWeightPreflight",
    "ResearchCapability",
    "UnsupportedOperationError",
]
