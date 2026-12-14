"""Edited exposed-prefix replay with KV invalidation and uncached parity (M6·1).

Retokenizes an edited assistant prefix, retains only the valid common prefix,
invalidates and recomputes the affected KV suffix through the M5·3
:class:`ModelSession`, and compares the cached replay against an uncached full
forward pass within the declared M5·3 dtype tolerance. No-op edits and unchanged
answers are valid outcomes; probability shifts are never forced.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.reasoning.inspector import (
    CAUSAL_CLAIM_NOTICE,
    CAUSAL_CLAIM_SCOPE,
    OperationGate,
    TraceProvenance,
    force_prefill_gate,
    logit_inspection_gate,
)
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import (
    PARITY_TOLERANCES,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    BYTE_TOKENIZER,
    ByteTokenizer,
    TokenConstraint,
    encode_assistant_prefix_continuation,
)
from pip_workbenches.session.session import (
    InvalidationResult,
    ModelSession,
    SessionForwardResult,
)


class ReplayError(RuntimeError):
    """Invalid replay request or inconsistent replay state."""


class ReplayParityReport(StrictModel):
    """Cached edited-prefix replay vs uncached full forward parity report."""

    passed: bool
    dtype: ResearchDtype
    tolerance: ParityTolerance
    compared_positions: tuple[int, ...]
    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)
    element_count: int = Field(ge=0)
    detail: str = Field(min_length=1, max_length=1_000)


class TopTokenProbability(StrictModel):
    """One token in the top-k next-token probability readout."""

    rank: int = Field(ge=1)
    token_id: int = Field(ge=0)
    logit: float
    probability: float = Field(ge=0.0, le=1.0)
    text: str = ""


class PrefixInvalidationEvidence(StrictModel):
    """Evidence that only the affected KV suffix was invalidated/recomputed."""

    used_recompute_api: str
    common_prefix_length: int = Field(ge=0)
    edit_position: int = Field(ge=0)
    retained_prefix_positions: tuple[int, ...]
    recomputed_token_count: int = Field(ge=0)
    session_generation_before: int = Field(ge=0)
    session_generation_after: int = Field(ge=0)
    truncated: bool = False
    dropped: bool = False
    invalidation: dict[str, object] | None = None
    detail: str = Field(min_length=1, max_length=1_000)


def _softmax(logits: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    values = np.asarray(logits, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full(values.shape, 1.0 / values.size, dtype=np.float64)
    maximum = float(np.max(finite))
    shifted = np.where(np.isfinite(values), values - maximum, -np.inf)
    exp = np.exp(shifted)
    total = float(np.sum(exp))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(values.shape, 1.0 / values.size, dtype=np.float64)
    return np.asarray(exp / total, dtype=np.float64)


def _top_k(
    logits: npt.NDArray[np.floating],
    *,
    k: int = 5,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> tuple[TopTokenProbability, ...]:
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)
    probs = _softmax(flat)
    order = np.argsort(-probs, kind="stable")[: max(1, min(k, flat.size))]
    items: list[TopTokenProbability] = []
    for rank, index in enumerate(order, start=1):
        token_id = int(index)
        items.append(
            TopTokenProbability(
                rank=rank,
                token_id=token_id,
                logit=float(flat[token_id]),
                probability=float(probs[token_id]),
                text=tokenizer.decode_bytes_only((token_id,)),
            )
        )
    return tuple(items)


def _decode_token(token_id: int, tokenizer: ByteTokenizer = BYTE_TOKENIZER) -> str:
    if token_id < 256:
        return tokenizer.decode_bytes_only((token_id,))
    return tokenizer.decode((token_id,))


@dataclass(frozen=True)
class BaselineSnapshot:
    """Frozen baseline prompt, tokenization and next-token distribution."""

    system_prompt: str
    user_prompt: str
    assistant_prefix: str
    token_ids: tuple[int, ...]
    assistant_prefix_start: int
    assistant_prefix_token_count: int
    provenance: TraceProvenance
    logits: tuple[float, ...]
    tokenizer_id: str


class ReplayAvailability(StrictModel):
    """Capability availability for force-prefill replay and logit readout."""

    force_prefill: OperationGate
    logit_inspection: OperationGate
    can_replay: bool
    can_inspect_logits: bool
    reason: str


class EditedPrefixReplay(StrictModel):
    """Complete immutable result of one edited-prefix replay intervention."""

    target: str = "edited_prefix_replay"
    baseline_provenance: TraceProvenance
    edited_provenance: TraceProvenance
    baseline_prefix_text: str | None = None
    edited_prefix_text: str = ""
    baseline_token_ids: tuple[int, ...]
    edited_token_ids: tuple[int, ...]
    assistant_prefix_start: int = Field(ge=0)
    common_prefix_length: int = Field(ge=0)
    edit_position: int = Field(ge=0)
    retained_prefix_length: int = Field(ge=0)
    recomputed_token_count: int = Field(ge=0)
    noop_edit: bool
    force_prefill_applied: bool
    invalidation: PrefixInvalidationEvidence
    parity: ReplayParityReport
    parity_passed: bool
    changed: bool
    null_result_valid: bool = True
    baseline_top_token_id: int = Field(ge=0)
    edited_top_token_id: int = Field(ge=0)
    baseline_top_token_probability: float = Field(ge=0.0, le=1.0)
    edited_top_token_probability: float = Field(ge=0.0, le=1.0)
    top_token_changed: bool
    max_abs_logit_delta: float = Field(ge=0.0)
    max_abs_probability_delta: float = Field(ge=0.0)
    baseline_selected_output: str
    edited_selected_output: str
    baseline_top_k: tuple[TopTokenProbability, ...] = ()
    edited_top_k: tuple[TopTokenProbability, ...] = ()
    session_id: str
    edited_cache_id: str | None = None
    causal_claim_scope: str = CAUSAL_CLAIM_SCOPE
    causal_claim_notice: str = CAUSAL_CLAIM_NOTICE


class ForcePrefillReplayer:
    """Replays edited assistant prefixes through an M5·3 ModelSession."""

    def __init__(
        self,
        session: ModelSession,
        *,
        tokenizer: ByteTokenizer | None = None,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer if tokenizer is not None else session.backend.tokenizer

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def tokenizer(self) -> ByteTokenizer:
        return self._tokenizer

    def availability(self) -> ReplayAvailability:
        report = self._session.capability_report
        prefill = force_prefill_gate(report)
        logits = logit_inspection_gate(report)
        can_replay = prefill.supported and logits.supported
        reasons: list[str] = []
        if not prefill.supported:
            reasons.append(prefill.reason)
        if not logits.supported:
            reasons.append(logits.reason)
        reason = "enabled" if can_replay else "; ".join(reasons)
        return ReplayAvailability(
            force_prefill=prefill,
            logit_inspection=logits,
            can_replay=can_replay,
            can_inspect_logits=logits.supported,
            reason=reason,
        )

    def _require_supported(self) -> ReplayAvailability:
        availability = self.availability()
        availability.force_prefill.require()
        availability.logit_inspection.require()
        return availability

    def _copy_logits_and_release(self, result: SessionForwardResult) -> npt.NDArray[np.float64]:
        try:
            raw = np.asarray(
                self._session.read_tensor(result.raw_logits_handle, copy=True),
                dtype=np.float64,
            )
            constrained = self._session.read_tensor(result.constrained_logits_handle, copy=True)
            del constrained
        finally:
            self._session.release_handle(result.raw_logits_handle)
            self._session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                self._session.release_handle(handle)
        return raw

    def _encode(self, system_prompt: str, user_prompt: str, assistant_prefix: str) -> tuple[
        tuple[int, ...], int, int
    ]:
        encoded = encode_assistant_prefix_continuation(
            system_prompt, user_prompt, assistant_prefix, tokenizer=self._tokenizer
        )
        prefix_start = len(encoded.token_ids) - encoded.assistant_prefix_token_count
        return (
            encoded.token_ids,
            prefix_start,
            encoded.assistant_prefix_token_count,
        )

    def baseline(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        assistant_prefix: str,
        provenance: TraceProvenance = TraceProvenance.PROMPTED_RATIONALE,
        constraint: TokenConstraint | None = None,
    ) -> BaselineSnapshot:
        """Prefill and freeze the baseline prompt's next-token logits."""

        self._require_supported()
        token_ids, prefix_start, prefix_count = self._encode(
            system_prompt, user_prompt, assistant_prefix
        )
        result = self._session.prefill(token_ids, constraint=constraint)
        raw = self._copy_logits_and_release(result)
        final_logits = raw[0, -1, :]
        return BaselineSnapshot(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            assistant_prefix=assistant_prefix,
            token_ids=token_ids,
            assistant_prefix_start=prefix_start,
            assistant_prefix_token_count=prefix_count,
            provenance=provenance,
            logits=tuple(float(value) for value in final_logits),
            tokenizer_id=self._tokenizer.tokenizer_id,
        )

    def replay_edit(
        self,
        baseline: BaselineSnapshot,
        edited_prefix: str,
        *,
        edited_provenance: TraceProvenance = TraceProvenance.HUMAN_EDIT,
        constraint: TokenConstraint | None = None,
        top_k: int = 5,
    ) -> EditedPrefixReplay:
        """Replay one edited assistant prefix against the frozen baseline."""

        self._require_supported()
        edited_ids, edited_prefix_start, edited_prefix_count = self._encode(
            baseline.system_prompt, baseline.user_prompt, edited_prefix
        )
        del edited_prefix_count
        if edited_prefix_start != baseline.assistant_prefix_start:
            raise ReplayError(
                "edited assistant prefix header shifted; the assistant prefix boundary changed"
            )
        baseline_ids = baseline.token_ids
        common = 0
        for left, right in zip(baseline_ids, edited_ids, strict=False):
            if left != right:
                break
            common += 1
        edit_position = common
        noop_edit = edited_ids == baseline_ids
        replacement = edited_ids[edit_position:]
        generation_before = self._session.generation
        invalidation_record: InvalidationResult | None = None

        if noop_edit:
            result = self._session.prefill(baseline_ids, constraint=constraint)
            cached_all = self._copy_logits_and_release(result)
            edited_cache_id = result.cache_id
            uncached_result = self._session.forward(baseline_ids, constraint=constraint)
            uncached_all = self._copy_logits_and_release(uncached_result)
            compared_positions = tuple(range(len(baseline_ids)))
            cached_slice = cached_all
            uncached_slice = uncached_all
            edited_final = cached_all[0, -1, :]
            invalidated = PrefixInvalidationEvidence(
                used_recompute_api="none_noop_parity",
                common_prefix_length=common,
                edit_position=edit_position,
                retained_prefix_positions=tuple(range(common)),
                recomputed_token_count=0,
                session_generation_before=generation_before,
                session_generation_after=self._session.generation,
                detail="no-op edit: tokens identical; no KV suffix invalidated",
            )
        else:
            prefill = self._session.prefill(baseline_ids, constraint=constraint)
            self._copy_logits_and_release(prefill)
            baseline_cache_id = prefill.cache_id
            if baseline_cache_id is None:  # pragma: no cover - defensive
                raise ReplayError("baseline prefill did not return a bound cache id")
            if replacement:
                recompute = self._session.recompute_after_token_edit(
                    baseline_cache_id,
                    edit_position,
                    replacement,
                    constraint=constraint,
                )
                cached_slice = self._copy_logits_and_release(recompute)
                edited_cache_id = recompute.cache_id
                used_api = "recompute_after_token_edit"
                invalidated = PrefixInvalidationEvidence(
                    used_recompute_api=used_api,
                    common_prefix_length=common,
                    edit_position=edit_position,
                    retained_prefix_positions=tuple(range(common)),
                    recomputed_token_count=len(replacement),
                    session_generation_before=generation_before,
                    session_generation_after=self._session.generation,
                    truncated=True,
                    dropped=edit_position == 0,
                    detail=(
                        f"retained valid common prefix [{0}:{edit_position}) and recomputed "
                        f"{len(replacement)} token(s) from position {edit_position}"
                    ),
                )
                uncached_result = self._session.forward(edited_ids, constraint=constraint)
                uncached_all = self._copy_logits_and_release(uncached_result)
                compared_positions = tuple(range(edit_position, len(edited_ids)))
                uncached_slice = uncached_all[:, edit_position:, :]
                edited_final = cached_slice[0, -1, :]
            else:
                invalidation_record = self._session.invalidate_from_position(
                    edit_position, cache_id=baseline_cache_id
                )
                reprefill = self._session.prefill(edited_ids, constraint=constraint)
                cached_slice = self._copy_logits_and_release(reprefill)
                edited_cache_id = reprefill.cache_id
                uncached_result = self._session.forward(edited_ids, constraint=constraint)
                uncached_all = self._copy_logits_and_release(uncached_result)
                compared_positions = tuple(range(len(edited_ids)))
                uncached_slice = uncached_all
                edited_final = cached_slice[0, -1, :]
                invalidated = PrefixInvalidationEvidence(
                    used_recompute_api="invalidate_from_position",
                    common_prefix_length=common,
                    edit_position=edit_position,
                    retained_prefix_positions=tuple(range(edit_position)),
                    recomputed_token_count=0,
                    session_generation_before=generation_before,
                    session_generation_after=self._session.generation,
                    truncated=invalidation_record.truncated,
                    dropped=invalidation_record.dropped,
                    invalidation={
                        "edited_position": invalidation_record.edited_position,
                        "surviving_prefix_length": invalidation_record.surviving_prefix_length,
                        "recompute_from_index": invalidation_record.recompute_from_index,
                        "generation": invalidation_record.generation,
                        "detail": invalidation_record.detail,
                    },
                    detail=(
                        "truncation edit: invalidated suffix at position "
                        f"{edit_position} and re-prefilled the edited prefix"
                    ),
                )

        tolerance = tolerance_for(self._session.identity.dtype)
        comparison = compare_arrays(cached_slice, uncached_slice, tolerance)
        parity = ReplayParityReport(
            passed=comparison.passed,
            dtype=self._session.identity.dtype,
            tolerance=tolerance,
            compared_positions=compared_positions,
            max_abs_error=comparison.max_abs_error,
            max_rel_error=comparison.max_rel_error,
            element_count=comparison.element_count,
            detail=(
                f"cached edited-prefix replay vs uncached full forward over "
                f"{len(compared_positions)} position(s) starting at "
                f"{compared_positions[0] if compared_positions else 0} in "
                f"{self._session.identity.dtype.value}: "
                f"max_abs={comparison.max_abs_error:.3e}, max_rel={comparison.max_rel_error:.3e}"
            )[:1000],
        )

        baseline_final = np.asarray(baseline.logits, dtype=np.float64)
        edited_final_arr = np.asarray(edited_final, dtype=np.float64)
        delta_comparison = compare_arrays(baseline_final, edited_final_arr, tolerance)
        baseline_probs = _softmax(baseline_final)
        edited_probs = _softmax(edited_final_arr)
        baseline_top_id = int(np.argmax(baseline_probs))
        edited_top_id = int(np.argmax(edited_probs))
        top_token_changed = baseline_top_id != edited_top_id
        max_prob_delta = float(np.max(np.abs(edited_probs - baseline_probs)))
        changed = (not delta_comparison.passed) or top_token_changed
        baseline_top_k = _top_k(baseline_final, k=top_k, tokenizer=self._tokenizer)
        edited_top_k = _top_k(edited_final_arr, k=top_k, tokenizer=self._tokenizer)
        return EditedPrefixReplay(
            baseline_provenance=baseline.provenance,
            edited_provenance=edited_provenance,
            baseline_prefix_text=baseline.assistant_prefix,
            edited_prefix_text=edited_prefix,
            baseline_token_ids=baseline_ids,
            edited_token_ids=edited_ids,
            assistant_prefix_start=baseline.assistant_prefix_start,
            common_prefix_length=common,
            edit_position=edit_position,
            retained_prefix_length=common if not noop_edit else len(edited_ids),
            recomputed_token_count=len(replacement) if not noop_edit else 0,
            noop_edit=noop_edit,
            force_prefill_applied=not noop_edit,
            invalidation=invalidated,
            parity=parity,
            parity_passed=parity.passed,
            changed=changed,
            null_result_valid=True,
            baseline_top_token_id=baseline_top_id,
            edited_top_token_id=edited_top_id,
            baseline_top_token_probability=float(baseline_probs[baseline_top_id]),
            edited_top_token_probability=float(edited_probs[edited_top_id]),
            top_token_changed=top_token_changed,
            max_abs_logit_delta=delta_comparison.max_abs_error,
            max_abs_probability_delta=max_prob_delta,
            baseline_selected_output=_decode_token(baseline_top_id, self._tokenizer),
            edited_selected_output=_decode_token(edited_top_id, self._tokenizer),
            baseline_top_k=baseline_top_k,
            edited_top_k=edited_top_k,
            session_id=self._session.session_id,
            edited_cache_id=edited_cache_id,
        )

    def replay_noop(self, baseline: BaselineSnapshot) -> EditedPrefixReplay:
        """Explicit no-op edit (identical prefix), valid even with unchanged output."""

        return self.replay_edit(
            baseline, baseline.assistant_prefix, edited_provenance=TraceProvenance.HUMAN_EDIT
        )


def parity_tolerance_for(dtype: ResearchDtype) -> ParityTolerance:
    """Expose the declared M5·3 dtype tolerance used by replay parity."""

    return PARITY_TOLERANCES[dtype]


def run_cached_edited_prefix_parity(
    session: ModelSession,
    *,
    system_prompt: str,
    user_prompt: str,
    baseline_prefix: str,
    edited_prefix: str,
    constraint: TokenConstraint | None = None,
    top_k: int = 5,
) -> EditedPrefixReplay:
    """Convenience wrapper: baseline + one edited-prefix replay on a session."""

    replayer = ForcePrefillReplayer(session)
    baseline = replayer.baseline(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        assistant_prefix=baseline_prefix,
        constraint=constraint,
    )
    return replayer.replay_edit(
        baseline, edited_prefix, constraint=constraint, top_k=top_k
    )


def invalidation_evidence_from_sequence(
    *, prefix: Sequence[int], edited: Sequence[int]
) -> tuple[int, int]:
    """Return (common_prefix_length, first_difference_position) for two token lists."""

    common = 0
    for left, right in zip(prefix, edited, strict=False):
        if int(left) != int(right):
            break
        common += 1
    return common, common


__all__ = [
    "BaselineSnapshot",
    "EditedPrefixReplay",
    "ForcePrefillReplayer",
    "PrefixInvalidationEvidence",
    "ReplayAvailability",
    "ReplayError",
    "ReplayParityReport",
    "TopTokenProbability",
    "invalidation_evidence_from_sequence",
    "parity_tolerance_for",
    "run_cached_edited_prefix_parity",
]
