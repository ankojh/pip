"""Speculative draft/verify decoding protocol (M7·3).

Speculative decoding is deliberately **not** an ordinary logit processor: the
draft model proposes a short token block, the target model verifies the whole
block, and exact lossless acceptance uses
``min(1, p_target(x) / p_draft(x))`` with residual resampling on rejection.
Greedy verification mode is also implemented.

Draft and target identities are pinned and must share an identical vocabulary,
tokenizer and chat template; otherwise :class:`IncompatibleDraftTargetError` is
raised before any proposal work. The resource envelope counts **every** draft
and target forward step/token processed. No speedup is assumed or fabricated:
a measured comparison reports faster, slower, equal or null/unmeasured status
honestly.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.decoder.protocols import (
    OperationGatedProtocol,
    ProtocolGateDecision,
    ProtocolGateRequest,
    ProtocolId,
    ProtocolSpec,
)
from pip_workbenches.decoder.runtime import (
    LogitSource,
    forward_next_token_logits,
    forward_raw_logits_matrix,
    identity_of,
    vocab_size_of,
)
from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.probes import ResearchCapability
from pip_workbenches.session.reference_backend import BYTE_VOCAB_SIZE, EOS_TOKEN_ID

SPECULATIVE_API_VERSION: Final = "m7.3.speculative-assisted.v1"
COST_ACCOUNTING_NOTE: Final = (
    "Total cost includes ALL draft AND target forward steps and tokens processed; "
    "no speedup is assumed and slower/null results are reported honestly."
)


class SpeculativeProtocolError(RuntimeError):
    """Base error for speculative draft/verify protocol failures."""


class IncompatibleDraftTargetError(SpeculativeProtocolError):
    """Draft and target models cannot participate in draft/verify decoding."""

    def __init__(
        self,
        message: str,
        *,
        reasons: Sequence[str],
        draft_identity: ResearchModelIdentity | None = None,
        target_identity: ResearchModelIdentity | None = None,
    ) -> None:
        self.reasons = tuple(reasons)
        self.draft_identity = draft_identity
        self.target_identity = target_identity
        super().__init__(message)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description for traces/UI."""

        return {
            "error_code": "incompatible_draft_target",
            "reasons": list(self.reasons),
            "draft_identity": (
                self.draft_identity.model_dump(mode="json")
                if self.draft_identity is not None
                else None
            ),
            "target_identity": (
                self.target_identity.model_dump(mode="json")
                if self.target_identity is not None
                else None
            ),
            "message": str(self),
        }


class SpeculativeVerificationMode(StrEnum):
    """Verification algorithm variant for draft/verify decoding."""

    LOSSLESS = "lossless"
    GREEDY = "greedy"


class SpeculativeConfig(StrictModel):
    """Declared configuration for one draft/verify run."""

    max_new_tokens: int = Field(default=8, ge=0, le=10_000)
    draft_tokens: int = Field(default=4, ge=1, le=256)
    verification_mode: SpeculativeVerificationMode = SpeculativeVerificationMode.LOSSLESS
    seed: int = Field(default=0, ge=0, le=2**63 - 1)
    eos_token_ids: tuple[int, ...] = (EOS_TOKEN_ID,)

    @model_validator(mode="after")
    def _eos_ids_unique(self) -> Self:
        if any(token < 0 for token in self.eos_token_ids):
            raise ValueError("eos_token_ids must be non-negative")
        if len(set(self.eos_token_ids)) != len(self.eos_token_ids):
            raise ValueError("eos_token_ids must be unique")
        return self


class SpeculativeStepRecord(StrictModel):
    """One draft/verify block with exact acceptance evidence."""

    step_index: int = Field(ge=0)
    proposed_tokens: tuple[int, ...] = ()
    accepted_draft_token_ids: tuple[int, ...] = ()
    replacement_token_id: int | None = None
    bonus_token_id: int | None = None
    acceptance_probabilities: tuple[float, ...] = ()
    rejected_draft_tokens: int = Field(ge=0)
    draft_forward_steps: int = Field(ge=0)
    target_forward_steps: int = Field(ge=0)
    target_forward_tokens: int = Field(ge=0)


class TargetOnlyBaseline(StrictModel):
    """Measured target-only baseline on the same uncached forward harness."""

    generated_token_ids: tuple[int, ...] = ()
    forward_steps: int = Field(ge=0)
    tokens_processed: int = Field(ge=0)
    elapsed_ms: float = Field(ge=0.0)
    matched_output: bool = False


class SpeculativeResourceEnvelope(StrictModel):
    """Full resource/cost accounting for draft+target work."""

    schema_version: str = SPECULATIVE_API_VERSION
    draft_forward_steps: int = Field(ge=0)
    target_forward_steps: int = Field(ge=0)
    total_forward_steps: int = Field(ge=0)
    draft_tokens_processed: int = Field(ge=0)
    target_tokens_processed: int = Field(ge=0)
    total_tokens_processed: int = Field(ge=0)
    draft_tokens_proposed: int = Field(ge=0)
    accepted_draft_tokens: int = Field(ge=0)
    rejected_draft_tokens: int = Field(ge=0)
    bonus_tokens: int = Field(ge=0)
    acceptance_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    elapsed_ms: float = Field(ge=0.0)
    target_only_forward_steps: int | None = Field(default=None, ge=0)
    target_only_tokens_processed: int | None = Field(default=None, ge=0)
    target_only_elapsed_ms: float | None = Field(default=None, ge=0.0)
    speedup_ratio: float | None = Field(default=None, ge=0.0)
    speedup_status: Literal["faster", "slower", "equal", "null_unmeasured"] = (
        "null_unmeasured"
    )
    cost_note: str = COST_ACCOUNTING_NOTE

    @model_validator(mode="after")
    def _cost_totals_are_consistent(self) -> Self:
        if self.total_forward_steps != self.draft_forward_steps + self.target_forward_steps:
            raise ValueError("total_forward_steps must include draft and target steps")
        if self.total_tokens_processed != (
            self.draft_tokens_processed + self.target_tokens_processed
        ):
            raise ValueError("total_tokens_processed must include draft and target tokens")
        if self.accepted_draft_tokens + self.rejected_draft_tokens != (
            self.draft_tokens_proposed
        ):
            raise ValueError(
                "accepted + rejected draft tokens must equal draft tokens proposed"
            )
        if self.speedup_status == "null_unmeasured" and self.speedup_ratio is not None:
            raise ValueError("null_unmeasured speedup must not carry a speedup ratio")
        return self


class SpeculativeResult(StrictModel):
    """Complete draft/verify result, steps and resource envelope."""

    api_version: str = SPECULATIVE_API_VERSION
    protocol_id: ProtocolId = ProtocolId.SPECULATIVE_DRAFT_VERIFY
    config: SpeculativeConfig
    draft_identity: ResearchModelIdentity
    target_identity: ResearchModelIdentity
    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    generated_token_ids: tuple[int, ...] = ()
    generated_text: str = ""
    steps: tuple[SpeculativeStepRecord, ...] = ()
    resource_envelope: SpeculativeResourceEnvelope
    ended_on_eos: bool = False
    truncated: bool = False
    target_only_baseline: TargetOnlyBaseline | None = None
    draft_verify_revision: str = SPECULATIVE_API_VERSION

    @property
    def cost(self) -> SpeculativeResourceEnvelope:
        """Alias for the full resource/cost envelope."""

        return self.resource_envelope

    @property
    def total_forward_steps(self) -> int:
        """Total draft + target forward steps."""

        return self.resource_envelope.total_forward_steps

    @property
    def faster_than_target_only(self) -> bool | None:
        """True/False only when a baseline was measured; otherwise ``None``."""

        if self.resource_envelope.speedup_status == "null_unmeasured":
            return None
        return self.resource_envelope.speedup_status == "faster"


def acceptance_probability(p_target: float, p_draft: float) -> float:
    """Exact lossless speculative acceptance ``min(1, p_target / p_draft)``."""

    target = float(p_target)
    draft = float(p_draft)
    if not math.isfinite(target) or not math.isfinite(draft):
        raise SpeculativeProtocolError("acceptance probabilities must be finite")
    if target < 0.0 or draft < 0.0:
        raise SpeculativeProtocolError("probabilities must be non-negative")
    if draft <= 0.0:
        return 1.0 if target > 0.0 else 0.0
    return float(min(1.0, target / draft))


def residual_distribution(
    p_target: npt.ArrayLike, p_draft: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Normalized residual ``max(0, p_target - p_draft)`` on rejection."""

    target = np.asarray(p_target, dtype=np.float64)
    draft = np.asarray(p_draft, dtype=np.float64)
    if target.ndim != 1 or draft.ndim != 1 or target.shape != draft.shape:
        raise SpeculativeProtocolError(
            "residual resampling needs matching 1-D target/draft probability vectors"
        )
    if not bool(np.all(np.isfinite(target))) or not bool(np.all(np.isfinite(draft))):
        raise SpeculativeProtocolError("target/draft probabilities must be finite")
    if bool(np.any(target < 0.0)) or bool(np.any(draft < 0.0)):
        raise SpeculativeProtocolError("target/draft probabilities must be non-negative")
    residual = np.maximum(0.0, target - draft)
    total = float(np.sum(residual))
    if total <= 0.0:
        raise SpeculativeProtocolError(
            "residual distribution is undefined when p_target <= p_draft everywhere"
        )
    return np.asarray(residual / total, dtype=np.float64)


def _softmax(logits: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    finite = np.isfinite(logits)
    if not bool(np.any(finite)):
        raise SpeculativeProtocolError("cannot normalize logits with no finite values")
    max_logit = float(np.max(logits[finite]))
    shifted = np.where(finite, logits - max_logit, -np.inf)
    exps = np.where(finite, np.exp(shifted), 0.0)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        raise SpeculativeProtocolError("logit normalizer is not finite")
    return np.asarray(exps / total, dtype=np.float64)


def _sample_distribution(
    probabilities: npt.NDArray[np.float64], rng: np.random.Generator
) -> int:
    probs = np.asarray(probabilities, dtype=np.float64)
    total = float(np.sum(probs))
    if total <= 0.0:
        raise SpeculativeProtocolError("cannot sample an empty probability vector")
    normalized = probs / total
    draw = float(rng.random())
    cumulative = 0.0
    for index, probability in enumerate(normalized):
        cumulative += float(probability)
        if draw < cumulative:
            return int(index)
    return int(len(normalized) - 1)


def _argmax_token(logits: npt.NDArray[np.float64]) -> int:
    return int(np.argmax(logits))


def validate_draft_target_compatibility(
    draft_identity: ResearchModelIdentity,
    target_identity: ResearchModelIdentity,
    *,
    draft_vocab_size: int,
    target_vocab_size: int,
    draft_tokenizer_id: str | None = None,
    target_tokenizer_id: str | None = None,
) -> None:
    """Fail closed unless draft and target share strict vocab/tokenizer/template."""

    reasons: list[str] = []
    if draft_vocab_size != target_vocab_size:
        reasons.append(
            f"vocabulary size mismatch: draft={draft_vocab_size}, "
            f"target={target_vocab_size}"
        )
    draft_tok = draft_tokenizer_id or draft_identity.tokenizer_id
    target_tok = target_tokenizer_id or target_identity.tokenizer_id
    if draft_tok != target_tok:
        reasons.append(
            f"tokenizer mismatch: draft={draft_tok!r}, target={target_tok!r}"
        )
    if draft_identity.chat_template_hash != target_identity.chat_template_hash:
        reasons.append("chat template hash mismatch between draft and target")
    if reasons:
        raise IncompatibleDraftTargetError(
            "draft and target are incompatible for speculative decoding: "
            + "; ".join(reasons),
            reasons=reasons,
            draft_identity=draft_identity,
            target_identity=target_identity,
        )


def validate_draft_target_sources(
    draft: LogitSource, target: LogitSource
) -> tuple[ResearchModelIdentity, ResearchModelIdentity]:
    """Validate real sources and return their pinned identities."""

    draft_identity = identity_of(draft)
    target_identity = identity_of(target)
    validate_draft_target_compatibility(
        draft_identity,
        target_identity,
        draft_vocab_size=vocab_size_of(draft),
        target_vocab_size=vocab_size_of(target),
    )
    if isinstance(draft, type(target)) and hasattr(draft, "tokenizer") and hasattr(
        target, "tokenizer"
    ):
        draft_tokenizer = draft.tokenizer
        target_tokenizer = target.tokenizer
        if (
            hasattr(draft_tokenizer, "hash")
            and hasattr(target_tokenizer, "hash")
            and draft_tokenizer.hash != target_tokenizer.hash
        ):
            raise IncompatibleDraftTargetError(
                "draft and target tokenizer specifications differ",
                reasons=("tokenizer specification hash mismatch",),
                draft_identity=draft_identity,
                target_identity=target_identity,
            )
    return draft_identity, target_identity


class _ForwardCounters:
    def __init__(self) -> None:
        self.draft_forward_steps = 0
        self.target_forward_steps = 0
        self.draft_tokens_processed = 0
        self.target_tokens_processed = 0


class SpeculativeDraftVerifyProtocol(OperationGatedProtocol):
    """Draft/verify protocol plugin (not an ordinary logit processor)."""

    _spec = ProtocolSpec(
        protocol_id=ProtocolId.SPECULATIVE_DRAFT_VERIFY,
        title="Speculative draft/verify protocol",
        summary=(
            "A pinned draft model proposes token blocks and a pinned target model "
            "verifies them losslessly (min(1, p_target/p_draft) + residual resampling) "
            "or greedily. This is a two-model protocol, not a logit processor."
        ),
        citation=(
            "Leviathan, Kalman & Matias, 2023, Fast Inference from Transformers via "
            "Speculative Decoding; Chen et al., 2023, Accelerating Large Language "
            "Model Decoding with Speculative Sampling; Hugging Face Transformers "
            "assisted decoding documentation"
        ),
        implementation_revision=SPECULATIVE_API_VERSION,
        required_capabilities=(ResearchCapability.RAW_LOGITS,),
        prerequisites=(
            "NOT an ordinary logit processor: requires paired draft and target models",
            "pinned draft and target ResearchModelIdentity values",
            "identical vocabulary size, tokenizer id and chat template hash",
            "explicit verification mode (lossless or greedy) and draft block size",
            "cost accounting includes ALL draft AND target forward steps",
        ),
        formula=(
            "accept x with min(1, p_target(x) / p_draft(x)); on rejection sample from "
            "normalized max(0, p_target - p_draft)"
        ),
        is_logit_processor=False,
        uses_paired_passes=True,
        requires_secondary_model=True,
    )

    def _specific_gate_reasons(self, request: ProtocolGateRequest) -> list[str]:
        reasons: list[str] = []
        if request.secondary_identity is None:
            reasons.append(
                "pinned draft model identity (secondary_identity) is required; "
                "speculative_draft_verify is not an ordinary logit processor"
            )
            return reasons
        if request.model_identity is None:
            return reasons
        target = request.model_identity
        draft = request.secondary_identity
        if request.vocab_size is None or request.secondary_vocab_size is None:
            reasons.append(
                "vocabulary sizes for draft and target are required for compatibility proof"
            )
        elif request.vocab_size != request.secondary_vocab_size:
            reasons.append(
                f"incompatible vocabulary sizes: target={request.vocab_size}, "
                f"draft={request.secondary_vocab_size}"
            )
        target_tok = request.tokenizer_id or target.tokenizer_id
        draft_tok = request.secondary_tokenizer_id or draft.tokenizer_id
        if target_tok != draft_tok:
            reasons.append(
                f"incompatible tokenizers: target={target_tok!r}, draft={draft_tok!r}"
            )
        if target.chat_template_hash != draft.chat_template_hash:
            reasons.append("incompatible chat templates between draft and target")
        return reasons

    def gate(self, request: ProtocolGateRequest) -> ProtocolGateDecision:
        return super().gate(request)

    def _run_target_only_baseline(
        self,
        target: LogitSource,
        prompt_token_ids: tuple[int, ...],
        config: SpeculativeConfig,
        eos_ids: set[int],
    ) -> TargetOnlyBaseline:
        started = time.perf_counter()
        rng = np.random.Generator(np.random.PCG64(config.seed))
        generated: list[int] = []
        forward_steps = 0
        tokens_processed = 0
        for _ in range(config.max_new_tokens):
            token_ids = prompt_token_ids + tuple(generated)
            logits = forward_next_token_logits(target, token_ids)
            forward_steps += 1
            tokens_processed += len(token_ids)
            if config.verification_mode is SpeculativeVerificationMode.GREEDY:
                token = _argmax_token(logits)
            else:
                token = _sample_distribution(_softmax(logits), rng)
            generated.append(int(token))
            if token in eos_ids:
                break
        elapsed_ms = (time.perf_counter() - started) * 1_000.0
        return TargetOnlyBaseline(
            generated_token_ids=tuple(generated),
            forward_steps=forward_steps,
            tokens_processed=tokens_processed,
            elapsed_ms=max(0.0, elapsed_ms),
            matched_output=False,
        )

    def run(
        self,
        draft: LogitSource,
        target: LogitSource,
        prompt_token_ids: Sequence[int],
        *,
        config: SpeculativeConfig | None = None,
        compare_target_only: bool = False,
    ) -> SpeculativeResult:
        """Execute draft/verify decoding and report full draft+target cost."""

        cfg = config if config is not None else SpeculativeConfig()
        prompt = tuple(int(token) for token in prompt_token_ids)
        if not prompt:
            raise SpeculativeProtocolError("prompt_token_ids must be non-empty")
        draft_identity, target_identity = validate_draft_target_sources(draft, target)
        eos_ids = set(cfg.eos_token_ids)
        rng = np.random.Generator(np.random.PCG64(cfg.seed))
        counters = _ForwardCounters()
        started = time.perf_counter()
        generated: list[int] = []
        steps: list[SpeculativeStepRecord] = []
        ended_on_eos = False
        total_proposed = 0
        total_accepted = 0
        total_bonus = 0
        step_index = 0

        def draft_next(ids: tuple[int, ...]) -> npt.NDArray[np.float64]:
            logits = forward_next_token_logits(draft, ids)
            counters.draft_forward_steps += 1
            counters.draft_tokens_processed += len(ids)
            return logits

        def target_matrix(ids: tuple[int, ...]) -> npt.NDArray[np.float64]:
            logits = forward_raw_logits_matrix(target, ids)
            counters.target_forward_steps += 1
            counters.target_tokens_processed += len(ids)
            return logits

        while len(generated) < cfg.max_new_tokens and not ended_on_eos:
            remaining = cfg.max_new_tokens - len(generated)
            block_size = min(cfg.draft_tokens, remaining)
            if block_size <= 0:
                break
            context = prompt + tuple(generated)
            base_len = len(context)
            proposed: list[int] = []
            draft_probabilities: list[npt.NDArray[np.float64]] = []
            draft_steps_before = counters.draft_forward_steps
            target_steps_before = counters.target_forward_steps
            target_tokens_before = counters.target_tokens_processed
            for _ in range(block_size):
                draft_input = context + tuple(proposed)
                draft_logits = draft_next(draft_input)
                if cfg.verification_mode is SpeculativeVerificationMode.GREEDY:
                    proposed_token = _argmax_token(draft_logits)
                    draft_probabilities.append(
                        np.zeros(draft_logits.shape[0], dtype=np.float64)
                    )
                else:
                    probs = _softmax(draft_logits)
                    proposed_token = _sample_distribution(probs, rng)
                    draft_probabilities.append(probs)
                proposed.append(int(proposed_token))
            target_logits = target_matrix(context + tuple(proposed))
            if target_logits.shape != (base_len + len(proposed), target_logits.shape[1]):
                raise SpeculativeProtocolError(
                    "target forward returned unexpected logits shape "
                    f"{target_logits.shape} for input length {base_len + len(proposed)}"
                )
            accepted_proposed_indices: list[int] = []
            acceptance_probabilities: list[float] = []
            replacement: int | None = None
            bonus: int | None = None
            if cfg.verification_mode is SpeculativeVerificationMode.GREEDY:
                for index, proposed_token in enumerate(proposed):
                    target_logit_row = target_logits[base_len - 1 + index]
                    target_argmax = _argmax_token(target_logit_row)
                    if target_argmax == proposed_token:
                        accepted_proposed_indices.append(index)
                        acceptance_probabilities.append(1.0)
                    else:
                        replacement = target_argmax
                        break
                if replacement is None and len(accepted_proposed_indices) == len(proposed):
                    bonus_row = target_logits[base_len + len(proposed) - 1]
                    bonus = _argmax_token(bonus_row)
            else:
                for index, proposed_token in enumerate(proposed):
                    target_probs = _softmax(target_logits[base_len - 1 + index])
                    draft_probs = draft_probabilities[index]
                    probability = acceptance_probability(
                        float(target_probs[proposed_token]),
                        float(draft_probs[proposed_token]),
                    )
                    acceptance_probabilities.append(probability)
                    if float(rng.random()) < probability:
                        accepted_proposed_indices.append(index)
                        continue
                    residual = residual_distribution(target_probs, draft_probs)
                    replacement = _sample_distribution(residual, rng)
                    break
                if replacement is None and len(accepted_proposed_indices) == len(proposed):
                    bonus_probs = _softmax(target_logits[base_len + len(proposed) - 1])
                    bonus = _sample_distribution(bonus_probs, rng)
            appended: list[int] = []
            accepted_draft_ids: list[int] = []
            for index in accepted_proposed_indices:
                if len(generated) >= cfg.max_new_tokens:
                    break
                token = proposed[index]
                generated.append(token)
                appended.append(token)
                accepted_draft_ids.append(token)
                total_accepted += 1
                if token in eos_ids:
                    ended_on_eos = True
                    break
            if (
                not ended_on_eos
                and replacement is not None
                and len(generated) < cfg.max_new_tokens
            ):
                generated.append(int(replacement))
                appended.append(int(replacement))
                if replacement in eos_ids:
                    ended_on_eos = True
            if (
                not ended_on_eos
                and bonus is not None
                and len(generated) < cfg.max_new_tokens
            ):
                generated.append(int(bonus))
                appended.append(int(bonus))
                total_bonus += 1
                if bonus in eos_ids:
                    ended_on_eos = True
            proposed_count = len(proposed)
            accepted_count = len(accepted_draft_ids)
            total_proposed += proposed_count
            steps.append(
                SpeculativeStepRecord(
                    step_index=step_index,
                    proposed_tokens=tuple(proposed),
                    accepted_draft_token_ids=tuple(accepted_draft_ids),
                    replacement_token_id=replacement,
                    bonus_token_id=bonus,
                    acceptance_probabilities=tuple(acceptance_probabilities),
                    rejected_draft_tokens=proposed_count - accepted_count,
                    draft_forward_steps=(
                        counters.draft_forward_steps - draft_steps_before
                    ),
                    target_forward_steps=(
                        counters.target_forward_steps - target_steps_before
                    ),
                    target_forward_tokens=(
                        counters.target_tokens_processed - target_tokens_before
                    ),
                )
            )
            step_index += 1
            if not appended and replacement is None and bonus is None:
                break
        elapsed_ms = max(0.0, (time.perf_counter() - started) * 1_000.0)
        total_steps = counters.draft_forward_steps + counters.target_forward_steps
        total_tokens = (
            counters.draft_tokens_processed + counters.target_tokens_processed
        )
        baseline: TargetOnlyBaseline | None = None
        if compare_target_only:
            raw_baseline = self._run_target_only_baseline(target, prompt, cfg, eos_ids)
            baseline = raw_baseline.model_copy(
                update={"matched_output": raw_baseline.generated_token_ids == tuple(generated)}
            )
            if baseline.elapsed_ms > 0.0 and elapsed_ms > 0.0:
                speedup_ratio: float | None = baseline.elapsed_ms / elapsed_ms
            else:
                speedup_ratio = None
            if speedup_ratio is None:
                speedup_status: Literal["faster", "slower", "equal", "null_unmeasured"] = (
                    "null_unmeasured"
                )
            elif abs(elapsed_ms - baseline.elapsed_ms) < 1e-9:
                speedup_status = "equal"
            elif elapsed_ms < baseline.elapsed_ms:
                speedup_status = "faster"
            else:
                speedup_status = "slower"
        else:
            speedup_ratio = None
            speedup_status = "null_unmeasured"
        rejected_total = total_proposed - total_accepted
        envelope = SpeculativeResourceEnvelope(
            draft_forward_steps=counters.draft_forward_steps,
            target_forward_steps=counters.target_forward_steps,
            total_forward_steps=total_steps,
            draft_tokens_processed=counters.draft_tokens_processed,
            target_tokens_processed=counters.target_tokens_processed,
            total_tokens_processed=total_tokens,
            draft_tokens_proposed=total_proposed,
            accepted_draft_tokens=total_accepted,
            rejected_draft_tokens=rejected_total,
            bonus_tokens=total_bonus,
            acceptance_rate=(
                total_accepted / total_proposed if total_proposed > 0 else None
            ),
            elapsed_ms=elapsed_ms,
            target_only_forward_steps=baseline.forward_steps if baseline else None,
            target_only_tokens_processed=baseline.tokens_processed if baseline else None,
            target_only_elapsed_ms=baseline.elapsed_ms if baseline else None,
            speedup_ratio=speedup_ratio,
            speedup_status=speedup_status,
        )
        generated_tuple = tuple(generated)
        text = bytes(
            token for token in generated_tuple if 0 <= token < BYTE_VOCAB_SIZE
        ).decode("utf-8", errors="replace")
        truncated = (
            len(generated) >= cfg.max_new_tokens
            and not ended_on_eos
            and cfg.max_new_tokens > 0
        )
        return SpeculativeResult(
            config=cfg,
            draft_identity=draft_identity,
            target_identity=target_identity,
            prompt_token_ids=prompt,
            generated_token_ids=generated_tuple,
            generated_text=text,
            steps=tuple(steps),
            resource_envelope=envelope,
            ended_on_eos=ended_on_eos,
            truncated=truncated,
            target_only_baseline=baseline,
        )


def run_speculative_draft_verify(
    draft: LogitSource,
    target: LogitSource,
    prompt_token_ids: Sequence[int],
    *,
    config: SpeculativeConfig | None = None,
    compare_target_only: bool = False,
) -> SpeculativeResult:
    """Convenience wrapper around :class:`SpeculativeDraftVerifyProtocol`."""

    return SpeculativeDraftVerifyProtocol().run(
        draft,
        target,
        prompt_token_ids,
        config=config,
        compare_target_only=compare_target_only,
    )


__all__ = [
    "COST_ACCOUNTING_NOTE",
    "SPECULATIVE_API_VERSION",
    "IncompatibleDraftTargetError",
    "SpeculativeConfig",
    "SpeculativeDraftVerifyProtocol",
    "SpeculativeProtocolError",
    "SpeculativeResourceEnvelope",
    "SpeculativeResult",
    "SpeculativeStepRecord",
    "SpeculativeVerificationMode",
    "TargetOnlyBaseline",
    "acceptance_probability",
    "residual_distribution",
    "run_speculative_draft_verify",
    "validate_draft_target_compatibility",
    "validate_draft_target_sources",
]
