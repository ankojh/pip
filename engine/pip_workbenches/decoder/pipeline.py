"""Ordered deterministic decoder pipeline with per-step telemetry (M7·3).

Stages always run in the fixed order
``raw_logits -> logit_bias -> supported_grammar_mask -> sampling``. The
per-step record exposes token position, vocabulary axes, pre/post-mask natural
log units (nats) and bits, Shannon entropy, top-k margin, truncation/EOS
failures and the permanent margin-is-not-certainty disclaimer.

A grammar-configured run also performs final runtime schema validation on the
decoded output (not just incremental masking). The schema subset is documented
in :mod:`pip_workbenches.decoder.processors`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.decoder.processors import (
    MARGIN_DISCLAIMER,
    PIPELINE_DEFINITION_VERSION,
    PIPELINE_STAGE_ORDER,
    DecoderConfigurationError,
    DecoderError,
    GrammarConstraintError,
    GrammarSpec,
    GrammarTrie,
    GrammarValidationResult,
    LogitBiasConfig,
    SamplingConfig,
    apply_grammar_mask,
    apply_logit_bias,
    distribution_metrics,
    filter_sampling_logits,
    sample_token_from_logits,
    softmax_probabilities,
)
from pip_workbenches.decoder.runtime import (
    LogitSource,
    eos_token_id_of,
    forward_next_token_logits,
    identity_of,
    vocab_size_of,
)
from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.reference_backend import BYTE_VOCAB_SIZE

DECODER_STEP_DISCLAIMER: Final = MARGIN_DISCLAIMER


class DecoderStepTelemetry(StrictModel):
    """Complete telemetry for one ordered decoder step (no raw tensors)."""

    pipeline_version: str = PIPELINE_DEFINITION_VERSION
    stage_order: tuple[str, ...] = PIPELINE_STAGE_ORDER
    token_position: int = Field(ge=0)
    vocabulary_axes: tuple[str, ...] = ("batch", "vocab")
    vocab_size: int = Field(ge=0)
    pre_mask_units: tuple[str, ...] = ("nats", "bits")
    post_mask_units: tuple[str, ...] = ("nats", "bits")
    pre_mask_log_partition_nats: float
    pre_mask_log_partition_bits: float
    post_mask_log_partition_nats: float
    post_mask_log_partition_bits: float
    pre_mask_entropy_nats: float = Field(ge=0.0)
    pre_mask_entropy_bits: float = Field(ge=0.0)
    post_mask_entropy_nats: float = Field(ge=0.0)
    post_mask_entropy_bits: float = Field(ge=0.0)
    top_k_margin: float
    top_k_probability_margin: float
    sampling_top_k_margin: float
    allowed_token_count: int = Field(ge=0)
    masked_token_count: int = Field(ge=0)
    logit_bias_applied: bool
    bias_entries_applied: int = Field(ge=0)
    grammar_mask_applied: bool
    temperature: float = Field(ge=0.0)
    top_k: int | None = None
    top_p: float | None = None
    min_p: float | None = None
    selected_token_id: int | None = None
    selected_token_logit: float | None = None
    selected_token_probability: float | None = None
    ended_on_eos: bool = False
    truncated: bool = False
    failure_reason: str | None = Field(default=None, max_length=600)
    margin_disclaimer: str = MARGIN_DISCLAIMER

    @property
    def top_k_logit_margin(self) -> float:
        """Alias for the post-mask top-1 minus top-2 logit gap."""

        return self.top_k_margin


class DecoderStepResult(StrictModel):
    """One pipeline step: optional selected token plus full telemetry."""

    token_id: int | None = None
    telemetry: DecoderStepTelemetry

    @property
    def failure_reason(self) -> str | None:
        """Failure reason from telemetry, if any."""

        return self.telemetry.failure_reason


class DecoderGenerationResult(StrictModel):
    """Complete deterministic generation result with bounded trace export."""

    pipeline_version: str = PIPELINE_DEFINITION_VERSION
    stage_order: tuple[str, ...] = PIPELINE_STAGE_ORDER
    model_identity: ResearchModelIdentity | None = None
    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    generated_token_ids: tuple[int, ...] = ()
    generated_text: str = ""
    steps: tuple[DecoderStepTelemetry, ...] = ()
    ended_on_eos: bool = False
    truncated: bool = False
    failure_reason: str | None = Field(default=None, max_length=600)
    grammar_validation: GrammarValidationResult | None = None
    margin_disclaimer: str = MARGIN_DISCLAIMER

    @property
    def full_token_ids(self) -> tuple[int, ...]:
        """Prompt followed by generated token ids."""

        return self.prompt_token_ids + self.generated_token_ids

    def bounded_export(
        self, *, max_steps: int = 64, max_bytes: int = 32_000
    ) -> dict[str, JsonValue]:
        """Redacted, bounded trace export (no raw tensors or raw prompt text)."""

        if max_steps < 1 or max_bytes < 256:
            raise DecoderConfigurationError(
                "bounded export requires max_steps >= 1 and max_bytes >= 256"
            )
        base: dict[str, JsonValue] = {
            "pipeline_version": self.pipeline_version,
            "stage_order": list(self.stage_order),
            "model_identity": (
                self.model_identity.model_dump(mode="json")
                if self.model_identity is not None
                else None
            ),
            "prompt_token_ids": [int(token) for token in self.prompt_token_ids],
            "generated_token_ids": [int(token) for token in self.generated_token_ids],
            "generated_text": self.generated_text,
            "ended_on_eos": self.ended_on_eos,
            "truncated": self.truncated,
            "failure_reason": self.failure_reason,
            "grammar_validation": (
                self.grammar_validation.model_dump(mode="json")
                if self.grammar_validation is not None
                else None
            ),
            "margin_disclaimer": self.margin_disclaimer,
        }
        steps = list(self.steps[:max_steps])
        omitted = max(0, len(self.steps) - len(steps))
        payload: dict[str, JsonValue] = {
            **base,
            "steps": [step.model_dump(mode="json") for step in steps],
            "omitted_step_count": omitted,
            "bounded_capture": {
                "max_steps": max_steps,
                "max_bytes": max_bytes,
                "raw_tensors_included": False,
                "raw_logits_included": False,
            },
        }
        while len(_canonical_size(payload)) > max_bytes and payload["steps"]:
            steps = steps[:-1]
            omitted += 1
            payload["steps"] = [step.model_dump(mode="json") for step in steps]
            payload["omitted_step_count"] = omitted
        if len(_canonical_size(payload)) > max_bytes:
            payload["generated_text"] = ""
            payload["prompt_token_ids"] = []
            payload["generated_token_ids"] = []
            payload["steps"] = []
            payload["omitted_step_count"] = len(self.steps)
            payload["bounded_capture"] = {
                "max_steps": max_steps,
                "max_bytes": max_bytes,
                "raw_tensors_included": False,
                "raw_logits_included": False,
                "metadata_only": True,
            }
        return payload


def _canonical_size(payload: dict[str, JsonValue]) -> bytes:
    import json

    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


class DecoderPipeline:
    """Deterministic ordered decoder pipeline over real logits."""

    def __init__(
        self,
        *,
        grammar: GrammarSpec | None = None,
        logit_bias: LogitBiasConfig | None = None,
        sampling: SamplingConfig | None = None,
        max_new_tokens: int = 16,
    ) -> None:
        if max_new_tokens < 0 or max_new_tokens > 100_000:
            raise DecoderConfigurationError("max_new_tokens must be within 0..100000")
        self._grammar = grammar
        self._grammar_trie = GrammarTrie(grammar) if grammar is not None else None
        self._logit_bias = logit_bias if logit_bias is not None else LogitBiasConfig()
        self._sampling = sampling if sampling is not None else SamplingConfig()
        self._max_new_tokens = int(max_new_tokens)
        self._rng = np.random.Generator(np.random.PCG64(self._sampling.seed))

    @property
    def grammar(self) -> GrammarSpec | None:
        """Configured grammar spec (or ``None``)."""

        return self._grammar

    @property
    def grammar_trie(self) -> GrammarTrie | None:
        """Byte trie for the configured grammar."""

        return self._grammar_trie

    @property
    def logit_bias(self) -> LogitBiasConfig:
        """Configured logit bias map."""

        return self._logit_bias

    @property
    def sampling(self) -> SamplingConfig:
        """Configured sampling settings."""

        return self._sampling

    @property
    def stage_order(self) -> tuple[str, ...]:
        """Fixed deterministic processor order."""

        return PIPELINE_STAGE_ORDER

    @property
    def max_new_tokens(self) -> int:
        """Configured generation cap."""

        return self._max_new_tokens

    def reset_rng(self, seed: int | None = None) -> None:
        """Reset the deterministic seeded RNG for reproducible sampling."""

        resolved = self._sampling.seed if seed is None else int(seed)
        if resolved < 0:
            raise DecoderConfigurationError("seed must be non-negative")
        self._rng = np.random.Generator(np.random.PCG64(resolved))

    def step(
        self,
        raw_logits: npt.ArrayLike,
        *,
        token_position: int,
        grammar_prefix_token_ids: Sequence[int] = (),
        seen_token_ids: Sequence[int] = (),
        rng: np.random.Generator | None = None,
        eos_token_ids: Sequence[int] | None = None,
    ) -> DecoderStepResult:
        """Run the ordered processors once and return selected token + telemetry."""

        if token_position < 0:
            raise DecoderConfigurationError("token_position must be non-negative")
        vector = np.asarray(raw_logits, dtype=np.float64)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1 or vector.shape[0] < 1:
            raise DecoderConfigurationError(
                f"raw_logits must be a 1-D logit vector; got shape {vector.shape}"
            )
        vocab_size = int(vector.shape[0])
        sampling = self._sampling
        eos_set = set(sampling.eos_token_ids if eos_token_ids is None else eos_token_ids)
        bias_count = sum(1 for token in self._logit_bias.biases if token < vocab_size)
        zero_metrics = distribution_metrics(np.zeros(vocab_size, dtype=np.float64))

        if not bool(np.all(np.isfinite(vector))):
            telemetry = _telemetry(
                token_position=token_position,
                vocab_size=vocab_size,
                pre=zero_metrics,
                post=zero_metrics,
                top_k_margin=0.0,
                sampling_top_k_margin=0.0,
                bias_applied=bool(self._logit_bias.biases),
                bias_count=bias_count,
                grammar_applied=self._grammar is not None,
                sampling=sampling,
                selected_token_id=None,
                selected_logit=None,
                selected_probability=None,
                ended_on_eos=False,
                failure_reason="non_finite_raw_logits",
            )
            return DecoderStepResult(token_id=None, telemetry=telemetry)

        # Stage 2: logit bias.
        try:
            biased = apply_logit_bias(vector, self._logit_bias)
        except DecoderError as exc:
            telemetry = _telemetry(
                token_position=token_position,
                vocab_size=vocab_size,
                pre=zero_metrics,
                post=zero_metrics,
                top_k_margin=0.0,
                sampling_top_k_margin=0.0,
                bias_applied=bool(self._logit_bias.biases),
                bias_count=bias_count,
                grammar_applied=self._grammar is not None,
                sampling=sampling,
                selected_token_id=None,
                selected_logit=None,
                selected_probability=None,
                ended_on_eos=False,
                failure_reason=f"logit_bias_error: {exc}",
            )
            return DecoderStepResult(token_id=None, telemetry=telemetry)
        pre_metrics = distribution_metrics(biased)

        # Stage 3: supported grammar mask.
        grammar_applied = self._grammar is not None
        try:
            if self._grammar_trie is not None:
                grammar_eos_id = (
                    min(eos_set)
                    if eos_set
                    else eos_token_id_of_tokenizer_fallback(vocab_size)
                )
                allowed_mask = self._grammar_trie.allowed_token_mask(
                    grammar_prefix_token_ids,
                    vocab_size,
                    eos_token_id=grammar_eos_id,
                )
                masked = apply_grammar_mask(biased, allowed_mask)
            else:
                masked = np.array(biased, dtype=np.float64, copy=True)
        except GrammarConstraintError as exc:
            telemetry = _telemetry(
                token_position=token_position,
                vocab_size=vocab_size,
                pre=pre_metrics,
                post=pre_metrics,
                top_k_margin=0.0,
                sampling_top_k_margin=0.0,
                bias_applied=bool(self._logit_bias.biases),
                bias_count=bias_count,
                grammar_applied=grammar_applied,
                sampling=sampling,
                selected_token_id=None,
                selected_logit=None,
                selected_probability=None,
                ended_on_eos=False,
                failure_reason=f"grammar_dead_end: {exc}",
            )
            return DecoderStepResult(token_id=None, telemetry=telemetry)
        post_metrics = distribution_metrics(masked)

        # Stage 4: deterministic sampling (penalties + filters + RNG/argmax).
        try:
            filtered = filter_sampling_logits(
                masked,
                sampling,
                seen_token_ids=seen_token_ids,
            )
            sampling_metrics = distribution_metrics(filtered)
            token_id = sample_token_from_logits(
                filtered,
                greedy=sampling.temperature == 0.0,
                rng=rng if rng is not None else self._rng,
            )
            probabilities = softmax_probabilities(filtered)
            selected_probability = float(probabilities[token_id])
            selected_logit = float(filtered[token_id])
        except DecoderError as exc:
            telemetry = _telemetry(
                token_position=token_position,
                vocab_size=vocab_size,
                pre=pre_metrics,
                post=post_metrics,
                top_k_margin=post_metrics.top_k_margin,
                sampling_top_k_margin=0.0,
                bias_applied=bool(self._logit_bias.biases),
                bias_count=bias_count,
                grammar_applied=grammar_applied,
                sampling=sampling,
                selected_token_id=None,
                selected_logit=None,
                selected_probability=None,
                ended_on_eos=False,
                failure_reason=f"sampling_error: {exc}",
            )
            return DecoderStepResult(token_id=None, telemetry=telemetry)
        ended_on_eos = token_id in eos_set
        failure_reason: str | None = None
        if grammar_applied and ended_on_eos:
            # Runtime validation happens after adding the generated tokens; the
            # caller refines this reason if final validation fails. Masking
            # only allows EOS at a terminal grammar prefix, so this is sanity.
            pass
        telemetry = _telemetry(
            token_position=token_position,
            vocab_size=vocab_size,
            pre=pre_metrics,
            post=post_metrics,
            top_k_margin=post_metrics.top_k_margin,
            sampling_top_k_margin=sampling_metrics.top_k_margin,
            bias_applied=bool(self._logit_bias.biases),
            bias_count=bias_count,
            grammar_applied=grammar_applied,
            sampling=sampling,
            selected_token_id=token_id,
            selected_logit=selected_logit,
            selected_probability=selected_probability,
            ended_on_eos=ended_on_eos,
            failure_reason=failure_reason,
        )
        return DecoderStepResult(token_id=token_id, telemetry=telemetry)

    def process_step(
        self,
        raw_logits: npt.ArrayLike,
        *,
        token_position: int,
        grammar_prefix_token_ids: Sequence[int] = (),
        seen_token_ids: Sequence[int] = (),
        rng: np.random.Generator | None = None,
    ) -> DecoderStepTelemetry:
        """Convenience returning only the telemetry record for one step."""

        return self.step(
            raw_logits,
            token_position=token_position,
            grammar_prefix_token_ids=grammar_prefix_token_ids,
            seen_token_ids=seen_token_ids,
            rng=rng,
        ).telemetry

    def generate(
        self,
        source: LogitSource,
        prompt_token_ids: Sequence[int],
        *,
        max_new_tokens: int | None = None,
    ) -> DecoderGenerationResult:
        """Run deterministic ordered decoding against a real M5·3 session/backend."""

        max_tokens = self._max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        if max_tokens < 0 or max_tokens > 100_000:
            raise DecoderConfigurationError("max_new_tokens must be within 0..100000")
        prompt = tuple(int(token) for token in prompt_token_ids)
        if not prompt:
            raise DecoderConfigurationError("prompt_token_ids must be non-empty")
        identity = identity_of(source)
        vocab_size = vocab_size_of(source)
        source_eos = eos_token_id_of(source)
        eos_ids = tuple(dict.fromkeys((*self._sampling.eos_token_ids, source_eos)))
        self.reset_rng()
        rng = np.random.Generator(np.random.PCG64(self._sampling.seed))
        generated: list[int] = []
        steps: list[DecoderStepTelemetry] = []
        failure_reason: str | None = None
        ended_on_eos = False
        truncated = False
        for _step_index in range(max_tokens):
            token_ids = prompt + tuple(generated)
            raw_logits = forward_next_token_logits(source, token_ids)
            if raw_logits.shape != (vocab_size,):
                raise DecoderError(
                    f"forward returned logits shape {raw_logits.shape}, expected ({vocab_size},)"
                )
            result = self.step(
                raw_logits,
                token_position=len(prompt) + len(generated),
                grammar_prefix_token_ids=tuple(generated),
                seen_token_ids=token_ids,
                rng=rng,
                eos_token_ids=eos_ids,
            )
            steps.append(result.telemetry)
            if result.token_id is None:
                failure_reason = result.telemetry.failure_reason or "decoder_step_failed"
                break
            generated.append(int(result.token_id))
            if result.telemetry.ended_on_eos:
                ended_on_eos = True
                break
        if not ended_on_eos and len(generated) >= max_tokens and max_tokens > 0:
            truncated = True
            if steps:
                steps[-1] = steps[-1].model_copy(update={"truncated": True})
        grammar_validation: GrammarValidationResult | None = None
        if self._grammar is not None and failure_reason is None:
            byte_tokens = tuple(token for token in generated if token != source_eos)
            grammar_validation = validate_generated_grammar(
                self._grammar, byte_tokens, eos_token_id=source_eos
            )
            if not grammar_validation.valid:
                if ended_on_eos:
                    failure_reason = (
                        "eos_grammar_validation_failed: " + grammar_validation.reason
                    )
                else:
                    failure_reason = (
                        "truncated_before_grammar_complete: " + grammar_validation.reason
                        if truncated
                        else "grammar_validation_failed: " + grammar_validation.reason
                    )
                if steps:
                    steps[-1] = steps[-1].model_copy(update={"failure_reason": failure_reason})
        text_tokens = tuple(token for token in generated if token != source_eos)
        generated_text = bytes(
            token for token in text_tokens if 0 <= token < BYTE_VOCAB_SIZE
        ).decode("utf-8", errors="replace")
        return DecoderGenerationResult(
            model_identity=identity,
            prompt_token_ids=prompt,
            generated_token_ids=tuple(generated),
            generated_text=generated_text,
            steps=tuple(steps),
            ended_on_eos=ended_on_eos,
            truncated=truncated,
            failure_reason=failure_reason,
            grammar_validation=grammar_validation,
        )


def validate_generated_grammar(
    grammar: GrammarSpec,
    generated_token_ids: Sequence[int],
    *,
    eos_token_id: int | None = None,
) -> GrammarValidationResult:
    """Final runtime validation of generated byte tokens against the grammar."""

    raw = bytearray()
    for raw_token in generated_token_ids:
        token = int(raw_token)
        if eos_token_id is not None and token == eos_token_id:
            return GrammarValidationResult(
                schema_id=grammar.schema_id,
                valid=False,
                reason="eos token appeared before the end of generated tokens",
            )
        if not 0 <= token < BYTE_VOCAB_SIZE:
            return GrammarValidationResult(
                schema_id=grammar.schema_id,
                valid=False,
                reason=f"special/non-byte token {token} cannot satisfy the byte JSON grammar",
            )
        raw.append(token)
    if not raw:
        return GrammarValidationResult(
            schema_id=grammar.schema_id,
            valid=False,
            reason="empty output cannot satisfy the grammar",
        )
    try:
        text = bytes(raw).decode("utf-8")
    except UnicodeDecodeError as exc:
        return GrammarValidationResult(
            schema_id=grammar.schema_id,
            valid=False,
            reason=f"invalid UTF-8 output: {exc}",
        )
    validation = grammar.validate_text(text)
    if validation.valid:
        # Also prove the generated bytes are in the finite grammar language
        # (runtime validation is separate from incremental masking).
        try:
            trie = GrammarTrie(grammar)
            terminal, children = trie.allowed_bytes(bytes(raw))
            if not terminal or children:
                return GrammarValidationResult(
                    schema_id=grammar.schema_id,
                    valid=False,
                    reason="output is not a complete terminal grammar document",
                )
        except GrammarConstraintError as exc:
            return GrammarValidationResult(
                schema_id=grammar.schema_id,
                valid=False,
                reason=f"output outside grammar language: {exc}",
            )
    return validation


def eos_token_id_of_tokenizer_fallback(vocab_size: int) -> int:
    """Fallback EOS id for byte-vocabulary grammars (M5·3 EOS_TOKEN_ID)."""

    from pip_workbenches.session.reference_backend import EOS_TOKEN_ID

    if vocab_size <= EOS_TOKEN_ID:
        return 0
    return EOS_TOKEN_ID


def _telemetry(
    *,
    token_position: int,
    vocab_size: int,
    pre: Any,
    post: Any,
    top_k_margin: float,
    sampling_top_k_margin: float,
    bias_applied: bool,
    bias_count: int,
    grammar_applied: bool,
    sampling: SamplingConfig,
    selected_token_id: int | None,
    selected_logit: float | None,
    selected_probability: float | None,
    ended_on_eos: bool,
    failure_reason: str | None,
) -> DecoderStepTelemetry:
    success = selected_token_id is not None
    return DecoderStepTelemetry(
        token_position=token_position,
        vocab_size=vocab_size,
        pre_mask_log_partition_nats=float(pre.log_partition_nats) if success else 0.0,
        pre_mask_log_partition_bits=float(pre.log_partition_bits) if success else 0.0,
        post_mask_log_partition_nats=float(post.log_partition_nats) if success else 0.0,
        post_mask_log_partition_bits=float(post.log_partition_bits) if success else 0.0,
        pre_mask_entropy_nats=float(pre.entropy_nats) if success else 0.0,
        pre_mask_entropy_bits=float(pre.entropy_bits) if success else 0.0,
        post_mask_entropy_nats=float(post.entropy_nats) if success else 0.0,
        post_mask_entropy_bits=float(post.entropy_bits) if success else 0.0,
        top_k_margin=float(top_k_margin) if math.isfinite(top_k_margin) else 0.0,
        top_k_probability_margin=(
            float(post.top_k_probability_margin) if success else 0.0
        ),
        sampling_top_k_margin=(
            float(sampling_top_k_margin) if math.isfinite(sampling_top_k_margin) else 0.0
        ),
        allowed_token_count=int(post.allowed_token_count) if success else 0,
        masked_token_count=int(post.masked_token_count) if success else vocab_size,
        logit_bias_applied=bias_applied,
        bias_entries_applied=bias_count,
        grammar_mask_applied=grammar_applied,
        temperature=float(sampling.temperature),
        top_k=sampling.top_k,
        top_p=sampling.top_p,
        min_p=sampling.min_p,
        selected_token_id=selected_token_id,
        selected_token_logit=selected_logit,
        selected_token_probability=selected_probability,
        ended_on_eos=ended_on_eos,
        failure_reason=failure_reason,
    )


def bounded_trace_export(
    steps: Sequence[DecoderStepTelemetry],
    *,
    max_steps: int = 64,
    max_bytes: int = 32_000,
) -> dict[str, JsonValue]:
    """Export a step sequence with explicit step/byte bounds and no raw tensors."""

    if max_steps < 1 or max_bytes < 256:
        raise DecoderConfigurationError(
            "bounded export requires max_steps >= 1 and max_bytes >= 256"
        )
    kept = list(steps[:max_steps])
    omitted = max(0, len(steps) - len(kept))
    payload: dict[str, JsonValue] = {
        "pipeline_version": PIPELINE_DEFINITION_VERSION,
        "stage_order": list(PIPELINE_STAGE_ORDER),
        "margin_disclaimer": MARGIN_DISCLAIMER,
        "steps": [step.model_dump(mode="json") for step in kept],
        "omitted_step_count": omitted,
        "bounded_capture": {
            "max_steps": max_steps,
            "max_bytes": max_bytes,
            "raw_tensors_included": False,
            "raw_logits_included": False,
        },
    }
    while len(_canonical_size(payload)) > max_bytes and payload["steps"]:
        kept = kept[:-1]
        omitted += 1
        payload["steps"] = [step.model_dump(mode="json") for step in kept]
        payload["omitted_step_count"] = omitted
    if len(_canonical_size(payload)) > max_bytes:
        payload["steps"] = []
        payload["omitted_step_count"] = len(steps)
        payload["bounded_capture"] = {
            "max_steps": max_steps,
            "max_bytes": max_bytes,
            "raw_tensors_included": False,
            "raw_logits_included": False,
            "metadata_only": True,
        }
    return payload


__all__ = [
    "DECODER_STEP_DISCLAIMER",
    "DecoderGenerationResult",
    "DecoderPipeline",
    "DecoderStepResult",
    "DecoderStepTelemetry",
    "bounded_trace_export",
    "eos_token_id_of_tokenizer_fallback",
    "validate_generated_grammar",
]
