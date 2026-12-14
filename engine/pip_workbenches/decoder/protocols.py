"""Operation-gated decoding protocol plugins (M7·3).

Each protocol is its own plugin with explicit prerequisites, paper citation and
implementation revision. Protocols are not interchangeable knobs:

* ``cfg_constrained`` — context-free grammar / structured constrained decoding;
* ``classifier_free_guidance`` — paired conditional + unconditional prefix
  passes combined as ``l_uncond + gamma * (l_cond - l_uncond)``
  (Sanchez et al., 2023);
* ``contrastive_decoding`` — pinned expert vs amateur models with compatible
  vocabulary and plausibility constraint ``alpha`` (Li et al., 2023);
* ``speculative_draft_verify`` — draft/verify protocol, defined in
  :mod:`pip_workbenches.decoder.speculative`, explicitly **not** an ordinary
  logit processor.

Gating is explicit and honest: a protocol reports a structured disabled reason
when a required capability probe, pinned identity, vocabulary/tokenizer match
or paired pass is missing.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.decoder.processors import (
    DecoderConfigurationError,
    GrammarSpec,
    GrammarTrie,
    apply_grammar_mask,
)
from pip_workbenches.decoder.runtime import (
    LogitSource,
    forward_next_token_logits,
)
from pip_workbenches.session.identity import ResearchModelIdentity
from pip_workbenches.session.probes import (
    CapabilityProbeReport,
    ResearchCapability,
)
from pip_workbenches.session.reference_backend import EOS_TOKEN_ID

PROTOCOL_API_VERSION: Final = "m7.3.decoder-protocols.v1"


class ProtocolId(StrEnum):
    """Stable protocol identifiers mirrored by the Swift L4 views."""

    CFG_CONSTRAINED = "cfg_constrained"
    CLASSIFIER_FREE_GUIDANCE = "classifier_free_guidance"
    CONTRASTIVE_DECODING = "contrastive_decoding"
    SPECULATIVE_DRAFT_VERIFY = "speculative_draft_verify"


class ProtocolError(RuntimeError):
    """Base error for protocol configuration and execution."""


class ProtocolGateError(ProtocolError):
    """A protocol operation was requested while one or more gates are closed."""

    def __init__(self, decision: ProtocolGateDecision) -> None:
        self.decision = decision
        reasons = "; ".join(decision.reasons)
        super().__init__(
            f"protocol {decision.protocol_id.value!r} is disabled: {reasons}"
        )

    def to_dict(self) -> dict[str, object]:
        """JSON-safe failure description for traces/UI."""

        return self.decision.model_dump(mode="json")


class ProtocolRegistrationError(ProtocolError):
    """Duplicate or invalid protocol plugin registration."""


class ContrastivePlausibilityError(ProtocolError):
    """The contrastive plausibility constraint removed every vocabulary token."""


class ProtocolSpec(StrictModel):
    """Declarative contract for one operation-gated protocol plugin."""

    api_version: str = PROTOCOL_API_VERSION
    protocol_id: ProtocolId
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=1_200)
    citation: str = Field(min_length=1, max_length=1_200)
    implementation_revision: str = Field(min_length=1, max_length=200)
    required_capabilities: tuple[ResearchCapability, ...] = ()
    prerequisites: tuple[str, ...] = Field(min_length=1, max_length=32)
    formula: str = Field(min_length=1, max_length=600)
    is_logit_processor: bool
    uses_paired_passes: bool
    requires_secondary_model: bool

    @model_validator(mode="after")
    def _prerequisites_are_explicit(self) -> Self:
        if len(set(self.prerequisites)) != len(self.prerequisites):
            raise ValueError("protocol prerequisites must be unique")
        if any(not item.strip() for item in self.prerequisites):
            raise ValueError("protocol prerequisites must not be blank")
        if (
            self.protocol_id is ProtocolId.SPECULATIVE_DRAFT_VERIFY
            and self.is_logit_processor
        ):
            raise ValueError("speculative draft/verify is not an ordinary logit processor")
        return self


class ProtocolGateRequest(StrictModel):
    """Inputs needed to prove or reject one protocol's operation prerequisites."""

    model_identity: ResearchModelIdentity | None = None
    secondary_identity: ResearchModelIdentity | None = None
    capability_report: CapabilityProbeReport | None = None
    vocab_size: int | None = Field(default=None, ge=1)
    secondary_vocab_size: int | None = Field(default=None, ge=1)
    tokenizer_id: str | None = Field(default=None, min_length=1, max_length=128)
    secondary_tokenizer_id: str | None = Field(default=None, min_length=1, max_length=128)
    grammar_schema: GrammarSpec | None = None
    conditional_prefix_token_ids: tuple[int, ...] | None = None
    unconditional_prefix_token_ids: tuple[int, ...] | None = None

    @classmethod
    def from_source(
        cls,
        source: LogitSource,
        *,
        capability_report: CapabilityProbeReport | None = None,
        grammar_schema: GrammarSpec | None = None,
    ) -> ProtocolGateRequest:
        """Build a gate request from a real M5·3 session or reference backend."""

        from pip_workbenches.decoder.runtime import identity_of, vocab_size_of

        identity = identity_of(source)
        report = capability_report
        if report is None and hasattr(source, "capability_report"):
            report = source.capability_report
        vocab = vocab_size_of(source)
        return cls(
            model_identity=identity,
            capability_report=report,
            vocab_size=vocab,
            tokenizer_id=identity.tokenizer_id,
            grammar_schema=grammar_schema,
        )


class ProtocolGateDecision(StrictModel):
    """Structured enabled/disabled decision with concrete reasons."""

    protocol_id: ProtocolId
    enabled: bool
    reasons: tuple[str, ...] = Field(min_length=1, max_length=32)
    spec: ProtocolSpec

    @model_validator(mode="after")
    def _disabled_has_reason(self) -> Self:
        if self.spec.protocol_id is not self.protocol_id:
            raise ValueError("gate decision protocol id disagrees with its spec")
        if not self.enabled and not self.reasons:
            raise ValueError("disabled protocol gate needs a concrete reason")
        return self


class OperationGatedProtocol:
    """Base class implementing shared capability/identity gating."""

    _spec: ProtocolSpec

    @property
    def spec(self) -> ProtocolSpec:
        """Versioned protocol contract, citations and prerequisites."""

        return self._spec

    @property
    def protocol_id(self) -> ProtocolId:
        """Stable protocol id."""

        return self._spec.protocol_id

    def _specific_gate_reasons(self, request: ProtocolGateRequest) -> list[str]:
        return []

    def gate(self, request: ProtocolGateRequest) -> ProtocolGateDecision:
        """Return enabled/disabled with exact prerequisite failure reasons."""

        reasons: list[str] = []
        report = request.capability_report
        if report is None:
            reasons.append(
                "capability probe report is missing; cannot demonstrate required "
                f"capabilities {[cap.value for cap in self._spec.required_capabilities]!r}"
            )
        else:
            for capability in self._spec.required_capabilities:
                if not report.is_enabled(capability):
                    outcome = report.outcome(capability)
                    detail = outcome.reason.strip() or f"status={outcome.status.value}"
                    reasons.append(
                        f"required capability {capability.value!r} is not demonstrated "
                        f"on backend {report.backend_id!r}: {detail}"
                    )
        if request.model_identity is None:
            reasons.append("no pinned primary model identity was supplied")
        reasons.extend(self._specific_gate_reasons(request))
        if reasons:
            return ProtocolGateDecision(
                protocol_id=self.protocol_id,
                enabled=False,
                reasons=tuple(dict.fromkeys(reasons)),
                spec=self._spec,
            )
        return ProtocolGateDecision(
            protocol_id=self.protocol_id,
            enabled=True,
            reasons=("all declared protocol prerequisites are demonstrated",),
            spec=self._spec,
        )

    def require_enabled(self, request: ProtocolGateRequest) -> ProtocolGateDecision:
        """Raise :class:`ProtocolGateError` unless every prerequisite is proven."""

        decision = self.gate(request)
        if not decision.enabled:
            raise ProtocolGateError(decision)
        return decision


def _compatibility_reasons(
    *,
    primary_identity: ResearchModelIdentity,
    secondary_identity: ResearchModelIdentity,
    primary_vocab: int | None,
    secondary_vocab: int | None,
    primary_tokenizer: str | None,
    secondary_tokenizer: str | None,
) -> list[str]:
    reasons: list[str] = []
    if primary_vocab is None or secondary_vocab is None:
        reasons.append(
            "vocabulary sizes for both models must be pinned for compatibility proof"
        )
    elif primary_vocab != secondary_vocab:
        reasons.append(
            f"incompatible vocabulary sizes: primary={primary_vocab}, "
            f"secondary={secondary_vocab}"
        )
    tok_primary = primary_tokenizer or primary_identity.tokenizer_id
    tok_secondary = secondary_tokenizer or secondary_identity.tokenizer_id
    if tok_primary != tok_secondary:
        reasons.append(
            f"incompatible tokenizers: primary={tok_primary!r}, secondary={tok_secondary!r}"
        )
    if primary_identity.chat_template_hash != secondary_identity.chat_template_hash:
        reasons.append(
            "incompatible chat templates between primary and secondary models"
        )
    return reasons


class CFGConstrainedProtocol(OperationGatedProtocol):
    """Context-free grammar / structured constrained decoding plugin."""

    _spec = ProtocolSpec(
        protocol_id=ProtocolId.CFG_CONSTRAINED,
        title="Context-free grammar / structured constrained decoding",
        summary=(
            "Incrementally restricts the vocabulary to a deterministic finite JSON "
            "grammar mask and performs final runtime schema validation on decoded "
            "output."
        ),
        citation=(
            "Willard & Louf, 2023, Efficient Guided Generation for LLMs; "
            "Geng et al., 2023, Grammar-Constrained Decoding for Structured NLP Tasks"
        ),
        implementation_revision="m7.3.cfg-constrained.v1",
        required_capabilities=(
            ResearchCapability.RAW_LOGITS,
            ResearchCapability.CONSTRAINED_LOGITS,
        ),
        prerequisites=(
            "supported grammar schema within the documented finite JSON subset",
            "constrained_logits and raw_logits capability probes demonstrated",
            "incremental grammar mask plus final runtime schema validation enabled",
        ),
        formula="allowed_t = grammar_prefix_mask(prefix_bytes); logits[disallowed] = -inf",
        is_logit_processor=True,
        uses_paired_passes=False,
        requires_secondary_model=False,
    )

    def _specific_gate_reasons(self, request: ProtocolGateRequest) -> list[str]:
        if request.grammar_schema is None:
            return ["a supported grammar schema is required for cfg_constrained"]
        try:
            GrammarTrie(request.grammar_schema)
        except Exception as exc:  # pragma: no cover - constructor already validates
            return [f"grammar schema cannot be compiled: {exc}"]
        return []

    def mask_logits(
        self,
        raw_logits: npt.ArrayLike,
        *,
        grammar: GrammarSpec,
        prefix_token_ids: Sequence[int] = (),
        eos_token_id: int = EOS_TOKEN_ID,
    ) -> npt.NDArray[np.float64]:
        """Apply the supported grammar mask to one next-token logit vector."""

        vector = np.asarray(raw_logits, dtype=np.float64)
        if vector.ndim != 1:
            raise DecoderConfigurationError("mask_logits expects a 1-D logit vector")
        trie = GrammarTrie(grammar)
        mask = trie.allowed_token_mask(
            tuple(int(token) for token in prefix_token_ids),
            int(vector.shape[0]),
            eos_token_id=eos_token_id,
        )
        return apply_grammar_mask(vector, mask)


class ClassifierFreeGuidanceProtocol(OperationGatedProtocol):
    """Classifier-free guidance over paired conditional/unconditional passes."""

    _spec = ProtocolSpec(
        protocol_id=ProtocolId.CLASSIFIER_FREE_GUIDANCE,
        title="Classifier-free guidance (CFG)",
        summary=(
            "Combines logits from a conditional prefix pass and an unconditional "
            "prefix pass with a declared guidance scale gamma."
        ),
        citation=(
            "Sanchez et al., 2023, classifier-free guidance — "
            "l_cfg = l_uncond + gamma * (l_cond - l_uncond)"
        ),
        implementation_revision="m7.3.cfg-guidance.v1",
        required_capabilities=(ResearchCapability.RAW_LOGITS,),
        prerequisites=(
            "paired conditional and unconditional prefix passes supplied",
            "same pinned model identity and vocabulary for both passes",
            "finite non-negative guidance scale gamma",
        ),
        formula="l_cfg = l_uncond + gamma * (l_cond - l_uncond)",
        is_logit_processor=True,
        uses_paired_passes=True,
        requires_secondary_model=False,
    )

    def _specific_gate_reasons(self, request: ProtocolGateRequest) -> list[str]:
        reasons: list[str] = []
        conditional = request.conditional_prefix_token_ids
        unconditional = request.unconditional_prefix_token_ids
        if conditional is None or len(conditional) == 0:
            reasons.append("conditional_prefix_token_ids is required for paired CFG pass")
        if unconditional is None or len(unconditional) == 0:
            reasons.append(
                "unconditional_prefix_token_ids is required for paired CFG pass"
            )
        secondary = request.secondary_identity
        if (
            secondary is not None
            and request.model_identity is not None
            and not request.model_identity.matches_checkpoint(secondary)
        ):
            reasons.append(
                "paired CFG passes must use the same pinned model identity, "
                "not a second distinct model"
            )
        return reasons

    @staticmethod
    def combine_logits(
        conditional_logits: npt.ArrayLike,
        unconditional_logits: npt.ArrayLike,
        *,
        gamma: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Compute ``l_uncond + gamma * (l_cond - l_uncond)`` elementwise."""

        if not np.isfinite(gamma) or gamma < 0.0:
            raise ProtocolError("CFG gamma must be finite and non-negative")
        cond = np.asarray(conditional_logits, dtype=np.float64)
        uncond = np.asarray(unconditional_logits, dtype=np.float64)
        if cond.shape != uncond.shape:
            raise ProtocolError(
                f"CFG paired logits shapes differ: {cond.shape} vs {uncond.shape}"
            )
        if cond.ndim not in (1, 2):
            raise ProtocolError("CFG logits must be 1-D or 2-D (batch, vocab)")
        return np.asarray(
            uncond + gamma * (cond - uncond), dtype=np.float64
        )

    def combine_paired_passes(
        self,
        source: LogitSource,
        *,
        conditional_token_ids: Sequence[int],
        unconditional_token_ids: Sequence[int],
        gamma: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Run real paired prefix forward passes and combine their next logits."""

        cond_logits = forward_next_token_logits(source, conditional_token_ids)
        uncond_logits = forward_next_token_logits(source, unconditional_token_ids)
        return self.combine_logits(cond_logits, uncond_logits, gamma=gamma)


class ContrastiveDecodingProtocol(OperationGatedProtocol):
    """Expert-vs-amateur contrastive decoding with plausibility constraint alpha."""

    _spec = ProtocolSpec(
        protocol_id=ProtocolId.CONTRASTIVE_DECODING,
        title="Contrastive decoding",
        summary=(
            "Contrasts a pinned expert model against a pinned amateur model over "
            "compatible vocabularies with a plausibility constraint alpha."
        ),
        citation=(
            "Li et al., 2023, Contrastive Decoding: Open-ended Text Generation from "
            "a Large Language Model as Contrastive Decoding"
        ),
        implementation_revision="m7.3.contrastive.v1",
        required_capabilities=(ResearchCapability.RAW_LOGITS,),
        prerequisites=(
            "pinned expert and amateur model identities",
            "identical vocabulary size, tokenizer and chat template",
            "finite plausibility threshold alpha in (0, 1]",
            "expert and amateur models are distinct checkpoints",
        ),
        formula=(
            "logits_cd = log p_expert - beta * log p_amateur where "
            "p_expert >= alpha * p_amateur, else -inf"
        ),
        is_logit_processor=True,
        uses_paired_passes=False,
        requires_secondary_model=True,
    )

    def _specific_gate_reasons(self, request: ProtocolGateRequest) -> list[str]:
        reasons: list[str] = []
        if request.secondary_identity is None:
            reasons.append(
                "pinned amateur model identity (secondary_identity) is required"
            )
            return reasons
        if request.model_identity is not None:
            reasons.extend(
                _compatibility_reasons(
                    primary_identity=request.model_identity,
                    secondary_identity=request.secondary_identity,
                    primary_vocab=request.vocab_size,
                    secondary_vocab=request.secondary_vocab_size,
                    primary_tokenizer=request.tokenizer_id,
                    secondary_tokenizer=request.secondary_tokenizer_id,
                )
            )
            if request.model_identity.matches_checkpoint(request.secondary_identity):
                reasons.append(
                    "expert and amateur must be distinct pinned checkpoints "
                    "(identical checkpoint identity has no contrast)"
                )
        return reasons

    @staticmethod
    def contrastive_logits(
        expert_logits: npt.ArrayLike,
        amateur_logits: npt.ArrayLike,
        *,
        alpha: float = 0.1,
        beta: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Compute contrastive scores with the Li et al. plausibility constraint."""

        if not np.isfinite(alpha) or not (0.0 < alpha <= 1.0):
            raise ProtocolError("contrastive alpha must satisfy 0 < alpha <= 1")
        if not np.isfinite(beta) or beta < 0.0:
            raise ProtocolError("contrastive beta must be finite and non-negative")
        expert = np.asarray(expert_logits, dtype=np.float64)
        amateur = np.asarray(amateur_logits, dtype=np.float64)
        if expert.shape != amateur.shape:
            raise ProtocolError(
                f"expert/amateur logits shapes differ: {expert.shape} vs {amateur.shape}"
            )
        if expert.ndim == 1:
            expert_b = expert[None, :]
            amateur_b = amateur[None, :]
            squeeze = True
        elif expert.ndim == 2:
            expert_b = expert
            amateur_b = amateur
            squeeze = False
        else:
            raise ProtocolError("contrastive logits must be 1-D or 2-D (batch, vocab)")
        if not bool(np.all(np.isfinite(expert_b))) or not bool(
            np.all(np.isfinite(amateur_b))
        ):
            raise ProtocolError("contrastive logits must be finite")
        max_e = np.max(expert_b, axis=-1, keepdims=True)
        log_p_e = expert_b - max_e - np.log(
            np.sum(np.exp(expert_b - max_e), axis=-1, keepdims=True)
        )
        max_a = np.max(amateur_b, axis=-1, keepdims=True)
        log_p_a = amateur_b - max_a - np.log(
            np.sum(np.exp(amateur_b - max_a), axis=-1, keepdims=True)
        )
        p_e = np.exp(log_p_e)
        p_a = np.exp(log_p_a)
        plausible = p_e >= (alpha * p_a)
        if not bool(np.all(np.any(plausible, axis=-1))):
            raise ContrastivePlausibilityError(
                "plausibility constraint p_expert >= alpha * p_amateur removed every "
                "vocabulary token for at least one row"
            )
        scores = np.where(plausible, log_p_e - beta * log_p_a, -np.inf)
        with np.errstate(invalid="ignore"):
            scores = np.where(plausible, scores, -np.inf)
        return np.asarray(scores[0] if squeeze else scores, dtype=np.float64)

    def contrastive_paired_passes(
        self,
        expert: LogitSource,
        amateur: LogitSource,
        *,
        expert_token_ids: Sequence[int],
        amateur_token_ids: Sequence[int],
        alpha: float = 0.1,
        beta: float = 1.0,
    ) -> npt.NDArray[np.float64]:
        """Run real expert/amateur passes and compute the contrastive logits."""

        expert_logits = forward_next_token_logits(expert, expert_token_ids)
        amateur_logits = forward_next_token_logits(amateur, amateur_token_ids)
        return self.contrastive_logits(
            expert_logits, amateur_logits, alpha=alpha, beta=beta
        )


class ProtocolRegistry:
    """Small fail-closed registry of operation-gated protocol plugins."""

    def __init__(self) -> None:
        self._plugins: dict[ProtocolId, OperationGatedProtocol] = {}

    def register(self, plugin: OperationGatedProtocol) -> OperationGatedProtocol:
        """Register one plugin; duplicate protocol ids fail closed."""

        spec = getattr(plugin, "spec", None)
        if not isinstance(spec, ProtocolSpec):
            raise ProtocolRegistrationError(
                "protocol plugin must expose a ProtocolSpec as .spec"
            )
        if spec.protocol_id in self._plugins:
            raise ProtocolRegistrationError(
                f"protocol {spec.protocol_id.value!r} is already registered"
            )
        self._plugins[spec.protocol_id] = plugin
        return plugin

    def get(self, protocol_id: ProtocolId | str) -> OperationGatedProtocol:
        """Resolve a protocol plugin by id."""

        try:
            resolved = ProtocolId(protocol_id)
        except ValueError as exc:
            raise KeyError(f"unknown protocol id {protocol_id!r}") from exc
        plugin = self._plugins.get(resolved)
        if plugin is None:
            raise KeyError(f"protocol {resolved.value!r} is not registered")
        return plugin

    def list_specs(self) -> tuple[ProtocolSpec, ...]:
        """Every registered spec in deterministic protocol-id order."""

        return tuple(
            self._plugins[protocol_id].spec
            for protocol_id in ProtocolId
            if protocol_id in self._plugins
        )

    def gate(
        self, protocol_id: ProtocolId | str, request: ProtocolGateRequest
    ) -> ProtocolGateDecision:
        """Gate one registered protocol."""

        return self.get(protocol_id).gate(request)


def default_protocol_registry() -> ProtocolRegistry:
    """Registry containing all four M7·3 operation-gated protocols."""

    from pip_workbenches.decoder.speculative import SpeculativeDraftVerifyProtocol

    registry = ProtocolRegistry()
    registry.register(CFGConstrainedProtocol())
    registry.register(ClassifierFreeGuidanceProtocol())
    registry.register(ContrastiveDecodingProtocol())
    registry.register(SpeculativeDraftVerifyProtocol())
    return registry


__all__ = [
    "PROTOCOL_API_VERSION",
    "CFGConstrainedProtocol",
    "ClassifierFreeGuidanceProtocol",
    "ContrastiveDecodingProtocol",
    "ContrastivePlausibilityError",
    "OperationGatedProtocol",
    "ProtocolError",
    "ProtocolGateDecision",
    "ProtocolGateError",
    "ProtocolGateRequest",
    "ProtocolId",
    "ProtocolRegistrationError",
    "ProtocolRegistry",
    "ProtocolSpec",
    "default_protocol_registry",
]
