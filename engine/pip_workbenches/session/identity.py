"""Honest identity pinning and cross-model disclosure for research sessions (M5·3).

Every L4 research backend is pinned by exact backend, checkpoint, tokenizer,
template, dtype and quantization identity. A deterministic reference transformer
and a real local open-weight checkpoint are *different evidence classes* and are
never conflated. When a research view sits next to the everyday VLM,
:class:`CrossModelDisclosure` names both models and states explicitly that
inspecting or editing one model does not reveal the other model's hidden
internals.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.models.contracts import ModelIdentity
from pip_core.schemas import StrictModel

RESEARCH_IDENTITY_API_VERSION: Final = "m5.3.research-identity.v1"


class EvidenceClass(StrEnum):
    """What kind of evidence a research identity or artifact actually represents."""

    DETERMINISTIC_REFERENCE_TRANSFORMER = "deterministic_reference_transformer"
    """A small, fully local deterministic transformer implemented in NumPy.

    It is a real transformer with real logits/activations/gradients/KV caches,
    but it is **not** a pretrained model and its behaviour is never presented as
    pretrained open-weight or closed-model evidence.
    """

    REAL_OPEN_WEIGHT_LOCAL = "real_open_weight_local"
    """A locally-present open-weight checkpoint loaded by an actual runtime."""

    UNSUPPORTED = "unsupported"
    """No compatible runtime/checkpoint is available; no capability is claimed."""


class ResearchDtype(StrEnum):
    """Numeric dtype pinned in a research identity and cache binding."""

    FLOAT64 = "float64"
    FLOAT32 = "float32"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"

    @property
    def bits_per_element(self) -> int:
        """Nominal storage width in bits."""

        return {
            ResearchDtype.FLOAT64: 64,
            ResearchDtype.FLOAT32: 32,
            ResearchDtype.FLOAT16: 16,
            ResearchDtype.BFLOAT16: 16,
        }[self]

    @property
    def bytes_per_element(self) -> int:
        """Nominal storage width in bytes (fractional widths round up)."""

        return (self.bits_per_element + 7) // 8

    @property
    def numpy_dtype_name(self) -> str:
        """NumPy dtype name used by the reference transformer.

        ``bfloat16`` and ``float16`` are not computed directly by the NumPy
        reference backend; they are declared here so tolerances and budgets can
        still be expressed honestly for other runtimes.
        """

        if self is ResearchDtype.FLOAT64:
            return "float64"
        if self is ResearchDtype.FLOAT32:
            return "float32"
        if self is ResearchDtype.FLOAT16:
            return "float16"
        return "bfloat16"


HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"


class ResearchModelIdentity(StrictModel):
    """Exact identity of one research backend/checkpoint configuration.

    A capability probe report, KV-cache binding and artifact lineage are only
    meaningful for the exact identity they were produced against. Changing the
    checkpoint hash, tokenizer, chat template, dtype, quantization, or backend
    invalidates earlier capability claims and cached prefixes.
    """

    backend_id: str = Field(min_length=1, max_length=128)
    checkpoint_id: str = Field(min_length=1, max_length=200)
    checkpoint_revision: str = Field(min_length=1, max_length=128)
    checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    tokenizer_id: str = Field(min_length=1, max_length=128)
    chat_template_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    dtype: ResearchDtype
    quantization: str | None = Field(default=None, max_length=64)
    seed_determinism_limit: str = Field(min_length=1, max_length=600)
    evidence_class: EvidenceClass
    everyday_vlm_identity: ModelIdentity | None = None

    @property
    def everyday_vlm(self) -> ModelIdentity | None:
        """Alias for :attr:`everyday_vlm_identity` used by disclosure helpers."""

        return self.everyday_vlm_identity

    @property
    def registry_key(self) -> str:
        """Stable key scoping capability reports to this exact identity."""

        return (
            f"{self.backend_id}:{self.checkpoint_id}@{self.checkpoint_revision}"
            f"::{self.dtype.value}::{self.checkpoint_hash[:16]}"
        )

    @property
    def is_reference_transformer(self) -> bool:
        """True only for the deterministic reference transformer evidence class."""

        return self.evidence_class is EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER

    @property
    def is_real_open_weight(self) -> bool:
        """True only for a real local open-weight checkpoint evidence class."""

        return self.evidence_class is EvidenceClass.REAL_OPEN_WEIGHT_LOCAL

    @property
    def label(self) -> str:
        """Human-readable identity label naming both model and runtime."""

        return (
            f"{self.checkpoint_id}@{self.checkpoint_revision} "
            f"[{self.backend_id}, {self.dtype.value}]"
        )

    def matches_checkpoint(self, other: ResearchModelIdentity) -> bool:
        """True when both identities pin the same model weights and runtime."""

        return (
            self.backend_id == other.backend_id
            and self.checkpoint_hash == other.checkpoint_hash
            and self.tokenizer_id == other.tokenizer_id
            and self.chat_template_hash == other.chat_template_hash
            and self.dtype is other.dtype
            and self.quantization == other.quantization
        )


class CrossModelDisclosure(StrictModel):
    """Explicit two-model notice required wherever models are compared.

    Inspecting or editing the research model never reveals the everyday VLM's
    hidden internals, and vice versa. The notice names both models rather than
    allowing a generic "model internals" claim.
    """

    research_model: str = Field(min_length=1, max_length=400)
    everyday_model: str = Field(min_length=1, max_length=400)
    statement: str = Field(min_length=1, max_length=1_200)
    research_identity: ResearchModelIdentity
    everyday_vlm: ModelIdentity | None = None
    reveals_hidden_internals: Literal[False] = False
    cross_model_claim_allowed: Literal[False] = False

    @model_validator(mode="after")
    def _both_models_are_named(self) -> Self:
        if self.research_model not in self.statement:
            raise ValueError("disclosure statement must name the research model")
        if self.everyday_model not in self.statement:
            raise ValueError("disclosure statement must name the everyday model")
        if "does not reveal" not in self.statement:
            raise ValueError(
                "disclosure statement must state that one model does not reveal "
                "the other's hidden internals"
            )
        return self

    @classmethod
    def between(
        cls,
        research_identity: ResearchModelIdentity,
        everyday_vlm: ModelIdentity | None = None,
    ) -> CrossModelDisclosure:
        """Build a disclosure that explicitly names both models."""

        research_label = (
            f"research model {research_identity.label} "
            f"({research_identity.evidence_class.value})"
        )
        if everyday_vlm is None:
            everyday_label = "everyday VLM (no identity pinned in this session)"
        else:
            everyday_label = (
                f"everyday VLM {everyday_vlm.adapter_id} "
                f"[{everyday_vlm.backend_id}:{everyday_vlm.checkpoint_id}"
                f"@{everyday_vlm.checkpoint_revision}, {everyday_vlm.dtype.value}]"
            )
        statement = (
            f"Inspecting or editing {research_label} exposes only that model's own "
            f"weights, activations, logits and KV cache. It does not reveal "
            f"{everyday_label}'s hidden internals, and results measured on "
            f"{research_label} are never evidence about {everyday_label}."
        )
        return cls(
            research_model=research_label,
            everyday_model=everyday_label,
            statement=statement,
            research_identity=research_identity,
            everyday_vlm=everyday_vlm,
        )

    def descriptor(self) -> dict[str, object]:
        """JSON-safe descriptor recorded alongside cross-model comparisons."""

        return {
            "api_version": RESEARCH_IDENTITY_API_VERSION,
            "research_model": self.research_model,
            "everyday_model": self.everyday_model,
            "statement": self.statement,
            "reveals_hidden_internals": self.reveals_hidden_internals,
            "cross_model_claim_allowed": self.cross_model_claim_allowed,
            "research_identity": self.research_identity.model_dump(mode="json"),
            "everyday_vlm": (
                self.everyday_vlm.model_dump(mode="json")
                if self.everyday_vlm is not None
                else None
            ),
        }


__all__ = [
    "HEX_SHA256_PATTERN",
    "RESEARCH_IDENTITY_API_VERSION",
    "CrossModelDisclosure",
    "EvidenceClass",
    "ResearchDtype",
    "ResearchModelIdentity",
]
