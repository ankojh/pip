"""Reinitialized scratch architecture topology sandbox (M7·4).

Shape-changing head/layer/width/activation/GQA-kv-head topology edits are
confined strictly to newly reinitialized scratch models. Attempting them on a
pretrained or base checkpoint raises
:class:`PretrainedTopologyEditForbiddenError`. Valid scratch creations validate
their shapes, run the M5·3 :class:`ResearchResourcePreflight` caps before any
weight allocation, honor cooperative cancellation and support clean atomic
discard leaving zero residual files or active profile mutations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Never, Self, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.network_extensions.errors import (
    PretrainedTopologyEditForbiddenError,
    TopologySandboxCancelledError,
    TopologySandboxError,
)
from pip_workbenches.network_extensions.registry import SCRATCH_ONLY_TOPOLOGY_BADGE
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.preflight import (
    ResearchResourceEnvelope,
    ResearchResourcePreflight,
    ResearchResourceRequest,
    TrainingMode,
    default_research_envelope,
)
from pip_workbenches.session.reference_backend import (
    FloatArray,
    ReferenceTransformer,
    weights_digest,
)

TOPOLOGY_SANDBOX_API_VERSION: Final = "m7.4.topology-sandbox.v1"
SCRATCH_EVIDENCE_CLASS: Final = "scratch_reinitialized"
_SCRATCH_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}$")


class ScratchActivation(StrEnum):
    """Activation functions available to freshly initialized scratch topologies."""

    GELU = "gelu"
    SWIGLU = "swiglu"
    RELU = "relu"


class TopologySpec(StrictModel):
    """Validated architecture shape for a newly reinitialized scratch model."""

    vocab_size: int = Field(default=262, ge=16, le=4_096)
    d_model: int = Field(default=16, ge=8, le=512)
    n_layers: int = Field(default=2, ge=1, le=16)
    n_heads: int = Field(default=2, ge=1, le=32)
    d_ff: int = Field(default=24, ge=8, le=4_096)
    max_seq_len: int = Field(default=128, ge=4, le=4_096)
    activation: ScratchActivation = ScratchActivation.GELU
    kv_head_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    dtype: ResearchDtype = ResearchDtype.FLOAT64
    init_scale: float = Field(default=0.1, gt=0.0, le=1.0)
    layer_norm_eps: float = Field(default=1e-5, gt=0.0, le=1e-2)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _topology_shapes_are_valid(self) -> Self:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_model // self.n_heads < 8:
            raise ValueError("head_dim must be >= 8 to satisfy M5·3 preflight constraints")
        ratio_heads = self.n_heads * self.kv_head_ratio
        rounded = round(ratio_heads)
        if rounded < 1 or abs(ratio_heads - rounded) > 1e-9:
            raise ValueError(
                "n_heads * kv_head_ratio must be a positive integer number of KV heads"
            )
        if self.n_heads % rounded != 0:
            raise ValueError("n_heads must be divisible by derived n_kv_heads")
        if self.dtype not in {ResearchDtype.FLOAT64, ResearchDtype.FLOAT32}:
            raise ValueError("scratch NumPy transformer computes in float64 or float32 only")
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_kv_heads(self) -> int:
        return round(self.n_heads * self.kv_head_ratio)

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def np_dtype(self) -> np.dtype[Any]:
        return np.dtype(self.dtype.numpy_dtype_name)

    @property
    def profile_key(self) -> str:
        return json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(mode="json"),
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
            "profile_key": self.profile_key,
        }


class TopologyEditRequest(StrictModel):
    """Optional shape/channel edits requested for a *scratch* topology."""

    n_heads: int | None = Field(default=None, ge=1, le=32)
    n_layers: int | None = Field(default=None, ge=1, le=16)
    d_model: int | None = Field(default=None, ge=8, le=512)
    d_ff: int | None = Field(default=None, ge=8, le=4_096)
    activation: ScratchActivation | None = None
    kv_head_ratio: float | None = Field(default=None, gt=0.0, le=1.0)

    def requested_fields(self) -> tuple[str, ...]:
        fields = self.model_dump(exclude_none=True)
        return tuple(sorted(str(key) for key in fields))

    def changed_fields(self, base_spec: TopologySpec) -> tuple[str, ...]:
        changes: list[str] = []
        for field_name in self.requested_fields():
            requested = getattr(self, field_name)
            if requested != getattr(base_spec, field_name):
                changes.append(field_name)
        return tuple(changes)

    def apply_to(
        self, base_spec: TopologySpec, *, seed_override: int | None = None
    ) -> TopologySpec:
        overrides: dict[str, Any] = {}
        for field_name in self.requested_fields():
            value = getattr(self, field_name)
            if field_name == "activation" and not isinstance(
                value, ScratchActivation
            ):
                value = ScratchActivation(str(value))
            overrides[field_name] = value
        if seed_override is not None:
            overrides["seed"] = int(seed_override)
        payload: dict[str, Any] = {
            name: getattr(base_spec, name) for name in TopologySpec.model_fields
        }
        payload.update(overrides)
        return TopologySpec(**payload)


def scratch_parameter_count(spec: TopologySpec) -> int:
    """Exact parameter count allocated by :class:`ScratchTransformer` for ``spec``."""

    d = spec.d_model
    count = spec.vocab_size * d + spec.max_seq_len * d
    per_layer = 2 * d + 2 * d  # two layer norms
    per_layer += d * d + 2 * d * spec.kv_dim + d * d  # attention projections
    if spec.activation is ScratchActivation.SWIGLU:
        per_layer += 3 * d * spec.d_ff
    else:
        per_layer += 2 * d * spec.d_ff
    count += spec.n_layers * per_layer
    count += 2 * d + d * spec.vocab_size  # final layer norm + LM head
    return int(count)


def _layernorm(x: FloatArray, weight: FloatArray, bias: FloatArray, eps: float) -> FloatArray:
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + eps)
    return cast(FloatArray, (centered * inv_std * weight + bias).astype(x.dtype, copy=False))


def _gelu(x: FloatArray) -> FloatArray:
    c = np.sqrt(2.0 / np.pi)
    inner = c * (x + 0.044715 * x * x * x)
    return cast(FloatArray, (0.5 * x * (1.0 + np.tanh(inner))).astype(x.dtype, copy=False))


def _silu(x: FloatArray) -> FloatArray:
    sigmoid = 1.0 / (1.0 + np.exp(-x))
    return cast(FloatArray, (x * sigmoid).astype(x.dtype, copy=False))


def _masked_softmax(scores: FloatArray, mask: npt.NDArray[np.bool_]) -> FloatArray:
    masked = np.where(mask, scores, -np.inf)
    max_scores = np.max(masked, axis=-1, keepdims=True)
    shifted = masked - max_scores
    exp_scores = np.where(mask, np.exp(np.where(mask, shifted, 0.0)), 0.0)
    denom = np.sum(exp_scores, axis=-1, keepdims=True)
    return cast(FloatArray, (exp_scores / denom).astype(scores.dtype, copy=False))


@dataclass(frozen=True)
class ScratchForwardResult:
    """Real forward result for a freshly initialized scratch model."""

    token_ids: tuple[int, ...]
    logits: FloatArray
    weights_sha256: str
    topology_profile: str
    evidence_class: str = SCRATCH_EVIDENCE_CLASS
    topology_badge: str = SCRATCH_ONLY_TOPOLOGY_BADGE


class ScratchTransformer:
    """Real NumPy transformer supporting GELU/SwiGLU/ReLU and GQA KV-head ratios."""

    def __init__(
        self,
        spec: TopologySpec | None = None,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._spec = spec if spec is not None else TopologySpec()
        self._stop_event = stop_event
        self._check_cancelled()
        self._np_dtype = self._spec.np_dtype
        self._params = self._initial_parameters()
        self._check_cancelled()

    @property
    def spec(self) -> TopologySpec:
        return self._spec

    @property
    def parameters(self) -> dict[str, FloatArray]:
        return {key: np.array(value, copy=True) for key, value in self._params.items()}

    @property
    def weights_sha256(self) -> str:
        return weights_digest(self._params)

    @property
    def parameter_count(self) -> int:
        return int(sum(int(value.size) for value in self._params.values()))

    def _check_cancelled(self) -> None:
        if self._stop_event is not None and self._stop_event.is_set():
            raise TopologySandboxCancelledError(
                "scratch topology initialization cancelled cooperatively before completion"
            )

    def _initial_parameters(self) -> dict[str, FloatArray]:
        spec = self._spec
        dtype = self._np_dtype
        rng = np.random.default_rng(spec.seed)
        init = spec.init_scale

        def normal(shape: tuple[int, ...]) -> FloatArray:
            return cast(
                FloatArray, rng.normal(0.0, init, size=shape).astype(dtype, copy=False)
            )

        params: dict[str, FloatArray] = {}
        params["wte"] = normal((spec.vocab_size, spec.d_model))
        params["wpe"] = normal((spec.max_seq_len, spec.d_model))
        self._check_cancelled()
        for layer in range(spec.n_layers):
            self._check_cancelled()
            prefix = f"blocks.{layer}"
            params[f"{prefix}.ln1.weight"] = np.ones(spec.d_model, dtype=dtype)
            params[f"{prefix}.ln1.bias"] = np.zeros(spec.d_model, dtype=dtype)
            params[f"{prefix}.attn.w_q"] = normal((spec.d_model, spec.d_model))
            params[f"{prefix}.attn.w_k"] = normal((spec.d_model, spec.kv_dim))
            params[f"{prefix}.attn.w_v"] = normal((spec.d_model, spec.kv_dim))
            params[f"{prefix}.attn.w_o"] = normal((spec.d_model, spec.d_model))
            params[f"{prefix}.ln2.weight"] = np.ones(spec.d_model, dtype=dtype)
            params[f"{prefix}.ln2.bias"] = np.zeros(spec.d_model, dtype=dtype)
            if spec.activation is ScratchActivation.SWIGLU:
                params[f"{prefix}.mlp.gate"] = normal((spec.d_model, spec.d_ff))
                params[f"{prefix}.mlp.up"] = normal((spec.d_model, spec.d_ff))
                params[f"{prefix}.mlp.down"] = normal((spec.d_ff, spec.d_model))
            else:
                params[f"{prefix}.mlp.fc1"] = normal((spec.d_model, spec.d_ff))
                params[f"{prefix}.mlp.fc2"] = normal((spec.d_ff, spec.d_model))
        params["ln_final.weight"] = np.ones(spec.d_model, dtype=dtype)
        params["ln_final.bias"] = np.zeros(spec.d_model, dtype=dtype)
        params["lm_head.weight"] = normal((spec.d_model, spec.vocab_size))
        return params

    def _mlp(self, prefix: str, ln2_out: FloatArray) -> FloatArray:
        spec = self._spec
        dtype = self._np_dtype
        if spec.activation is ScratchActivation.SWIGLU:
            gate = cast(
                FloatArray,
                (
                    ln2_out @ np.asarray(self._params[f"{prefix}.mlp.gate"], dtype=dtype)
                ).astype(dtype, copy=False),
            )
            up = cast(
                FloatArray,
                (ln2_out @ np.asarray(self._params[f"{prefix}.mlp.up"], dtype=dtype)).astype(
                    dtype, copy=False
                ),
            )
            hidden = cast(FloatArray, (_silu(gate) * up).astype(dtype, copy=False))
            return cast(
                FloatArray,
                (
                    hidden @ np.asarray(self._params[f"{prefix}.mlp.down"], dtype=dtype)
                ).astype(dtype, copy=False),
            )
        fc1 = cast(
            FloatArray,
            (ln2_out @ np.asarray(self._params[f"{prefix}.mlp.fc1"], dtype=dtype)).astype(
                dtype, copy=False
            ),
        )
        if spec.activation is ScratchActivation.GELU:
            hidden = _gelu(fc1)
        else:
            hidden = cast(FloatArray, np.maximum(fc1, 0.0))
        return cast(
            FloatArray,
            (
                hidden @ np.asarray(self._params[f"{prefix}.mlp.fc2"], dtype=dtype)
            ).astype(dtype, copy=False),
        )

    def forward_logits(self, token_ids: Sequence[int]) -> FloatArray:
        """Run a real causal transformer forward pass and return raw logits."""

        spec = self._spec
        dtype = self._np_dtype
        ids = tuple(int(token) for token in token_ids)
        if not ids:
            raise TopologySandboxError("token_ids must be non-empty")
        if len(ids) > spec.max_seq_len:
            raise TopologySandboxError(
                f"sequence length {len(ids)} exceeds scratch max_seq_len {spec.max_seq_len}"
            )
        if any(token < 0 or token >= spec.vocab_size for token in ids):
            raise TopologySandboxError("token id outside scratch vocabulary")
        seq_len = len(ids)
        id_array = np.asarray([ids], dtype=np.int64)
        position_array = np.asarray(range(seq_len), dtype=np.int64)
        h = cast(
            FloatArray,
            (
                np.asarray(self._params["wte"], dtype=dtype)[id_array]
                + np.asarray(self._params["wpe"], dtype=dtype)[position_array][None, :, :]
            ).astype(dtype, copy=False),
        )
        causal = np.zeros((seq_len, seq_len), dtype=np.bool_)
        for query in range(seq_len):
            for key in range(seq_len):
                causal[query, key] = key <= query
        group = spec.n_heads // spec.n_kv_heads
        for layer in range(spec.n_layers):
            prefix = f"blocks.{layer}"
            resid_pre = h
            ln1_out = _layernorm(
                resid_pre,
                np.asarray(self._params[f"{prefix}.ln1.weight"], dtype=dtype),
                np.asarray(self._params[f"{prefix}.ln1.bias"], dtype=dtype),
                spec.layer_norm_eps,
            )
            q = (
                ln1_out @ np.asarray(self._params[f"{prefix}.attn.w_q"], dtype=dtype)
            ).reshape(1, seq_len, spec.n_heads, spec.head_dim).transpose(0, 2, 1, 3)
            k = (
                ln1_out @ np.asarray(self._params[f"{prefix}.attn.w_k"], dtype=dtype)
            ).reshape(1, seq_len, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            v = (
                ln1_out @ np.asarray(self._params[f"{prefix}.attn.w_v"], dtype=dtype)
            ).reshape(1, seq_len, spec.n_kv_heads, spec.head_dim).transpose(0, 2, 1, 3)
            if group > 1:
                k = np.repeat(k, group, axis=1)
                v = np.repeat(v, group, axis=1)
            scores = np.einsum("bhqd,bhkd->bhqk", q, k) / np.sqrt(float(spec.head_dim))
            pattern = _masked_softmax(
                cast(FloatArray, scores), causal[None, None, :, :]
            )
            attn_heads = np.einsum("bhqk,bhkd->bhqd", pattern, v)
            attn_concat = attn_heads.transpose(0, 2, 1, 3).reshape(
                1, seq_len, spec.d_model
            )
            attn_out = cast(
                FloatArray,
                (
                    attn_concat
                    @ np.asarray(self._params[f"{prefix}.attn.w_o"], dtype=dtype)
                ).astype(dtype, copy=False),
            )
            resid_mid = cast(FloatArray, (resid_pre + attn_out).astype(dtype, copy=False))
            ln2_out = _layernorm(
                resid_mid,
                np.asarray(self._params[f"{prefix}.ln2.weight"], dtype=dtype),
                np.asarray(self._params[f"{prefix}.ln2.bias"], dtype=dtype),
                spec.layer_norm_eps,
            )
            mlp_out = self._mlp(prefix, ln2_out)
            h = cast(FloatArray, (resid_mid + mlp_out).astype(dtype, copy=False))
        final_out = _layernorm(
            h,
            np.asarray(self._params["ln_final.weight"], dtype=dtype),
            np.asarray(self._params["ln_final.bias"], dtype=dtype),
            spec.layer_norm_eps,
        )
        logits = cast(
            FloatArray,
            (
                final_out @ np.asarray(self._params["lm_head.weight"], dtype=dtype)
            ).astype(dtype, copy=False),
        )
        return logits

    def forward(self, token_ids: Sequence[int]) -> ScratchForwardResult:
        logits = self.forward_logits(token_ids)
        return ScratchForwardResult(
            token_ids=tuple(int(token) for token in token_ids),
            logits=logits,
            weights_sha256=self.weights_sha256,
            topology_profile=self._spec.profile_key,
        )


class ScratchDiscardReport(StrictModel):
    """Clean atomic discard evidence for one scratch topology artifact."""

    api_version: str = TOPOLOGY_SANDBOX_API_VERSION
    artifact_id: str
    discarded: bool
    removed_file_count: int = Field(ge=0)
    residual_files: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    profile_mutations_remaining: int = Field(ge=0)
    live_profile_mutated: bool = False
    detail: str = Field(min_length=1, max_length=600)

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class ScratchModelArtifact:
    """Handle to a freshly initialized scratch topology model (discardable)."""

    def __init__(
        self,
        *,
        artifact_id: str,
        spec: TopologySpec,
        model: ScratchTransformer,
        artifact_dir: Path | None,
    ) -> None:
        self._artifact_id = artifact_id
        self._spec = spec
        self._model = model
        self._artifact_dir = artifact_dir
        self._discarded = False

    @property
    def artifact_id(self) -> str:
        return self._artifact_id

    @property
    def spec(self) -> TopologySpec:
        return self._spec

    @property
    def model(self) -> ScratchTransformer:
        return self._model

    @property
    def artifact_dir(self) -> Path | None:
        return self._artifact_dir

    @property
    def persisted(self) -> bool:
        return self._artifact_dir is not None

    @property
    def discarded(self) -> bool:
        return self._discarded

    @property
    def weights_sha256(self) -> str:
        return self._model.weights_sha256

    @property
    def parameter_count(self) -> int:
        return self._model.parameter_count

    @property
    def evidence_class(self) -> str:
        return SCRATCH_EVIDENCE_CLASS

    @property
    def topology_badge(self) -> str:
        return SCRATCH_ONLY_TOPOLOGY_BADGE

    @property
    def profile_mutations(self) -> tuple[str, ...]:
        return ()

    def _require_active(self) -> None:
        if self._discarded:
            raise TopologySandboxError(
                f"scratch artifact {self._artifact_id!r} has been discarded",
                reason_code="artifact_discarded",
            )

    def logits(self, token_ids: Sequence[int]) -> FloatArray:
        self._require_active()
        return self._model.forward_logits(token_ids)

    def forward(self, token_ids: Sequence[int]) -> ScratchForwardResult:
        self._require_active()
        return self._model.forward(token_ids)

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": TOPOLOGY_SANDBOX_API_VERSION,
            "artifact_id": self._artifact_id,
            "evidence_class": self.evidence_class,
            "topology_badge": self.topology_badge,
            "spec": self._spec.descriptor(),
            "parameter_count": self.parameter_count,
            "weights_sha256": self.weights_sha256,
            "persisted": self.persisted,
            "discarded": self._discarded,
            "profile_mutations": list(self.profile_mutations),
            "live_profile_mutated": False,
        }

    def discard(self) -> ScratchDiscardReport:
        if self._discarded:
            return ScratchDiscardReport(
                artifact_id=self._artifact_id,
                discarded=True,
                removed_file_count=0,
                residual_files=(),
                profile_mutations_remaining=0,
                live_profile_mutated=False,
                detail=f"scratch artifact {self._artifact_id!r} was already discarded",
            )
        removed = 0
        if self._artifact_dir is not None and self._artifact_dir.exists():
            for path in sorted(self._artifact_dir.rglob("*")):
                if path.is_file():
                    removed += 1
            shutil.rmtree(self._artifact_dir)
        self._discarded = True
        residual: tuple[str, ...] = ()
        if self._artifact_dir is not None and self._artifact_dir.exists():
            residual = tuple(
                str(path.relative_to(self._artifact_dir))
                for path in sorted(self._artifact_dir.rglob("*"))
            )
        return ScratchDiscardReport(
            artifact_id=self._artifact_id,
            discarded=True,
            removed_file_count=removed,
            residual_files=residual,
            profile_mutations_remaining=0,
            live_profile_mutated=False,
            detail=(
                f"scratch artifact {self._artifact_id!r} discarded; removed "
                f"{removed} files, residual_files={len(residual)}, "
                "live profile mutations=0"
            ),
        )

    def __enter__(self) -> ScratchModelArtifact:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.discard()


class ScratchTopologySandbox:
    """Allocation-capped scratch topology sandbox with atomic discard."""

    def __init__(
        self,
        *,
        envelope: ResearchResourceEnvelope | None = None,
        scratch_root: Path | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._envelope = (
            envelope if envelope is not None else default_research_envelope()
        )
        self._scratch_root = scratch_root
        self._stop_event = stop_event
        self._artifacts: dict[str, ScratchModelArtifact] = {}
        self._counter = 0
        self._profile_mutations: tuple[str, ...] = ()

    @property
    def envelope(self) -> ResearchResourceEnvelope:
        return self._envelope

    @property
    def scratch_root(self) -> Path | None:
        return self._scratch_root

    @property
    def active_profile_mutations(self) -> tuple[str, ...]:
        return self._profile_mutations

    @property
    def live_profile_mutated(self) -> bool:
        return bool(self._profile_mutations)

    def active_artifacts(self) -> tuple[ScratchModelArtifact, ...]:
        return tuple(
            sorted(self._artifacts.values(), key=lambda item: item.artifact_id)
        )

    def residual_files(self) -> tuple[str, ...]:
        if self._scratch_root is None or not self._scratch_root.exists():
            return ()
        return tuple(
            str(path.relative_to(self._scratch_root))
            for path in sorted(self._scratch_root.rglob("*"))
        )

    def _check_cancelled(self, extra: threading.Event | None = None) -> None:
        for event in (self._stop_event, extra):
            if event is not None and event.is_set():
                raise TopologySandboxCancelledError(
                    "scratch topology sandbox cancelled cooperatively"
                )

    @staticmethod
    def _is_pretrained_or_base(source: object) -> bool:
        if isinstance(source, ReferenceTransformer):
            return True
        if hasattr(source, "backend") and hasattr(source, "identity"):
            return True
        if bool(getattr(source, "is_pretrained", False)):
            return True
        evidence = getattr(source, "evidence_class", None)
        if evidence in {
            "deterministic_reference_transformer",
            "deterministic_reference_moe",
            "real_open_weight_local",
        }:
            return True
        return bool(
            getattr(source, "config", None) is not None
            and hasattr(source, "base_weights_sha256")
        )

    def edit_pretrained_topology(
        self, source: object, request: TopologyEditRequest
    ) -> Never:
        """Always reject shape-changing topology edits on pretrained/base checkpoints."""

        if not isinstance(request, TopologyEditRequest):
            raise TopologySandboxError("request must be a TopologyEditRequest")
        fields = request.requested_fields()
        if not fields:
            raise TopologySandboxError(
                "topology edit request changes no fields",
                reason_code="empty_topology_edit",
            )
        if self._is_pretrained_or_base(source):
            raise PretrainedTopologyEditForbiddenError(
                "shape-changing topology edits are confined strictly to newly "
                "reinitialized scratch models; pretrained/base checkpoints cannot be "
                f"edited with fields {list(fields)}",
                details={"source_type": type(source).__name__, "requested_fields": list(fields)},
            )
        raise PretrainedTopologyEditForbiddenError(
            "topology edits must create a newly reinitialized scratch model through "
            "create_scratch(...); editing an existing model object in place is forbidden",
            details={"source_type": type(source).__name__, "requested_fields": list(fields)},
        )

    def _atomic_persist(
        self,
        *,
        artifact_id: str,
        spec: TopologySpec,
        model: ScratchTransformer,
        extra_stop: threading.Event | None,
    ) -> Path:
        if self._scratch_root is None:
            raise TopologySandboxError(
                "persist requires scratch_root to be configured",
                reason_code="missing_scratch_root",
            )
        self._scratch_root.mkdir(parents=True, exist_ok=True)
        final_dir = self._scratch_root / artifact_id
        if final_dir.exists():
            raise TopologySandboxError(
                f"scratch artifact path {final_dir} already exists",
                reason_code="artifact_path_exists",
            )
        temp_dir = Path(
            tempfile.mkdtemp(prefix=f".tmp-{artifact_id}-", dir=str(self._scratch_root))
        )
        try:
            self._check_cancelled(extra_stop)
            manifest = {
                "api_version": TOPOLOGY_SANDBOX_API_VERSION,
                "artifact_id": artifact_id,
                "evidence_class": SCRATCH_EVIDENCE_CLASS,
                "topology_badge": SCRATCH_ONLY_TOPOLOGY_BADGE,
                "spec": spec.descriptor(),
                "parameter_count": model.parameter_count,
                "weights_sha256": model.weights_sha256,
                "live_profile_mutated": False,
            }
            (temp_dir / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8"
            )
            with (temp_dir / "weights.npz").open("wb") as handle:
                params: dict[str, Any] = dict(model.parameters)
                np.savez(handle, allow_pickle=False, **params)
            self._check_cancelled(extra_stop)
            os.replace(temp_dir, final_dir)
            return final_dir
        except Exception:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise

    def create_scratch(
        self,
        *,
        base_spec: TopologySpec | None = None,
        request: TopologyEditRequest | None = None,
        scratch_id: str | None = None,
        seed: int | None = None,
        persist: bool | None = None,
        stop_event: threading.Event | None = None,
    ) -> ScratchModelArtifact:
        """Validate, preflight, allocate and register a freshly initialized scratch model."""

        self._check_cancelled(stop_event)
        base = base_spec if base_spec is not None else TopologySpec()
        if request is not None:
            spec = request.apply_to(base, seed_override=seed)
        else:
            payload: dict[str, Any] = {
                name: getattr(base, name) for name in TopologySpec.model_fields
            }
            if seed is not None:
                payload["seed"] = int(seed)
            spec = TopologySpec(**payload)
        self._check_cancelled(stop_event)
        parameter_count = scratch_parameter_count(spec)
        resource_request = ResearchResourceRequest(
            envelope=self._envelope,
            model_parameters=max(1, parameter_count),
            layers=spec.n_layers,
            kv_heads=spec.n_kv_heads,
            head_dim=spec.head_dim,
            hidden_size=spec.d_model,
            vocab_size=spec.vocab_size,
            context_len=spec.max_seq_len,
            dtype=spec.dtype,
            training_mode=TrainingMode.INFERENCE,
        )
        ResearchResourcePreflight(resource_request).preflight()
        self._check_cancelled(stop_event)
        model = ScratchTransformer(spec, stop_event=stop_event or self._stop_event)
        self._check_cancelled(stop_event)
        self._counter += 1
        if scratch_id is None:
            profile_digest = hashlib.sha256(spec.profile_key.encode("utf-8")).hexdigest()
            resolved_id = f"scratch-{profile_digest[:10]}-{self._counter:04d}"
        else:
            resolved_id = scratch_id
        if not _SCRATCH_ID_PATTERN.match(resolved_id):
            raise TopologySandboxError(
                f"scratch_id {resolved_id!r} must match {_SCRATCH_ID_PATTERN.pattern}",
                reason_code="invalid_scratch_id",
            )
        if resolved_id in self._artifacts:
            raise TopologySandboxError(
                f"scratch artifact {resolved_id!r} is already active",
                reason_code="duplicate_scratch_id",
            )
        should_persist = (
            self._scratch_root is not None if persist is None else bool(persist)
        )
        artifact_dir: Path | None = None
        if should_persist:
            try:
                artifact_dir = self._atomic_persist(
                    artifact_id=resolved_id,
                    spec=spec,
                    model=model,
                    extra_stop=stop_event,
                )
            except TopologySandboxCancelledError:
                raise
            except Exception:
                raise
        self._check_cancelled(stop_event)
        if artifact_dir is not None and self._scratch_root is not None:
            # A cancellation arriving after atomic rename must not leave files behind.
            try:
                self._check_cancelled(stop_event)
            except TopologySandboxCancelledError:
                shutil.rmtree(artifact_dir, ignore_errors=True)
                raise
        artifact = ScratchModelArtifact(
            artifact_id=resolved_id,
            spec=spec,
            model=model,
            artifact_dir=artifact_dir,
        )
        self._artifacts[resolved_id] = artifact
        return artifact

    def create_scratch_model(
        self,
        *,
        base_spec: TopologySpec | None = None,
        request: TopologyEditRequest | None = None,
        scratch_id: str | None = None,
        seed: int | None = None,
        persist: bool | None = None,
        stop_event: threading.Event | None = None,
    ) -> ScratchModelArtifact:
        """Alias for :meth:`create_scratch` emphasizing newly reinitialized scratch models."""

        return self.create_scratch(
            base_spec=base_spec,
            request=request,
            scratch_id=scratch_id,
            seed=seed,
            persist=persist,
            stop_event=stop_event,
        )

    def discard(self, artifact_or_id: ScratchModelArtifact | str) -> ScratchDiscardReport:
        artifact_id = (
            artifact_or_id.artifact_id
            if isinstance(artifact_or_id, ScratchModelArtifact)
            else str(artifact_or_id)
        )
        artifact = self._artifacts.get(artifact_id)
        if artifact is None:
            raise TopologySandboxError(
                f"scratch artifact {artifact_id!r} is not active in this sandbox",
                reason_code="artifact_not_found",
            )
        report = artifact.discard()
        del self._artifacts[artifact_id]
        return report

    def discard_all(self) -> tuple[ScratchDiscardReport, ...]:
        reports = [
            self.discard(artifact_id)
            for artifact_id in sorted(self._artifacts)
        ]
        return tuple(reports)


__all__ = [
    "SCRATCH_EVIDENCE_CLASS",
    "SCRATCH_ONLY_TOPOLOGY_BADGE",
    "TOPOLOGY_SANDBOX_API_VERSION",
    "PretrainedTopologyEditForbiddenError",
    "ScratchActivation",
    "ScratchDiscardReport",
    "ScratchForwardResult",
    "ScratchModelArtifact",
    "ScratchTopologySandbox",
    "ScratchTransformer",
    "TopologyEditRequest",
    "TopologySpec",
    "scratch_parameter_count",
]
