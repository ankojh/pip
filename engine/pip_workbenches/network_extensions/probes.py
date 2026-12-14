"""Tuned-lens and SAE feature probe extensions (M7·4).

A tuned lens is only produced from a SHA-256 checkpoint-bound affine
:class:`TunedLensAsset` or an explicit sandbox probe-training job. The M7·1
baseline logit lens is never silently relabeled as a tuned lens. SAE feature
probes require a matching checkpoint/layer :class:`SAEAsset`; when none exists
the exact visible state is ``Unavailable for this checkpoint — no compatible SAE
asset``. When a compatible reference/sandbox asset is registered, the lab
supports feature encoding, sparsity inspection, feature clamping/ablation and
baseline restoration parity on isolated per-forward edits.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    CaptureBudgetSnapshot,
    CaptureRecord,
    capture_forward,
)
from pip_workbenches.llm_internals.logit_lens import LensTokenProbability
from pip_workbenches.llm_internals.model_math import (
    layernorm_forward,
    resolve_answer_position,
    softmax_rows,
)
from pip_workbenches.network_extensions.errors import (
    AssetCompatibilityError,
    ProbeTrainingCancelledError,
    ProbeTrainingError,
)
from pip_workbenches.network_extensions.registry import (
    NO_COMPATIBLE_SAE_STATE,
    AssetKind,
    AssetRegistry,
    ExtensionKind,
    UnavailableExtensionState,
)
from pip_workbenches.session.identity import HEX_SHA256_PATTERN
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.preflight import (
    ResearchResourceEnvelope,
    ResearchResourcePreflight,
    ResearchResourceRequest,
    TrainingMode,
    default_research_envelope,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    FloatArray,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSession

PROBES_API_VERSION: Final = "m7.4.probes.v1"
ABSOLUTE_MAX_PROBE_TRAINING_STEPS: Final = 500
DEFAULT_PROBE_TRAINING_STEPS: Final = 24
DEFAULT_PROBE_TRAINING_ENVELOPE: Final = default_research_envelope()
DEFAULT_TRAINING_CORPUS: Final = (
    (1, 2, 3, 4, 5, 6, 7, 8),
    (9, 10, 11, 12, 13, 14),
    (65, 66, 67, 68, 69, 70, 71, 72),
)
PROBE_TRAINING_BANDWIDTH_NOTE: Final = (
    "tuned-lens probe-training jobs are explicit, capped sandbox jobs on the "
    "deterministic reference transformer; they never train on pretrained weights "
    "and never mutate base checkpoint parameters"
)


def _array_sha256(hasher: Any, name: str, array: npt.NDArray[Any]) -> None:
    contiguous = np.ascontiguousarray(array)
    hasher.update(name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(contiguous.dtype).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(str(tuple(int(dim) for dim in contiguous.shape)).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(contiguous.tobytes())


def _metadata_sha256(metadata: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _check_metadata(
    *,
    asset_kind: AssetKind,
    checkpoint_hash: str,
    layer_index: int | None,
    d_model: int,
    version: str,
    license_name: str,
    provenance: str,
) -> None:
    if len(checkpoint_hash) != 64 or any(
        character not in "0123456789abcdef" for character in checkpoint_hash
    ):
        raise AssetCompatibilityError(
            "asset checkpoint_hash must be a lowercase 64-character SHA-256",
            reason_code="invalid_checkpoint_hash",
            asset_kind=asset_kind.value,
        )
    if layer_index is None or layer_index < 0:
        raise AssetCompatibilityError(
            "asset layer_index must be a non-negative integer",
            reason_code="invalid_layer_index",
            asset_kind=asset_kind.value,
        )
    if d_model < 1:
        raise AssetCompatibilityError(
            "asset d_model must be positive",
            reason_code="invalid_d_model",
            asset_kind=asset_kind.value,
        )
    if not version.strip() or not license_name.strip() or not provenance.strip():
        raise AssetCompatibilityError(
            "asset version, license and provenance must be non-empty",
            reason_code="invalid_asset_metadata",
            asset_kind=asset_kind.value,
        )


def _tuned_lens_content_sha256(
    *,
    asset_id: str,
    checkpoint_hash: str,
    layer_index: int,
    d_model: int,
    weight: npt.NDArray[Any],
    bias: npt.NDArray[Any],
    version: str,
    license_name: str,
    provenance: str,
    training_metadata: Mapping[str, Any],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"tuned_lens_asset.v1")
    hasher.update(
        _metadata_sha256(
            {
                "asset_id": asset_id,
                "checkpoint_hash": checkpoint_hash,
                "layer_index": layer_index,
                "d_model": d_model,
                "version": version,
                "license": license_name,
                "provenance": provenance,
                "training_metadata": dict(training_metadata),
            }
        ).encode("ascii")
    )
    _array_sha256(hasher, "weight", weight)
    _array_sha256(hasher, "bias", bias)
    return hasher.hexdigest()


@dataclass(frozen=True)
class TunedLensAsset:
    """SHA-256 checkpoint-bound affine tuned-lens translator for one layer."""

    asset_id: str
    checkpoint_hash: str
    layer_index: int
    d_model: int
    weight: FloatArray
    bias: FloatArray
    asset_hash: str
    version: str = "1.0"
    license: str = "synthetic-fixture"
    provenance: str = "synthetic deterministic reference tuned-lens asset fixture"
    training_metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def asset_kind(self) -> AssetKind:
        return AssetKind.TUNED_LENS

    def computed_sha256(self) -> str:
        return _tuned_lens_content_sha256(
            asset_id=self.asset_id,
            checkpoint_hash=self.checkpoint_hash,
            layer_index=self.layer_index,
            d_model=self.d_model,
            weight=self.weight,
            bias=self.bias,
            version=self.version,
            license_name=self.license,
            provenance=self.provenance,
            training_metadata=self.training_metadata,
        )

    def verify_integrity(self) -> None:
        _check_metadata(
            asset_kind=self.asset_kind,
            checkpoint_hash=self.checkpoint_hash,
            layer_index=self.layer_index,
            d_model=self.d_model,
            version=self.version,
            license_name=self.license,
            provenance=self.provenance,
        )
        weight = np.asarray(self.weight)
        bias = np.asarray(self.bias)
        if weight.shape != (self.d_model, self.d_model):
            raise AssetCompatibilityError(
                f"tuned lens weight shape {weight.shape} != {(self.d_model, self.d_model)}",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        if bias.shape != (self.d_model,):
            raise AssetCompatibilityError(
                f"tuned lens bias shape {bias.shape} != {(self.d_model,)}",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        if not np.issubdtype(weight.dtype, np.floating) or not np.issubdtype(
            bias.dtype, np.floating
        ):
            raise AssetCompatibilityError(
                "tuned lens arrays must have floating dtype",
                reason_code="invalid_asset_dtype",
                asset_kind=self.asset_kind.value,
            )
        if not bool(np.all(np.isfinite(weight))) or not bool(np.all(np.isfinite(bias))):
            raise AssetCompatibilityError(
                "tuned lens arrays must be finite",
                reason_code="non_finite_asset_values",
                asset_kind=self.asset_kind.value,
            )
        computed = self.computed_sha256()
        if computed != self.asset_hash:
            raise AssetCompatibilityError(
                f"tuned lens asset {self.asset_id!r} SHA-256 mismatch: declared "
                f"{self.asset_hash} != computed {computed}",
                reason_code="asset_sha256_mismatch",
                asset_kind=self.asset_kind.value,
                expected={"asset_hash": self.asset_hash},
                actual={"computed_asset_hash": computed},
            )

    def descriptor(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "asset_kind": self.asset_kind.value,
            "checkpoint_hash": self.checkpoint_hash,
            "layer_index": self.layer_index,
            "d_model": self.d_model,
            "asset_hash": self.asset_hash,
            "version": self.version,
            "license": self.license,
            "provenance": self.provenance,
            "training_metadata": dict(self.training_metadata),
            "weight_shape": list(np.asarray(self.weight).shape),
            "bias_shape": list(np.asarray(self.bias).shape),
        }


def build_tuned_lens_asset(
    *,
    asset_id: str,
    checkpoint_hash: str,
    layer_index: int,
    d_model: int,
    weight: npt.ArrayLike,
    bias: npt.ArrayLike,
    version: str = "1.0",
    license: str = "synthetic-fixture",
    provenance: str = "synthetic deterministic reference tuned-lens asset fixture",
    training_metadata: Mapping[str, Any] | None = None,
    asset_hash: str | None = None,
) -> TunedLensAsset:
    """Build an integrity-hashed tuned-lens asset (or an intentionally tampered one)."""

    weight_array = np.asarray(weight, dtype=np.float64)
    bias_array = np.asarray(bias, dtype=np.float64)
    metadata = dict(training_metadata or {})
    computed = _tuned_lens_content_sha256(
        asset_id=asset_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=d_model,
        weight=weight_array,
        bias=bias_array,
        version=version,
        license_name=license,
        provenance=provenance,
        training_metadata=metadata,
    )
    asset = TunedLensAsset(
        asset_id=asset_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=d_model,
        weight=cast(FloatArray, weight_array),
        bias=cast(FloatArray, bias_array),
        asset_hash=asset_hash if asset_hash is not None else computed,
        version=version,
        license=license,
        provenance=provenance,
        training_metadata=metadata,
    )
    asset.verify_integrity()
    return asset


def build_reference_tuned_lens_asset(
    backend: ReferenceTransformer,
    *,
    layer_index: int,
    seed: int = 0,
    asset_id: str | None = None,
    version: str = "1.0",
    license: str = "synthetic-fixture",
    provenance: str | None = None,
) -> TunedLensAsset:
    """Deterministic synthetic reference tuned-lens asset fixture (not pretrained)."""

    config = backend.config
    if not 0 <= layer_index < config.n_layers:
        raise AssetCompatibilityError(
            f"layer_index {layer_index} outside [0, {config.n_layers})",
            reason_code="layer_index_mismatch",
            asset_kind=AssetKind.TUNED_LENS.value,
        )
    rng = np.random.default_rng(seed)
    weight = np.eye(config.d_model, dtype=np.float64) + rng.normal(
        0.0, 0.05, size=(config.d_model, config.d_model)
    )
    bias = rng.normal(0.0, 0.01, size=(config.d_model,))
    checkpoint_hash = backend.identity.checkpoint_hash
    resolved_id = asset_id or (
        f"tuned-lens-ref-{checkpoint_hash[:8]}-L{layer_index}-s{seed}"
    )
    return build_tuned_lens_asset(
        asset_id=resolved_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=config.d_model,
        weight=weight,
        bias=bias,
        version=version,
        license=license,
        provenance=provenance
        or (
            "deterministic synthetic reference tuned-lens asset fixture on the M5·3 "
            "reference transformer; not trained on a pretrained checkpoint"
        ),
        training_metadata={"fixture_seed": seed, "trained": False},
    )


def _sae_content_sha256(
    *,
    asset_id: str,
    checkpoint_hash: str,
    layer_index: int,
    d_model: int,
    dictionary_size: int,
    encoder: npt.NDArray[Any],
    decoder: npt.NDArray[Any],
    encoder_bias: npt.NDArray[Any],
    activation: str,
    mean_sparsity: float,
    version: str,
    license_name: str,
    provenance: str,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(b"sae_asset.v1")
    hasher.update(
        _metadata_sha256(
            {
                "asset_id": asset_id,
                "checkpoint_hash": checkpoint_hash,
                "layer_index": layer_index,
                "d_model": d_model,
                "dictionary_size": dictionary_size,
                "activation": activation,
                "mean_sparsity": mean_sparsity,
                "version": version,
                "license": license_name,
                "provenance": provenance,
            }
        ).encode("ascii")
    )
    _array_sha256(hasher, "encoder", encoder)
    _array_sha256(hasher, "decoder", decoder)
    _array_sha256(hasher, "encoder_bias", encoder_bias)
    return hasher.hexdigest()


@dataclass(frozen=True)
class SAEAsset:
    """SHA-256 checkpoint/layer-bound sparse autoencoder dictionary asset."""

    asset_id: str
    checkpoint_hash: str
    layer_index: int
    d_model: int
    dictionary_size: int
    encoder: FloatArray
    decoder: FloatArray
    encoder_bias: FloatArray
    asset_hash: str
    activation: str = "relu"
    mean_sparsity: float = 0.0
    version: str = "1.0"
    license: str = "synthetic-fixture"
    provenance: str = "synthetic deterministic reference SAE asset fixture"

    @property
    def asset_kind(self) -> AssetKind:
        return AssetKind.SAE_DICTIONARY

    def computed_sha256(self) -> str:
        return _sae_content_sha256(
            asset_id=self.asset_id,
            checkpoint_hash=self.checkpoint_hash,
            layer_index=self.layer_index,
            d_model=self.d_model,
            dictionary_size=self.dictionary_size,
            encoder=self.encoder,
            decoder=self.decoder,
            encoder_bias=self.encoder_bias,
            activation=self.activation,
            mean_sparsity=self.mean_sparsity,
            version=self.version,
            license_name=self.license,
            provenance=self.provenance,
        )

    def verify_integrity(self) -> None:
        _check_metadata(
            asset_kind=self.asset_kind,
            checkpoint_hash=self.checkpoint_hash,
            layer_index=self.layer_index,
            d_model=self.d_model,
            version=self.version,
            license_name=self.license,
            provenance=self.provenance,
        )
        if self.dictionary_size < 1:
            raise AssetCompatibilityError(
                "SAE dictionary_size must be positive",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        encoder = np.asarray(self.encoder)
        decoder = np.asarray(self.decoder)
        bias = np.asarray(self.encoder_bias)
        if encoder.shape != (self.d_model, self.dictionary_size):
            raise AssetCompatibilityError(
                f"SAE encoder shape {encoder.shape} != "
                f"{(self.d_model, self.dictionary_size)}",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        if decoder.shape != (self.dictionary_size, self.d_model):
            raise AssetCompatibilityError(
                f"SAE decoder shape {decoder.shape} != "
                f"{(self.dictionary_size, self.d_model)}",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        if bias.shape != (self.dictionary_size,):
            raise AssetCompatibilityError(
                f"SAE encoder_bias shape {bias.shape} != {(self.dictionary_size,)}",
                reason_code="invalid_asset_shape",
                asset_kind=self.asset_kind.value,
            )
        for array in (encoder, decoder, bias):
            if not np.issubdtype(array.dtype, np.floating):
                raise AssetCompatibilityError(
                    "SAE arrays must have floating dtype",
                    reason_code="invalid_asset_dtype",
                    asset_kind=self.asset_kind.value,
                )
            if not bool(np.all(np.isfinite(array))):
                raise AssetCompatibilityError(
                    "SAE arrays must be finite",
                    reason_code="non_finite_asset_values",
                    asset_kind=self.asset_kind.value,
                )
        if self.activation != "relu":
            raise AssetCompatibilityError(
                f"unsupported SAE activation {self.activation!r}; only 'relu' is supported",
                reason_code="unsupported_activation",
                asset_kind=self.asset_kind.value,
            )
        if not math.isfinite(self.mean_sparsity) or not 0.0 <= self.mean_sparsity <= 1.0:
            raise AssetCompatibilityError(
                "SAE mean_sparsity must be within [0, 1]",
                reason_code="invalid_sparsity_metadata",
                asset_kind=self.asset_kind.value,
            )
        computed = self.computed_sha256()
        if computed != self.asset_hash:
            raise AssetCompatibilityError(
                f"SAE asset {self.asset_id!r} SHA-256 mismatch: declared "
                f"{self.asset_hash} != computed {computed}",
                reason_code="asset_sha256_mismatch",
                asset_kind=self.asset_kind.value,
                expected={"asset_hash": self.asset_hash},
                actual={"computed_asset_hash": computed},
            )

    def descriptor(self) -> dict[str, object]:
        return {
            "asset_id": self.asset_id,
            "asset_kind": self.asset_kind.value,
            "checkpoint_hash": self.checkpoint_hash,
            "layer_index": self.layer_index,
            "d_model": self.d_model,
            "dictionary_size": self.dictionary_size,
            "activation": self.activation,
            "mean_sparsity": self.mean_sparsity,
            "asset_hash": self.asset_hash,
            "version": self.version,
            "license": self.license,
            "provenance": self.provenance,
            "encoder_shape": list(np.asarray(self.encoder).shape),
            "decoder_shape": list(np.asarray(self.decoder).shape),
        }


def build_sae_asset(
    *,
    asset_id: str,
    checkpoint_hash: str,
    layer_index: int,
    d_model: int,
    dictionary_size: int,
    encoder: npt.ArrayLike,
    decoder: npt.ArrayLike,
    encoder_bias: npt.ArrayLike,
    activation: str = "relu",
    mean_sparsity: float = 0.0,
    version: str = "1.0",
    license: str = "synthetic-fixture",
    provenance: str = "synthetic deterministic reference SAE asset fixture",
    asset_hash: str | None = None,
) -> SAEAsset:
    """Build an integrity-hashed SAE asset (or an intentionally tampered one)."""

    enc = np.asarray(encoder, dtype=np.float64)
    dec = np.asarray(decoder, dtype=np.float64)
    bias_array = np.asarray(encoder_bias, dtype=np.float64)
    computed = _sae_content_sha256(
        asset_id=asset_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=d_model,
        dictionary_size=dictionary_size,
        encoder=enc,
        decoder=dec,
        encoder_bias=bias_array,
        activation=activation,
        mean_sparsity=mean_sparsity,
        version=version,
        license_name=license,
        provenance=provenance,
    )
    asset = SAEAsset(
        asset_id=asset_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=d_model,
        dictionary_size=dictionary_size,
        encoder=cast(FloatArray, enc),
        decoder=cast(FloatArray, dec),
        encoder_bias=cast(FloatArray, bias_array),
        asset_hash=asset_hash if asset_hash is not None else computed,
        activation=activation,
        mean_sparsity=mean_sparsity,
        version=version,
        license=license,
        provenance=provenance,
    )
    asset.verify_integrity()
    return asset


def build_reference_sae_asset(
    backend: ReferenceTransformer,
    *,
    layer_index: int,
    dictionary_size: int = 16,
    seed: int = 11,
    asset_id: str | None = None,
    version: str = "1.0",
    license: str = "synthetic-fixture",
    provenance: str | None = None,
) -> SAEAsset:
    """Deterministic synthetic reference SAE dictionary fixture (not pretrained)."""

    config = backend.config
    if not 0 <= layer_index < config.n_layers:
        raise AssetCompatibilityError(
            f"layer_index {layer_index} outside [0, {config.n_layers})",
            reason_code="layer_index_mismatch",
            asset_kind=AssetKind.SAE_DICTIONARY.value,
        )
    if dictionary_size < 1 or dictionary_size > 4096:
        raise AssetCompatibilityError(
            "dictionary_size must be within 1..4096",
            reason_code="invalid_asset_shape",
            asset_kind=AssetKind.SAE_DICTIONARY.value,
        )
    rng = np.random.default_rng(seed)
    encoder = rng.normal(
        0.0, 1.0 / math.sqrt(max(1, config.d_model)), size=(config.d_model, dictionary_size)
    )
    decoder = np.linalg.pinv(encoder)
    encoder_bias = rng.normal(0.0, 0.02, size=(dictionary_size,))
    checkpoint_hash = backend.identity.checkpoint_hash
    resolved_id = asset_id or (
        f"sae-ref-{checkpoint_hash[:8]}-L{layer_index}-D{dictionary_size}-s{seed}"
    )
    return build_sae_asset(
        asset_id=resolved_id,
        checkpoint_hash=checkpoint_hash,
        layer_index=layer_index,
        d_model=config.d_model,
        dictionary_size=dictionary_size,
        encoder=encoder,
        decoder=decoder,
        encoder_bias=encoder_bias,
        mean_sparsity=0.0,
        version=version,
        license=license,
        provenance=provenance
        or (
            "deterministic synthetic reference SAE asset fixture on the M5·3 "
            "reference transformer; not a pretrained dictionary"
        ),
    )


@dataclass(frozen=True)
class ProbeTrainingReport:
    """Result of one explicit sandbox tuned-lens probe-training job."""

    asset: TunedLensAsset
    steps_completed: int
    initial_loss: float
    final_loss: float
    learning_rate: float
    training_sequences: int
    token_positions: int
    base_weights_preserved: bool
    base_weights_sha256: str
    planned_peak_bytes: int
    preflight_profile_id: str
    note: str = PROBE_TRAINING_BANDWIDTH_NOTE

    @property
    def asset_id(self) -> str:
        return self.asset.asset_id

    @property
    def asset_kind(self) -> AssetKind:
        return self.asset.asset_kind

    @property
    def checkpoint_hash(self) -> str:
        return self.asset.checkpoint_hash

    @property
    def layer_index(self) -> int:
        return self.asset.layer_index

    @property
    def d_model(self) -> int:
        return self.asset.d_model

    @property
    def asset_hash(self) -> str:
        return self.asset.asset_hash

    @property
    def version(self) -> str:
        return self.asset.version

    @property
    def license(self) -> str:
        return self.asset.license

    @property
    def provenance(self) -> str:
        return self.asset.provenance

    def verify_integrity(self) -> None:
        self.asset.verify_integrity()

    def descriptor(self) -> dict[str, object]:
        return {
            "asset": self.asset.descriptor(),
            "steps_completed": self.steps_completed,
            "initial_loss": self.initial_loss,
            "final_loss": self.final_loss,
            "learning_rate": self.learning_rate,
            "training_sequences": self.training_sequences,
            "token_positions": self.token_positions,
            "base_weights_preserved": self.base_weights_preserved,
            "base_weights_sha256": self.base_weights_sha256,
            "planned_peak_bytes": self.planned_peak_bytes,
            "preflight_profile_id": self.preflight_profile_id,
            "note": self.note,
        }


def _probe_model_parameters(backend: ReferenceTransformer) -> int:
    return int(sum(int(array.size) for array in backend.parameters.values()))


def train_tuned_lens_probe(
    session: ModelSession,
    *,
    layer_index: int,
    steps: int = DEFAULT_PROBE_TRAINING_STEPS,
    learning_rate: float = 0.05,
    max_steps: int = ABSOLUTE_MAX_PROBE_TRAINING_STEPS,
    token_corpus: Sequence[Sequence[int]] = DEFAULT_TRAINING_CORPUS,
    envelope: ResearchResourceEnvelope | None = None,
    stop_event: threading.Event | None = None,
) -> ProbeTrainingReport:
    """Explicit capped sandbox training of an affine tuned-lens probe asset."""

    backend = session.backend
    config = backend.config
    if not 0 <= layer_index < config.n_layers:
        raise ProbeTrainingError(
            f"layer_index {layer_index} outside [0, {config.n_layers})",
            reason_code="invalid_layer_index",
        )
    if max_steps < 1 or max_steps > ABSOLUTE_MAX_PROBE_TRAINING_STEPS:
        raise ProbeTrainingError(
            f"max_steps must be within 1..{ABSOLUTE_MAX_PROBE_TRAINING_STEPS}",
            reason_code="step_cap_invalid",
        )
    if steps < 1 or steps > max_steps:
        raise ProbeTrainingError(
            f"requested steps {steps} exceeds the explicit step cap {max_steps}",
            reason_code="step_cap_exceeded",
        )
    if not math.isfinite(learning_rate) or learning_rate <= 0.0 or learning_rate > 1.0:
        raise ProbeTrainingError(
            "learning_rate must be a finite value in (0, 1]",
            reason_code="invalid_learning_rate",
        )
    if not token_corpus:
        raise ProbeTrainingError(
            "token_corpus must contain at least one sequence",
            reason_code="empty_training_corpus",
        )
    clean_corpus: list[tuple[int, ...]] = []
    for sequence in token_corpus:
        ids = tuple(int(token) for token in sequence)
        if not ids:
            raise ProbeTrainingError(
                "token_corpus contains an empty sequence",
                reason_code="empty_training_sequence",
            )
        if len(ids) > config.max_seq_len:
            raise ProbeTrainingError(
                f"training sequence length {len(ids)} exceeds max_seq_len "
                f"{config.max_seq_len}",
                reason_code="sequence_too_long",
            )
        if any(token < 0 or token >= config.vocab_size for token in ids):
            raise ProbeTrainingError(
                "training token outside checkpoint vocabulary",
                reason_code="token_out_of_vocab",
            )
        clean_corpus.append(ids)
    trainable = config.d_model * config.d_model + config.d_model
    resource_request = ResearchResourceRequest(
        envelope=envelope if envelope is not None else DEFAULT_PROBE_TRAINING_ENVELOPE,
        model_parameters=_probe_model_parameters(backend),
        layers=config.n_layers,
        kv_heads=config.n_heads,
        head_dim=config.head_dim,
        hidden_size=config.d_model,
        vocab_size=config.vocab_size,
        context_len=config.max_seq_len,
        dtype=config.dtype,
        training_mode=TrainingMode.LORA_TRAINING,
        trainable_parameter_count=trainable,
    )
    plan = ResearchResourcePreflight(resource_request).preflight()
    if stop_event is not None and stop_event.is_set():
        raise ProbeTrainingCancelledError()
    weights_before = backend.base_weights_sha256
    layer_site = f"blocks.{layer_index}.resid_post"
    final_site = f"blocks.{config.n_layers - 1}.resid_post"
    sites = tuple(dict.fromkeys((layer_site, final_site)))
    inputs: list[npt.NDArray[np.float64]] = []
    targets: list[npt.NDArray[np.float64]] = []
    for ids in clean_corpus:
        if stop_event is not None and stop_event.is_set():
            raise ProbeTrainingCancelledError()
        result = session.forward(ids, taps=sites)
        try:
            layer_tensor = np.asarray(
                session.read_tensor(result.handle_for(layer_site), copy=True),
                dtype=np.float64,
            )
            final_tensor = np.asarray(
                session.read_tensor(result.handle_for(final_site), copy=True),
                dtype=np.float64,
            )
        finally:
            session.release_handle(result.raw_logits_handle)
            session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                session.release_handle(handle)
        inputs.append(layer_tensor.reshape(-1, config.d_model))
        targets.append(final_tensor.reshape(-1, config.d_model))
    x = np.concatenate(inputs, axis=0)
    y = np.concatenate(targets, axis=0)
    if x.shape[0] < 1:
        raise ProbeTrainingError(
            "no training positions were produced", reason_code="empty_training_data"
        )
    weight = np.eye(config.d_model, dtype=np.float64)
    bias = np.zeros((config.d_model,), dtype=np.float64)
    n_positions = int(x.shape[0])
    losses: list[float] = []
    for _step in range(steps):
        if stop_event is not None and stop_event.is_set():
            raise ProbeTrainingCancelledError()
        prediction = x @ weight + bias
        residual = prediction - y
        loss = float(np.mean(residual * residual))
        losses.append(loss)
        grad_weight = (2.0 / n_positions) * (x.T @ residual)
        grad_bias = (2.0 / n_positions) * np.sum(residual, axis=0)
        weight = weight - learning_rate * grad_weight
        bias = bias - learning_rate * grad_bias
    if stop_event is not None and stop_event.is_set():
        raise ProbeTrainingCancelledError()
    weights_after = backend.base_weights_sha256
    if weights_after != weights_before:
        raise ProbeTrainingError(
            "sandbox probe-training job mutated base checkpoint parameters",
            reason_code="base_weights_mutated",
        )
    asset = build_tuned_lens_asset(
        asset_id=(
            f"tuned-lens-sandbox-{session.identity.checkpoint_hash[:8]}-"
            f"L{layer_index}-s{steps}"
        )[:100],
        checkpoint_hash=session.identity.checkpoint_hash,
        layer_index=layer_index,
        d_model=config.d_model,
        weight=weight,
        bias=bias,
        version="1.0",
        license="sandbox-generated",
        provenance=(
            f"explicit sandbox probe-training job on {session.identity.label} layer "
            f"{layer_index}: steps={steps} lr={learning_rate} positions={n_positions}"
        )[:1_000],
        training_metadata={
            "steps": steps,
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "positions": n_positions,
            "corpus_sha256": _metadata_sha256({"corpus": [list(seq) for seq in clean_corpus]}),
            "initial_loss": losses[0],
            "final_loss": losses[-1],
            "preflight_profile_id": plan.profile_id,
            "planned_peak_bytes": int(plan.committed_bytes),
        },
    )
    return ProbeTrainingReport(
        asset=asset,
        steps_completed=steps,
        initial_loss=losses[0],
        final_loss=losses[-1],
        learning_rate=learning_rate,
        training_sequences=len(clean_corpus),
        token_positions=n_positions,
        base_weights_preserved=True,
        base_weights_sha256=weights_before,
        planned_peak_bytes=int(plan.committed_bytes),
        preflight_profile_id=plan.profile_id,
    )


class TunedLensResult(StrictModel):
    """Tuned-lens readout computed from a verified checkpoint-bound affine asset."""

    api_version: str = PROBES_API_VERSION
    lens_kind: Literal["tuned_lens"] = "tuned_lens"
    baseline_logit_lens_substituted: Literal[False] = False
    asset_id: str
    asset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    asset_version: str
    asset_license: str
    asset_provenance: str
    checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    layer_index: int = Field(ge=0)
    token_ids: tuple[int, ...] = Field(min_length=1)
    position: int = Field(ge=0)
    target_token_id: int | None = None
    foil_token_id: int | None = None
    top_tokens: tuple[LensTokenProbability, ...] = Field(min_length=1)
    target_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    foil_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    target_minus_foil_logit_margin: float | None = None
    entropy_nats: float = Field(ge=0.0)
    residual_capture: CaptureRecord
    translated_capture: CaptureRecord
    logits_capture: CaptureRecord
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    notes: tuple[str, ...] = (
        "tuned lens readout uses a verified SHA-256 checkpoint-bound affine probe asset; "
        "M7·1 BaselineLogitLens is never silently relabeled as a tuned lens",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "lens_kind": self.lens_kind,
            "baseline_logit_lens_substituted": self.baseline_logit_lens_substituted,
            "asset_id": self.asset_id,
            "asset_hash": self.asset_hash,
            "asset_version": self.asset_version,
            "asset_license": self.asset_license,
            "asset_provenance": self.asset_provenance,
            "checkpoint_hash": self.checkpoint_hash,
            "layer_index": self.layer_index,
            "token_ids": list(self.token_ids),
            "position": self.position,
            "target_token_id": self.target_token_id,
            "foil_token_id": self.foil_token_id,
            "top_tokens": [token.descriptor() for token in self.top_tokens],
            "target_probability": self.target_probability,
            "foil_probability": self.foil_probability,
            "target_minus_foil_logit_margin": self.target_minus_foil_logit_margin,
            "entropy_nats": self.entropy_nats,
            "residual_capture": self.residual_capture.descriptor(),
            "translated_capture": self.translated_capture.descriptor(),
            "logits_capture": self.logits_capture.descriptor(),
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "base_weights_preserved": self.base_weights_preserved,
            "base_weights_sha256": self.base_weights_sha256,
            "notes": list(self.notes),
        }


class TunedLensProbe:
    """Asset-gated tuned-lens readout; never falls back to baseline logit lens."""

    def __init__(
        self,
        session: ModelSession,
        asset_registry: AssetRegistry,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = False,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("tuned lens requires an isolated predict-only session")
        self._session = session
        self._registry = asset_registry
        self._budget = (
            budget if budget is not None else CaptureBudget(dtype=session.identity.dtype)
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def asset_registry(self) -> AssetRegistry:
        return self._registry

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    def availability(self, layer_index: int | None = None) -> UnavailableExtensionState | None:
        return self._registry.asset_state(
            AssetKind.TUNED_LENS,
            checkpoint_hash=self._session.identity.checkpoint_hash,
            layer_index=layer_index,
            d_model=self.config.d_model,
            extension_id="tuned_lens_probe",
            required_architecture="dense_transformer",
        )

    def require_asset(
        self, layer_index: int, *, asset_hash: str | None = None
    ) -> TunedLensAsset:
        if not 0 <= layer_index < self.config.n_layers:
            raise AssetCompatibilityError(
                f"layer_index {layer_index} outside [0, {self.config.n_layers})",
                reason_code="layer_index_mismatch",
                asset_kind=AssetKind.TUNED_LENS.value,
            )
        asset = self._registry.resolve(
            AssetKind.TUNED_LENS,
            checkpoint_hash=self._session.identity.checkpoint_hash,
            layer_index=layer_index,
            d_model=self.config.d_model,
            asset_hash=asset_hash,
        )
        if not isinstance(asset, TunedLensAsset):
            raise AssetCompatibilityError(
                "resolved tuned-lens asset has an unexpected implementation type",
                reason_code="invalid_asset_object",
                asset_kind=AssetKind.TUNED_LENS.value,
            )
        asset.verify_integrity()
        return asset

    def run(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        position: int | None = None,
        target_token_id: int | None = None,
        foil_token_id: int | None = None,
        top_k: int = 5,
        asset_hash: str | None = None,
    ) -> TunedLensResult:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        config = self.config
        if top_k < 1 or top_k > config.vocab_size:
            raise ValueError("top_k must be within 1..vocab_size")
        if (target_token_id is None) != (foil_token_id is None):
            raise ValueError("provide both target_token_id and foil_token_id or neither")
        for token_id in (target_token_id, foil_token_id):
            if token_id is not None and not 0 <= token_id < config.vocab_size:
                raise ValueError(f"token id {token_id} outside model vocabulary")
        resolved_position = resolve_answer_position(position, len(token_tuple))
        asset = self.require_asset(layer_index, asset_hash=asset_hash)
        weights_before = self._session.backend.base_weights_sha256
        site = f"blocks.{layer_index}.resid_post"
        snapshot = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=(site,),
            label="tuned_lens_residual",
            measure_peak=self._measure_peak,
        )
        raw_residual = self._budget.read(snapshot.capture_for(site))
        window_slice = slice(resolved_position, resolved_position + 1)
        residual = np.asarray(raw_residual[:, window_slice, :], dtype=np.float64)
        translated = residual @ np.asarray(asset.weight, dtype=np.float64) + np.asarray(
            asset.bias, dtype=np.float64
        )
        translated_typed = translated.astype(config.np_dtype, copy=False)
        translated_capture = self._budget.capture(
            f"tuned_lens.layer.{layer_index}.translated",
            translated_typed,
            axes=("batch", "seq", "d_model"),
        )
        params = self._session.backend.parameters
        ln_w = np.asarray(params["ln_final.weight"], dtype=config.np_dtype)
        ln_b = np.asarray(params["ln_final.bias"], dtype=config.np_dtype)
        normed = layernorm_forward(
            translated_typed, ln_w, ln_b, config.layer_norm_eps
        )
        if config.tie_embeddings:
            lm_head = np.asarray(params["wte"], dtype=config.np_dtype).T
        else:
            lm_head = np.asarray(params["lm_head.weight"], dtype=config.np_dtype)
        lens_logits = np.asarray(normed @ lm_head, dtype=config.np_dtype)
        logits_capture = self._budget.capture(
            f"tuned_lens.layer.{layer_index}.logits",
            lens_logits,
            axes=("batch", "seq", "vocab"),
        )
        vector = np.asarray(lens_logits[0, 0, :], dtype=np.float64)
        probs = np.asarray(softmax_rows(vector), dtype=np.float64)
        order = np.argsort(-probs, kind="stable")[:top_k]
        top_tokens = tuple(
            LensTokenProbability(
                rank=rank + 1,
                token_id=int(token_id),
                probability=min(1.0, max(0.0, float(probs[int(token_id)]))),
            )
            for rank, token_id in enumerate(order)
        )
        clipped = np.clip(probs, 1e-300, 1.0)
        entropy = float(-np.sum(probs * np.log(clipped)))
        target_probability: float | None = None
        foil_probability: float | None = None
        margin: float | None = None
        if target_token_id is not None and foil_token_id is not None:
            target_probability = float(probs[target_token_id])
            foil_probability = float(probs[foil_token_id])
            margin = float(vector[target_token_id] - vector[foil_token_id])
        weights_after = self._session.backend.base_weights_sha256
        tolerance = tolerance_for(self._session.identity.dtype)
        return TunedLensResult(
            asset_id=asset.asset_id,
            asset_hash=asset.asset_hash,
            asset_version=asset.version,
            asset_license=asset.license,
            asset_provenance=asset.provenance,
            checkpoint_hash=asset.checkpoint_hash,
            layer_index=layer_index,
            token_ids=token_tuple,
            position=resolved_position,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            top_tokens=top_tokens,
            target_probability=target_probability,
            foil_probability=foil_probability,
            target_minus_foil_logit_margin=margin,
            entropy_nats=max(0.0, entropy),
            residual_capture=snapshot.capture_for(site),
            translated_capture=translated_capture,
            logits_capture=logits_capture,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
            base_weights_preserved=weights_before == weights_after,
            base_weights_sha256=weights_after,
        )


SAE_FEATURE_AXES: Final = ("batch", "seq", "dictionary")


class SAEFeatureResult(StrictModel):
    """Encoded SAE features for a checkpoint/layer token pass."""

    api_version: str = PROBES_API_VERSION
    asset_id: str
    asset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    layer_index: int = Field(ge=0)
    dictionary_size: int = Field(ge=1)
    token_ids: tuple[int, ...] = Field(min_length=1)
    position: int = Field(ge=0)
    features_axes: tuple[str, ...] = SAE_FEATURE_AXES
    residual_capture: CaptureRecord
    features_capture: CaptureRecord
    active_feature_indices: tuple[int, ...]
    active_feature_values: tuple[float, ...]
    sparsity_fraction: float = Field(ge=0.0, le=1.0)
    mean_activation: float = Field(ge=0.0)
    max_activation: float = Field(ge=0.0)
    epsilon: float = Field(gt=0.0)
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "asset_id": self.asset_id,
            "asset_hash": self.asset_hash,
            "checkpoint_hash": self.checkpoint_hash,
            "layer_index": self.layer_index,
            "dictionary_size": self.dictionary_size,
            "token_ids": list(self.token_ids),
            "position": self.position,
            "features_axes": list(self.features_axes),
            "residual_capture": self.residual_capture.descriptor(),
            "features_capture": self.features_capture.descriptor(),
            "active_feature_indices": list(self.active_feature_indices),
            "active_feature_values": list(self.active_feature_values),
            "sparsity_fraction": self.sparsity_fraction,
            "mean_activation": self.mean_activation,
            "max_activation": self.max_activation,
            "epsilon": self.epsilon,
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "base_weights_sha256": self.base_weights_sha256,
        }


class SAESparsityReport(StrictModel):
    """Activation sparsity inspection for SAE feature dictionary."""

    api_version: str = PROBES_API_VERSION
    asset_id: str
    layer_index: int = Field(ge=0)
    dictionary_size: int = Field(ge=1)
    total_elements: int = Field(ge=0)
    nonzero_elements: int = Field(ge=0)
    sparsity_fraction: float = Field(ge=0.0, le=1.0)
    mean_activation: float = Field(ge=0.0)
    max_activation: float = Field(ge=0.0)
    dead_feature_count: int = Field(ge=0)
    active_features_at_position: tuple[int, ...]
    active_values_at_position: tuple[float, ...]
    asset_mean_sparsity: float = Field(ge=0.0, le=1.0)
    epsilon: float = Field(gt=0.0)
    notes: tuple[str, ...] = (
        "sparsity is measured on the actual captured residual activation at the "
        "selected layer; no target sparsity or sparsity quality is fabricated",
    )

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class SAEFeatureInterventionResult(StrictModel):
    """Feature clamp/ablation result with restored baseline parity evidence."""

    api_version: str = PROBES_API_VERSION
    asset_id: str
    layer_index: int = Field(ge=0)
    token_ids: tuple[int, ...] = Field(min_length=1)
    position: int = Field(ge=0)
    feature_indices: tuple[int, ...] = Field(min_length=1)
    mode: Literal["ablate", "clamp"]
    clamp_value: float | None = None
    baseline_feature_values: tuple[float, ...]
    intervened_feature_values: tuple[float, ...]
    sparsity_before: float = Field(ge=0.0, le=1.0)
    sparsity_after: float = Field(ge=0.0, le=1.0)
    baseline_capture: CaptureRecord
    intervened_capture: CaptureRecord
    restored_capture: CaptureRecord
    baseline_vs_intervened: ArrayComparison
    restoration_comparison: ArrayComparison
    changed: bool
    restoration_passed: bool
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    notes: tuple[str, ...] = (
        "feature clamp/ablation is applied as an isolated residual-stream activation "
        "edit via the SAE decoder; base weights stay immutable and restoration parity "
        "matches baseline within declared dtype tolerance",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(
                mode="json",
                exclude={
                    "baseline_capture",
                    "intervened_capture",
                    "restored_capture",
                    "baseline_vs_intervened",
                    "restoration_comparison",
                },
            ),
            "baseline_capture": self.baseline_capture.descriptor(),
            "intervened_capture": self.intervened_capture.descriptor(),
            "restored_capture": self.restored_capture.descriptor(),
            "baseline_vs_intervened": self.baseline_vs_intervened.model_dump(mode="json"),
            "restoration_comparison": self.restoration_comparison.model_dump(mode="json"),
        }


class SAEFeatureProbe:
    """Checkpoint/layer-gated SAE feature encoding, sparsity and interventions."""

    def __init__(
        self,
        session: ModelSession,
        asset_registry: AssetRegistry,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = False,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("SAE probes require an isolated predict-only session")
        self._session = session
        self._registry = asset_registry
        self._budget = (
            budget if budget is not None else CaptureBudget(dtype=session.identity.dtype)
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def asset_registry(self) -> AssetRegistry:
        return self._registry

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    def availability(self, layer_index: int | None = None) -> UnavailableExtensionState | None:
        state = self._registry.asset_state(
            AssetKind.SAE_DICTIONARY,
            checkpoint_hash=self._session.identity.checkpoint_hash,
            layer_index=layer_index,
            d_model=self.config.d_model,
            extension_id="sae_feature_probe",
            required_architecture="dense_transformer",
        )
        if state is None:
            return None
        return UnavailableExtensionState(
            extension_id=state.extension_id,
            kind=ExtensionKind.SAE_FEATURE_PROBE,
            reason_code=state.reason_code,
            reason=state.reason,
            visible_state=NO_COMPATIBLE_SAE_STATE,
            required_architecture=state.required_architecture,
            missing_assets=state.missing_assets,
            details=state.details,
        )

    def require_asset(self, layer_index: int, *, asset_hash: str | None = None) -> SAEAsset:
        if not 0 <= layer_index < self.config.n_layers:
            raise AssetCompatibilityError(
                f"layer_index {layer_index} outside [0, {self.config.n_layers})",
                reason_code="layer_index_mismatch",
                asset_kind=AssetKind.SAE_DICTIONARY.value,
            )
        asset = self._registry.resolve(
            AssetKind.SAE_DICTIONARY,
            checkpoint_hash=self._session.identity.checkpoint_hash,
            layer_index=layer_index,
            d_model=self.config.d_model,
            asset_hash=asset_hash,
        )
        if not isinstance(asset, SAEAsset):
            raise AssetCompatibilityError(
                "resolved SAE asset has an unexpected implementation type",
                reason_code="invalid_asset_object",
                asset_kind=AssetKind.SAE_DICTIONARY.value,
            )
        asset.verify_integrity()
        return asset

    @staticmethod
    def _encode(residual: npt.NDArray[Any], asset: SAEAsset) -> npt.NDArray[np.float64]:
        pre = np.asarray(residual, dtype=np.float64) @ np.asarray(
            asset.encoder, dtype=np.float64
        ) + np.asarray(asset.encoder_bias, dtype=np.float64)
        return cast(npt.NDArray[np.float64], np.maximum(pre, 0.0))

    def encode_features(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        position: int | None = None,
        epsilon: float = 1e-12,
        asset_hash: str | None = None,
    ) -> SAEFeatureResult:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive and finite")
        resolved_position = resolve_answer_position(position, len(token_tuple))
        asset = self.require_asset(layer_index, asset_hash=asset_hash)
        site = f"blocks.{layer_index}.resid_post"
        snapshot = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=(site,),
            label="sae_residual",
            measure_peak=self._measure_peak,
        )
        residual_capture = snapshot.capture_for(site)
        residual = np.asarray(self._budget.read(residual_capture), dtype=np.float64)
        features = self._encode(residual, asset)
        features_capture = self._budget.capture(
            f"sae.layer.{layer_index}.features",
            features,
            axes=SAE_FEATURE_AXES,
        )
        active_mask = features > epsilon
        active_vector = features[0, resolved_position]
        active_indices = tuple(
            int(index)
            for index in np.nonzero(active_vector > epsilon)[0].tolist()
        )
        active_values = tuple(float(active_vector[index]) for index in active_indices)
        total = int(features.size)
        nonzero = int(np.count_nonzero(active_mask))
        sparsity = 1.0 - (nonzero / total) if total > 0 else 1.0
        tolerance = tolerance_for(self._session.identity.dtype)
        return SAEFeatureResult(
            asset_id=asset.asset_id,
            asset_hash=asset.asset_hash,
            checkpoint_hash=asset.checkpoint_hash,
            layer_index=layer_index,
            dictionary_size=asset.dictionary_size,
            token_ids=token_tuple,
            position=resolved_position,
            residual_capture=residual_capture,
            features_capture=features_capture,
            active_feature_indices=active_indices,
            active_feature_values=active_values,
            sparsity_fraction=min(1.0, max(0.0, sparsity)),
            mean_activation=max(0.0, float(np.mean(features))),
            max_activation=max(0.0, float(np.max(features))),
            epsilon=epsilon,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
            base_weights_sha256=self._session.backend.base_weights_sha256,
        )

    def inspect_sparsity(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        position: int | None = None,
        epsilon: float = 1e-12,
        asset_hash: str | None = None,
    ) -> SAESparsityReport:
        result = self.encode_features(
            token_ids,
            layer_index=layer_index,
            position=position,
            epsilon=epsilon,
            asset_hash=asset_hash,
        )
        asset = self.require_asset(layer_index, asset_hash=asset_hash)
        features = np.asarray(
            self._budget.read(result.features_capture), dtype=np.float64
        )
        active_mask = features > epsilon
        total = int(features.size)
        nonzero = int(np.count_nonzero(active_mask))
        sparsity = 1.0 - (nonzero / total) if total > 0 else 1.0
        dead = int(np.count_nonzero(np.all(~active_mask, axis=(0, 1))))
        return SAESparsityReport(
            asset_id=asset.asset_id,
            layer_index=layer_index,
            dictionary_size=asset.dictionary_size,
            total_elements=total,
            nonzero_elements=nonzero,
            sparsity_fraction=min(1.0, max(0.0, sparsity)),
            mean_activation=max(0.0, float(np.mean(features))),
            max_activation=max(0.0, float(np.max(features))),
            dead_feature_count=dead,
            active_features_at_position=result.active_feature_indices,
            active_values_at_position=result.active_feature_values,
            asset_mean_sparsity=asset.mean_sparsity,
            epsilon=epsilon,
        )

    def intervene(
        self,
        token_ids: Sequence[int],
        *,
        layer_index: int,
        feature_indices: Sequence[int],
        mode: Literal["ablate", "clamp"] = "ablate",
        clamp_value: float | None = None,
        position: int | None = None,
        epsilon: float = 1e-12,
        asset_hash: str | None = None,
    ) -> SAEFeatureInterventionResult:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        asset = self.require_asset(layer_index, asset_hash=asset_hash)
        indices = tuple(int(index) for index in feature_indices)
        if not indices:
            raise ValueError("feature_indices must be non-empty")
        if len(set(indices)) != len(indices):
            raise ValueError("feature_indices must be unique")
        if any(index < 0 or index >= asset.dictionary_size for index in indices):
            raise ValueError(
                f"feature index outside SAE dictionary [0, {asset.dictionary_size})"
            )
        if mode not in ("ablate", "clamp"):
            raise ValueError("mode must be 'ablate' or 'clamp'")
        if mode == "clamp":
            if clamp_value is None or not math.isfinite(float(clamp_value)):
                raise ValueError("clamp mode requires a finite clamp_value")
            resolved_clamp_value: float | None = float(clamp_value)
        else:
            resolved_clamp_value = None
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be positive and finite")
        resolved_position = resolve_answer_position(position, len(token_tuple))
        site = f"blocks.{layer_index}.resid_post"
        config = self.config
        weights_before = self._session.backend.base_weights_sha256
        baseline = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=(site,),
            label="sae_intervene:baseline",
            measure_peak=self._measure_peak,
        )
        baseline_residual = np.asarray(
            self._budget.read(baseline.capture_for(site)), dtype=np.float64
        )
        baseline_features = self._encode(baseline_residual, asset)
        baseline_vector = baseline_features[0, resolved_position].copy()
        modified_vector = baseline_vector.copy()
        for index in indices:
            modified_vector[index] = (
                0.0 if mode == "ablate" else float(resolved_clamp_value or 0.0)
            )
        delta_features = np.zeros_like(baseline_vector)
        delta_features[list(indices)] = (
            modified_vector[list(indices)] - baseline_vector[list(indices)]
        )
        delta = (delta_features @ np.asarray(asset.decoder, dtype=np.float64)).reshape(
            1, 1, config.d_model
        )
        edit = ActivationEdit.add(
            site,
            cast(FloatArray, delta.astype(config.np_dtype, copy=False)),
            positions=(resolved_position,),
        )
        intervened = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            edits=(edit,),
            taps=(site,),
            label="sae_intervene:intervened",
            measure_peak=self._measure_peak,
        )
        intervened_residual = np.asarray(
            self._budget.read(intervened.capture_for(site)), dtype=np.float64
        )
        intervened_features = self._encode(intervened_residual, asset)
        restored = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=(),
            label="sae_intervene:restored",
            measure_peak=self._measure_peak,
        )
        baseline_logits = np.asarray(
            self._budget.read(baseline.logits_capture), dtype=np.float64
        )
        intervened_logits = np.asarray(
            self._budget.read(intervened.logits_capture), dtype=np.float64
        )
        restored_logits = np.asarray(
            self._budget.read(restored.logits_capture), dtype=np.float64
        )
        tolerance = tolerance_for(self._session.identity.dtype)
        intervention_comparison = compare_arrays(
            intervened_logits, baseline_logits, tolerance
        )
        restoration_comparison = compare_arrays(
            restored_logits, baseline_logits, tolerance
        )
        weights_after = self._session.backend.base_weights_sha256
        weights_preserved = weights_before == weights_after
        baseline_sparsity = 1.0 - float(np.count_nonzero(baseline_features > epsilon)) / float(
            baseline_features.size
        )
        intervened_sparsity = 1.0 - float(
            np.count_nonzero(intervened_features > epsilon)
        ) / float(intervened_features.size)
        changed = float(
            np.max(np.abs(intervened_logits - baseline_logits))
        ) > tolerance.max_abs_error
        intervened_vector = intervened_features[0, resolved_position]
        return SAEFeatureInterventionResult(
            asset_id=asset.asset_id,
            layer_index=layer_index,
            token_ids=token_tuple,
            position=resolved_position,
            feature_indices=indices,
            mode=mode,
            clamp_value=resolved_clamp_value,
            baseline_feature_values=tuple(float(baseline_vector[i]) for i in indices),
            intervened_feature_values=tuple(
                float(intervened_vector[i]) for i in indices
            ),
            sparsity_before=min(1.0, max(0.0, baseline_sparsity)),
            sparsity_after=min(1.0, max(0.0, intervened_sparsity)),
            baseline_capture=baseline.logits_capture,
            intervened_capture=intervened.logits_capture,
            restored_capture=restored.logits_capture,
            baseline_vs_intervened=intervention_comparison,
            restoration_comparison=restoration_comparison,
            changed=changed,
            restoration_passed=restoration_comparison.passed and weights_preserved,
            base_weights_preserved=weights_preserved,
            base_weights_sha256=weights_after,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
        )


__all__ = [
    "ABSOLUTE_MAX_PROBE_TRAINING_STEPS",
    "DEFAULT_PROBE_TRAINING_ENVELOPE",
    "DEFAULT_PROBE_TRAINING_STEPS",
    "DEFAULT_TRAINING_CORPUS",
    "NO_COMPATIBLE_SAE_STATE",
    "PROBES_API_VERSION",
    "PROBE_TRAINING_BANDWIDTH_NOTE",
    "SAE_FEATURE_AXES",
    "ProbeTrainingReport",
    "SAEAsset",
    "SAEFeatureInterventionResult",
    "SAEFeatureProbe",
    "SAEFeatureResult",
    "SAESparsityReport",
    "TunedLensAsset",
    "TunedLensProbe",
    "TunedLensResult",
    "build_reference_sae_asset",
    "build_reference_tuned_lens_asset",
    "build_sae_asset",
    "build_tuned_lens_asset",
    "train_tuned_lens_probe",
]
