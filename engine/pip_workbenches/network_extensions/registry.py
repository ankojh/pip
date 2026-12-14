"""Per-checkpoint compatibility and asset registry for specialized extensions (M7·4).

The registry never assumes that every architecture exposes the same probes or
intervention surface. Each extension declaration records its required
architecture, required checkpoint-bound assets (checkpoint hash, layer index,
``d_model`` and asset SHA-256), version/license/provenance and the concrete
demonstrated operation. Missing, mismatched or tampered assets fail cleanly with
typed :class:`AssetCompatibilityError` / :class:`UnavailableExtensionState`
records rather than falling back to a baseline probe.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, runtime_checkable

from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.network_extensions.errors import (
    AssetCompatibilityError,
    NetworkExtensionError,
)
from pip_workbenches.session.identity import (
    HEX_SHA256_PATTERN,
    CrossModelDisclosure,
    ResearchModelIdentity,
)
from pip_workbenches.session.reference_backend import ReferenceTransformer

NETWORK_EXTENSIONS_API_VERSION: Final = "m7.4.network-extensions.v1"
NO_COMPATIBLE_SAE_STATE: Final = (
    "Unavailable for this checkpoint — no compatible SAE asset"
)
NO_COMPATIBLE_TUNED_LENS_STATE: Final = (
    "Unavailable for this checkpoint — no compatible tuned lens asset"
)
DENSE_NOT_MOE_REASON: Final = "architecture_is_dense_not_moe"
SCRATCH_ONLY_TOPOLOGY_BADGE: Final = "Scratch-only · newly reinitialized model"
_OPAQUE_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,99}$"


class ExtensionKind(StrEnum):
    """Specialized network-extension families owned by M7·4."""

    MOE_ROUTER_GATE = "moe_router_gate"
    MOE_EXPERT_TOPK = "moe_expert_topk"
    TUNED_LENS_PROBE = "tuned_lens_probe"
    SAE_FEATURE_PROBE = "sae_feature_probe"
    ATTENTION_MASK_OVERRIDE = "attention_mask_override"
    LAYER_SKIP = "layer_skip"
    LAYER_REORDER = "layer_reorder"
    EARLY_EXIT = "early_exit"
    SCRATCH_TOPOLOGY = "scratch_topology"


EXTENSION_KIND_ORDER: tuple[ExtensionKind, ...] = tuple(ExtensionKind)

MOE_EXTENSION_KINDS: tuple[ExtensionKind, ...] = (
    ExtensionKind.MOE_ROUTER_GATE,
    ExtensionKind.MOE_EXPERT_TOPK,
)

FLOW_SURGERY_KINDS: tuple[ExtensionKind, ...] = (
    ExtensionKind.ATTENTION_MASK_OVERRIDE,
    ExtensionKind.LAYER_SKIP,
    ExtensionKind.LAYER_REORDER,
    ExtensionKind.EARLY_EXIT,
)

PROBE_EXTENSION_KINDS: tuple[ExtensionKind, ...] = (
    ExtensionKind.TUNED_LENS_PROBE,
    ExtensionKind.SAE_FEATURE_PROBE,
)


class AssetKind(StrEnum):
    """Kinds of checkpoint-bound extension assets."""

    TUNED_LENS = "tuned_lens"
    SAE_DICTIONARY = "sae_dictionary"
    MOE_ROUTER = "moe_router"


class AssetRequirement(StrictModel):
    """Exact asset identity required by a registry entry for one checkpoint."""

    asset_kind: AssetKind
    checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    layer_index: int | None = Field(default=None, ge=0)
    d_model: int = Field(ge=1)
    asset_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    note: str = Field(default="", max_length=400)

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class ExtensionRegistryEntry(StrictModel):
    """One versioned, per-checkpoint extension capability declaration."""

    schema_version: Literal["1.0"] = "1.0"
    extension_id: str = Field(pattern=_OPAQUE_ID_PATTERN)
    kind: ExtensionKind
    title: str = Field(min_length=1, max_length=200)
    required_architecture: str = Field(min_length=1, max_length=120)
    required_assets: tuple[AssetRequirement, ...] = Field(default_factory=tuple, max_length=32)
    version: str = Field(min_length=1, max_length=64)
    license: str = Field(min_length=1, max_length=160)
    provenance: str = Field(min_length=1, max_length=1_000)
    demonstrated_operation: str = Field(min_length=1, max_length=1_000)
    checkpoint_hash: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    evidence_class: str = Field(
        default="deterministic_reference_transformer", min_length=1, max_length=80
    )
    supports_flow_surgery: bool = False
    notes: tuple[str, ...] = Field(default_factory=tuple, max_length=16)

    def descriptor(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "extension_id": self.extension_id,
            "kind": self.kind.value,
            "title": self.title,
            "required_architecture": self.required_architecture,
            "required_assets": [item.descriptor() for item in self.required_assets],
            "version": self.version,
            "license": self.license,
            "provenance": self.provenance,
            "demonstrated_operation": self.demonstrated_operation,
            "checkpoint_hash": self.checkpoint_hash,
            "evidence_class": self.evidence_class,
            "supports_flow_surgery": self.supports_flow_surgery,
            "notes": list(self.notes),
        }


class ArchitectureSignature(StrictModel):
    """Concrete architecture signature used for registry compatibility checks."""

    architecture: str = Field(min_length=1, max_length=120)
    is_moe: bool
    checkpoint_id: str = Field(min_length=1, max_length=200)
    checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    n_layers: int = Field(ge=1, le=4_096)
    d_model: int = Field(ge=1, le=65_536)
    n_heads: int = Field(ge=1, le=4_096)
    d_ff: int = Field(ge=1, le=1_000_000)
    vocab_size: int = Field(ge=1, le=2_000_000)
    max_seq_len: int = Field(ge=4, le=4_000_000)
    mlp_activation: str = Field(min_length=1, max_length=32)
    n_experts: int = Field(default=0, ge=0, le=4_096)
    top_k: int = Field(default=0, ge=0, le=4_096)
    kv_head_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    evidence_class: str = Field(
        default="deterministic_reference_transformer", min_length=1, max_length=80
    )

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class UnavailableExtensionState(StrictModel):
    """Explicit unavailable state shown instead of fabricating a result."""

    available: Literal[False] = False
    extension_id: str = Field(min_length=1, max_length=120)
    kind: ExtensionKind
    reason_code: str = Field(min_length=1, max_length=120)
    reason: str = Field(min_length=1, max_length=1_600)
    visible_state: str = Field(min_length=1, max_length=600)
    required_architecture: str = Field(min_length=1, max_length=120)
    missing_assets: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    details: dict[str, Any] = Field(default_factory=dict)

    def descriptor(self) -> dict[str, object]:
        payload = self.model_dump(mode="json")
        payload["available"] = False
        return payload


class ExtensionCompatibility(StrictModel):
    """Compatibility answer for one extension on one exact checkpoint."""

    extension_id: str = Field(min_length=1, max_length=120)
    kind: ExtensionKind
    available: bool
    reason: str = Field(min_length=1, max_length=1_600)
    visible_state: str = Field(min_length=1, max_length=600)
    required_architecture: str = Field(min_length=1, max_length=120)
    architecture_compatible: bool
    assets: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    missing_assets: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    unavailable_state: UnavailableExtensionState | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    def descriptor(self) -> dict[str, object]:
        return {
            "extension_id": self.extension_id,
            "kind": self.kind.value,
            "available": self.available,
            "reason": self.reason,
            "visible_state": self.visible_state,
            "required_architecture": self.required_architecture,
            "architecture_compatible": self.architecture_compatible,
            "assets": list(self.assets),
            "missing_assets": list(self.missing_assets),
            "unavailable_state": (
                self.unavailable_state.descriptor()
                if self.unavailable_state is not None
                else None
            ),
            "details": dict(self.details),
        }


@runtime_checkable
class CompatibleAsset(Protocol):
    """Common metadata/integrity surface of checkpoint-bound assets."""

    @property
    def asset_id(self) -> str: ...

    @property
    def asset_kind(self) -> AssetKind: ...

    @property
    def checkpoint_hash(self) -> str: ...

    @property
    def layer_index(self) -> int | None: ...

    @property
    def d_model(self) -> int: ...

    @property
    def asset_hash(self) -> str: ...

    @property
    def version(self) -> str: ...

    @property
    def license(self) -> str: ...

    @property
    def provenance(self) -> str: ...

    def verify_integrity(self) -> None: ...


def architecture_for_dense_backend(backend: ReferenceTransformer) -> ArchitectureSignature:
    """Architecture signature for the M5·3 dense reference transformer."""

    config = backend.config
    return ArchitectureSignature(
        architecture="dense_transformer",
        is_moe=False,
        checkpoint_id=config.checkpoint_id,
        checkpoint_hash=backend.identity.checkpoint_hash,
        n_layers=config.n_layers,
        d_model=config.d_model,
        n_heads=config.n_heads,
        d_ff=config.d_mlp,
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        mlp_activation=config.mlp_activation.value,
        evidence_class=backend.identity.evidence_class.value,
    )


class AssetRegistry:
    """Thread-safe registry of checkpoint-bound probe assets with integrity checks."""

    def __init__(self) -> None:
        self._assets: dict[str, CompatibleAsset] = {}
        self._lock = threading.RLock()

    def register(self, asset: CompatibleAsset) -> CompatibleAsset:
        if not isinstance(asset, CompatibleAsset):
            raise AssetCompatibilityError(
                "asset does not expose the compatible asset metadata/integrity surface",
                reason_code="invalid_asset_object",
            )
        if not asset.asset_id or len(asset.asset_id) > 100:
            raise AssetCompatibilityError(
                "asset_id must be 1..100 characters",
                reason_code="invalid_asset_id",
            )
        if not isinstance(asset.asset_kind, AssetKind):
            raise AssetCompatibilityError(
                f"unsupported asset kind {asset.asset_kind!r}",
                reason_code="invalid_asset_kind",
            )
        asset.verify_integrity()
        with self._lock:
            if asset.asset_id in self._assets:
                raise AssetCompatibilityError(
                    f"asset {asset.asset_id!r} is already registered",
                    reason_code="duplicate_asset_id",
                    asset_kind=asset.asset_kind.value,
                    actual={"asset_id": asset.asset_id},
                )
            self._assets[asset.asset_id] = asset
        return asset

    def remove(self, asset_id: str) -> None:
        with self._lock:
            if asset_id not in self._assets:
                raise AssetCompatibilityError(
                    f"asset {asset_id!r} is not registered",
                    reason_code="asset_missing",
                    details={"asset_id": asset_id},
                )
            del self._assets[asset_id]

    def clear(self) -> None:
        with self._lock:
            self._assets.clear()

    def assets(self, kind: AssetKind | None = None) -> tuple[CompatibleAsset, ...]:
        with self._lock:
            values = [
                asset
                for asset in self._assets.values()
                if kind is None or asset.asset_kind is kind
            ]
        return tuple(sorted(values, key=lambda item: item.asset_id))

    def get(self, asset_id: str) -> CompatibleAsset:
        with self._lock:
            asset = self._assets.get(asset_id)
        if asset is None:
            raise AssetCompatibilityError(
                f"asset {asset_id!r} is not registered",
                reason_code="asset_missing",
                details={"asset_id": asset_id},
            )
        return asset

    @staticmethod
    def _mismatch_reason(
        asset: CompatibleAsset,
        *,
        checkpoint_hash: str,
        layer_index: int | None,
        d_model: int,
        asset_hash: str | None,
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        if asset.checkpoint_hash != checkpoint_hash:
            reasons.append("checkpoint_hash_mismatch")
        if layer_index is not None and asset.layer_index != layer_index:
            reasons.append("layer_index_mismatch")
        if asset.d_model != d_model:
            reasons.append("d_model_mismatch")
        if asset_hash is not None and asset.asset_hash != asset_hash:
            reasons.append("asset_hash_mismatch")
        return tuple(reasons)

    def resolve(
        self,
        kind: AssetKind,
        *,
        checkpoint_hash: str,
        layer_index: int | None,
        d_model: int,
        asset_hash: str | None = None,
    ) -> CompatibleAsset:
        """Resolve one compatible verified asset or raise a typed compatibility error."""

        candidates = self.assets(kind)
        expected = {
            "asset_kind": kind.value,
            "checkpoint_hash": checkpoint_hash,
            "layer_index": layer_index,
            "d_model": d_model,
            "asset_hash": asset_hash,
        }
        if not candidates:
            raise AssetCompatibilityError(
                f"no {kind.value} asset is registered for this checkpoint",
                reason_code="asset_missing",
                asset_kind=kind.value,
                expected=expected,
            )
        best_asset: CompatibleAsset | None = None
        best_reasons: tuple[str, ...] | None = None
        for asset in candidates:
            reasons = self._mismatch_reason(
                asset,
                checkpoint_hash=checkpoint_hash,
                layer_index=layer_index,
                d_model=d_model,
                asset_hash=asset_hash,
            )
            if not reasons:
                try:
                    asset.verify_integrity()
                except AssetCompatibilityError as exc:
                    raise AssetCompatibilityError(
                        f"{kind.value} asset {asset.asset_id!r} failed integrity check: {exc}",
                        reason_code=exc.reason_code,
                        asset_kind=kind.value,
                        expected=expected,
                        actual={
                            "asset_id": asset.asset_id,
                            "asset_hash": asset.asset_hash,
                        },
                    ) from exc
                return asset
            if best_reasons is None or len(reasons) < len(best_reasons):
                best_asset = asset
                best_reasons = reasons
        assert best_reasons is not None and best_asset is not None
        reason_code = best_reasons[0]
        raise AssetCompatibilityError(
            f"{kind.value} asset {best_asset.asset_id!r} is incompatible: {reason_code}",
            reason_code=reason_code,
            asset_kind=kind.value,
            expected=expected,
            actual={
                "asset_id": best_asset.asset_id,
                "checkpoint_hash": best_asset.checkpoint_hash,
                "layer_index": best_asset.layer_index,
                "d_model": best_asset.d_model,
                "asset_hash": best_asset.asset_hash,
            },
        )

    def resolve_requirements(
        self, requirements: Sequence[AssetRequirement]
    ) -> tuple[CompatibleAsset, ...]:
        resolved: list[CompatibleAsset] = []
        for requirement in requirements:
            resolved.append(
                self.resolve(
                    requirement.asset_kind,
                    checkpoint_hash=requirement.checkpoint_hash,
                    layer_index=requirement.layer_index,
                    d_model=requirement.d_model,
                    asset_hash=requirement.asset_hash,
                )
            )
        return tuple(resolved)

    def _any_compatible(
        self,
        kind: AssetKind,
        *,
        checkpoint_hash: str,
        d_model: int,
    ) -> CompatibleAsset:
        candidates = self.assets(kind)
        expected = {
            "asset_kind": kind.value,
            "checkpoint_hash": checkpoint_hash,
            "d_model": d_model,
        }
        if not candidates:
            raise AssetCompatibilityError(
                f"no {kind.value} asset is registered for this checkpoint",
                reason_code="asset_missing",
                asset_kind=kind.value,
                expected=expected,
            )
        best_mismatch = "checkpoint_hash_mismatch"
        for asset in candidates:
            if asset.checkpoint_hash != checkpoint_hash or asset.d_model != d_model:
                continue
            asset.verify_integrity()
            return asset
        reasons = [
            self._mismatch_reason(
                asset,
                checkpoint_hash=checkpoint_hash,
                layer_index=None,
                d_model=d_model,
                asset_hash=None,
            )
            for asset in candidates
        ]
        if any("d_model_mismatch" in item for item in reasons):
            best_mismatch = "d_model_mismatch"
        raise AssetCompatibilityError(
            f"no compatible {kind.value} asset matches checkpoint/d_model",
            reason_code=best_mismatch,
            asset_kind=kind.value,
            expected=expected,
        )

    def asset_state(
        self,
        kind: AssetKind,
        *,
        checkpoint_hash: str,
        layer_index: int | None,
        d_model: int,
        extension_id: str | None = None,
        required_architecture: str = "dense_transformer",
    ) -> UnavailableExtensionState | None:
        """Return explicit unavailable state or ``None`` when a compatible asset exists."""

        try:
            if layer_index is None:
                self._any_compatible(kind, checkpoint_hash=checkpoint_hash, d_model=d_model)
            else:
                self.resolve(
                    kind,
                    checkpoint_hash=checkpoint_hash,
                    layer_index=layer_index,
                    d_model=d_model,
                )
        except AssetCompatibilityError as exc:
            if kind is AssetKind.SAE_DICTIONARY:
                visible = NO_COMPATIBLE_SAE_STATE
                kind_enum = ExtensionKind.SAE_FEATURE_PROBE
            elif kind is AssetKind.TUNED_LENS:
                visible = NO_COMPATIBLE_TUNED_LENS_STATE
                kind_enum = ExtensionKind.TUNED_LENS_PROBE
            else:
                visible = f"Unavailable for this checkpoint — no compatible {kind.value} asset"
                kind_enum = ExtensionKind.MOE_ROUTER_GATE
            return UnavailableExtensionState(
                extension_id=extension_id or f"{kind.value}_checkpoint",
                kind=kind_enum,
                reason_code=exc.reason_code,
                reason=str(exc),
                visible_state=visible,
                required_architecture=required_architecture,
                missing_assets=(f"{kind.value}:{exc.reason_code}",),
                details={"expected": exc.details.get("expected", {})},
            )
        return None


class NetworkExtensionRegistry:
    """Compatibility registry of extension declarations plus checkpoint assets."""

    def __init__(self, asset_registry: AssetRegistry | None = None) -> None:
        self._entries: dict[str, ExtensionRegistryEntry] = {}
        self._asset_registry = asset_registry if asset_registry is not None else AssetRegistry()
        self._lock = threading.RLock()

    @property
    def asset_registry(self) -> AssetRegistry:
        return self._asset_registry

    def register_entry(self, entry: ExtensionRegistryEntry) -> ExtensionRegistryEntry:
        with self._lock:
            if entry.extension_id in self._entries:
                raise NetworkExtensionError(
                    f"extension entry {entry.extension_id!r} is already registered",
                    reason_code="duplicate_extension_entry",
                    details={"extension_id": entry.extension_id},
                )
            self._entries[entry.extension_id] = entry
        return entry

    def get_entry(self, extension_id: str) -> ExtensionRegistryEntry:
        with self._lock:
            entry = self._entries.get(extension_id)
        if entry is None:
            raise NetworkExtensionError(
                f"extension entry {extension_id!r} is not registered",
                reason_code="extension_not_registered",
                details={"extension_id": extension_id},
            )
        return entry

    def has_entry(self, extension_id: str) -> bool:
        with self._lock:
            return extension_id in self._entries

    def entries(self, kind: ExtensionKind | None = None) -> tuple[ExtensionRegistryEntry, ...]:
        with self._lock:
            items = [
                entry
                for entry in self._entries.values()
                if kind is None or entry.kind is kind
            ]
        return tuple(sorted(items, key=lambda entry: entry.extension_id))

    def register_asset(self, asset: CompatibleAsset) -> CompatibleAsset:
        return self._asset_registry.register(asset)

    def register_asset_entry(
        self,
        *,
        extension_id: str,
        kind: ExtensionKind,
        asset: CompatibleAsset,
        title: str,
        required_architecture: str = "dense_transformer",
        demonstrated_operation: str | None = None,
        notes: Sequence[str] = (),
    ) -> ExtensionRegistryEntry:
        """Register a checkpoint-bound entry whose required asset matches ``asset``."""

        asset.verify_integrity()
        requirement = AssetRequirement(
            asset_kind=asset.asset_kind,
            checkpoint_hash=asset.checkpoint_hash,
            layer_index=asset.layer_index,
            d_model=asset.d_model,
            asset_hash=asset.asset_hash,
            note=f"asset {asset.asset_id} version {asset.version}",
        )
        entry = ExtensionRegistryEntry(
            extension_id=extension_id,
            kind=kind,
            title=title,
            required_architecture=required_architecture,
            required_assets=(requirement,),
            version=asset.version,
            license=asset.license,
            provenance=asset.provenance,
            demonstrated_operation=demonstrated_operation
            or (
                f"{kind.value} on {required_architecture} using verified asset "
                f"{asset.asset_id}"
            ),
            checkpoint_hash=asset.checkpoint_hash,
            notes=tuple(notes),
        )
        return self.register_entry(entry)

    def _unavailable(
        self,
        entry: ExtensionRegistryEntry,
        *,
        reason_code: str,
        reason: str,
        visible_state: str,
        missing_assets: Sequence[str] = (),
        details: dict[str, Any] | None = None,
    ) -> ExtensionCompatibility:
        state = UnavailableExtensionState(
            extension_id=entry.extension_id,
            kind=entry.kind,
            reason_code=reason_code,
            reason=reason,
            visible_state=visible_state,
            required_architecture=entry.required_architecture,
            missing_assets=tuple(missing_assets),
            details=dict(details or {}),
        )
        return ExtensionCompatibility(
            extension_id=entry.extension_id,
            kind=entry.kind,
            available=False,
            reason=reason,
            visible_state=visible_state,
            required_architecture=entry.required_architecture,
            architecture_compatible=False,
            missing_assets=tuple(missing_assets),
            unavailable_state=state,
            details=dict(details or {}),
        )

    def compatibility_for_architecture(
        self,
        extension_id: str,
        *,
        checkpoint_hash: str,
        architecture: ArchitectureSignature,
        layer_index: int | None = None,
    ) -> ExtensionCompatibility:
        """Evaluate compatibility using an explicit architecture and checkpoint hash."""

        entry = self.get_entry(extension_id)
        if entry.kind in MOE_EXTENSION_KINDS and not architecture.is_moe:
            reason = (
                f"{DENSE_NOT_MOE_REASON}: dense architecture "
                f"{architecture.architecture!r} cannot claim MoE support; MoE router "
                "gate/expert top-k overrides require a sparse MoE checkpoint"
            )
            return self._unavailable(
                entry,
                reason_code=DENSE_NOT_MOE_REASON,
                reason=reason,
                visible_state=f"Disabled — {DENSE_NOT_MOE_REASON}",
                details={"architecture": architecture.architecture, "is_moe": False},
            )
        if entry.required_architecture != architecture.architecture:
            reason = (
                f"architecture_mismatch: extension requires "
                f"{entry.required_architecture!r} but checkpoint is "
                f"{architecture.architecture!r}"
            )
            return self._unavailable(
                entry,
                reason_code="architecture_mismatch",
                reason=reason,
                visible_state=f"Disabled — architecture_mismatch ({architecture.architecture})",
                details={
                    "required_architecture": entry.required_architecture,
                    "architecture": architecture.architecture,
                },
            )
        if entry.checkpoint_hash is not None and entry.checkpoint_hash != checkpoint_hash:
            reason = (
                "checkpoint_hash_mismatch: extension entry is bound to a different "
                "checkpoint hash"
            )
            return self._unavailable(
                entry,
                reason_code="checkpoint_hash_mismatch",
                reason=reason,
                visible_state="Unavailable for this checkpoint — checkpoint_hash_mismatch",
                details={
                    "required_checkpoint_hash": entry.checkpoint_hash,
                    "actual_checkpoint_hash": checkpoint_hash,
                },
            )
        asset_ids: list[str] = []
        if entry.required_assets:
            try:
                resolved = self._asset_registry.resolve_requirements(entry.required_assets)
            except AssetCompatibilityError as exc:
                visible = (
                    NO_COMPATIBLE_SAE_STATE
                    if entry.kind is ExtensionKind.SAE_FEATURE_PROBE
                    else (
                        NO_COMPATIBLE_TUNED_LENS_STATE
                        if entry.kind is ExtensionKind.TUNED_LENS_PROBE
                        else f"Unavailable for this checkpoint — {exc.reason_code}"
                    )
                )
                return self._unavailable(
                    entry,
                    reason_code=exc.reason_code,
                    reason=str(exc),
                    visible_state=visible,
                    missing_assets=tuple(
                        f"{item.asset_kind.value}:layer={item.layer_index}:{item.asset_hash[:12]}"
                        for item in entry.required_assets
                    ),
                    details=dict(exc.details),
                )
            asset_ids.extend(asset.asset_id for asset in resolved)
        elif entry.kind in PROBE_EXTENSION_KINDS:
            asset_kind = (
                AssetKind.SAE_DICTIONARY
                if entry.kind is ExtensionKind.SAE_FEATURE_PROBE
                else AssetKind.TUNED_LENS
            )
            state = self._asset_registry.asset_state(
                asset_kind,
                checkpoint_hash=checkpoint_hash,
                layer_index=layer_index,
                d_model=architecture.d_model,
                extension_id=entry.extension_id,
                required_architecture=entry.required_architecture,
            )
            if state is not None:
                return self._unavailable(
                    entry,
                    reason_code=state.reason_code,
                    reason=state.reason,
                    visible_state=state.visible_state,
                    missing_assets=state.missing_assets,
                    details=dict(state.details),
                )
            try:
                if layer_index is None:
                    asset = self._asset_registry._any_compatible(
                        asset_kind,
                        checkpoint_hash=checkpoint_hash,
                        d_model=architecture.d_model,
                    )
                else:
                    asset = self._asset_registry.resolve(
                        asset_kind,
                        checkpoint_hash=checkpoint_hash,
                        layer_index=layer_index,
                        d_model=architecture.d_model,
                    )
                asset_ids.append(asset.asset_id)
            except AssetCompatibilityError as exc:
                return self._unavailable(
                    entry,
                    reason_code=exc.reason_code,
                    reason=str(exc),
                    visible_state=(
                        NO_COMPATIBLE_SAE_STATE
                        if entry.kind is ExtensionKind.SAE_FEATURE_PROBE
                        else NO_COMPATIBLE_TUNED_LENS_STATE
                    ),
                    missing_assets=(f"{asset_kind.value}:{exc.reason_code}",),
                    details=dict(exc.details),
                )
        return ExtensionCompatibility(
            extension_id=entry.extension_id,
            kind=entry.kind,
            available=True,
            reason="compatible architecture, checkpoint and verified assets satisfied",
            visible_state="Available",
            required_architecture=entry.required_architecture,
            architecture_compatible=True,
            assets=tuple(asset_ids),
        )

    def compatibility(
        self,
        extension_id: str,
        *,
        identity: ResearchModelIdentity,
        architecture: ArchitectureSignature,
        layer_index: int | None = None,
    ) -> ExtensionCompatibility:
        """Evaluate architecture/checkpoint/asset compatibility for one checkpoint."""

        return self.compatibility_for_architecture(
            extension_id,
            checkpoint_hash=identity.checkpoint_hash,
            architecture=architecture,
            layer_index=layer_index,
        )

    def sae_availability(
        self,
        *,
        identity: ResearchModelIdentity,
        architecture: ArchitectureSignature,
        layer_index: int | None = None,
    ) -> UnavailableExtensionState | None:
        """Return the exact unavailable SAE state or ``None`` when compatible."""

        entry = self.get_entry("sae_feature_probe")
        compat = self.compatibility(
            entry.extension_id,
            identity=identity,
            architecture=architecture,
            layer_index=layer_index,
        )
        if compat.available:
            return None
        return compat.unavailable_state

    def tuned_lens_availability(
        self,
        *,
        identity: ResearchModelIdentity,
        architecture: ArchitectureSignature,
        layer_index: int | None = None,
    ) -> UnavailableExtensionState | None:
        entry = self.get_entry("tuned_lens_probe")
        compat = self.compatibility(
            entry.extension_id,
            identity=identity,
            architecture=architecture,
            layer_index=layer_index,
        )
        if compat.available:
            return None
        return compat.unavailable_state


class CrossModelExtensionComparison(StrictModel):
    """Two-model comparison notice that names both models and disclaims equivalence."""

    extension_kind: ExtensionKind
    research_model: str = Field(min_length=1, max_length=400)
    comparison_model: str = Field(min_length=1, max_length=400)
    disclosure: CrossModelDisclosure
    statement: str = Field(min_length=1, max_length=1_600)
    equivalence_of_hidden_internals_disclaimed: Literal[True] = True
    cross_model_claim_allowed: Literal[False] = False

    def descriptor(self) -> dict[str, object]:
        return {
            "extension_kind": self.extension_kind.value,
            "research_model": self.research_model,
            "comparison_model": self.comparison_model,
            "disclosure": self.disclosure.descriptor(),
            "statement": self.statement,
            "equivalence_of_hidden_internals_disclaimed": (
                self.equivalence_of_hidden_internals_disclaimed
            ),
            "cross_model_claim_allowed": self.cross_model_claim_allowed,
        }


def build_cross_model_comparison(
    *,
    research_identity: ResearchModelIdentity,
    comparison_model: str | ResearchModelIdentity,
    extension_kind: ExtensionKind,
) -> CrossModelExtensionComparison:
    """Name both models explicitly and disclaim equivalence of hidden internals."""

    research_label = (
        f"research model {research_identity.label} "
        f"({research_identity.evidence_class.value})"
    )
    if isinstance(comparison_model, ResearchModelIdentity):
        comparison_label = (
            f"comparison model {comparison_model.label} "
            f"({comparison_model.evidence_class.value})"
        )
        comparison_identity = comparison_model
    else:
        label = comparison_model.strip() or "unspecified comparison model"
        comparison_label = f"comparison model {label}"
        comparison_identity = None
    statement = (
        f"Inspecting or editing {research_label} exposes only that model's own weights, "
        f"activations, logits and KV cache. It does not reveal {comparison_label}'s hidden "
        f"internals, and this does not establish equivalence of hidden internals with "
        f"{comparison_label}."
    )
    if len(statement) > 1_600:
        statement = statement[:1_597] + "..."
    disclosure = CrossModelDisclosure(
        research_model=research_label,
        everyday_model=comparison_label,
        statement=statement,
        research_identity=research_identity,
        everyday_vlm=None,
    )
    _ = comparison_identity
    return CrossModelExtensionComparison(
        extension_kind=extension_kind,
        research_model=research_label,
        comparison_model=comparison_label,
        disclosure=disclosure,
        statement=statement,
    )


def _builtin_entries() -> tuple[ExtensionRegistryEntry, ...]:
    return (
        ExtensionRegistryEntry(
            extension_id="moe_router_gate",
            kind=ExtensionKind.MOE_ROUTER_GATE,
            title="MoE router gate override",
            required_architecture="sparse_moe_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance=(
                "M7·4 ReferenceMoETransformer deterministic synthetic sparse MoE "
                "(evidence_class=deterministic_reference_moe); real pretrained MoE "
                "verification is unverified on linux-x64 without an open-weight MoE checkpoint"
            ),
            demonstrated_operation=(
                "Router gate logit override changing expert routing and logits with exact "
                "baseline restoration parity on deterministic_reference_moe"
            ),
            evidence_class="deterministic_reference_moe",
        ),
        ExtensionRegistryEntry(
            extension_id="moe_expert_topk",
            kind=ExtensionKind.MOE_EXPERT_TOPK,
            title="MoE expert top-k forcing and ablation",
            required_architecture="sparse_moe_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance=(
                "M7·4 ReferenceMoETransformer deterministic synthetic sparse MoE "
                "(evidence_class=deterministic_reference_moe); dense models are disabled "
                "with architecture_is_dense_not_moe"
            ),
            demonstrated_operation=(
                "Forced expert top-k selection, single-expert ablation (zero contribution) "
                "and baseline reset parity on deterministic_reference_moe"
            ),
            evidence_class="deterministic_reference_moe",
        ),
        ExtensionRegistryEntry(
            extension_id="tuned_lens_probe",
            kind=ExtensionKind.TUNED_LENS_PROBE,
            title="Tuned lens affine probe",
            required_architecture="dense_transformer",
            version="1.0",
            license="asset-specific",
            provenance="per-checkpoint SHA-256-bound TunedLensAsset or explicit sandbox training",
            demonstrated_operation=(
                "Layer-wise tuned-lens readout using a checkpoint-bound affine translator "
                "asset or explicit sandbox probe-training job; baseline logit lens is never "
                "silently relabeled as a tuned lens"
            ),
        ),
        ExtensionRegistryEntry(
            extension_id="sae_feature_probe",
            kind=ExtensionKind.SAE_FEATURE_PROBE,
            title="SAE feature probe",
            required_architecture="dense_transformer",
            version="1.0",
            license="asset-specific",
            provenance="per-checkpoint/layer SHA-256-bound SAEAsset dictionary",
            demonstrated_operation=(
                "SAE feature encoding, sparsity inspection, feature clamping/ablation and "
                "baseline restoration parity; missing asset shows exact unavailable state"
            ),
        ),
        ExtensionRegistryEntry(
            extension_id="attention_mask_override",
            kind=ExtensionKind.ATTENTION_MASK_OVERRIDE,
            title="Attention-mask override",
            required_architecture="dense_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance="M7·4 FlowSurgeryEngine with M7·1 CaptureBudget and named tensor axes",
            demonstrated_operation=(
                "Custom causal/head attention-mask override with named-axis CaptureBudget "
                "captures, cooperative cancellation and exact restoration parity"
            ),
            supports_flow_surgery=True,
        ),
        ExtensionRegistryEntry(
            extension_id="layer_skip",
            kind=ExtensionKind.LAYER_SKIP,
            title="Layer skip",
            required_architecture="dense_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance="M7·4 FlowSurgeryEngine / M7·1 intervention plugin registry",
            demonstrated_operation=(
                "Skip named transformer layer(s) by residual bypass with restoration parity "
                "and equivalent isolated zero-output edits"
            ),
            supports_flow_surgery=True,
        ),
        ExtensionRegistryEntry(
            extension_id="layer_reorder",
            kind=ExtensionKind.LAYER_REORDER,
            title="Layer reorder",
            required_architecture="dense_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance="M7·4 FlowSurgeryEngine executing transformer blocks in a validated order",
            demonstrated_operation=(
                "Execute transformer blocks in a permutation of layer order with named-axis "
                "captures and restoration parity"
            ),
            supports_flow_surgery=True,
        ),
        ExtensionRegistryEntry(
            extension_id="early_exit",
            kind=ExtensionKind.EARLY_EXIT,
            title="Early-exit projection",
            required_architecture="dense_transformer",
            version="1.0",
            license="deterministic-reference-fixture",
            provenance=(
                "M7·4 FlowSurgeryEngine projecting an early residual through "
                "ln_final/LM head"
            ),
            demonstrated_operation=(
                "Early-exit projection after a named layer through final layer norm and LM "
                "head with restoration parity"
            ),
            supports_flow_surgery=True,
        ),
        ExtensionRegistryEntry(
            extension_id="scratch_topology",
            kind=ExtensionKind.SCRATCH_TOPOLOGY,
            title="Scratch topology sandbox",
            required_architecture="scratch_reinitialized_transformer",
            version="1.0",
            license="scratch-generated",
            provenance=(
                "M7·4 ScratchTopologySandbox newly reinitialized scratch models only; "
                "pretrained/base shape edits fail with PretrainedTopologyEditForbiddenError"
            ),
            demonstrated_operation=(
                "Reinitialize scratch topology with changed n_heads/n_layers/d_model/d_ff/"
                "activation/GQA kv-head ratio after M5·3 preflight caps, with cooperative "
                "cancellation and clean atomic discard"
            ),
            evidence_class="scratch_reinitialized",
            notes=("shape-changing edits are forbidden on pretrained/base checkpoints",),
        ),
    )


def default_extension_registry() -> NetworkExtensionRegistry:
    """Fresh registry preloaded with the M7·4 built-in extension catalog."""

    registry = NetworkExtensionRegistry()
    for entry in _builtin_entries():
        registry.register_entry(entry)
    return registry


CompatibilityRegistry = NetworkExtensionRegistry
default_network_extension_registry = default_extension_registry


_SHARED_REGISTRY: NetworkExtensionRegistry | None = None
_SHARED_LOCK = threading.Lock()


def shared_network_extension_registry() -> NetworkExtensionRegistry:
    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        if _SHARED_REGISTRY is None:
            _SHARED_REGISTRY = default_extension_registry()
        return _SHARED_REGISTRY


def reset_shared_network_extension_registry_for_tests() -> None:
    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        _SHARED_REGISTRY = None


__all__ = [
    "DENSE_NOT_MOE_REASON",
    "EXTENSION_KIND_ORDER",
    "FLOW_SURGERY_KINDS",
    "MOE_EXTENSION_KINDS",
    "NETWORK_EXTENSIONS_API_VERSION",
    "NO_COMPATIBLE_SAE_STATE",
    "NO_COMPATIBLE_TUNED_LENS_STATE",
    "PROBE_EXTENSION_KINDS",
    "SCRATCH_ONLY_TOPOLOGY_BADGE",
    "ArchitectureSignature",
    "AssetKind",
    "AssetRegistry",
    "AssetRequirement",
    "CompatibilityRegistry",
    "CompatibleAsset",
    "CrossModelExtensionComparison",
    "ExtensionCompatibility",
    "ExtensionKind",
    "ExtensionRegistryEntry",
    "NetworkExtensionRegistry",
    "UnavailableExtensionState",
    "architecture_for_dense_backend",
    "build_cross_model_comparison",
    "default_extension_registry",
    "default_network_extension_registry",
    "reset_shared_network_extension_registry_for_tests",
    "shared_network_extension_registry",
]
