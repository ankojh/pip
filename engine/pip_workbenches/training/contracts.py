"""Shared Training Lab plugin registry and DPO/GRPO public contracts (M8·1).

This module owns *contracts only* for DPO (M8·2) and GRPO (M8·3):

* :class:`TrainingMethodPlugin` / :class:`TrainingMethodRegistry` — runtime
  registration API so later method plugins register without editing M8·1 files.
* :class:`DPOReferenceContract` / :class:`DPOBatch` — explicit frozen-reference
  and preference-batch contract for M8·2 (no DPO training implementation here).
* :class:`GRPORolloutContract` / :class:`GRPORolloutSample` /
  :class:`RewardVerifierProtocol` — explicit rollout/reward contract for M8·3
  (no GRPO loop or verifier implementation here).
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Final, Literal, Protocol, runtime_checkable

from pydantic import Field

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.training.datasets import (
    PreferencePairExample,
    RolloutContract,
    RolloutSample,
)
from pip_workbenches.training.errors import (
    TrainingMethodNotFoundError,
    TrainingMethodRegistrationError,
)

TRAINING_METHOD_REGISTRY_API_VERSION: Final = "m8.1.training-methods.v1"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,99}$"
HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"


class TrainingMethodKind(StrEnum):
    """Post-training method families."""

    SFT = "sft"
    DPO = "dpo"
    GRPO = "grpo"


class TrainingMethodSpec(StrictModel):
    """Versioned declaration of one training method plugin."""

    schema_version: Literal["m8.1.training_method_spec.v1"] = (
        "m8.1.training_method_spec.v1"
    )
    method_id: str = Field(pattern=_OPAQUE_ID)
    kind: TrainingMethodKind
    version: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=1_000)
    implementation_owner: str = Field(min_length=1, max_length=64)
    implemented: bool = True
    contract_only: bool = False
    supports_lora: bool = True
    supports_full_weight: bool = True
    requires_reference_model: bool = False
    requires_reward_verifier: bool = False
    limits: tuple[str, ...] = Field(default_factory=tuple, max_length=32)


@runtime_checkable
class TrainingMethodPlugin(Protocol):
    """Runtime plugin interface consumed by the L4 Training Lab."""

    @property
    def spec(self) -> TrainingMethodSpec: ...

    def run(self, request: Any = None) -> Any: ...


class TrainingMethodRegistry:
    """Thread-safe registry of training method plugins."""

    def __init__(
        self, *, api_version: str = TRAINING_METHOD_REGISTRY_API_VERSION
    ) -> None:
        self._api_version = api_version
        self._plugins: dict[str, TrainingMethodPlugin] = {}
        self._lock = threading.RLock()

    @property
    def api_version(self) -> str:
        """Frozen registry API version."""

        return self._api_version

    def register(self, plugin: TrainingMethodPlugin) -> TrainingMethodPlugin:
        """Register one plugin; duplicate ids fail closed."""

        spec = getattr(plugin, "spec", None)
        if not isinstance(spec, TrainingMethodSpec):
            raise TrainingMethodRegistrationError(
                "a training method plugin must expose a TrainingMethodSpec as .spec"
            )
        if not callable(getattr(plugin, "run", None)):
            raise TrainingMethodRegistrationError(
                "a training method plugin must implement run(request)"
            )
        with self._lock:
            if spec.method_id in self._plugins:
                raise TrainingMethodRegistrationError(
                    f"training method {spec.method_id!r} is already registered"
                )
            self._plugins[spec.method_id] = plugin
        return plugin

    def get(self, method_id: str) -> TrainingMethodPlugin:
        """Return a registered plugin by id or raise an honest error."""

        with self._lock:
            plugin = self._plugins.get(method_id)
        if plugin is None:
            available = ", ".join(sorted(self._plugins)) or "none"
            raise TrainingMethodNotFoundError(
                f"training method {method_id!r} is not registered; available: "
                f"{available}"
            )
        return plugin

    def get_spec(self, method_id: str) -> TrainingMethodSpec:
        """Return the registered plugin's spec by id."""

        return self.get(method_id).spec

    def list(
        self, kind: TrainingMethodKind | str | None = None
    ) -> tuple[TrainingMethodSpec, ...]:
        """List registered method specs, optionally filtered by kind."""

        resolved: TrainingMethodKind | None = None
        if kind is not None:
            if isinstance(kind, TrainingMethodKind):
                resolved = kind
            else:
                try:
                    resolved = TrainingMethodKind(str(kind))
                except ValueError as exc:
                    raise TrainingMethodRegistrationError(
                        f"unknown training method kind {kind!r}"
                    ) from exc
        with self._lock:
            specs = [
                plugin.spec
                for plugin in self._plugins.values()
                if resolved is None or plugin.spec.kind is resolved
            ]
        return tuple(sorted(specs, key=lambda spec: spec.method_id))

    def unregister(self, method_id: str) -> None:
        """Remove one registration (isolated tests/composition only)."""

        with self._lock:
            if method_id not in self._plugins:
                raise TrainingMethodNotFoundError(
                    f"training method {method_id!r} is not registered"
                )
            del self._plugins[method_id]

    def __contains__(self, method_id: object) -> bool:
        if not isinstance(method_id, str):
            return False
        with self._lock:
            return method_id in self._plugins

    def __len__(self) -> int:
        with self._lock:
            return len(self._plugins)


_SHARED_REGISTRY: TrainingMethodRegistry | None = None
_SHARED_LOCK = threading.Lock()


def shared_training_method_registry() -> TrainingMethodRegistry:
    """Process-wide registry that M8·2/M8·3 add method plugins to."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        if _SHARED_REGISTRY is None:
            _SHARED_REGISTRY = TrainingMethodRegistry()
        return _SHARED_REGISTRY


def register_training_method(plugin: TrainingMethodPlugin) -> TrainingMethodPlugin:
    """Public registration API for M8·2/M8·3 method plugins."""

    return shared_training_method_registry().register(plugin)


def get_training_method(method_id: str) -> TrainingMethodPlugin:
    """Get one registered training method plugin."""

    return shared_training_method_registry().get(method_id)


def list_training_methods(
    kind: TrainingMethodKind | str | None = None,
) -> tuple[TrainingMethodSpec, ...]:
    """List all registered training method specs."""

    return shared_training_method_registry().list(kind=kind)


def reset_shared_training_method_registry_for_tests() -> None:
    """Reset the process-wide registry (test isolation only)."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        _SHARED_REGISTRY = None


# ------------------------------------------------------------ DPO contract


class DPOReferenceContract(StrictModel):
    """Frozen-reference contract for DPO runs implemented by M8·2."""

    schema_version: Literal["m8.1.dpo_reference.v1"] = "m8.1.dpo_reference.v1"
    contract_id: str = Field(pattern=_OPAQUE_ID)
    dataset_id: str = Field(pattern=_OPAQUE_ID)
    dataset_version: int = Field(ge=1)
    base_weights_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    reference_checkpoint_id: str = Field(min_length=1, max_length=200)
    reference_checkpoint_revision: str = Field(min_length=1, max_length=128)
    beta: float = Field(gt=0.0, le=100.0)
    reference_frozen: Literal[True] = True
    reference_updated_by_optimizer: Literal[False] = False
    loss_definition: Literal["dpo_sigmoid_pairwise_logratio"] = (
        "dpo_sigmoid_pairwise_logratio"
    )
    sequence_axis: Literal["chosen_rejected,batch,sequence"] = (
        "chosen_rejected,batch,sequence"
    )
    token_axis: Literal["vocab"] = "vocab"
    mask_axis: Literal["batch,sequence"] = "batch,sequence"
    implementation_owner: Literal["M8·2"] = "M8·2"
    implemented_by_m8_1: Literal[False] = False


class DPOBatch(StrictModel):
    """Preference-pair batch contract consumed by the M8·2 DPO implementation."""

    schema_version: Literal["m8.1.dpo_batch.v1"] = "m8.1.dpo_batch.v1"
    batch_id: str = Field(pattern=_OPAQUE_ID)
    contract_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    pairs: tuple[PreferencePairExample, ...] = Field(min_length=1, max_length=256)
    chosen_token_ids: tuple[tuple[int, ...], ...] = Field(default_factory=tuple)
    rejected_token_ids: tuple[tuple[int, ...], ...] = Field(default_factory=tuple)
    chosen_loss_masks: tuple[tuple[bool, ...], ...] = Field(default_factory=tuple)
    rejected_loss_masks: tuple[tuple[bool, ...], ...] = Field(default_factory=tuple)
    sequence_axis: Literal["chosen_rejected,batch,sequence"] = (
        "chosen_rejected,batch,sequence"
    )
    token_axis: Literal["vocab"] = "vocab"
    implementation_owner: Literal["M8·2"] = "M8·2"
    implemented_by_m8_1: Literal[False] = False

    @property
    def pair_ids(self) -> tuple[str, ...]:
        """Ordered pair ids in this batch."""

        return tuple(pair.pair_id for pair in self.pairs)


# ----------------------------------------------------------- GRPO contract


class GRPORolloutContract(RolloutContract):
    """GRPO rollout/reward contract (implementation owned by M8·3)."""

    schema_version: str = "m8.1.grpo_rollout_contract.v1"
    implementation_owner: Literal["M8·3"] = "M8·3"
    implemented_by_m8_1: Literal[False] = False


class GRPORolloutSample(RolloutSample):
    """Typed GRPO rollout sample (implementation owned by M8·3)."""


class RewardVerification(StrictModel):
    """Result returned by a deterministic verifiable-reward implementation."""

    reward: float
    passed: bool
    components: dict[str, float] = Field(default_factory=dict)
    detail: str = Field(default="", max_length=1_000)


@runtime_checkable
class RewardVerifierProtocol(Protocol):
    """Verifiable-reward verifier interface consumed by M8·3 GRPO."""

    @property
    def verifier_id(self) -> str: ...

    def verify(
        self,
        *,
        prompt: str,
        completion_text: str,
        config: Mapping[str, JsonValue],
    ) -> RewardVerification: ...


__all__ = [
    "TRAINING_METHOD_REGISTRY_API_VERSION",
    "DPOBatch",
    "DPOReferenceContract",
    "GRPORolloutContract",
    "GRPORolloutSample",
    "RewardVerification",
    "RewardVerifierProtocol",
    "TrainingMethodKind",
    "TrainingMethodPlugin",
    "TrainingMethodRegistry",
    "TrainingMethodSpec",
    "get_training_method",
    "list_training_methods",
    "register_training_method",
    "reset_shared_training_method_registry_for_tests",
    "shared_training_method_registry",
]
