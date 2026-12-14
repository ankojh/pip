"""LoRA adapter lifecycle: attach, hot-swap, stack, scale, detach and bake (M7·2).

Every adapter mutation goes through the M5·3 :class:`ModelSession` methods
(``attach_adapter`` / ``set_active_adapters`` / ``detach_adapter`` /
``reset_adapters``) so dependent KV/prefix caches are invalidated and the
session generation/epoch advances; stale cache reuse therefore fails with
:class:`StaleCacheBindingError`. Baking writes a new cloned checkpoint through
:class:`WeightCheckpointManager` and never mutates base weights.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.session.artifacts import ArtifactKind
from pip_workbenches.session.reference_backend import (
    AdapterSpec,
    FloatArray,
    LoRAAdapter,
    ReferenceTransformerConfig,
    create_lora_adapter,
)
from pip_workbenches.session.session import ModelSession, ModelSessionManager
from pip_workbenches.weights.checkpoint_manager import (
    CheckpointArtifact,
    WeightCheckpointManager,
)
from pip_workbenches.weights.errors import WeightAdapterError
from pip_workbenches.weights.manifest import AdapterScalingRecord, WeightOperation


class AdapterStateReport(StrictModel):
    """Immutable report for one adapter lifecycle mutation and cache invalidation."""

    action: str = Field(min_length=1, max_length=64)
    adapter_id: str | None = None
    active_adapter_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    attached_adapter_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    generation_before: int = Field(ge=0)
    generation_after: int = Field(ge=0)
    caches_invalidated: bool
    prefixes_invalidated: int = Field(ge=0)
    active_adapter_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    rank: int | None = Field(default=None, ge=1)
    alpha: float | None = Field(default=None, gt=0.0)
    alpha_over_rank: float | None = Field(default=None, gt=0.0)
    multiplier: float | None = None
    effective_scale: float | None = None
    digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_modules: tuple[str, ...] = Field(default_factory=tuple, max_length=32)
    detail: str = Field(min_length=1, max_length=1_000)


class AdapterBaselineDiff(StrictModel):
    """Instant baseline comparison for the current active adapter stack."""

    baseline_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    current_base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_weights_unchanged: bool
    active_adapter_ids: tuple[str, ...] = Field(default_factory=tuple, max_length=64)
    generation: int = Field(ge=0)
    parameter_delta_l2: float = Field(ge=0.0)
    parameter_delta_max_abs: float = Field(ge=0.0)
    changed_parameter_fraction: float = Field(ge=0.0, le=1.0)
    logits_max_abs_diff: float = Field(ge=0.0)
    logits_mean_abs_diff: float = Field(ge=0.0)
    target_token_before: int = Field(ge=0)
    target_token_after: int = Field(ge=0)
    target_token_changed: bool
    detail: str = Field(min_length=1, max_length=1_000)


@dataclass(frozen=True)
class _AdapterRecord:
    spec: AdapterSpec
    a: Mapping[str, FloatArray]
    b: Mapping[str, FloatArray]
    multiplier: float

    @property
    def adapter_id(self) -> str:
        return self.spec.adapter_id

    @property
    def alpha_over_rank(self) -> float:
        return self.spec.scale

    @property
    def effective_scale(self) -> float:
        return self.multiplier * self.spec.scale


class LoRAAdapterManager:
    """Manage hot-swappable LoRA adapters over one M5·3 ModelSession."""

    def __init__(
        self,
        source: CheckpointArtifact,
        *,
        manager: WeightCheckpointManager,
        session_manager: ModelSessionManager | None = None,
        session_id: str | None = None,
        session: ModelSession | None = None,
    ) -> None:
        self._source = source
        self._manager = manager
        self._records: dict[str, _AdapterRecord] = {}
        self._owned_session_manager: ModelSessionManager | None = None
        if session is not None:
            self._session = session
            self._session_manager = session_manager
        else:
            backend = source.load_backend()
            if session_manager is not None:
                resolved_manager = session_manager
                resolved_backend = backend
                opened = resolved_manager.open_session(
                    session_id=session_id or f"weights-{source.artifact_id}"[:64],
                    backend=resolved_backend,
                    clone_backend=True,
                )
                self._session_manager = resolved_manager
                self._session = opened
            else:
                resolved_manager = ModelSessionManager(backend=backend)
                resolved_backend = backend
                opened = resolved_manager.open_session(
                    session_id=session_id or f"weights-{source.artifact_id}"[:64],
                    backend=resolved_backend,
                    clone_backend=True,
                )
                self._owned_session_manager = resolved_manager
                self._session_manager = resolved_manager
                self._session = opened
        if self._session.backend.base_weights_sha256 != source.weights_sha256:
            raise WeightAdapterError(
                "session backend base weights do not match the source weight artifact",
                source_weights_sha256=source.weights_sha256,
                session_base_weights_sha256=self._session.backend.base_weights_sha256,
            )
        if self._session.backend.config != source.manifest.architecture:
            raise WeightAdapterError(
                "session backend architecture does not match the source weight artifact"
            )

    def __enter__(self) -> LoRAAdapterManager:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close an internally owned session manager; external sessions stay open."""

        if self._owned_session_manager is not None:
            self._owned_session_manager.close()
            self._owned_session_manager = None

    @property
    def session(self) -> ModelSession:
        """Isolated M5·3 session owning the backend and cache invalidation."""

        return self._session

    @property
    def source(self) -> CheckpointArtifact:
        """Immutable/cloned source artifact this adapter workspace starts from."""

        return self._source

    @property
    def manager(self) -> WeightCheckpointManager:
        """Checkpoint manager used for preflight and adapter baking."""

        return self._manager

    @property
    def config(self) -> ReferenceTransformerConfig:
        """Base architecture config every adapter must validate against."""

        return self._session.backend.config

    @property
    def active_adapter_ids(self) -> tuple[str, ...]:
        """Active adapters in stacking order."""

        return self._session.backend.active_adapter_ids

    @property
    def attached_adapter_ids(self) -> tuple[str, ...]:
        """Every attached adapter in deterministic id order."""

        return tuple(sorted(self._records))

    def _record(self, adapter_id: str) -> _AdapterRecord:
        record = self._records.get(adapter_id)
        if record is None:
            raise WeightAdapterError(
                f"adapter {adapter_id!r} is not attached", adapter_id=adapter_id
            )
        return record

    def _resolve_adapter(
        self,
        adapter: LoRAAdapter | None,
        spec: AdapterSpec | None,
        a: Mapping[str, npt.NDArray[Any]] | None,
        b: Mapping[str, npt.NDArray[Any]] | None,
    ) -> LoRAAdapter:
        if adapter is not None:
            if spec is not None or a is not None or b is not None:
                raise WeightAdapterError(
                    "pass either a LoRAAdapter or spec/a/b, not both"
                )
            resolved = adapter
        else:
            if spec is None:
                raise WeightAdapterError("adapter attach requires a spec or LoRAAdapter")
            if (a is None) != (b is None):
                raise WeightAdapterError("provide both A and B matrices or neither")
            if a is None and b is None:
                resolved = create_lora_adapter(spec, self.config)
            else:
                assert a is not None and b is not None
                resolved = LoRAAdapter(
                    spec=spec,
                    a={
                        key: np.asarray(value, dtype=self.config.np_dtype)
                        for key, value in a.items()
                    },
                    b={
                        key: np.asarray(value, dtype=self.config.np_dtype)
                        for key, value in b.items()
                    },
                )
        resolved.validate_against(self.config)
        for key, value in resolved.a.items():
            if not bool(np.all(np.isfinite(value))):
                raise WeightAdapterError(
                    f"adapter {resolved.spec.adapter_id!r} matrix A[{key!r}] is non-finite"
                )
        for key, value in resolved.b.items():
            if not bool(np.all(np.isfinite(value))):
                raise WeightAdapterError(
                    f"adapter {resolved.spec.adapter_id!r} matrix B[{key!r}] is non-finite"
                )
        return resolved

    @staticmethod
    def _validate_multiplier(multiplier: float) -> float:
        if not math.isfinite(float(multiplier)):
            raise WeightAdapterError("adapter multiplier must be finite")
        return float(multiplier)

    def _scaled_b(
        self, b: Mapping[str, FloatArray], multiplier: float
    ) -> dict[str, FloatArray]:
        dtype = self.config.np_dtype
        if multiplier == 1.0:
            return {key: np.array(value, copy=True) for key, value in b.items()}
        scaled: dict[str, FloatArray] = {}
        for key, value in b.items():
            candidate = np.asarray(
                np.asarray(value, dtype=dtype) * multiplier, dtype=dtype
            )
            if not bool(np.all(np.isfinite(candidate))):
                raise WeightAdapterError(
                    f"scaled adapter matrix B[{key!r}] is non-finite for multiplier "
                    f"{multiplier!r}"
                )
            scaled[key] = candidate
        return scaled

    def _prefix_count(self) -> int:
        return len(self._session.active_prefixes())

    def _make_report(
        self,
        *,
        action: str,
        record: _AdapterRecord | None,
        generation_before: int,
        prefixes_before: int,
        detail: str,
    ) -> AdapterStateReport:
        after = self._session.generation
        effective_digest: str | None = None
        if record is not None and record.adapter_id in self._session.backend.active_adapter_ids:
            effective_digest = self._session.backend.adapter(record.adapter_id).digest()
        elif record is not None:
            try:
                effective_digest = self._session.backend.adapter(record.adapter_id).digest()
            except KeyError:
                effective_digest = None
        return AdapterStateReport(
            action=action,
            adapter_id=record.adapter_id if record is not None else None,
            active_adapter_ids=self._session.backend.active_adapter_ids,
            attached_adapter_ids=self.attached_adapter_ids,
            generation_before=generation_before,
            generation_after=after,
            caches_invalidated=after > generation_before,
            prefixes_invalidated=prefixes_before if after > generation_before else 0,
            active_adapter_hash=self._session.backend.active_adapter_hash,
            rank=record.spec.rank if record is not None else None,
            alpha=record.spec.alpha if record is not None else None,
            alpha_over_rank=record.alpha_over_rank if record is not None else None,
            multiplier=record.multiplier if record is not None else None,
            effective_scale=record.effective_scale if record is not None else None,
            digest=effective_digest,
            target_modules=record.spec.target_modules if record is not None else (),
            detail=detail,
        )

    # ------------------------------------------------------------- mutations

    def attach(
        self,
        adapter: LoRAAdapter | None = None,
        *,
        spec: AdapterSpec | None = None,
        a: Mapping[str, npt.NDArray[Any]] | None = None,
        b: Mapping[str, npt.NDArray[Any]] | None = None,
        multiplier: float = 1.0,
        activate: bool = True,
    ) -> AdapterStateReport:
        """Attach a LoRA adapter with effective scale ``multiplier * alpha/r``."""

        resolved_multiplier = self._validate_multiplier(multiplier)
        resolved = self._resolve_adapter(adapter, spec, a, b)
        adapter_id = resolved.spec.adapter_id
        if adapter_id in self._records:
            raise WeightAdapterError(
                f"adapter {adapter_id!r} is already attached; use hot_swap or detach",
                adapter_id=adapter_id,
            )
        record = _AdapterRecord(
            spec=resolved.spec,
            a={key: np.array(value, copy=True) for key, value in resolved.a.items()},
            b={key: np.array(value, copy=True) for key, value in resolved.b.items()},
            multiplier=resolved_multiplier,
        )
        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        self._session.attach_adapter(
            resolved.spec,
            a={key: np.array(value, copy=True) for key, value in record.a.items()},
            b=self._scaled_b(record.b, resolved_multiplier),
            activate=activate,
        )
        self._records[adapter_id] = record
        return self._make_report(
            action="attach",
            record=record,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail=(
                f"attached LoRA adapter {adapter_id!r} rank={record.spec.rank} "
                f"alpha/r={record.alpha_over_rank:.6g} multiplier={resolved_multiplier:.6g} "
                f"effective_scale={record.effective_scale:.6g}; ModelSession caches invalidated"
            ),
        )

    def hot_swap(
        self,
        adapter: LoRAAdapter | None = None,
        *,
        spec: AdapterSpec | None = None,
        a: Mapping[str, npt.NDArray[Any]] | None = None,
        b: Mapping[str, npt.NDArray[Any]] | None = None,
        multiplier: float = 1.0,
    ) -> AdapterStateReport:
        """Replace an attached adapter (same id) or activate a new adapter hot."""

        resolved_multiplier = self._validate_multiplier(multiplier)
        resolved = self._resolve_adapter(adapter, spec, a, b)
        adapter_id = resolved.spec.adapter_id
        record = _AdapterRecord(
            spec=resolved.spec,
            a={key: np.array(value, copy=True) for key, value in resolved.a.items()},
            b={key: np.array(value, copy=True) for key, value in resolved.b.items()},
            multiplier=resolved_multiplier,
        )
        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        active_before = self._session.backend.active_adapter_ids
        if adapter_id in self._records:
            was_active = adapter_id in active_before
            self._session.detach_adapter(adapter_id)
            self._records.pop(adapter_id, None)
            self._session.attach_adapter(
                resolved.spec,
                a={key: np.array(value, copy=True) for key, value in record.a.items()},
                b=self._scaled_b(record.b, resolved_multiplier),
                activate=False,
            )
            self._records[adapter_id] = record
            desired = list(active_before)
            if not was_active:
                desired.append(adapter_id)
            self._session.set_active_adapters(desired)
            detail = (
                f"hot-swapped LoRA adapter {adapter_id!r} rank={record.spec.rank} "
                f"effective_scale={record.effective_scale:.6g}; dependent caches invalidated"
            )
        else:
            self._records[adapter_id] = record
            try:
                self._session.attach_adapter(
                    resolved.spec,
                    a={
                        key: np.array(value, copy=True)
                        for key, value in record.a.items()
                    },
                    b=self._scaled_b(record.b, resolved_multiplier),
                    activate=False,
                )
            except Exception:
                self._records.pop(adapter_id, None)
                raise
            desired = [*list(active_before), adapter_id]
            self._session.set_active_adapters(desired)
            detail = (
                f"hot-attached LoRA adapter {adapter_id!r} rank={record.spec.rank} "
                f"effective_scale={record.effective_scale:.6g}; dependent caches invalidated"
            )
        return self._make_report(
            action="hot_swap",
            record=record,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail=detail,
        )

    def scale(
        self,
        adapter_id: str,
        *,
        multiplier: float | None = None,
        alpha: float | None = None,
    ) -> AdapterStateReport:
        """Rescale an attached adapter via explicit multiplier and/or new alpha."""

        if multiplier is None and alpha is None:
            raise WeightAdapterError("scale requires multiplier and/or alpha")
        record = self._record(adapter_id)
        new_multiplier = (
            self._validate_multiplier(multiplier)
            if multiplier is not None
            else record.multiplier
        )
        if alpha is not None:
            if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
                raise WeightAdapterError("adapter alpha must be positive and finite")
            new_spec = replace(record.spec, alpha=float(alpha))
        else:
            new_spec = record.spec
        new_record = _AdapterRecord(
            spec=new_spec,
            a=record.a,
            b=record.b,
            multiplier=new_multiplier,
        )
        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        active_before = self._session.backend.active_adapter_ids
        self._session.detach_adapter(adapter_id)
        self._records.pop(adapter_id, None)
        self._session.attach_adapter(
            new_spec,
            a={key: np.array(value, copy=True) for key, value in new_record.a.items()},
            b=self._scaled_b(new_record.b, new_multiplier),
            activate=False,
        )
        self._records[adapter_id] = new_record
        self._session.set_active_adapters(list(active_before))
        return self._make_report(
            action="scale",
            record=new_record,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail=(
                f"rescaled LoRA adapter {adapter_id!r} alpha/r="
                f"{new_record.alpha_over_rank:.6g} multiplier={new_multiplier:.6g} "
                f"effective_scale={new_record.effective_scale:.6g}; caches invalidated"
            ),
        )

    def stack(self, adapter_ids: Sequence[str]) -> AdapterStateReport:
        """Set the active adapter stack order; invalidates dependent caches."""

        ids = [str(item) for item in adapter_ids]
        if len(set(ids)) != len(ids):
            raise WeightAdapterError("adapter stack ids must be unique")
        for adapter_id in ids:
            if adapter_id not in self._records:
                raise WeightAdapterError(
                    f"adapter {adapter_id!r} is not attached", adapter_id=adapter_id
                )
        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        self._session.set_active_adapters(ids)
        return self._make_report(
            action="stack",
            record=None,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail=(
                f"active adapter stack set to {tuple(ids)!r}; dependent caches invalidated"
            ),
        )

    def detach(self, adapter_id: str) -> AdapterStateReport:
        """Detach one adapter; base weights stay intact and caches are invalidated."""

        record = self._record(adapter_id)
        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        self._session.detach_adapter(adapter_id)
        self._records.pop(adapter_id, None)
        return self._make_report(
            action="detach",
            record=record,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail=f"detached LoRA adapter {adapter_id!r}; dependent caches invalidated",
        )

    def reset(self) -> AdapterStateReport:
        """Remove every adapter and restore baseline forward behaviour."""

        generation_before = self._session.generation
        prefixes_before = self._prefix_count()
        self._session.reset_adapters()
        self._records.clear()
        return self._make_report(
            action="reset",
            record=None,
            generation_before=generation_before,
            prefixes_before=prefixes_before,
            detail="reset all LoRA adapters; baseline restored and caches invalidated",
        )

    # --------------------------------------------------------- diff and bake

    def baseline_diff(self, token_ids: Sequence[int]) -> AdapterBaselineDiff:
        """Compare current adapted logits/parameters against the source baseline."""

        tokens = tuple(int(token) for token in token_ids)
        if not tokens:
            raise ValueError("token_ids must be non-empty")
        baseline_backend = self._source.load_backend()
        baseline_params = baseline_backend.parameters
        current_base_params = self._session.backend.parameters
        base_sha = self._session.backend.base_weights_sha256
        base_unchanged = base_sha == self._source.weights_sha256
        effective = {
            key: np.array(value, dtype=np.float64, copy=True)
            for key, value in current_base_params.items()
        }
        for adapter_id in self._session.backend.active_adapter_ids:
            adapter = self._session.backend.adapter(adapter_id)
            for key, a_matrix in adapter.a.items():
                delta = adapter.scale * (a_matrix @ adapter.b[key])
                effective[key] = effective[key] + np.asarray(delta, dtype=np.float64)
        delta_sq = 0.0
        max_abs = 0.0
        changed_elements = 0
        total_elements = 0
        for key in sorted(baseline_params):
            left = np.asarray(baseline_params[key], dtype=np.float64)
            right = effective[key]
            delta = right - left
            delta_sq += float(np.sum(delta**2))
            max_abs = max(max_abs, float(np.max(np.abs(delta))))
            changed_elements += int(np.sum(np.abs(delta) > 0.0))
            total_elements += int(delta.size)
        baseline_logits = baseline_backend.forward(tokens).raw_logits
        result = self._session.forward(tokens)
        try:
            adapted_logits = self._session.read_tensor(
                result.raw_logits_handle, copy=True
            )
        finally:
            self._session.release_handle(result.raw_logits_handle)
            self._session.release_handle(result.constrained_logits_handle)
        abs_diff = np.abs(
            np.asarray(adapted_logits, dtype=np.float64)
            - np.asarray(baseline_logits, dtype=np.float64)
        )
        before_token = int(np.argmax(baseline_logits[0, -1, :]))
        after_token = int(np.argmax(adapted_logits[0, -1, :]))
        return AdapterBaselineDiff(
            baseline_weights_sha256=self._source.weights_sha256,
            current_base_weights_sha256=base_sha,
            base_weights_unchanged=base_unchanged,
            active_adapter_ids=self._session.backend.active_adapter_ids,
            generation=self._session.generation,
            parameter_delta_l2=math.sqrt(delta_sq),
            parameter_delta_max_abs=max_abs,
            changed_parameter_fraction=(
                0.0 if total_elements == 0 else changed_elements / total_elements
            ),
            logits_max_abs_diff=float(np.max(abs_diff)),
            logits_mean_abs_diff=float(np.mean(abs_diff)),
            target_token_before=before_token,
            target_token_after=after_token,
            target_token_changed=before_token != after_token,
            detail=(
                f"active={self._session.backend.active_adapter_ids!r} "
                f"parameter_delta_l2={math.sqrt(delta_sq):.3e} "
                f"logits_max_abs_diff={float(np.max(abs_diff)):.3e}"
            ),
        )

    def bake(
        self,
        *,
        adapter_ids: Sequence[str] | None = None,
        artifact_id: str | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> CheckpointArtifact:
        """Bake adapter(s) into a new cloned checkpoint artifact (base unchanged)."""

        resolved_ids = (
            tuple(adapter_ids)
            if adapter_ids is not None
            else self._session.backend.active_adapter_ids
        )
        if not resolved_ids:
            raise WeightAdapterError("no adapter is selected to bake")
        if len(set(resolved_ids)) != len(resolved_ids):
            raise WeightAdapterError("bake adapter ids must be unique")
        for adapter_id in resolved_ids:
            self._record(adapter_id)
            try:
                self._session.backend.adapter(adapter_id)
            except KeyError as exc:
                raise WeightAdapterError(
                    f"adapter {adapter_id!r} is not attached on the session backend"
                ) from exc
        if self._session.backend.base_weights_sha256 != self._source.weights_sha256:
            raise WeightAdapterError(
                "session base weights changed since source artifact; "
                "bake requires an unmodified source baseline"
            )
        plan = self._manager.plan_operation([self._source], output_copies=1)

        def _compute() -> dict[str, FloatArray]:
            if cancel_check is not None and cancel_check():
                from pip_workbenches.weights.errors import WeightOperationCancelledError

                raise WeightOperationCancelledError("adapter bake cancelled")
            params = {
                key: np.array(value, copy=True)
                for key, value in self._session.backend.parameters.items()
            }
            dtype = self.config.np_dtype
            for adapter_id in resolved_ids:
                adapter = self._session.backend.adapter(adapter_id)
                for key in sorted(adapter.a):
                    if cancel_check is not None and cancel_check():
                        from pip_workbenches.weights.errors import (
                            WeightOperationCancelledError,
                        )

                        raise WeightOperationCancelledError(
                            "adapter bake cancelled during tensor bake"
                        )
                    delta = adapter.scale * (adapter.a[key] @ adapter.b[key])
                    params[key] = np.asarray(
                        np.asarray(params[key], dtype=dtype)
                        + np.asarray(delta, dtype=dtype),
                        dtype=dtype,
                    )
            return params

        measured = self._manager.run_measured(plan, _compute, cancel_check=cancel_check)
        scaling_records: list[AdapterScalingRecord] = []
        for adapter_id in resolved_ids:
            record = self._record(adapter_id)
            adapter = self._session.backend.adapter(adapter_id)
            scaling_records.append(
                AdapterScalingRecord(
                    adapter_id=adapter_id,
                    rank=record.spec.rank,
                    alpha=record.spec.alpha,
                    alpha_over_rank=record.alpha_over_rank,
                    multiplier=record.multiplier,
                    effective_scale=record.effective_scale,
                    digest=adapter.digest(),
                    target_modules=record.spec.target_modules,
                )
            )
        return self._manager.clone_from_weights(
            self._source,
            measured.result,
            operation=WeightOperation.LORA_BAKE,
            operation_parameters={
                "adapter_ids": list(resolved_ids),
                "adapter_scales": {
                    record.adapter_id: record.effective_scale
                    for record in scaling_records
                },
                "source_generation": self._session.generation,
                "algorithm_revision": "lora-bake-v1",
            },
            seed=None,
            artifact_kind=ArtifactKind.WEIGHTS,
            adapter_scaling=tuple(scaling_records),
            resource_usage=measured.resource_usage,
            artifact_id=artifact_id,
            cancel_check=cancel_check,
        )


__all__ = [
    "AdapterBaselineDiff",
    "AdapterStateReport",
    "LoRAAdapterManager",
]
