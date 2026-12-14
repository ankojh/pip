"""Isolated activation surgery and extensible intervention plugin seam (M7·1).

Delivers composable, registry-backed interventions on the M5·3 reference
transformer:

* activation patching (clean -> corrupted transfer at a named site/position),
* attention head ablation (zero or mean) and MLP neuron ablation (zero or mean),
* steering-vector injection (normalized/scaled direction at a residual site).

Every surgery executes on an isolated predict-only session through per-forward
activation edits, leaves base weights untouched and verifies restored baseline
forward parity within the declared dtype tolerance. The plugin protocol and
registry are the public seam M7·4 extends with SAE/tuned-lens/MoE/attention-mask/
layer-skip/topology operations; those are explicitly *not* implemented here.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    ForwardSnapshot,
    capture_forward,
)
from pip_workbenches.llm_internals.model_math import (
    direction_vector,
    mlp_down_weight,
    mlp_hidden_activation,
    parse_activation_site,
)
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.probes import ResearchCapability
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    FloatArray,
    ReferenceTransformerConfig,
    activatable_sites,
)
from pip_workbenches.session.session import ModelSession

SURGERY_API_VERSION: Final = "m7.1.activation-surgery.v1"
_OPAQUE_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"


class InterventionError(RuntimeError):
    """Base error for intervention plugins and isolated surgery."""


class InterventionRegistrationError(InterventionError):
    """A plugin could not be registered (duplicate/invalid)."""


class InterventionNotRegisteredError(LookupError):
    """No intervention plugin is registered under the requested id."""


class InterventionUnavailableError(InterventionError):
    """A registered plugin is unavailable for this checkpoint/session."""


class InternalsPluginSpec(StrictModel):
    """Versioned declaration of one composable internals intervention plugin."""

    schema_version: Literal["1.0"] = "1.0"
    plugin_id: str = Field(pattern=_OPAQUE_ID_PATTERN)
    kind: str = Field(min_length=1, max_length=80)
    version: str = Field(min_length=1, max_length=32)
    description: str = Field(min_length=1, max_length=800)
    requires_capabilities: tuple[ResearchCapability, ...] = Field(
        default_factory=tuple, max_length=16
    )
    implemented_by_ticket: str = Field(default="M7·1", min_length=1, max_length=32)

    def descriptor(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "plugin_id": self.plugin_id,
            "kind": self.kind,
            "version": self.version,
            "description": self.description,
            "requires_capabilities": [
                capability.value for capability in self.requires_capabilities
            ],
            "implemented_by_ticket": self.implemented_by_ticket,
        }


class PluginAvailability(StrictModel):
    """Honest availability answer for one plugin on one exact session/checkpoint."""

    plugin_id: str = Field(min_length=1, max_length=64)
    available: bool
    reason: str = Field(min_length=1, max_length=1_200)
    missing_capabilities: tuple[str, ...] = Field(default_factory=tuple, max_length=16)

    def descriptor(self) -> dict[str, object]:
        return {
            "plugin_id": self.plugin_id,
            "available": self.available,
            "reason": self.reason,
            "missing_capabilities": list(self.missing_capabilities),
        }


@dataclass(frozen=True)
class InterventionPlan:
    """Built isolated intervention plan: ordered M5·3 activation edits + metadata."""

    intervention_id: str
    plugin_id: str
    description: str
    edits: tuple[ActivationEdit, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def descriptor(self) -> dict[str, object]:
        return {
            "intervention_id": self.intervention_id,
            "plugin_id": self.plugin_id,
            "description": self.description,
            "edits": [edit.signature_payload() for edit in self.edits],
            "metadata": dict(self.metadata),
            "isolated_forward_edit": True,
            "parameter_changes": 0,
        }


@dataclass(frozen=True)
class InternalsPluginContext:
    """Shared read/tap context handed to intervention plugins.

    M7·4 extensions use :meth:`forward_taps` to inspect a frozen input's named
    activation sites (through an isolated session forward, with bounded session
    handles released before returning copies) and then return an
    :class:`InterventionPlan` made only of M5·3 :class:`ActivationEdit`s.
    """

    session: ModelSession

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self.session.backend.config

    @property
    def d_model(self) -> int:
        return self.config.d_model

    @property
    def np_dtype(self) -> np.dtype[Any]:
        return self.config.np_dtype

    @property
    def parameters(self) -> Mapping[str, FloatArray]:
        return self.session.backend.parameters

    @property
    def capabilities(self) -> Any:
        return self.session.capability_report

    def forward_taps(
        self,
        token_ids: Sequence[int],
        sites: Sequence[str],
        *,
        positions: Sequence[int] | None = None,
        edits: Sequence[ActivationEdit] = (),
    ) -> dict[str, npt.NDArray[np.generic]]:
        """Return independent copies of named activation taps for one isolated pass."""

        token_tuple = tuple(int(token) for token in token_ids)
        site_tuple = tuple(dict.fromkeys(str(site) for site in sites))
        result = self.session.forward(
            token_tuple,
            positions=positions,
            taps=site_tuple,
            edits=tuple(edits),
        )
        try:
            output: dict[str, npt.NDArray[np.generic]] = {}
            for site in site_tuple:
                output[site] = self.session.read_tensor(
                    result.handle_for(site), copy=True
                )
            return output
        finally:
            self.session.release_handle(result.raw_logits_handle)
            self.session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                self.session.release_handle(handle)

    def forward_logits(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
        edits: Sequence[ActivationEdit] = (),
    ) -> npt.NDArray[np.generic]:
        """Return an independent copy of raw logits for one isolated forward."""

        token_tuple = tuple(int(token) for token in token_ids)
        result = self.session.forward(
            token_tuple,
            positions=positions,
            edits=tuple(edits),
        )
        try:
            return self.session.read_tensor(result.raw_logits_handle, copy=True)
        finally:
            self.session.release_handle(result.raw_logits_handle)
            self.session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                self.session.release_handle(handle)


@runtime_checkable
class InternalsInterventionPlugin(Protocol):
    """Public intervention plugin seam for M7·1 and M7·4 extensions."""

    @property
    def spec(self) -> InternalsPluginSpec: ...

    def availability(self, context: InternalsPluginContext) -> PluginAvailability: ...

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan: ...


class InternalsPluginRegistry:
    """Thread-safe registry of composable intervention plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, InternalsInterventionPlugin] = {}
        self._lock = threading.RLock()

    def register(
        self, plugin: InternalsInterventionPlugin
    ) -> InternalsInterventionPlugin:
        spec = getattr(plugin, "spec", None)
        if not isinstance(spec, InternalsPluginSpec):
            raise InterventionRegistrationError(
                "an intervention plugin must expose an InternalsPluginSpec as .spec"
            )
        if not callable(getattr(plugin, "availability", None)) or not callable(
            getattr(plugin, "build", None)
        ):
            raise InterventionRegistrationError(
                "an intervention plugin must implement availability(context) and "
                "build(context, parameters)"
            )
        with self._lock:
            if spec.plugin_id in self._plugins:
                raise InterventionRegistrationError(
                    f"intervention plugin {spec.plugin_id!r} is already registered"
                )
            self._plugins[spec.plugin_id] = plugin
        return plugin

    def get(self, plugin_id: str) -> InternalsInterventionPlugin:
        with self._lock:
            plugin = self._plugins.get(plugin_id)
        if plugin is None:
            available = ", ".join(sorted(self._plugins)) or "none"
            raise InterventionNotRegisteredError(
                f"intervention plugin {plugin_id!r} is not registered; available: {available}"
            )
        return plugin

    def __contains__(self, plugin_id: object) -> bool:
        if not isinstance(plugin_id, str):
            return False
        with self._lock:
            return plugin_id in self._plugins

    def list_specs(self) -> tuple[InternalsPluginSpec, ...]:
        with self._lock:
            return tuple(
                sorted(
                    (plugin.spec for plugin in self._plugins.values()),
                    key=lambda spec: spec.plugin_id,
                )
            )

    def list_plugins(self) -> tuple[InternalsInterventionPlugin, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._plugins.values(), key=lambda plugin: plugin.spec.plugin_id
                )
            )

    def unregister(self, plugin_id: str) -> None:
        with self._lock:
            if plugin_id not in self._plugins:
                raise InterventionNotRegisteredError(
                    f"intervention plugin {plugin_id!r} is not registered"
                )
            del self._plugins[plugin_id]

    def availability(
        self, plugin_id: str, context: InternalsPluginContext
    ) -> PluginAvailability:
        plugin = self.get(plugin_id)
        availability = plugin.availability(context)
        if availability.plugin_id != plugin_id:
            raise InterventionError(
                f"plugin {plugin_id!r} returned availability for {availability.plugin_id!r}"
            )
        return availability

    def build(
        self,
        plugin_id: str,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        availability = self.availability(plugin_id, context)
        if not availability.available:
            raise InterventionUnavailableError(
                f"intervention plugin {plugin_id!r} is unavailable: {availability.reason}"
            )
        plugin = self.get(plugin_id)
        plan = plugin.build(context, parameters)
        if plan.plugin_id != plugin_id:
            raise InterventionError(
                f"plugin {plugin_id!r} built a plan for {plan.plugin_id!r}"
            )
        if not isinstance(plan.edits, tuple) or any(
            not isinstance(edit, ActivationEdit) for edit in plan.edits
        ):
            raise InterventionError(
                f"plugin {plugin_id!r} must return a tuple of ActivationEdit objects"
            )
        return plan


def _capability_availability(
    plugin_id: str, context: InternalsPluginContext, required: Sequence[ResearchCapability]
) -> PluginAvailability:
    report = context.session.capability_report
    missing: list[str] = []
    reasons: list[str] = []
    for capability in required:
        blocked = report.blocked_report(capability, operation=plugin_id)
        if blocked is not None:
            missing.append(capability.value)
            reasons.append(f"{capability.value}: {blocked.reason}")
    if missing:
        return PluginAvailability(
            plugin_id=plugin_id,
            available=False,
            reason="; ".join(reasons),
            missing_capabilities=tuple(missing),
        )
    return PluginAvailability(
        plugin_id=plugin_id,
        available=True,
        reason="all required M5·3 capabilities are empirically supported on this session",
    )


def _derive_intervention_id(plugin_id: str, parameters: Mapping[str, Any]) -> str:
    raw = repr(sorted((str(key), repr(value)) for key, value in parameters.items()))
    import hashlib

    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{plugin_id}-{digest}"


def _editable_site(config: ReferenceTransformerConfig, site: str) -> str:
    allowed = set(activatable_sites(config))
    if site not in allowed:
        raise InterventionError(
            f"unknown activation site {site!r}; available: {sorted(allowed)!r}"
        )
    if site.endswith(".attn_pattern"):
        raise InterventionError(
            f"site {site!r} is read-only; attention-pattern editing is unsupported"
        )
    return site


def _normalize_positions(
    raw: Any,
    *,
    seq_len: int | None,
    default_all: bool,
) -> tuple[int, ...] | None:
    if raw is None:
        if default_all:
            if seq_len is None:
                raise InterventionError("positions default requires token_ids/seq_len")
            return tuple(range(seq_len))
        return None
    positions: tuple[int, ...]
    if isinstance(raw, (int, np.integer)):
        positions = (int(raw),)
    elif isinstance(raw, (tuple, list)):
        positions = tuple(int(item) for item in cast(Sequence[Any], raw))
    else:
        raise InterventionError("positions must be an int or sequence of ints")
    if not positions:
        raise InterventionError("positions must be non-empty")
    if tuple(sorted(set(positions))) != positions:
        raise InterventionError("positions must be strictly increasing and unique")
    if any(position < 0 for position in positions):
        raise InterventionError("positions must be non-negative")
    if seq_len is not None and any(position >= seq_len for position in positions):
        raise InterventionError(
            f"positions {list(positions)} outside sequence length {seq_len}"
        )
    return positions


def _seq_len_from_params(parameters: Mapping[str, Any]) -> int | None:
    for key in ("corrupted_token_ids", "token_ids", "clean_token_ids"):
        value = parameters.get(key)
        if value is not None:
            return len(cast(Sequence[int], value))
    return None


def _vector_for_position(
    array: npt.NDArray[Any],
    *,
    position_index: int,
    n_positions: int,
    d_model: int,
    dtype: npt.DTypeLike,
    label: str,
) -> FloatArray:
    raw = np.asarray(array, dtype=np.float64)
    if raw.shape == (d_model,):
        vector = raw
    elif raw.shape == (1, 1, d_model):
        vector = raw[0, 0, :]
    elif raw.shape == (n_positions, d_model):
        vector = raw[position_index, :]
    elif raw.shape == (1, n_positions, d_model):
        vector = raw[0, position_index, :]
    else:
        raise InterventionError(
            f"{label} shape {raw.shape} cannot broadcast to one {d_model}-wide position"
        )
    if not bool(np.all(np.isfinite(vector))):
        raise InterventionError(f"{label} must contain finite values")
    return cast(FloatArray, vector.astype(dtype, copy=False).reshape(1, 1, d_model))


class ActivationPatchPlugin:
    """Replace one named-site activation with a clean/source vector at positions."""

    _SPEC = InternalsPluginSpec(
        plugin_id="activation_patch",
        kind="activation_patching",
        version="1.0",
        description=(
            "Transfer clean/source activations into a corrupted forward at a named "
            "layer/site and token position via isolated M5·3 REPLACE edits."
        ),
        requires_capabilities=(
            ResearchCapability.RAW_LOGITS,
            ResearchCapability.ACTIVATION_TAP,
            ResearchCapability.ACTIVATION_EDIT,
        ),
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(
            self._SPEC.plugin_id, context, self._SPEC.requires_capabilities
        )

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        site_value = params.get("site")
        if not isinstance(site_value, str) or not site_value:
            raise InterventionError("activation_patch requires a named 'site'")
        site = _editable_site(context.config, site_value)
        seq_len = _seq_len_from_params(params)
        positions = _normalize_positions(
            params.get("positions", params.get("position")),
            seq_len=seq_len,
            default_all=False,
        )
        assert positions is not None
        token_ids_raw = params.get("corrupted_token_ids", params.get("token_ids"))
        token_ids = (
            tuple(int(token) for token in cast(Sequence[int], token_ids_raw))
            if token_ids_raw is not None
            else ()
        )
        n_positions = len(positions)
        d_model = context.d_model
        dtype = context.np_dtype
        source_value = params.get("source_vector", params.get("source"))
        clean_token_ids_raw = params.get("clean_token_ids")
        if source_value is not None:
            source_array = np.asarray(source_value, dtype=np.float64)
        elif clean_token_ids_raw is not None:
            clean_ids = tuple(int(token) for token in cast(Sequence[int], clean_token_ids_raw))
            if any(position >= len(clean_ids) for position in positions):
                raise InterventionError(
                    "patch positions exceed the clean token sequence length"
                )
            clean_taps = context.forward_taps(clean_ids, (site,))
            full_clean = np.asarray(clean_taps[site], dtype=np.float64)
            # Clean forward uses default positions 0..len(clean_ids)-1.
            source_array = full_clean[:, list(positions), :]
        else:
            raise InterventionError(
                "activation_patch requires 'source_vector' or 'clean_token_ids'"
            )
        edits: list[ActivationEdit] = []
        for index, position in enumerate(positions):
            vector = _vector_for_position(
                source_array,
                position_index=index,
                n_positions=n_positions,
                d_model=d_model,
                dtype=dtype,
                label="activation patch source",
            )
            edits.append(
                ActivationEdit.replace(site, vector, positions=(position,))
            )
        metadata: dict[str, Any] = {
            "site": site,
            "positions": list(positions),
            "mode": "patch_replace",
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_derive_intervention_id(self._SPEC.plugin_id, {
                "site": site,
                "positions": positions,
                "token_ids": token_ids,
            }),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"Patch {site} at positions {list(positions)} with clean/source "
                "activations"
            ),
            edits=tuple(edits),
            metadata=metadata,
        )


class HeadAblationPlugin:
    """Zero or mean ablation of targeted attention head(s) at named positions."""

    _SPEC = InternalsPluginSpec(
        plugin_id="head_ablation",
        kind="attention_head_ablation",
        version="1.0",
        description=(
            "Remove or replace targeted attention head contributions at named sequence "
            "positions via isolated edits to the layer attention output."
        ),
        requires_capabilities=(
            ResearchCapability.RAW_LOGITS,
            ResearchCapability.ACTIVATION_TAP,
            ResearchCapability.ACTIVATION_EDIT,
        ),
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(
            self._SPEC.plugin_id, context, self._SPEC.requires_capabilities
        )

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        token_ids_raw = params.get("token_ids", params.get("corrupted_token_ids"))
        if token_ids_raw is None:
            raise InterventionError("head_ablation requires frozen token_ids")
        token_ids = tuple(int(token) for token in cast(Sequence[int], token_ids_raw))
        if not token_ids:
            raise InterventionError("token_ids must be non-empty")
        layer = params.get("layer")
        if not isinstance(layer, (int, np.integer)):
            raise InterventionError("head_ablation requires integer 'layer'")
        layer_index = int(layer)
        config = context.config
        if layer_index < 0 or layer_index >= config.n_layers:
            raise InterventionError(f"layer {layer_index} outside [0, {config.n_layers})")
        heads_raw = params.get("heads", params.get("head"))
        if heads_raw is None:
            raise InterventionError("head_ablation requires 'heads' or 'head'")
        heads: tuple[int, ...]
        if isinstance(heads_raw, (int, np.integer)):
            heads = (int(heads_raw),)
        else:
            heads = tuple(int(item) for item in cast(Sequence[Any], heads_raw))
        if not heads:
            raise InterventionError("head_ablation requires at least one head")
        if len(set(heads)) != len(heads):
            raise InterventionError("head_ablation heads must be unique")
        if any(head < 0 or head >= config.n_heads for head in heads):
            raise InterventionError(
                f"head index outside [0, {config.n_heads})"
            )
        mode = str(params.get("mode", "zero"))
        if mode not in ("zero", "mean"):
            raise InterventionError("head_ablation mode must be 'zero' or 'mean'")
        positions = _normalize_positions(
            params.get("positions", params.get("position")),
            seq_len=len(token_ids),
            default_all=True,
        )
        assert positions is not None
        prefix = f"blocks.{layer_index}"
        taps = context.forward_taps(
            token_ids,
            (f"{prefix}.ln1_out", f"{prefix}.attn_pattern"),
        )
        ln1_out = np.asarray(taps[f"{prefix}.ln1_out"], dtype=np.float64)
        pattern = np.asarray(taps[f"{prefix}.attn_pattern"], dtype=np.float64)
        weights = context.parameters
        w_v = np.asarray(weights[f"{prefix}.attn.w_v"], dtype=np.float64)
        w_o = np.asarray(weights[f"{prefix}.attn.w_o"], dtype=np.float64)
        batch, seq_len, d_model = ln1_out.shape
        head_dim = config.head_dim
        v_flat = ln1_out @ w_v
        v_heads = v_flat.reshape(batch, seq_len, config.n_heads, head_dim).transpose(
            0, 2, 1, 3
        )
        head_outs = np.einsum("bhqk,bhkd->bhqd", pattern, v_heads)
        contributions: list[np.ndarray[Any, Any]] = []
        for head in heads:
            concat = np.zeros((batch, seq_len, d_model), dtype=np.float64)
            concat[:, :, head * head_dim : (head + 1) * head_dim] = head_outs[
                :, head, :, :
            ]
            contributions.append(concat @ w_o)
        total_contribution = np.sum(np.stack(contributions, axis=0), axis=0)
        mean_contribution = (
            np.mean(total_contribution, axis=1, keepdims=True)
            if mode == "mean"
            else np.zeros((batch, 1, d_model), dtype=np.float64)
        )
        dtype = config.np_dtype
        edits: list[ActivationEdit] = []
        for position in positions:
            if mode == "zero":
                delta = -total_contribution[:, position : position + 1, :]
            else:
                delta = (
                    mean_contribution
                    - total_contribution[:, position : position + 1, :]
                )
            edits.append(
                ActivationEdit.add(
                    f"{prefix}.attn_out",
                    delta.astype(dtype, copy=False),
                    positions=(position,),
                )
            )
        metadata: dict[str, Any] = {
            "layer": layer_index,
            "heads": list(heads),
            "mode": mode,
            "positions": list(positions),
            "site": f"{prefix}.attn_out",
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_derive_intervention_id(
                self._SPEC.plugin_id,
                {
                    "layer": layer_index,
                    "heads": heads,
                    "mode": mode,
                    "positions": positions,
                    "token_ids": token_ids,
                },
            ),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"{mode} ablation of layer {layer_index} head(s) {list(heads)} at "
                f"positions {list(positions)}"
            ),
            edits=tuple(edits),
            metadata=metadata,
        )


class NeuronAblationPlugin:
    """Zero or mean ablation of targeted MLP neuron(s) at named positions."""

    _SPEC = InternalsPluginSpec(
        plugin_id="neuron_ablation",
        kind="mlp_neuron_ablation",
        version="1.0",
        description=(
            "Remove or replace targeted MLP neuron contributions at named sequence "
            "positions via isolated edits to the layer MLP output."
        ),
        requires_capabilities=(
            ResearchCapability.RAW_LOGITS,
            ResearchCapability.ACTIVATION_TAP,
            ResearchCapability.ACTIVATION_EDIT,
        ),
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(
            self._SPEC.plugin_id, context, self._SPEC.requires_capabilities
        )

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        token_ids_raw = params.get("token_ids", params.get("corrupted_token_ids"))
        if token_ids_raw is None:
            raise InterventionError("neuron_ablation requires frozen token_ids")
        token_ids = tuple(int(token) for token in cast(Sequence[int], token_ids_raw))
        if not token_ids:
            raise InterventionError("token_ids must be non-empty")
        layer = params.get("layer")
        if not isinstance(layer, (int, np.integer)):
            raise InterventionError("neuron_ablation requires integer 'layer'")
        layer_index = int(layer)
        config = context.config
        if layer_index < 0 or layer_index >= config.n_layers:
            raise InterventionError(f"layer {layer_index} outside [0, {config.n_layers})")
        neurons_raw = params.get("neurons", params.get("neuron"))
        if neurons_raw is None:
            raise InterventionError("neuron_ablation requires 'neurons' or 'neuron'")
        neurons: tuple[int, ...]
        if isinstance(neurons_raw, (int, np.integer)):
            neurons = (int(neurons_raw),)
        else:
            neurons = tuple(int(item) for item in cast(Sequence[Any], neurons_raw))
        if not neurons:
            raise InterventionError("neuron_ablation requires at least one neuron")
        if len(set(neurons)) != len(neurons):
            raise InterventionError("neuron_ablation neurons must be unique")
        if any(neuron < 0 or neuron >= config.d_mlp for neuron in neurons):
            raise InterventionError(f"neuron index outside [0, {config.d_mlp})")
        mode = str(params.get("mode", "zero"))
        if mode not in ("zero", "mean"):
            raise InterventionError("neuron_ablation mode must be 'zero' or 'mean'")
        positions = _normalize_positions(
            params.get("positions", params.get("position")),
            seq_len=len(token_ids),
            default_all=True,
        )
        assert positions is not None
        prefix = f"blocks.{layer_index}"
        taps = context.forward_taps(token_ids, (f"{prefix}.ln2_out",))
        ln2_out = np.asarray(taps[f"{prefix}.ln2_out"], dtype=np.float64)
        weights = context.parameters
        # Keep dtype-exact math with the model's own parameters.
        params_dtype = {
            key: np.asarray(value, dtype=config.np_dtype)
            for key, value in weights.items()
        }
        hidden = np.asarray(
            mlp_hidden_activation(
                ln2_out.astype(config.np_dtype, copy=False),
                params_dtype,
                config,
                layer_index,
            ),
            dtype=np.float64,
        )
        down = np.asarray(
            mlp_down_weight(params_dtype, config, layer_index), dtype=np.float64
        )
        selected = hidden[:, :, list(neurons)]
        total_contribution = selected @ down[list(neurons), :]
        mean_contribution = (
            np.mean(total_contribution, axis=1, keepdims=True)
            if mode == "mean"
            else np.zeros((1, 1, config.d_model), dtype=np.float64)
        )
        dtype = config.np_dtype
        edits: list[ActivationEdit] = []
        for position in positions:
            if mode == "zero":
                delta = -total_contribution[:, position : position + 1, :]
            else:
                delta = (
                    mean_contribution
                    - total_contribution[:, position : position + 1, :]
                )
            edits.append(
                ActivationEdit.add(
                    f"{prefix}.mlp_out",
                    delta.astype(dtype, copy=False),
                    positions=(position,),
                )
            )
        metadata: dict[str, Any] = {
            "layer": layer_index,
            "neurons": list(neurons),
            "mode": mode,
            "positions": list(positions),
            "site": f"{prefix}.mlp_out",
            "parameter_changes": 0,
        }
        return InterventionPlan(
            intervention_id=_derive_intervention_id(
                self._SPEC.plugin_id,
                {
                    "layer": layer_index,
                    "neurons": neurons,
                    "mode": mode,
                    "positions": positions,
                    "token_ids": token_ids,
                },
            ),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"{mode} ablation of layer {layer_index} MLP neuron(s) {list(neurons)} "
                f"at positions {list(positions)}"
            ),
            edits=tuple(edits),
            metadata=metadata,
        )


class SteeringVectorPlugin:
    """Add a normalized/scaled steering direction at a named residual site."""

    _SPEC = InternalsPluginSpec(
        plugin_id="steering_vector",
        kind="steering_vector_injection",
        version="1.0",
        description=(
            "Inject a normalized, scaled steering direction at a named editable "
            "activation site via isolated additive edit(s)."
        ),
        requires_capabilities=(
            ResearchCapability.RAW_LOGITS,
            ResearchCapability.ACTIVATION_EDIT,
        ),
    )

    @property
    def spec(self) -> InternalsPluginSpec:
        return self._SPEC

    def availability(self, context: InternalsPluginContext) -> PluginAvailability:
        return _capability_availability(
            self._SPEC.plugin_id, context, self._SPEC.requires_capabilities
        )

    def build(
        self,
        context: InternalsPluginContext,
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        params = dict(parameters or {})
        site_value = params.get("site", "blocks.0.resid_post")
        if not isinstance(site_value, str) or not site_value:
            raise InterventionError("steering_vector requires a named 'site'")
        site = _editable_site(context.config, site_value)
        if parse_activation_site(site) is None:
            # embedding / ln_final are valid editable sites; only reject read-only
            # pattern sites (already rejected) and unknown names (already rejected).
            allowed_extra = {"embedding", "ln_final"}
            if site not in allowed_extra:
                raise InterventionError(f"unsupported steering site {site!r}")
        direction_value = params.get("direction")
        if direction_value is None:
            raise InterventionError("steering_vector requires 'direction'")
        scale_value = params.get("scale", 1.0)
        if isinstance(scale_value, bool) or not isinstance(
            scale_value, (int, float, np.floating, np.integer)
        ):
            raise InterventionError("steering_vector 'scale' must be a finite number")
        scale = float(scale_value)
        normalize = bool(params.get("normalize", True))
        vector = direction_vector(
            cast(npt.ArrayLike, direction_value),
            d_model=context.d_model,
            normalize=normalize,
            scale=scale,
            dtype=context.np_dtype,
        )
        seq_len = _seq_len_from_params(params)
        positions = _normalize_positions(
            params.get("positions", params.get("position")),
            seq_len=seq_len,
            default_all=False,
        )
        if positions is None:
            edit = ActivationEdit.add(site, vector)
        else:
            edit = ActivationEdit.add(site, vector, positions=positions)
        metadata: dict[str, Any] = {
            "site": site,
            "scale": scale,
            "normalize": normalize,
            "positions": list(positions) if positions is not None else None,
            "parameter_changes": 0,
            "vector_norm": float(np.linalg.norm(vector)),
        }
        return InterventionPlan(
            intervention_id=_derive_intervention_id(
                self._SPEC.plugin_id,
                {
                    "site": site,
                    "scale": scale,
                    "normalize": normalize,
                    "positions": positions,
                },
            ),
            plugin_id=self._SPEC.plugin_id,
            description=(
                f"Add steering vector scaled by {scale} at {site}"
                + (f" positions {list(positions)}" if positions is not None else "")
            ),
            edits=(edit,),
            metadata=metadata,
        )


def default_internals_registry() -> InternalsPluginRegistry:
    """Registry with the M7·1 built-in intervention plugins registered."""

    registry = InternalsPluginRegistry()
    registry.register(ActivationPatchPlugin())
    registry.register(HeadAblationPlugin())
    registry.register(NeuronAblationPlugin())
    registry.register(SteeringVectorPlugin())
    return registry


_SHARED_REGISTRY: InternalsPluginRegistry | None = None
_SHARED_LOCK = threading.Lock()


def shared_internals_registry() -> InternalsPluginRegistry:
    """Process-wide plugin registry M7·4 can extend with new interventions."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        if _SHARED_REGISTRY is None:
            _SHARED_REGISTRY = default_internals_registry()
        return _SHARED_REGISTRY


def register_internals_plugin(
    plugin: InternalsInterventionPlugin,
) -> InternalsInterventionPlugin:
    """Public registration seam for M7·4 extensions."""

    return shared_internals_registry().register(plugin)


def reset_shared_internals_registry_for_tests() -> None:
    """Reset the shared internals registry (test isolation only)."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        _SHARED_REGISTRY = None


class UnsupportedFeatureNotice(StrictModel):
    """Explicit non-claim for an operation that belongs to another ticket."""

    feature: str = Field(min_length=1, max_length=80)
    owning_ticket: str = Field(min_length=1, max_length=32)
    reason: str = Field(min_length=1, max_length=600)
    implemented: bool = False

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


UNSUPPORTED_FEATURE_NOTICES: tuple[UnsupportedFeatureNotice, ...] = (
    UnsupportedFeatureNotice(
        feature="moe_routing",
        owning_ticket="M7·4",
        reason="MoE router gate/expert/top-k overrides are owned by M7·4, not M7·1.",
    ),
    UnsupportedFeatureNotice(
        feature="tuned_lens",
        owning_ticket="M7·4",
        reason=(
            "Tuned-lens learned translators are owned by M7·4; M7·1 delivers baseline "
            "logit lens only."
        ),
    ),
    UnsupportedFeatureNotice(
        feature="sae_feature_probes",
        owning_ticket="M7·4",
        reason="SAE assets and feature probes are owned by M7·4 and are not advertised here.",
    ),
    UnsupportedFeatureNotice(
        feature="attention_mask_editing",
        owning_ticket="M7·4",
        reason="Explicit token-to-token attention-mask editing is owned by M7·4.",
    ),
    UnsupportedFeatureNotice(
        feature="layer_skip_reorder_early_exit",
        owning_ticket="M7·4",
        reason="Layer skipping, reordering and early exit are owned by M7·4.",
    ),
    UnsupportedFeatureNotice(
        feature="topology_edits",
        owning_ticket="M7·4",
        reason="Shape/topology architecture sandbox edits are owned by M7·4.",
    ),
    UnsupportedFeatureNotice(
        feature="decoder_kv_editing",
        owning_ticket="M7·3",
        reason="Composable decoding protocols and direct K/V cache editing are owned by M7·3.",
    ),
    UnsupportedFeatureNotice(
        feature="direct_weight_surgery_model_merging",
        owning_ticket="M7·2",
        reason="Direct weight matrix editing and model merging are owned by M7·2.",
    ),
    UnsupportedFeatureNotice(
        feature="standalone_training",
        owning_ticket="M8·1",
        reason="Standalone SFT/LoRA/DPO/GRPO training loops are owned by M8·1.",
    ),
)


def unsupported_feature_notices() -> tuple[UnsupportedFeatureNotice, ...]:
    """Honest non-claim list for operations belonging to peer tickets."""

    return UNSUPPORTED_FEATURE_NOTICES


class SurgeryResult(StrictModel):
    """Isolated surgery outcome with restoration parity and immutable-weight evidence."""

    api_version: str = SURGERY_API_VERSION
    intervention_id: str = Field(min_length=1, max_length=128)
    plugin_id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=800)
    edits: tuple[dict[str, Any], ...] = Field(default_factory=tuple, max_length=1_024)
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    baseline: ForwardSnapshot
    intervened: ForwardSnapshot
    restored: ForwardSnapshot
    baseline_minus_intervened_max_abs_delta: float = Field(ge=0.0)
    changed: bool
    restoration_passed: bool
    restoration_comparison: ArrayComparison
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    isolated_session_id: str = Field(min_length=1, max_length=128)
    session_generation_before: int = Field(ge=0)
    session_generation_after: int = Field(ge=0)
    dtype: str
    tolerance: ParityTolerance
    budget: dict[str, Any]
    notes: tuple[str, ...] = (
        "activation edits are applied on an isolated predict-only session per forward "
        "call; base weights remain immutable and restored forward matches baseline "
        "within the declared dtype tolerance",
        "M7·1 implements activation patching, head/neuron ablation and steering only; "
        "MoE, tuned lens/SAE, attention-mask, layer skip/reorder and decoder/KV editing "
        "belong to M7·3/M7·4",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "intervention_id": self.intervention_id,
            "plugin_id": self.plugin_id,
            "description": self.description,
            "edits": list(self.edits),
            "metadata": self.metadata,
            "token_ids": list(self.token_ids),
            "baseline": self.baseline.descriptor(),
            "intervened": self.intervened.descriptor(),
            "restored": self.restored.descriptor(),
            "baseline_minus_intervened_max_abs_delta": (
                self.baseline_minus_intervened_max_abs_delta
            ),
            "changed": self.changed,
            "restoration_passed": self.restoration_passed,
            "restoration_comparison": self.restoration_comparison.model_dump(mode="json"),
            "base_weights_preserved": self.base_weights_preserved,
            "base_weights_sha256": self.base_weights_sha256,
            "isolated_session_id": self.isolated_session_id,
            "session_generation_before": self.session_generation_before,
            "session_generation_after": self.session_generation_after,
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget,
            "notes": list(self.notes),
        }


class ActivationSurgeon:
    """Runs isolated activation surgery through the composable plugin registry."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        registry: InternalsPluginRegistry | None = None,
        measure_peak: bool = False,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("activation surgery requires an isolated predict-only session")
        self._session = session
        self._budget = (
            budget if budget is not None else CaptureBudget(dtype=session.identity.dtype)
        )
        self._registry = (
            registry if registry is not None else shared_internals_registry()
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    @property
    def registry(self) -> InternalsPluginRegistry:
        return self._registry

    @property
    def context(self) -> InternalsPluginContext:
        return InternalsPluginContext(session=self._session)

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    def plugin_availability(self, plugin_id: str) -> PluginAvailability:
        return self._registry.availability(plugin_id, self.context)

    def unsupported_features(self) -> tuple[UnsupportedFeatureNotice, ...]:
        return unsupported_feature_notices()

    def build(
        self,
        plugin_id: str,
        token_ids: Sequence[int],
        parameters: Mapping[str, Any] | None = None,
    ) -> InterventionPlan:
        """Build one plan from a registered plugin without running it."""

        params = dict(parameters or {})
        if (
            "token_ids" not in params
            and "corrupted_token_ids" not in params
            and "clean_token_ids" not in params
        ):
            params["token_ids"] = tuple(int(token) for token in token_ids)
        return self._registry.build(plugin_id, self.context, params)

    def apply(
        self,
        token_ids: Sequence[int],
        plan: InterventionPlan,
        *,
        capture_sites: Sequence[str] = (),
        label: str | None = None,
    ) -> SurgeryResult:
        """Apply one composed plan on the isolated session and verify restoration."""

        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        sites = tuple(dict.fromkeys(str(site) for site in capture_sites))
        name = label if label is not None else plan.intervention_id
        weights_before = self._session.backend.base_weights_sha256
        generation_before = self._session.generation
        baseline = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=sites,
            label=f"{name}:baseline",
            measure_peak=self._measure_peak,
        )
        intervened = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            edits=plan.edits,
            taps=sites,
            label=f"{name}:intervened",
            measure_peak=self._measure_peak,
        )
        restored = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=sites,
            label=f"{name}:restored",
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
        delta = float(np.max(np.abs(intervened_logits - baseline_logits)))
        restoration = compare_arrays(restored_logits, baseline_logits, tolerance)
        weights_after = self._session.backend.base_weights_sha256
        generation_after = self._session.generation
        base_preserved = weights_before == weights_after
        return SurgeryResult(
            intervention_id=plan.intervention_id,
            plugin_id=plan.plugin_id,
            description=plan.description,
            edits=tuple(dict(edit.signature_payload()) for edit in plan.edits),
            metadata=dict(plan.metadata),
            token_ids=token_tuple,
            baseline=baseline,
            intervened=intervened,
            restored=restored,
            baseline_minus_intervened_max_abs_delta=max(0.0, delta),
            changed=delta > tolerance.max_abs_error,
            restoration_passed=restoration.passed and base_preserved,
            restoration_comparison=restoration,
            base_weights_preserved=base_preserved,
            base_weights_sha256=weights_before,
            isolated_session_id=self._session.session_id,
            session_generation_before=generation_before,
            session_generation_after=generation_after,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot().descriptor(),
        )

    def run(
        self,
        plugin_id: str,
        token_ids: Sequence[int],
        parameters: Mapping[str, Any] | None = None,
        *,
        capture_sites: Sequence[str] = (),
        label: str | None = None,
    ) -> SurgeryResult:
        plan = self.build(plugin_id, token_ids, parameters)
        return self.apply(
            token_ids, plan, capture_sites=capture_sites, label=label
        )

    def run_activation_patch(
        self,
        corrupted_token_ids: Sequence[int],
        clean_token_ids: Sequence[int],
        *,
        site: str,
        positions: Sequence[int],
        capture_sites: Sequence[str] = (),
    ) -> SurgeryResult:
        params: dict[str, Any] = {
            "token_ids": tuple(int(token) for token in corrupted_token_ids),
            "corrupted_token_ids": tuple(int(token) for token in corrupted_token_ids),
            "clean_token_ids": tuple(int(token) for token in clean_token_ids),
            "site": site,
            "positions": tuple(int(position) for position in positions),
        }
        return self.run(
            "activation_patch",
            corrupted_token_ids,
            params,
            capture_sites=capture_sites,
        )

    def run_head_ablation(
        self,
        token_ids: Sequence[int],
        *,
        layer: int,
        heads: Sequence[int],
        mode: Literal["zero", "mean"] = "zero",
        positions: Sequence[int] | None = None,
        capture_sites: Sequence[str] = (),
    ) -> SurgeryResult:
        params: dict[str, Any] = {
            "token_ids": tuple(int(token) for token in token_ids),
            "layer": int(layer),
            "heads": tuple(int(head) for head in heads),
            "mode": mode,
        }
        if positions is not None:
            params["positions"] = tuple(int(position) for position in positions)
        return self.run(
            "head_ablation",
            token_ids,
            params,
            capture_sites=capture_sites,
        )

    def run_neuron_ablation(
        self,
        token_ids: Sequence[int],
        *,
        layer: int,
        neurons: Sequence[int],
        mode: Literal["zero", "mean"] = "zero",
        positions: Sequence[int] | None = None,
        capture_sites: Sequence[str] = (),
    ) -> SurgeryResult:
        params: dict[str, Any] = {
            "token_ids": tuple(int(token) for token in token_ids),
            "layer": int(layer),
            "neurons": tuple(int(neuron) for neuron in neurons),
            "mode": mode,
        }
        if positions is not None:
            params["positions"] = tuple(int(position) for position in positions)
        return self.run(
            "neuron_ablation",
            token_ids,
            params,
            capture_sites=capture_sites,
        )

    def run_steering(
        self,
        token_ids: Sequence[int],
        *,
        site: str,
        direction: npt.ArrayLike,
        scale: float = 1.0,
        normalize: bool = True,
        positions: Sequence[int] | None = None,
        capture_sites: Sequence[str] = (),
    ) -> SurgeryResult:
        params: dict[str, Any] = {
            "token_ids": tuple(int(token) for token in token_ids),
            "site": site,
            "direction": np.asarray(direction, dtype=np.float64),
            "scale": float(scale),
            "normalize": bool(normalize),
        }
        if positions is not None:
            params["positions"] = tuple(int(position) for position in positions)
        return self.run(
            "steering_vector",
            token_ids,
            params,
            capture_sites=capture_sites,
        )

    def verify_reset_parity(
        self, token_ids: Sequence[int], *, capture_sites: Sequence[str] = ()
    ) -> ArrayComparison:
        """Capture two clean isolated forwards and compare logits within tolerance."""

        token_tuple = tuple(int(token) for token in token_ids)
        first = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=tuple(capture_sites),
            label="surgery_reset:first",
        )
        second = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=tuple(capture_sites),
            label="surgery_reset:second",
        )
        return compare_arrays(
            self._budget.read(second.logits_capture),
            self._budget.read(first.logits_capture),
            tolerance_for(self._session.identity.dtype),
        )


__all__ = [
    "SURGERY_API_VERSION",
    "UNSUPPORTED_FEATURE_NOTICES",
    "ActivationPatchPlugin",
    "ActivationSurgeon",
    "HeadAblationPlugin",
    "InternalsInterventionPlugin",
    "InternalsPluginContext",
    "InternalsPluginRegistry",
    "InternalsPluginSpec",
    "InterventionError",
    "InterventionNotRegisteredError",
    "InterventionPlan",
    "InterventionRegistrationError",
    "InterventionUnavailableError",
    "NeuronAblationPlugin",
    "PluginAvailability",
    "SteeringVectorPlugin",
    "SurgeryResult",
    "UnsupportedFeatureNotice",
    "default_internals_registry",
    "register_internals_plugin",
    "reset_shared_internals_registry_for_tests",
    "shared_internals_registry",
    "unsupported_feature_notices",
]
