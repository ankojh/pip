"""A capability-restricted adapter that exercises missing flags honestly.

Wrapping any completed adapter, this class disables selected operations and must
report every disabled capability as ``False`` with the caller's explicit
:class:`~pip_core.schemas.AbsentReason` (for example ``not_exposed`` for a provider
that hides logits, or ``redacted_by_provider`` for hidden thinking). It is the
test and workbench vehicle for "disable unsupported controls with a clear reason",
never a privacy filter: it cannot add a capability the inner adapter lacks.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

from pip_core.models.capabilities import CAPABILITY_FLAGS, CapabilityFlag, ModelCapabilities
from pip_core.models.contracts import (
    AdapterHealth,
    AdapterRequest,
    AdapterResponse,
    KVCacheStats,
    ModelAdapter,
    ModelIdentity,
)
from pip_core.models.errors import CapabilityUnavailableError
from pip_core.schemas import AbsentReason


class CapabilityRestrictedAdapter(ModelAdapter):
    """Delegate to an inner adapter after restricting selected capabilities."""

    def __init__(
        self,
        inner: ModelAdapter,
        *,
        enabled: Collection[CapabilityFlag],
        reasons: Mapping[CapabilityFlag, AbsentReason] | None = None,
        label: str = "restricted",
    ) -> None:
        self._inner = inner
        self._enabled = frozenset(enabled)
        self._reasons = dict(reasons or {})
        self._label = label
        base = inner.identity
        self._identity = base.model_copy(
            update={"adapter_id": f"{base.adapter_id}::{label}"}
        )

    @property
    def identity(self) -> ModelIdentity:
        """Restricted identity; checkpoint revisions stay identical to the inner adapter."""

        return self._identity

    @property
    def inner_adapter(self) -> ModelAdapter:
        """The wrapped adapter (for tests and diagnostics only)."""

        return self._inner

    def capabilities_claim(self) -> ModelCapabilities:
        """Inner capabilities minus the disabled set, with explicit reasons."""

        inner = self._inner.capabilities_claim()
        values: dict[str, bool] = {}
        reasons: dict[str, AbsentReason] = {
            key: value
            for key, value in inner.unavailable_reasons.items()
            if key not in {flag.value for flag in CAPABILITY_FLAGS}
        }
        for flag in CAPABILITY_FLAGS:
            inner_value = inner.flag(flag)
            allowed = flag in self._enabled and inner_value
            values[flag.value] = allowed
            if not allowed:
                reasons[flag.value] = self._reason_for(flag, inner)
        return ModelCapabilities(
            identity=self._identity,
            supports_vision=inner.supports_vision,
            vision_max_resolution=inner.vision_max_resolution,
            image_token_estimate=inner.image_token_estimate,
            **values,
            unavailable_reasons=reasons,
        )

    def _reason_for(self, flag: CapabilityFlag, inner: ModelCapabilities) -> AbsentReason:
        explicit = self._reasons.get(flag)
        if explicit is not None:
            return explicit
        return inner.reason_for(flag) or AbsentReason.UNSUPPORTED_CAPABILITY

    def preflight(self) -> AdapterHealth:
        """Preflight is delegated unchanged; restriction changes operations, not hardware."""

        return self._inner.preflight()

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Refuse unsupported operations, then delegate the request."""

        claim = self.capabilities_claim()
        requested: tuple[tuple[bool, str], ...] = (
            (request.grammar is not None, CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR.value),
            (request.want_logprobs, CapabilityFlag.EXPOSED_LOGPROBS.value),
            (
                request.assistant_prefix is not None,
                CapabilityFlag.ASSISTANT_PREFIX_CONTINUATION.value,
            ),
            (request.want_thinking, CapabilityFlag.EXPOSED_THINKING_TOKENS.value),
        )
        for requested_flag, capability in requested:
            if requested_flag and capability in claim.unavailable_reasons:
                raise CapabilityUnavailableError(
                    adapter_id=self._identity.adapter_id,
                    capability=capability,
                    absent_reason=claim.unavailable_reasons[capability],
                    detail="operation is disabled on this restricted adapter",
                )
        return self._inner.generate(request)

    def kv_cache_stats(self) -> KVCacheStats:
        """KV statistics only when cache controls survive the restriction."""

        if CapabilityFlag.KV_CACHE_CONTROLS not in self._enabled:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.KV_CACHE_CONTROLS.value,
                absent_reason=self._reasons.get(
                    CapabilityFlag.KV_CACHE_CONTROLS,
                    AbsentReason.UNSUPPORTED_CAPABILITY,
                ),
                detail="KV cache controls are disabled on this restricted adapter",
            )
        return self._inner.kv_cache_stats()

    def list_activation_layers(self) -> tuple[str, ...]:
        """Activation layers only when hooks survive the restriction."""

        if CapabilityFlag.ACTIVATION_LAYER_HOOKS not in self._enabled:
            raise CapabilityUnavailableError(
                adapter_id=self._identity.adapter_id,
                capability=CapabilityFlag.ACTIVATION_LAYER_HOOKS.value,
                absent_reason=self._reasons.get(
                    CapabilityFlag.ACTIVATION_LAYER_HOOKS,
                    AbsentReason.UNSUPPORTED_CAPABILITY,
                ),
                detail="activation hooks are disabled on this restricted adapter",
            )
        return self._inner.list_activation_layers()

    def close(self) -> None:
        """Close the wrapped adapter."""

        self._inner.close()


__all__ = ["CapabilityRestrictedAdapter"]
