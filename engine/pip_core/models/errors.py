"""Structured failure modes for the pure prediction contract (M1·2).

Every failure a model backend or prediction pipeline can produce is a typed
:class:`ModelAdapterError` subclass carrying named fields. Nothing here raises a
bare ``Exception``, substitutes a fake result, or lets an unhandled out-of-memory
crash escape: a backend that cannot run explains exactly why, in machine-readable
form, so the UI can show an honest state and Stop/Take Over stay responsive.

These errors are *prediction-side only*. They carry no dispatch handle, no
permission and no desktop effect: a failed prediction simply has no proposal.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Literal

from pydantic import Field

from pip_core.schemas import AbsentReason, StrictModel

ERROR_SCHEMA_VERSION = "m1.2.errors.v1"


class ModelOutputFailure(StrictModel):
    """One rejected model output from a bounded parse-retry attempt."""

    attempt: int = Field(ge=1, le=64)
    stage: Literal["json_decode", "grammar", "action_validation", "reasoning"]
    detail: str = Field(min_length=1, max_length=2000)
    raw_text_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    raw_text_excerpt: str | None = Field(default=None, max_length=500)


class ModelAdapterError(RuntimeError):
    """Base class for every structured model/prediction failure.

    ``code`` is a stable machine-readable identifier. ``details`` holds bounded,
    JSON-safe field values so a trace can store the failure without special
    cases. Messages are for humans and never carry secrets or full prompts.
    """

    code: ClassVar[str] = "model_adapter_error"

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = {
            "schema_version": ERROR_SCHEMA_VERSION,
            **details,
        }

    def to_dict(self) -> dict[str, object]:
        """Structured, JSON-safe description for a trace or UI state."""

        return {
            "error_code": self.code,
            "message": self.message,
            **self.details,
        }


class MissingWeightsError(ModelAdapterError):
    """The configured local checkpoint is absent. Nothing is downloaded.

    Silent weight downloads are forbidden by PLAN §04/§10, so this error records
    exactly which paths were searched and that no download was attempted. The
    remedy is always an explicit user action (point ``weights_path`` at an
    already-downloaded checkpoint).
    """

    code: ClassVar[str] = "missing_weights"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        searched_paths: Sequence[str],
        expected_files: Sequence[str],
        guidance: str = (
            "Point weights_path at an already-downloaded checkpoint; Pip never "
            "downloads model weights implicitly."
        ),
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.searched_paths = tuple(searched_paths)
        self.expected_files = tuple(expected_files)
        self.guidance = guidance
        super().__init__(
            f"local weights for checkpoint {checkpoint_id!r} were not found; "
            "no download was attempted",
            checkpoint_id=checkpoint_id,
            searched_paths=list(self.searched_paths),
            expected_files=list(self.expected_files),
            download_attempted=False,
            guidance=guidance,
        )


class UnsupportedBackendError(ModelAdapterError):
    """The host cannot run this backend (wrong OS/arch, missing runtime)."""

    code: ClassVar[str] = "unsupported_backend"

    def __init__(
        self,
        *,
        backend_id: str,
        backend_kind: str,
        platform: str,
        missing_modules: Sequence[str] = (),
        guidance: str = "",
    ) -> None:
        self.backend_id = backend_id
        self.backend_kind = backend_kind
        self.platform = platform
        self.missing_modules = tuple(missing_modules)
        self.guidance = guidance
        super().__init__(
            f"backend {backend_id!r} is unavailable on {platform}: "
            f"missing modules={list(self.missing_modules)}",
            backend_id=backend_id,
            backend_kind=backend_kind,
            platform=platform,
            missing_modules=list(self.missing_modules),
            guidance=guidance,
        )


class RemoteOptInRequiredError(UnsupportedBackendError):
    """A remote provider was configured without the explicit opt-in flag."""

    code: ClassVar[str] = "remote_opt_in_required"

    def __init__(self, *, provider_label: str, guidance: str = "") -> None:
        self.provider_label = provider_label
        super().__init__(
            backend_id=f"remote:{provider_label}",
            backend_kind="openai_compatible_remote",
            platform="remote",
            missing_modules=(),
            guidance=guidance
            or "Remote inference is opt-in; set allow_remote=True after reviewing "
            "the exact data disclosure.",
        )
        self.details["allow_remote"] = False
        self.details["provider_label"] = provider_label


class CapabilityUnavailableError(ModelAdapterError):
    """A request needs an operation the probed backend did not prove."""

    code: ClassVar[str] = "capability_unavailable"

    def __init__(
        self,
        *,
        adapter_id: str,
        capability: str,
        absent_reason: AbsentReason,
        detail: str = "",
    ) -> None:
        self.adapter_id = adapter_id
        self.capability = capability
        self.absent_reason = absent_reason
        self.detail = detail
        super().__init__(
            f"adapter {adapter_id!r} does not provide {capability!r} "
            f"({absent_reason.value})",
            adapter_id=adapter_id,
            capability=capability,
            absent_reason=absent_reason.value,
            detail=detail,
        )


class AdapterRequestError(ModelAdapterError):
    """A structurally invalid or out-of-bounds request reached the adapter."""

    code: ClassVar[str] = "adapter_request_error"

    def __init__(
        self,
        *,
        adapter_id: str,
        detail: str,
        field_name: str = "request",
    ) -> None:
        self.adapter_id = adapter_id
        self.field_name = field_name
        super().__init__(
            f"invalid {field_name} for adapter {adapter_id!r}: {detail}",
            adapter_id=adapter_id,
            field_name=field_name,
            detail=detail,
        )


class BackendInferenceError(ModelAdapterError):
    """The runtime failed while loading or executing a generation.

    This wraps vendor/runtime exceptions with the backend id and a bounded detail;
    it never substitutes an empty or fabricated response.
    """

    code: ClassVar[str] = "backend_inference_error"

    def __init__(self, *, adapter_id: str, stage: str, detail: str) -> None:
        self.adapter_id = adapter_id
        self.stage = stage
        super().__init__(
            f"backend {adapter_id!r} failed during {stage}: {detail[:500]}",
            adapter_id=adapter_id,
            stage=stage,
            detail=detail[:500],
        )


class InferenceTimeoutError(ModelAdapterError):
    """Inference did not finish inside its bounded deadline."""
    code: ClassVar[str] = "inference_timeout"

    def __init__(
        self,
        *,
        timeout_ms: int,
        elapsed_ms: float,
        stage: str,
        attempts: int,
        adapter_id: str,
    ) -> None:
        self.timeout_ms = timeout_ms
        self.elapsed_ms = elapsed_ms
        self.stage = stage
        self.attempts = attempts
        self.adapter_id = adapter_id
        super().__init__(
            f"inference timed out in {stage} after {elapsed_ms:.1f} ms "
            f"(limit {timeout_ms} ms)",
            timeout_ms=timeout_ms,
            elapsed_ms=round(elapsed_ms, 3),
            stage=stage,
            attempts=attempts,
            adapter_id=adapter_id,
        )


class MalformedModelOutputError(ModelAdapterError):
    """Model output stayed unparseable after the bounded retry budget.

    The raw text is never re-raised wholesale: each attempt stores a SHA-256 and
    a short bounded excerpt, so a trace explains the failure without retaining an
    unbounded model echo.
    """

    code: ClassVar[str] = "malformed_model_output"

    def __init__(
        self,
        *,
        adapter_id: str,
        attempts: int,
        max_retries: int,
        failures: Sequence[ModelOutputFailure],
        last_detail: str,
    ) -> None:
        self.adapter_id = adapter_id
        self.attempts = attempts
        self.max_retries = max_retries
        self.failures = tuple(failures)
        self.last_detail = last_detail
        super().__init__(
            f"model output remained malformed after {attempts} attempt(s): "
            f"{last_detail}",
            adapter_id=adapter_id,
            attempts=attempts,
            max_retries=max_retries,
            failures=[failure.model_dump(mode="json") for failure in self.failures],
            last_detail=last_detail,
        )


class MemoryPressureError(ModelAdapterError):
    """A memory plan or measured peak does not fit the unified-memory budget.

    This is raised *before* an allocation would fail (preflight) or after a
    measured peak exceeds the declared envelope. It is a controlled rejection,
    never an unhandled ``MemoryError``: the reserved Stop/UI headroom is reported
    so the caller can prove emergency control stays responsive.
    """

    code: ClassVar[str] = "memory_pressure"

    def __init__(
        self,
        *,
        stage: Literal["preflight", "measured_peak", "envelope"],
        required_bytes: int,
        available_bytes: int,
        largest_consumer: str,
        stop_path_reserve_bytes: int,
        guidance: str,
    ) -> None:
        self.stage = stage
        self.required_bytes = required_bytes
        self.available_bytes = available_bytes
        self.overflow_bytes = max(0, required_bytes - available_bytes)
        self.largest_consumer = largest_consumer
        self.stop_path_reserve_bytes = stop_path_reserve_bytes
        self.guidance = guidance
        super().__init__(
            f"memory {stage} rejected the configuration: requires "
            f"{required_bytes} bytes, {available_bytes} available "
            f"(overflow {self.overflow_bytes} bytes; largest consumer "
            f"{largest_consumer!r})",
            stage=stage,
            required_bytes=required_bytes,
            available_bytes=available_bytes,
            overflow_bytes=self.overflow_bytes,
            largest_consumer=largest_consumer,
            stop_path_reserve_bytes=stop_path_reserve_bytes,
            guidance=guidance,
        )


__all__ = [
    "ERROR_SCHEMA_VERSION",
    "AdapterRequestError",
    "BackendInferenceError",
    "CapabilityUnavailableError",
    "InferenceTimeoutError",
    "MalformedModelOutputError",
    "MemoryPressureError",
    "MissingWeightsError",
    "ModelAdapterError",
    "ModelOutputFailure",
    "RemoteOptInRequiredError",
    "UnsupportedBackendError",
]
