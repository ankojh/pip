"""Structured failures for perception preprocessing and offline grounding checks.

Preprocessing never raises a bare exception for bad input: a missing/corrupt
capture, an impossible crop or an unusable image format is a typed
:class:`PreprocessingError` explaining exactly what was wrong. Nothing here can
perform a desktop effect.
"""

from __future__ import annotations

PERCEPTION_ERROR_SCHEMA_VERSION = "m1.2.perception-errors.v1"


class PerceptionError(RuntimeError):
    """Base class for perception-side failures."""

    code = "perception_error"

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = {
            "schema_version": PERCEPTION_ERROR_SCHEMA_VERSION,
            **details,
        }

    def to_dict(self) -> dict[str, object]:
        """Structured, JSON-safe description for a trace or UI state."""

        return {"error_code": self.code, "message": self.message, **self.details}


class PreprocessingError(PerceptionError):
    """A capture cannot be preprocessed as configured."""

    code = "preprocessing_error"


class GroundingBenchmarkError(PerceptionError):
    """An offline grounding benchmark fixture or run is invalid."""

    code = "grounding_benchmark_error"


__all__ = [
    "PERCEPTION_ERROR_SCHEMA_VERSION",
    "GroundingBenchmarkError",
    "PerceptionError",
    "PreprocessingError",
]
