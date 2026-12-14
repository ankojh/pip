"""Live Training Lab telemetry records and JSONL log (M8·1)."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel

TELEMETRY_SCHEMA_VERSION: Final = "m8.1.training_telemetry.v1"


class TrainingTelemetryPoint(StrictModel):
    """One step of live training telemetry.

    ``loss``, ``grad_norm``, ``kl_divergence``, ``learning_rate``,
    ``memory_bytes``, ``step`` and ``tokens_per_sec`` are always populated; zero
    KL is recorded literally for SFT (there is no reference KL term).
    """

    schema_version: str = TELEMETRY_SCHEMA_VERSION
    step: int = Field(ge=0)
    loss: float
    grad_norm: float = Field(ge=0.0)
    kl_divergence: float = Field(ge=0.0)
    learning_rate: float = Field(ge=0.0)
    memory_bytes: int = Field(ge=0)
    tokens_per_sec: float = Field(ge=0.0)
    tokens: int = Field(default=0, ge=0)
    wall_seconds: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _telemetry_is_finite(self) -> TrainingTelemetryPoint:
        for name in (
            "loss",
            "grad_norm",
            "kl_divergence",
            "learning_rate",
            "tokens_per_sec",
            "wall_seconds",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"telemetry field {name!r} must be finite")
        return self


class TrainingTelemetryLog:
    """Thread-safe in-memory telemetry log with optional JSONL persistence."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._points: list[TrainingTelemetryPoint] = []
        self._subscribers: list[Callable[[TrainingTelemetryPoint], None]] = []

    @property
    def points(self) -> tuple[TrainingTelemetryPoint, ...]:
        """All recorded telemetry points in step order."""

        with self._lock:
            return tuple(self._points)

    @property
    def latest(self) -> TrainingTelemetryPoint | None:
        """Most recent telemetry point, if any."""

        with self._lock:
            return self._points[-1] if self._points else None

    def subscribe(self, callback: Callable[[TrainingTelemetryPoint], None]) -> None:
        """Register a live callback invoked for every new telemetry point."""

        with self._lock:
            self._subscribers.append(callback)

    def record(self, point: TrainingTelemetryPoint) -> TrainingTelemetryPoint:
        """Append one telemetry point and notify live subscribers."""

        with self._lock:
            self._points.append(point)
            subscribers = tuple(self._subscribers)
        for callback in subscribers:
            callback(point)
        return point

    def write_jsonl(self, path: Path | str) -> Path:
        """Write every recorded point as JSONL."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(point.model_dump(mode="json"), sort_keys=True)
            for point in self.points
        ]
        destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return destination

    @classmethod
    def load_jsonl(cls, path: Path | str) -> TrainingTelemetryLog:
        """Load telemetry points from a JSONL log."""

        log = cls()
        source = Path(path)
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            log.record(TrainingTelemetryPoint.model_validate_json(line))
        return log

    def loss_series(self) -> tuple[float, ...]:
        """Loss values in step order for the L4 loss curve."""

        return tuple(point.loss for point in self.points)


__all__ = [
    "TELEMETRY_SCHEMA_VERSION",
    "TrainingTelemetryLog",
    "TrainingTelemetryPoint",
]
