"""Perception preprocessing and exact Retina coordinate transforms (M1·2).

The operator imports this package for :class:`PerceptionPreprocessor`,
:class:`PreprocessConfig`, :class:`PerceptionSource` and
:class:`ModelCoordinateTransform`. The offline grounding benchmark lives in
:mod:`pip_core.perception.grounding_benchmark` and is deliberately **not** imported
here: it depends on the independent evaluator fixtures and must never enter the
operator's import graph.
"""

from __future__ import annotations

from pip_core.perception.errors import (
    PERCEPTION_ERROR_SCHEMA_VERSION,
    GroundingBenchmarkError,
    PerceptionError,
    PreprocessingError,
)
from pip_core.perception.preprocess import (
    ImageFormat,
    ImageTokenPolicy,
    ObservationLike,
    PerceptionPreprocessor,
    PerceptionSource,
    PreprocessConfig,
    PreprocessEvidence,
    PreprocessResult,
    retention_flags,
)
from pip_core.perception.tokens import ImageTokenEstimate, Resolution
from pip_core.perception.transforms import ModelCoordinateTransform

__all__ = [
    "PERCEPTION_ERROR_SCHEMA_VERSION",
    "GroundingBenchmarkError",
    "ImageFormat",
    "ImageTokenEstimate",
    "ImageTokenPolicy",
    "ModelCoordinateTransform",
    "ObservationLike",
    "PerceptionError",
    "PerceptionPreprocessor",
    "PerceptionSource",
    "PreprocessConfig",
    "PreprocessEvidence",
    "PreprocessResult",
    "PreprocessingError",
    "Resolution",
    "retention_flags",
]
