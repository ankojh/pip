"""Immutable conclusion records linked to exact trial IDs and manifests (M5·4).

A conclusion links the learner/user ``prediction``, measured
``observed_effect``, explicit interpretation limits (stochasticity and
cross-model limits included), a valid-null-result policy, an optional
``follow_up_hypothesis`` and the exact immutable M0·4 ``trial_ids`` plus
``experiment_manifest_hash``. Records self-verify their hash, persist to
canonical JSON or SQLite with redaction, and never retain raw secrets/PII.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_eval.experiments.io import export_experiment_manifest
from pip_eval.experiments.models import ExperimentResult
from pip_workbenches.compare.alignment import summarize_experiment_result
from pip_workbenches.compare.redaction import find_unsafe_text, sanitize_text
from pip_workbenches.compare.retention import HEX_SHA256_PATTERN

if TYPE_CHECKING:
    from pip_workbenches.compare.runner import CompareRunResult

CONCLUSION_SCHEMA_VERSION: Final = "1.0"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,63}$"


class ConclusionIntegrityError(RuntimeError):
    """A conclusion record failed hash or persistence integrity checks."""


def manifest_sha256_for_result(result: ExperimentResult) -> str:
    """SHA-256 of the exact M0·4 redacted experiment manifest JSON."""

    result.assert_result_intact()
    manifest = export_experiment_manifest(result)
    return hashlib.sha256(canonical_json(manifest)).hexdigest()


def describe_observed_effect(result: ExperimentResult) -> str:
    """Deterministic, honest one-line summary of observed comparisons and issues."""

    result.assert_result_intact()
    summary = summarize_experiment_result(result)
    comparison_parts = [
        (
            f"{item.variant_arm_id} vs {item.baseline_arm_id}: "
            f"{item.metric_id} delta={item.mean_delta:.4f} "
            f"direction={item.direction.value} ({item.ci_summary})"
        )
        for item in summary.comparisons
    ]
    issues_note = (
        f"preserved_issues={len(summary.issues)}"
        if summary.issues
        else "no timeout/error/inconclusive attempts"
    )
    warning = (
        f"; warning={summary.small_sample_warning}"
        if summary.small_sample_warning is not None
        else ""
    )
    return (
        f"verdict={result.verdict.value}; finalist={result.finalist_arm_id}; "
        f"clusters={result.stats.cluster_count}; "
        + "; ".join(comparison_parts)
        + f"; {issues_note}{warning}"
    )


class ConclusionRecord(StrictModel):
    """Frozen, self-verifying compare/lesson conclusion record."""

    schema_version: Literal["1.0"] = CONCLUSION_SCHEMA_VERSION
    conclusion_id: str = Field(pattern=_OPAQUE_ID)
    lesson_id: str | None = Field(default=None, max_length=100)
    compare_id: str | None = Field(default=None, max_length=64)
    prediction: str = Field(min_length=1, max_length=2_000)
    observed_effect: str = Field(min_length=1, max_length=4_000)
    null_result_is_valid: bool = True
    null_result_observed: bool = False
    interpretation_limits: tuple[str, ...] = Field(min_length=1, max_length=32)
    follow_up_hypothesis: str | None = Field(default=None, max_length=1_500)
    trial_ids: tuple[str, ...] = Field(min_length=1, max_length=100_000)
    experiment_manifest_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    experiment_result_hash: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    redaction_count: int = Field(default=0, ge=0, le=10_000)
    record_hash: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="before")
    @classmethod
    def _coerce_json_sequence_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in ("interpretation_limits", "trial_ids"):
            if key in result and isinstance(result[key], list):
                result[key] = tuple(result[key])
        return result

    @model_validator(mode="after")
    def _record_is_immutable_and_redacted(self) -> Self:
        if self.schema_version != CONCLUSION_SCHEMA_VERSION:
            raise ValueError("unsupported conclusion schema_version")
        if len(set(self.trial_ids)) != len(self.trial_ids):
            raise ValueError("conclusion trial_ids must be unique")
        if any(not trial_id for trial_id in self.trial_ids):
            raise ValueError("conclusion trial_ids must be non-empty")
        if any(not limit.strip() for limit in self.interpretation_limits):
            raise ValueError("interpretation_limits must not contain blank entries")
        for field_name in (
            "prediction",
            "observed_effect",
            "follow_up_hypothesis",
        ):
            value = getattr(self, field_name)
            if value is None:
                continue
            findings = find_unsafe_text(value)
            if findings:
                raise ValueError(
                    f"conclusion {field_name!r} contains unredacted {findings!r}; "
                    "use ConclusionRecord.create(...) to redact before persistence"
                )
        for limit in self.interpretation_limits:
            findings = find_unsafe_text(limit)
            if findings:
                raise ValueError(
                    f"conclusion interpretation limit contains unredacted {findings!r}"
                )
        if not self.verify_record_hash():
            raise ValueError("conclusion record_hash does not match its payload")
        return self

    def payload(self) -> dict[str, Any]:
        """Canonical payload covered by ``record_hash``."""

        return dict(self.model_dump(mode="json", exclude={"record_hash"}))

    def verify_record_hash(self) -> bool:
        """Recompute the self-hash; ``False`` proves post-hoc tampering."""

        return compute_conclusion_hash(self.payload()) == self.record_hash

    def assert_intact(self) -> None:
        """Fail closed when a persisted conclusion was edited."""

        if not self.verify_record_hash():
            raise ConclusionIntegrityError(
                f"conclusion {self.conclusion_id!r} no longer matches its record_hash"
            )

    @classmethod
    def create(
        cls,
        *,
        conclusion_id: str,
        prediction: str,
        observed_effect: str,
        interpretation_limits: Sequence[str],
        trial_ids: Sequence[str],
        experiment_manifest_hash: str,
        experiment_result_hash: str | None = None,
        follow_up_hypothesis: str | None = None,
        null_result_is_valid: bool = True,
        null_result_observed: bool = False,
        lesson_id: str | None = None,
        compare_id: str | None = None,
    ) -> ConclusionRecord:
        """Create a record with secret/PII redaction and a computed record hash."""

        redactions = 0
        sanitized_prediction, hits = sanitize_text(prediction)
        redactions += hits
        sanitized_observed, hits = sanitize_text(observed_effect)
        redactions += hits
        sanitized_limits: list[str] = []
        for limit in interpretation_limits:
            sanitized, hits = sanitize_text(limit)
            redactions += hits
            sanitized_limits.append(sanitized)
        follow_up = None
        if follow_up_hypothesis is not None:
            follow_up, hits = sanitize_text(follow_up_hypothesis)
            redactions += hits
        normalized_trial_ids = tuple(str(trial_id) for trial_id in trial_ids)
        payload: dict[str, Any] = {
            "schema_version": CONCLUSION_SCHEMA_VERSION,
            "conclusion_id": conclusion_id,
            "lesson_id": lesson_id,
            "compare_id": compare_id,
            "prediction": sanitized_prediction,
            "observed_effect": sanitized_observed,
            "null_result_is_valid": null_result_is_valid,
            "null_result_observed": null_result_observed,
            "interpretation_limits": tuple(sanitized_limits),
            "follow_up_hypothesis": follow_up,
            "trial_ids": normalized_trial_ids,
            "experiment_manifest_hash": experiment_manifest_hash,
            "experiment_result_hash": experiment_result_hash,
            "redaction_count": redactions,
        }
        draft = cls.model_construct(**payload, record_hash="0" * 64)
        digest = compute_conclusion_hash(draft.payload())
        return cls(**payload, record_hash=digest)

    @classmethod
    def from_result(
        cls,
        result: ExperimentResult,
        *,
        conclusion_id: str | None = None,
        prediction: str,
        observed_effect: str | None = None,
        interpretation_limits: Sequence[str],
        follow_up_hypothesis: str | None = None,
        null_result_is_valid: bool = True,
        null_result_observed: bool | None = None,
        lesson_id: str | None = None,
        compare_id: str | None = None,
    ) -> ConclusionRecord:
        """Build a conclusion linked to an intact M0·4 result and its trial IDs."""

        result.assert_result_intact()
        trial_ids = tuple(trial.trial_id for trial in result.trials)
        summary = summarize_experiment_result(result)
        if null_result_observed is None:
            null_result_observed = (
                result.verdict.value == "no_change"
                or summary.null_results_present
            )
        resolved_id = conclusion_id or (
            "concl-" + result.result_hash[:16]
        )
        return cls.create(
            conclusion_id=resolved_id,
            prediction=prediction,
            observed_effect=(
                observed_effect
                if observed_effect is not None
                else describe_observed_effect(result)
            ),
            interpretation_limits=interpretation_limits,
            follow_up_hypothesis=follow_up_hypothesis,
            trial_ids=trial_ids,
            experiment_manifest_hash=manifest_sha256_for_result(result),
            experiment_result_hash=result.result_hash,
            null_result_is_valid=null_result_is_valid,
            null_result_observed=null_result_observed,
            lesson_id=lesson_id,
            compare_id=compare_id,
        )

    @classmethod
    def from_compare_run(
        cls,
        compare_run: CompareRunResult,
        *,
        conclusion_id: str | None = None,
        prediction: str,
        observed_effect: str | None = None,
        interpretation_limits: Sequence[str] | None = None,
        follow_up_hypothesis: str | None = None,
        null_result_is_valid: bool = True,
        null_result_observed: bool | None = None,
        lesson_id: str | None = None,
    ) -> ConclusionRecord:
        """Build a conclusion from a CompareRunResult, inheriting its limits."""

        limits = (
            interpretation_limits
            if interpretation_limits is not None
            else compare_run.limits
        )
        return cls.from_result(
            compare_run.result,
            conclusion_id=conclusion_id,
            prediction=prediction,
            observed_effect=observed_effect,
            interpretation_limits=limits,
            follow_up_hypothesis=follow_up_hypothesis,
            null_result_is_valid=null_result_is_valid,
            null_result_observed=null_result_observed,
            lesson_id=lesson_id,
            compare_id=compare_run.compare_spec.compare_id,
        )

    # ------------------------------------------------------------- persistence

    def to_json(self) -> str:
        """Canonical redacted JSON text."""

        self.assert_intact()
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def save_json(self, path: Path | str) -> Path:
        """Persist canonical JSON; returns the written path."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.to_json() + "\n", encoding="utf-8")
        return destination

    @classmethod
    def load_json(cls, path: Path | str) -> ConclusionRecord:
        """Load and verify a conclusion JSON file."""

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ConclusionIntegrityError("conclusion JSON root must be an object")
        record = cls.model_validate(raw)
        record.assert_intact()
        return record

    def save_sqlite(self, path: Path | str) -> Path:
        """Persist the redacted record into a local SQLite table."""

        self.assert_intact()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(destination)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS compare_conclusions (
                    conclusion_id TEXT PRIMARY KEY,
                    experiment_manifest_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            existing = connection.execute(
                "SELECT payload_json FROM compare_conclusions WHERE conclusion_id = ?",
                (self.conclusion_id,),
            ).fetchone()
            if existing is not None and existing[0] != self.to_json():
                raise ConclusionIntegrityError(
                    f"conclusion {self.conclusion_id!r} already exists with different content"
                )
            connection.execute(
                """
                INSERT OR REPLACE INTO compare_conclusions
                    (conclusion_id, experiment_manifest_hash, record_hash, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    self.conclusion_id,
                    self.experiment_manifest_hash,
                    self.record_hash,
                    self.to_json(),
                ),
            )
        return destination

    @classmethod
    def load_sqlite(
        cls, path: Path | str, conclusion_id: str
    ) -> ConclusionRecord | None:
        """Load and verify one conclusion from a local SQLite table."""

        destination = Path(path)
        if not destination.is_file():
            return None
        with sqlite3.connect(str(destination)) as connection:
            table = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='compare_conclusions'"
            ).fetchone()
            if table is None:
                return None
            row = connection.execute(
                "SELECT payload_json FROM compare_conclusions WHERE conclusion_id = ?",
                (conclusion_id,),
            ).fetchone()
        if row is None:
            return None
        record = cls.model_validate_json(row[0])
        record.assert_intact()
        return record


def compute_conclusion_hash(payload: dict[str, Any]) -> str:
    """SHA-256 over canonical JSON of the conclusion payload (hash excluded)."""

    return hashlib.sha256(canonical_json(payload)).hexdigest()


__all__ = [
    "CONCLUSION_SCHEMA_VERSION",
    "ConclusionIntegrityError",
    "ConclusionRecord",
    "compute_conclusion_hash",
    "describe_observed_effect",
    "manifest_sha256_for_result",
]
