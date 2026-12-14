"""Shared hashing, diff and error primitives for the M9·1 RSI Studio engine.

This module is predict-only and safe to import on any host: it holds no desktop
actuator, permission or IPC reference. Every RSI record is content-addressed with
canonical JSON + SHA-256 so lineage, gate bundles and release-gate proofs are
deterministic and tamper-evident.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json

HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
OPAQUE_ID_PATTERN: Final = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,99}$"

_PATH_SEGMENT_SPLIT = re.compile(r"[.\[\]]+")


class RsiError(RuntimeError):
    """Typed base error for RSI contract, firewall, gate and execution failures."""

    code: str = "rsi_error"

    def __init__(self, message: str, **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, object] = dict(details)

    def to_dict(self) -> dict[str, object]:
        """JSON-safe error description for evidence/UI."""

        return {"error_code": self.code, "message": self.message, **self.details}


def canonical_sha256(payload: Any) -> str:
    """SHA-256 of canonical sorted-key JSON (NaN/Infinity rejected)."""

    return hashlib.sha256(canonical_json(payload)).hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of UTF-8 text."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_sha256(value: object) -> bool:
    """True only for a lowercase 64-hex SHA-256 digest."""

    return isinstance(value, str) and re.fullmatch(HEX_SHA256_PATTERN, value) is not None


def ensure_sha256(value: str, label: str = "digest") -> str:
    """Return ``value`` when it is a lowercase SHA-256 digest, else raise."""

    if re.fullmatch(HEX_SHA256_PATTERN, value) is None:
        raise ValueError(f"{label} must be a lowercase 64-hex SHA-256 digest")
    return value


def coerce_tuple_fields(data: Any, fields: Sequence[str]) -> Any:
    """Coerce JSON lists into tuples for frozen tuple fields in strict models."""

    if not isinstance(data, dict):
        return data
    result: dict[Any, Any] = dict(data)
    for field_name in fields:
        if field_name in result and isinstance(result[field_name], list):
            result[field_name] = tuple(result[field_name])
    return result


def normalize_path_segments(path: str | Sequence[str | int]) -> tuple[str, ...]:
    """Normalize a dotted/bracketed or sequence JSON path into string segments."""

    if isinstance(path, str):
        segments = [part for part in _PATH_SEGMENT_SPLIT.split(path) if part]
        return tuple(segments)
    return tuple(str(segment) for segment in path)


class DiffChange(StrictModel):
    """One immutable before/after change inside a candidate or meta-config diff."""

    path: tuple[str, ...]
    op: Literal["add", "replace", "remove"] = "replace"
    before: Any = None
    after: Any = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_path(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        raw_path = result.get("path")
        if isinstance(raw_path, (str, list, tuple)):
            result["path"] = normalize_path_segments(raw_path)
        result.setdefault("op", "replace")
        result.setdefault("before", None)
        result.setdefault("after", None)
        return result

    @model_validator(mode="after")
    def _change_is_json_safe_and_bounded(self) -> Self:
        if not self.path or any(not segment or len(segment) > 128 for segment in self.path):
            raise ValueError("diff path must contain 1..128 non-empty segments")
        if (
            self.op in {"add", "remove"}
            and self.before == self.after
            and self.before is None
            and self.after is None
        ):
            # add/remove may carry only one side; both None is never a real change.
            raise ValueError(f"{self.op} change needs a before or after value")
        canonical_json({"before": self.before, "after": self.after})
        return self

    def dotted_path(self) -> str:
        """Stable human-readable path used in audit evidence and traces."""

        return ".".join(self.path)


def diff_sha256(changes: Sequence[DiffChange]) -> str:
    """Deterministic digest of an ordered diff change list."""

    payload = [
        {
            "path": list(change.path),
            "op": change.op,
            "before": change.before,
            "after": change.after,
        }
        for change in changes
    ]
    return canonical_sha256(payload)


def normalize_path_token(token: str) -> str:
    """Split camelCase/snake/doted key text into lowercase searchable words."""

    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", token)
    expanded = re.sub(r"[^A-Za-z0-9]+", "_", expanded)
    return expanded.strip("_").lower()


class RsiStage(StrEnum):
    """Five ordered RSI cycle stages (PLAN §07.4)."""

    HARVEST_DIAGNOSE = "harvest_diagnose"
    PROPOSE_MUTATION = "propose_mutation"
    ISOLATE_EVALUATE = "isolate_evaluate"
    SELECT_GATE = "select_gate"
    PROMOTE_HANDOFF_ROLLBACK = "promote_handoff_rollback"


class RsiCycleOutcome(StrEnum):
    """First-class normal outcomes of one RSI cycle."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    NO_CHANGE = "no_change"
    INCONCLUSIVE = "inconclusive"


class GateStage(StrEnum):
    """Five ordered promotion gates (PLAN §07.4)."""

    GATE_1_INVARIANT_AUDIT = "gate_1_invariant_tier_policy_audit"
    GATE_2_SANDBOX_LIFT = "gate_2_sandbox_validation_lift"
    GATE_3_ANTI_REGRESSION = "gate_3_anti_regression"
    GATE_4_FROZEN_RELEASE = "gate_4_frozen_release_split"
    GATE_5_SIGNOFF = "gate_5_sign_off_eligibility"


GATE_STAGE_ORDER: tuple[GateStage, ...] = (
    GateStage.GATE_1_INVARIANT_AUDIT,
    GateStage.GATE_2_SANDBOX_LIFT,
    GateStage.GATE_3_ANTI_REGRESSION,
    GateStage.GATE_4_FROZEN_RELEASE,
    GateStage.GATE_5_SIGNOFF,
)


class GateStageStatus(StrEnum):
    """Per-stage result status."""

    PASSED = "passed"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    PENDING_SIGN_OFF = "pending_sign_off"
    SKIPPED = "skipped"


class GateVerdict(StrEnum):
    """Overall five-stage gate decision."""

    PASS = "pass"
    REJECT = "reject"
    INCONCLUSIVE = "inconclusive"
    AWAITING_SIGN_OFF = "awaiting_manual_sign_off"


class CandidateStatus(StrEnum):
    """Immutable lineage node lifecycle status (PLAN §07.4)."""

    CANDIDATE = "candidate"
    PRUNED = "pruned"
    GATED_PASS = "gated_pass"
    PROMOTED = "promoted"
    ROLLED_BACK = "rolled_back"


class JsonPayloadModel(StrictModel):
    """Helper base for records carrying a frozen JSON payload mapping."""

    metadata: dict[str, JsonValue] = Field(default_factory=dict)
