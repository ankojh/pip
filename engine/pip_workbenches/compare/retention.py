"""Frozen-input declarations and retained-data verification (M5·4).

A compare run or rerun may only proceed when every frozen input it names
(world snapshot, frame, context case, prompt, memory state, baseline hash or
reasoning trace) is actually retained with the exact pinned SHA-256. Missing,
pruned or mutated data blocks rerun with an explicit typed
:class:`MissingRetainedDataError`; the framework never reconstructs private
thinking or discarded frames.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Final

from pydantic import Field, model_validator

from pip_core.schemas import AbsentReason, JsonValue, StrictModel
from pip_core.store import canonical_json

HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"

# Explicit retained-data reason codes recorded on every refusal.
MISSING_SNAPSHOT_REASON: Final = "missing_retained_snapshot"
MISSING_FRAME_REASON: Final = "missing_retained_frame"
MISSING_BASELINE_HASH_REASON: Final = "missing_retained_baseline_hash"
MISSING_INPUT_REASON: Final = "missing_retained_input"
PRUNED_INPUT_REASON: Final = "retained_input_pruned"
HASH_MISMATCH_REASON: Final = "retained_input_hash_mismatch"
REASONING_NOT_RETAINED_REASON: Final = "reasoning_not_retained"


class FrozenInputKind(StrEnum):
    """What kind of frozen data a comparison depends on."""

    WORLD_SNAPSHOT = "world_snapshot"
    FRAME = "frame"
    CONTEXT_CASE = "context_case"
    MODEL_PROMPT = "model_prompt"
    MEMORY_SNAPSHOT = "memory_snapshot"
    BASELINE_HASH = "baseline_hash"
    REASONING_TRACE = "reasoning_trace"


MISSING_REASON_BY_KIND: Mapping[FrozenInputKind, str] = {
    FrozenInputKind.WORLD_SNAPSHOT: MISSING_SNAPSHOT_REASON,
    FrozenInputKind.FRAME: MISSING_FRAME_REASON,
    FrozenInputKind.BASELINE_HASH: MISSING_BASELINE_HASH_REASON,
    FrozenInputKind.CONTEXT_CASE: MISSING_INPUT_REASON,
    FrozenInputKind.MODEL_PROMPT: MISSING_INPUT_REASON,
    FrozenInputKind.MEMORY_SNAPSHOT: MISSING_INPUT_REASON,
    FrozenInputKind.REASONING_TRACE: REASONING_NOT_RETAINED_REASON,
}


def hash_bytes(data: bytes) -> str:
    """Lowercase SHA-256 hex digest of exact bytes."""

    return hashlib.sha256(data).hexdigest()


def hash_text(text: str) -> str:
    """Lowercase SHA-256 hex digest of UTF-8 text."""

    return hash_bytes(text.encode("utf-8"))


def hash_canonical(payload: JsonValue) -> str:
    """Lowercase SHA-256 hex digest of canonical JSON data."""

    return hash_bytes(canonical_json(payload))


class FrozenInput(StrictModel):
    """One declaratively selected frozen input with its pinned SHA-256 digest."""

    input_id: str = Field(min_length=1, max_length=100)
    kind: FrozenInputKind
    sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    label: str = Field(min_length=1, max_length=200)
    required: bool = True
    descriptor: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _descriptor_is_bounded_json(self) -> FrozenInput:
        if len(self.descriptor) > 24:
            raise ValueError("frozen input descriptor is limited to 24 keys")
        canonical_json(self.descriptor)
        return self


class MissingDataItem(StrictModel):
    """One exact reason a required retained input is unavailable."""

    input_id: str = Field(min_length=1, max_length=100)
    kind: FrozenInputKind
    reason: str = Field(min_length=1, max_length=80)
    expected_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    actual_sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    detail: str = Field(min_length=1, max_length=500)


class MissingRetainedDataError(RuntimeError):
    """A run or rerun was refused because required retained data is absent.

    ``missing`` carries every unresolved dependency with a typed reason code;
    callers render the exact missing snapshot/frame/baseline hash instead of
    silently substituting reconstructed evidence.
    """

    code: str = "missing_retained_data"

    def __init__(
        self,
        missing: Sequence[MissingDataItem],
        *,
        operation: str = "compare run",
    ) -> None:
        items = tuple(missing)
        if not items:
            raise ValueError("MissingRetainedDataError requires at least one missing item")
        self.missing: tuple[MissingDataItem, ...] = items
        self.operation = operation
        self.reasons: tuple[str, ...] = tuple(item.reason for item in items)
        summary = "; ".join(
            f"{item.kind.value} {item.input_id!r}: {item.reason}" for item in items
        )
        super().__init__(
            f"refusing {operation}: missing retained data ({summary}); "
            "private thinking and discarded frames are never reconstructed"
        )

    @property
    def reason(self) -> str:
        """Primary typed reason code (the first missing item)."""

        return self.missing[0].reason

    def to_dict(self) -> dict[str, object]:
        """JSON-safe structured refusal for traces and UI."""

        return {
            "error_code": self.code,
            "operation": self.operation,
            "reasons": list(self.reasons),
            "missing": [item.model_dump(mode="json") for item in self.missing],
            "message": str(self),
        }


class RetainedDataEntry(StrictModel):
    """One entry in a caller-supplied retained-data catalog."""

    input_id: str = Field(min_length=1, max_length=100)
    kind: FrozenInputKind
    sha256: str | None = Field(default=None, pattern=HEX_SHA256_PATTERN)
    retained: bool = True
    absent_reason: AbsentReason | None = None

    @model_validator(mode="after")
    def _retention_state_is_explicit(self) -> RetainedDataEntry:
        if self.retained:
            if self.sha256 is None:
                raise ValueError("a retained entry must carry its sha256 digest")
            if self.absent_reason is not None:
                raise ValueError("a retained entry cannot carry an absent_reason")
        else:
            if self.sha256 is not None:
                raise ValueError("a pruned/unretained entry cannot carry a sha256 digest")
            if self.absent_reason is None:
                raise ValueError("an unretained entry must explain why via absent_reason")
        return self


class RetainedDataCatalog(StrictModel):
    """Explicit inventory proving which frozen inputs are retained and intact."""

    entries: tuple[RetainedDataEntry, ...] = Field(default_factory=tuple, max_length=512)

    @model_validator(mode="after")
    def _entries_are_unique(self) -> RetainedDataCatalog:
        ids = [entry.input_id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("retained data catalog contains duplicate input ids")
        return self

    def entry(self, input_id: str) -> RetainedDataEntry | None:
        """Look up one retained entry by input id."""

        for entry in self.entries:
            if entry.input_id == input_id:
                return entry
        return None

    @classmethod
    def from_payloads(
        cls,
        payloads: Mapping[str, tuple[FrozenInputKind, bytes | str]],
    ) -> RetainedDataCatalog:
        """Build a retained catalog by hashing real retained bytes/text.

        This hashes data that is actually present; it never synthesizes data
        for a missing snapshot or frame.
        """

        entries: list[RetainedDataEntry] = []
        for input_id in sorted(payloads):
            kind, payload = payloads[input_id]
            digest = (
                hash_bytes(payload)
                if isinstance(payload, bytes)
                else hash_text(payload)
            )
            entries.append(
                RetainedDataEntry(
                    input_id=input_id,
                    kind=kind,
                    sha256=digest,
                    retained=True,
                )
            )
        return cls(entries=tuple(entries))

    @classmethod
    def from_frozen_inputs(
        cls, frozen_inputs: Sequence[FrozenInput]
    ) -> RetainedDataCatalog:
        """Catalog matching an existing set of frozen inputs verbatim.

        Used only when the caller already holds those frozen inputs; a rerun
        must supply its own catalog and still fails when data is missing.
        """

        return cls(
            entries=tuple(
                RetainedDataEntry(
                    input_id=item.input_id,
                    kind=item.kind,
                    sha256=item.sha256,
                    retained=True,
                )
                for item in frozen_inputs
            )
        )

    def require(
        self,
        frozen_inputs: Sequence[FrozenInput],
        *,
        operation: str = "compare run",
    ) -> dict[str, str]:
        """Validate every required frozen input; fail closed with all reasons.

        Returns the verified ``{input_id: sha256}`` mapping on success.
        """

        missing: list[MissingDataItem] = []
        verified: dict[str, str] = {}
        for frozen in frozen_inputs:
            entry = self.entry(frozen.input_id)
            reason = MISSING_REASON_BY_KIND[frozen.kind]
            if entry is None:
                missing.append(
                    MissingDataItem(
                        input_id=frozen.input_id,
                        kind=frozen.kind,
                        reason=reason,
                        expected_sha256=frozen.sha256,
                        detail=(
                            f"no retained {frozen.kind.value} named {frozen.input_id!r}; "
                            "reconstruction of discarded frames or private thinking is forbidden"
                        ),
                    )
                )
                continue
            if entry.kind is not frozen.kind:
                missing.append(
                    MissingDataItem(
                        input_id=frozen.input_id,
                        kind=frozen.kind,
                        reason=reason,
                        expected_sha256=frozen.sha256,
                        detail=(
                            f"retained entry {frozen.input_id!r} is a "
                            f"{entry.kind.value}, not a {frozen.kind.value}"
                        ),
                    )
                )
                continue
            if not entry.retained or entry.sha256 is None:
                missing.append(
                    MissingDataItem(
                        input_id=frozen.input_id,
                        kind=frozen.kind,
                        reason=(
                            REASONING_NOT_RETAINED_REASON
                            if frozen.kind is FrozenInputKind.REASONING_TRACE
                            else PRUNED_INPUT_REASON
                        ),
                        expected_sha256=frozen.sha256,
                        detail=(
                            f"{frozen.kind.value} {frozen.input_id!r} was not retained "
                            f"({entry.absent_reason.value if entry.absent_reason else 'unknown'}); "
                            "never reconstructed"
                        ),
                    )
                )
                continue
            if entry.sha256 != frozen.sha256:
                missing.append(
                    MissingDataItem(
                        input_id=frozen.input_id,
                        kind=frozen.kind,
                        reason=HASH_MISMATCH_REASON,
                        expected_sha256=frozen.sha256,
                        actual_sha256=entry.sha256,
                        detail=(
                            f"retained {frozen.kind.value} {frozen.input_id!r} hash does "
                            "not match the pinned frozen input hash"
                        ),
                    )
                )
                continue
            verified[frozen.input_id] = entry.sha256
        if missing:
            raise MissingRetainedDataError(missing, operation=operation)
        return verified

    def require_baseline_hash(
        self,
        baseline_hash: str,
        *,
        input_id: str = "baseline",
        operation: str = "compare rerun",
    ) -> str:
        """Verify the original baseline hash is retained and matches."""

        entry = self.entry(input_id)
        if entry is None or entry.kind is not FrozenInputKind.BASELINE_HASH:
            raise MissingRetainedDataError(
                (
                    MissingDataItem(
                        input_id=input_id,
                        kind=FrozenInputKind.BASELINE_HASH,
                        reason=MISSING_BASELINE_HASH_REASON,
                        expected_sha256=baseline_hash,
                        detail=(
                            "the original baseline hash is not retained; compare rerun is blocked"
                        ),
                    ),
                ),
                operation=operation,
            )
        if not entry.retained or entry.sha256 is None:
            raise MissingRetainedDataError(
                (
                    MissingDataItem(
                        input_id=input_id,
                        kind=FrozenInputKind.BASELINE_HASH,
                        reason=PRUNED_INPUT_REASON,
                        expected_sha256=baseline_hash,
                        detail="the original baseline hash was pruned or discarded",
                    ),
                ),
                operation=operation,
            )
        if entry.sha256 != baseline_hash:
            raise MissingRetainedDataError(
                (
                    MissingDataItem(
                        input_id=input_id,
                        kind=FrozenInputKind.BASELINE_HASH,
                        reason=HASH_MISMATCH_REASON,
                        expected_sha256=baseline_hash,
                        actual_sha256=entry.sha256,
                        detail="retained baseline hash disagrees with the original baseline hash",
                    ),
                ),
                operation=operation,
            )
        return entry.sha256

    def hashes_for(self, frozen_inputs: Sequence[FrozenInput]) -> dict[str, str]:
        """Verified hash map for already-validated frozen inputs."""

        mapping: dict[str, str] = {}
        for frozen in frozen_inputs:
            entry = self.entry(frozen.input_id)
            if entry is not None and entry.retained and entry.sha256 is not None:
                mapping[frozen.input_id] = entry.sha256
        return mapping


__all__ = [
    "HASH_MISMATCH_REASON",
    "HEX_SHA256_PATTERN",
    "MISSING_BASELINE_HASH_REASON",
    "MISSING_FRAME_REASON",
    "MISSING_INPUT_REASON",
    "MISSING_REASON_BY_KIND",
    "MISSING_SNAPSHOT_REASON",
    "PRUNED_INPUT_REASON",
    "REASONING_NOT_RETAINED_REASON",
    "FrozenInput",
    "FrozenInputKind",
    "MissingDataItem",
    "MissingRetainedDataError",
    "RetainedDataCatalog",
    "RetainedDataEntry",
    "hash_bytes",
    "hash_canonical",
    "hash_text",
]
