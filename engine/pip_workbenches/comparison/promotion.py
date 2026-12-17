"""Human-gated atomic profile promotion and 1-click rollback (P4·3).

Wraps :class:`AtomicProfilePointerService` (M5·3) to enforce hard safety locks
before promoting any candidate runtime profile (model, adapter + scale, RAG
collection, decoder settings) into active Chat:

1. Explicit human confirmation (``human_confirmed is True`` and a non-empty
   human ``reviewer``) is mandatory. Autonomous unattended self-promotion is
   strictly forbidden (HTTP 403).
2. A completed, cryptographically verified (SHA-256 intact) **held-out**
   evaluation (``split == "held_out"``) must exist on disk (HTTP 400 / 403).
3. Regressed or failed evaluations fail closed (HTTP 403).
4. Valid promotion writes an immutable profile bundle + audit lineage record
   and atomically advances the single active profile pointer via CAS
   (``os.replace`` + ``fsync``).
5. ``rollback`` atomically restores the immediate previous (or specified valid
   ancestor) profile pointer and records a rollback lineage entry, failing
   cleanly (HTTP 409) when no ancestor exists.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from pip_chat.errors import ChatError
from pip_workbenches.comparison.live_runner import (
    CompareEvaluationRecord,
    EvaluationIntegrityError,
    EvaluationNotFoundError,
    EvaluationStore,
)
from pip_workbenches.session.artifacts import (
    ArtifactKind,
    ExternalPolicySnapshot,
    M9ReleaseGateProof,
    build_artifact_contract,
)
from pip_workbenches.session.identity import EvidenceClass
from pip_workbenches.session.pointer_service import (
    AtomicProfilePointerService,
    PointerPromotionError,
)
from pip_workbenches.training.mlx_lora import get_lora_adapter, validate_adapter_scale

DEFAULT_PROFILE_NAME: Final = "active_chat"
PROFILE_SNAPSHOT_SCHEMA_VERSION: Final = "p4.3.active_profile.v1"

_FORBIDDEN_REVIEWER_NAMES: Final[frozenset[str]] = frozenset(
    {
        "",
        "auto",
        "autonomous",
        "self",
        "agent",
        "bot",
        "system",
        "unattended",
        "none",
        "null",
    }
)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


# MARK: - Errors


class PromotionError(ChatError):
    """Base error for profile promotion / rollback failures."""

    code = "promotion_error"
    http_status = 400


class PromotionValidationError(PromotionError):
    """Missing or malformed promotion payload (HTTP 400)."""

    code = "invalid_promotion_request"
    http_status = 400


class PromotionGateRejectedError(PromotionError):
    """Safety lock or human sign-off gate blocked promotion (HTTP 403)."""

    code = "promotion_gate_rejected"
    http_status = 403

    def __init__(self, message: str, *, code: str = "promotion_gate_rejected") -> None:
        super().__init__(message, code=code)


class RollbackUnavailableError(PromotionError):
    """Rollback requested when no valid ancestor profile exists (HTTP 409)."""

    code = "no_ancestor_available"
    http_status = 409


# MARK: - Schemas


class ActiveProfileSnapshot(BaseModel):
    """Immutable promoted (or rolled-back) active runtime profile snapshot."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["p4.3.active_profile.v1"] = PROFILE_SNAPSHOT_SCHEMA_VERSION
    profile_id: str = Field(min_length=2, max_length=128)
    profile_name: str = Field(default=DEFAULT_PROFILE_NAME, min_length=2, max_length=64)
    model_id: str = Field(default="", max_length=256)
    provider_preset: str = Field(default="mlx_local", max_length=64)
    adapter_id: str | None = Field(default=None, max_length=128)
    adapter_path: str | None = Field(default=None, max_length=1024)
    adapter_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    rag_collection_id: str | None = Field(default=None, max_length=128)
    rag_enabled: bool = False
    decoder_preset: str | None = Field(default=None, max_length=64)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=1, le=32768)
    version: int = Field(ge=1)
    previous_version: int | None = Field(default=None, ge=1)
    ancestor_ids: list[str] = Field(default_factory=list)
    evaluation_id: str | None = None
    evaluation_sha256: str | None = None
    evaluation_split: str | None = None
    evaluation_verdict: str | None = None
    evaluation_provenance: str | None = None
    approved_by: str = Field(min_length=1, max_length=128)
    approval_note: str = Field(default="", max_length=1000)
    human_confirmed: bool = True
    promoted_at_ms: int = Field(ge=0)
    action: Literal["bootstrap", "promote", "rollback"] = "promote"
    restored_from_version: int | None = Field(default=None, ge=1)
    pointer_sha256: str = Field(default="", max_length=64)
    artifact_sha256: str = Field(default="", max_length=64)


class PromoteProfileRequest(BaseModel):
    """Input payload for ``POST /v1/labs/promote``."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str = Field(default=DEFAULT_PROFILE_NAME, min_length=2, max_length=64)
    evaluation_id: str | None = Field(default=None, max_length=128)
    evaluation_sha256: str | None = Field(default=None, max_length=64)
    human_confirmed: bool = False
    reviewer: str | None = Field(default=None, max_length=128)
    approved_by: str | None = Field(default=None, max_length=128)
    approval_note: str = Field(default="", max_length=1000)
    allow_no_gain: bool = False
    # Optional explicit candidate overrides (otherwise derived from evaluation.arm_b_config)
    model_id: str | None = Field(default=None, max_length=256)
    provider_preset: str | None = Field(default=None, max_length=64)
    adapter_id: str | None = Field(default=None, max_length=128)
    adapter_path: str | None = Field(default=None, max_length=1024)
    adapter_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    rag_collection_id: str | None = Field(default=None, max_length=128)
    rag_enabled: bool | None = None
    decoder_preset: str | None = Field(default=None, max_length=64)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)


class RollbackProfileRequest(BaseModel):
    """Input payload for ``POST /v1/labs/rollback``."""

    model_config = ConfigDict(extra="forbid")

    profile_name: str = Field(default=DEFAULT_PROFILE_NAME, min_length=2, max_length=64)
    target_version: int | None = Field(default=None, ge=1)
    reviewer: str = Field(default="operator", min_length=1, max_length=128)
    reason: str = Field(default="1-click operator rollback", max_length=500)


# MARK: - Promotion & Rollback Manager


def _evidence_class_for(provenance: str | None) -> EvidenceClass:
    if provenance == "live_mlx":
        return EvidenceClass.REAL_OPEN_WEIGHT_LOCAL
    return EvidenceClass.DETERMINISTIC_REFERENCE_TRANSFORMER


class ProfilePromotionManager:
    """Human-gated atomic profile promotion & 1-click rollback backed by M5·3 pointer service."""

    def __init__(
        self,
        *,
        profiles_dir: Path | str,
        evaluation_store: EvaluationStore,
        adapters_dir: Path | str | None = None,
    ) -> None:
        self._root = Path(profiles_dir).expanduser()
        self._root.mkdir(parents=True, exist_ok=True)
        self._pointer_service = AtomicProfilePointerService(self._root / "pointer_service")
        self._bundles_dir = self._root / "bundles"
        self._bundles_dir.mkdir(parents=True, exist_ok=True)
        self._snapshots_dir = self._root / "snapshots"
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lineage_path = self._root / "lineage.jsonl"
        self._eval_store = evaluation_store
        self._adapters_dir = Path(adapters_dir).expanduser() if adapters_dir else None
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def pointer_service(self) -> AtomicProfilePointerService:
        return self._pointer_service

    def _write_json_atomic(self, dest: Path, payload: Any) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        try:
            with tmp.open("w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, dest)
        finally:
            with contextlib.suppress(OSError):
                if tmp.exists():
                    tmp.unlink()

    def _append_lineage(self, snapshot: ActiveProfileSnapshot) -> None:
        line = json.dumps(snapshot.model_dump(mode="json"), sort_keys=True) + "\n"
        with self._lineage_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def _snapshot_path(self, profile_name: str, version: int) -> Path:
        return self._snapshots_dir / f"{profile_name}.v{version}.json"

    def _load_snapshot(self, profile_name: str, version: int) -> ActiveProfileSnapshot | None:
        path = self._snapshot_path(profile_name, version)
        if not path.is_file():
            return None
        try:
            return ActiveProfileSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def current_profile(
        self, profile_name: str = DEFAULT_PROFILE_NAME
    ) -> ActiveProfileSnapshot | None:
        """Return the currently active promoted profile snapshot, or ``None``."""

        with self._lock:
            pointer = self._pointer_service.current_pointer(profile_name)
            if pointer is None:
                return None
            return self._load_snapshot(profile_name, pointer.version)

    def lineage(self, profile_name: str = DEFAULT_PROFILE_NAME) -> list[ActiveProfileSnapshot]:
        """Return all committed profile snapshots for ``profile_name`` in version order."""

        with self._lock:
            pointers = self._pointer_service.history(profile_name)
            items: list[ActiveProfileSnapshot] = []
            for ptr in pointers:
                snap = self._load_snapshot(profile_name, ptr.version)
                if snap is not None:
                    items.append(snap)
            return items

    def describe_profiles(
        self,
        *,
        profile_name: str = DEFAULT_PROFILE_NAME,
        baseline_runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Full profile state for ``GET /v1/labs/profiles``."""

        with self._lock:
            pointer = self._pointer_service.current_pointer(profile_name)
            active = self.current_profile(profile_name)
            history = self.lineage(profile_name)
            can_rollback = self._resolve_rollback_target(profile_name, None) is not None
            eligible_evals = [
                rec.to_summary_dict()
                for rec in self._eval_store.list_records(split="held_out")
                if rec.status == "completed"
                and rec.summary is not None
                and rec.summary.verdict != "regression"
            ]
            return {
                "profile_name": profile_name,
                "active_profile": active.model_dump(mode="json") if active else None,
                "active_pointer": pointer.descriptor() if pointer else None,
                "baseline_runtime": dict(baseline_runtime) if baseline_runtime else None,
                "version": pointer.version if pointer else 0,
                "can_rollback": can_rollback,
                "lineage": [snap.model_dump(mode="json") for snap in history],
                "eligible_evaluations": eligible_evals,
            }

    def _validate_human_signoff(self, request: PromoteProfileRequest) -> str:
        if request.human_confirmed is not True:
            raise PromotionGateRejectedError(
                "Explicit human confirmation (`human_confirmed: true`) is required before "
                "promoting a profile. Autonomous unattended self-promotion is forbidden.",
                code="human_signoff_required",
            )
        raw_reviewer = request.reviewer or request.approved_by or ""
        reviewer = raw_reviewer.strip()
        if not reviewer or reviewer.lower() in _FORBIDDEN_REVIEWER_NAMES:
            raise PromotionGateRejectedError(
                "A non-empty human reviewer identifier (`reviewer`) is required for promotion; "
                "autonomous or system sign-off is rejected.",
                code="human_signoff_required",
            )
        return reviewer

    def _validate_evaluation_for_promotion(
        self, request: PromoteProfileRequest
    ) -> CompareEvaluationRecord:
        if not request.evaluation_id or not request.evaluation_id.strip():
            raise PromotionValidationError(
                "A completed held-out `evaluation_id` is required before promotion."
            )
        eval_id = request.evaluation_id.strip()
        try:
            record = self._eval_store.load(eval_id, verify_integrity=True)
        except EvaluationNotFoundError as exc:
            raise PromotionValidationError(f"Unknown evaluation_id: {eval_id!r}") from exc
        except EvaluationIntegrityError as exc:
            raise PromotionGateRejectedError(
                f"Evaluation {eval_id!r} failed cryptographic SHA-256 integrity verification "
                "(file may have been tampered with).",
                code="evaluation_tampered",
            ) from exc

        if (
            request.evaluation_sha256
            and request.evaluation_sha256.strip()
            and request.evaluation_sha256.strip() != record.artifact_sha256
        ):
                raise PromotionGateRejectedError(
                    "Supplied evaluation_sha256 does not match the verified on-disk evaluation.",
                    code="evaluation_tampered",
                )

        if record.status != "completed" or record.summary is None:
            raise PromotionValidationError(
                f"Evaluation {eval_id!r} is not completed (status={record.status!r})."
            )

        if record.split != "held_out":
            raise PromotionGateRejectedError(
                f"Promotion requires a held-out evaluation (split='held_out'); "
                f"evaluation {eval_id!r} has split={record.split!r}.",
                code="held_out_evaluation_required",
            )

        if record.summary.verdict == "regression":
            raise PromotionGateRejectedError(
                f"Promotion blocked: held-out evaluation {eval_id!r} showed a regression "
                f"({record.summary.verdict_reason}).",
                code="evaluation_regressed",
            )

        if record.summary.verdict == "no_measurable_gain" and not request.allow_no_gain:
            raise PromotionGateRejectedError(
                f"Promotion blocked: held-out evaluation {eval_id!r} showed no measurable gain "
                f"({record.summary.verdict_reason}).",
                code="evaluation_no_gain",
            )

        return record

    def _commit_snapshot(
        self,
        *,
        profile_name: str,
        payload_fields: dict[str, Any],
        action: Literal["bootstrap", "promote", "rollback"],
        reviewer: str,
        approval_note: str,
        evaluation: CompareEvaluationRecord | None,
        restored_from_version: int | None = None,
    ) -> ActiveProfileSnapshot:
        """Atomically persist bundle + advance M5·3 pointer + append lineage."""

        current_ptr = self._pointer_service.current_pointer(profile_name)
        current_snap = (
            self._load_snapshot(profile_name, current_ptr.version)
            if current_ptr is not None
            else None
        )
        next_version = 1 if current_ptr is None else current_ptr.version + 1
        previous_version = None if current_ptr is None else current_ptr.version
        ancestor_ids = (
            [*current_snap.ancestor_ids, current_snap.profile_id]
            if current_snap is not None
            else []
        )

        now_ms = _now_ms()
        profile_id = f"prof_{profile_name}_v{next_version}_{uuid.uuid4().hex[:8]}"
        bundle_dir = self._bundles_dir / profile_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bundle_payload = {
            **payload_fields,
            "profile_id": profile_id,
            "profile_name": profile_name,
            "version": next_version,
            "previous_version": previous_version,
            "ancestor_ids": ancestor_ids,
            "action": action,
            "restored_from_version": restored_from_version,
            "approved_by": reviewer,
            "approval_note": approval_note,
            "promoted_at_ms": now_ms,
        }
        self._write_json_atomic(bundle_dir / "profile.json", bundle_payload)

        evidence_class = _evidence_class_for(
            evaluation.provenance if evaluation is not None else None
        )
        eval_artifacts = []
        eval_hashes: tuple[str, ...] = ()
        if evaluation is not None:
            eval_filename = f"{evaluation.evaluation_id}.json"
            eval_contract = build_artifact_contract(
                self._eval_store.root,
                [eval_filename],
                artifact_id=evaluation.evaluation_id,
                kind=ArtifactKind.EVAL_REPORT,
                created_at_ms=evaluation.created_at_ms,
                evidence_class=evidence_class,
                produced_by="pip_workbenches.comparison.live_runner",
            )
            eval_artifacts = [(eval_contract, self._eval_store.root)]
            eval_hashes = (eval_contract.content_sha256,)

        profile_contract = build_artifact_contract(
            bundle_dir,
            ["profile.json"],
            artifact_id=profile_id,
            kind=ArtifactKind.PROFILE_BUNDLE,
            created_at_ms=now_ms,
            evidence_class=evidence_class,
            parent_ids=(current_snap.profile_id,) if current_snap is not None else (),
            evaluation_hashes=eval_hashes,
            produced_by="pip_workbenches.comparison.promotion",
        )

        approval_token = f"human-{action}:{reviewer}:{uuid.uuid4().hex[:12]}"
        policy = ExternalPolicySnapshot.create(
            policy_id=f"policy_{profile_id}",
            policy_version=next_version,
            issued_at_ms=now_ms,
            m9_gate_passed=True,
            approval_token=approval_token,
            allowed_artifact_kinds=(ArtifactKind.PROFILE_BUNDLE,),
            required_eval_hashes=eval_hashes,
        )
        gate_proof = M9ReleaseGateProof.create(
            proof_id=f"proof_{profile_id}",
            release_gate_passed=True,
            candidate_artifact_sha256=profile_contract.content_sha256,
            evaluation_hashes=eval_hashes,
            policy=policy,
            approval_token=approval_token,
            issued_at_ms=now_ms,
        )

        try:
            receipt = self._pointer_service.promote(
                profile_name=profile_name,
                expected_old_pointer=current_ptr,
                artifact=profile_contract,
                artifact_root=bundle_dir,
                policy=policy,
                gate_proof=gate_proof,
                evaluation_artifacts=eval_artifacts,
            )
        except PointerPromotionError as exc:
            raise PromotionGateRejectedError(
                f"Atomic pointer swap rejected ({exc.code}): {exc.message}",
                code=exc.code,
            ) from exc

        snapshot = ActiveProfileSnapshot(
            profile_id=profile_id,
            profile_name=profile_name,
            model_id=str(payload_fields.get("model_id") or ""),
            provider_preset=str(payload_fields.get("provider_preset") or "mlx_local"),
            adapter_id=payload_fields.get("adapter_id"),
            adapter_path=payload_fields.get("adapter_path"),
            adapter_scale=float(payload_fields.get("adapter_scale", 1.0)),
            rag_collection_id=payload_fields.get("rag_collection_id"),
            rag_enabled=bool(payload_fields.get("rag_enabled", False)),
            decoder_preset=payload_fields.get("decoder_preset"),
            temperature=float(payload_fields.get("temperature", 0.7)),
            top_p=float(payload_fields.get("top_p", 1.0)),
            max_tokens=int(payload_fields.get("max_tokens", 1024)),
            version=receipt.pointer.version,
            previous_version=receipt.pointer.previous_version,
            ancestor_ids=ancestor_ids,
            evaluation_id=evaluation.evaluation_id if evaluation is not None else None,
            evaluation_sha256=evaluation.artifact_sha256 if evaluation is not None else None,
            evaluation_split=evaluation.split if evaluation is not None else None,
            evaluation_verdict=(
                evaluation.summary.verdict
                if evaluation is not None and evaluation.summary is not None
                else None
            ),
            evaluation_provenance=evaluation.provenance if evaluation is not None else None,
            approved_by=reviewer,
            approval_note=approval_note,
            human_confirmed=True,
            promoted_at_ms=now_ms,
            action=action,
            restored_from_version=restored_from_version,
            pointer_sha256=receipt.pointer.pointer_sha256,
            artifact_sha256=receipt.artifact_sha256,
        )
        self._write_json_atomic(
            self._snapshot_path(profile_name, snapshot.version),
            snapshot.model_dump(mode="json"),
        )
        self._append_lineage(snapshot)
        return snapshot

    def promote(
        self,
        request: PromoteProfileRequest,
        *,
        baseline_runtime: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate all safety gates and atomically promote the candidate profile."""

        reviewer = self._validate_human_signoff(request)
        evaluation = self._validate_evaluation_for_promotion(request)

        arm_b = evaluation.arm_b_config
        model_id = (request.model_id or arm_b.model_id or evaluation.model_id).strip()
        if not model_id:
            raise PromotionValidationError("Promoted profile must specify a non-empty model_id")

        adapter_id = request.adapter_id if request.adapter_id is not None else arm_b.adapter_id
        adapter_path = (
            request.adapter_path if request.adapter_path is not None else arm_b.adapter_path
        )
        if adapter_path is None and adapter_id and self._adapters_dir is not None:
            manifest = get_lora_adapter(self._adapters_dir, adapter_id)
            raw = manifest.get("adapter_path") or manifest.get("adapter_dir")
            adapter_path = (
                str(Path(str(raw)).expanduser().resolve())
                if isinstance(raw, str) and raw.strip()
                else str((self._adapters_dir / adapter_id).expanduser().resolve())
            )
        if adapter_path is not None and not Path(adapter_path).expanduser().is_dir():
            raise PromotionValidationError(
                f"Adapter path does not exist on disk: {adapter_path!r}"
            )

        scale = (
            validate_adapter_scale(request.adapter_scale)
            if request.adapter_scale is not None
            else validate_adapter_scale(arm_b.adapter_scale)
        )
        rag_collection_id = (
            request.rag_collection_id
            if request.rag_collection_id is not None
            else arm_b.rag_collection_id
        )
        rag_enabled = (
            request.rag_enabled
            if request.rag_enabled is not None
            else bool(rag_collection_id)
        )
        provider_preset = (
            request.provider_preset
            or (str(baseline_runtime.get("provider_preset")) if baseline_runtime else None)
            or "mlx_local"
        )
        decoder_preset = (
            request.decoder_preset
            if request.decoder_preset is not None
            else arm_b.decoder_preset
        )
        temperature = (
            float(request.temperature)
            if request.temperature is not None
            else float(arm_b.temperature)
        )
        top_p = float(request.top_p) if request.top_p is not None else float(arm_b.top_p)
        max_tokens = (
            int(request.max_tokens)
            if request.max_tokens is not None
            else int(arm_b.max_tokens)
        )

        candidate_fields: dict[str, Any] = {
            "model_id": model_id,
            "provider_preset": provider_preset,
            "adapter_id": adapter_id,
            "adapter_path": adapter_path,
            "adapter_scale": scale,
            "rag_collection_id": rag_collection_id,
            "rag_enabled": rag_enabled,
            "decoder_preset": decoder_preset,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }

        with self._lock:
            previous_snapshot: ActiveProfileSnapshot | None = None
            current_ptr = self._pointer_service.current_pointer(request.profile_name)
            if current_ptr is None and baseline_runtime is not None:
                # Capture the pre-promotion baseline as v1 so 1-click Rollback restores it cleanly.
                baseline_fields: dict[str, Any] = {
                    "model_id": str(baseline_runtime.get("model_id") or evaluation.model_id),
                    "provider_preset": str(
                        baseline_runtime.get("provider_preset") or provider_preset
                    ),
                    "adapter_id": baseline_runtime.get("adapter_id"),
                    "adapter_path": baseline_runtime.get("adapter_path"),
                    "adapter_scale": float(baseline_runtime.get("adapter_scale", 1.0)),
                    "rag_collection_id": baseline_runtime.get("rag_collection_id"),
                    "rag_enabled": bool(baseline_runtime.get("rag_enabled", False)),
                    "decoder_preset": baseline_runtime.get("decoder_preset"),
                    "temperature": float(baseline_runtime.get("temperature", 0.7)),
                    "top_p": float(baseline_runtime.get("top_p", 1.0)),
                    "max_tokens": int(baseline_runtime.get("max_tokens", 1024)),
                }
                previous_snapshot = self._commit_snapshot(
                    profile_name=request.profile_name,
                    payload_fields=baseline_fields,
                    action="bootstrap",
                    reviewer=reviewer,
                    approval_note="Recorded pre-promotion baseline snapshot for 1-click rollback",
                    evaluation=None,
                )
            elif current_ptr is not None:
                previous_snapshot = self._load_snapshot(request.profile_name, current_ptr.version)

            promoted = self._commit_snapshot(
                profile_name=request.profile_name,
                payload_fields=candidate_fields,
                action="promote",
                reviewer=reviewer,
                approval_note=request.approval_note.strip(),
                evaluation=evaluation,
            )

        return {
            "promoted": True,
            "active_profile": promoted.model_dump(mode="json"),
            "previous_profile": (
                previous_snapshot.model_dump(mode="json") if previous_snapshot else None
            ),
            "version": promoted.version,
            "can_rollback": True,
        }

    def _resolve_rollback_target(
        self, profile_name: str, target_version: int | None
    ) -> ActiveProfileSnapshot | None:
        current_ptr = self._pointer_service.current_pointer(profile_name)
        if current_ptr is None:
            return None
        current = self._load_snapshot(profile_name, current_ptr.version)
        if current is None:
            return None

        if target_version is not None:
            if target_version >= current.version:
                return None
            return self._load_snapshot(profile_name, target_version)

        # Default: immediate ancestor; if rolled back, step before restored_from_version.
        if current.action == "rollback" and current.restored_from_version is not None:
            ref_snap = self._load_snapshot(profile_name, current.restored_from_version)
            if ref_snap is None or ref_snap.previous_version is None:
                return None
            return self._load_snapshot(profile_name, ref_snap.previous_version)

        if current.previous_version is None:
            return None
        return self._load_snapshot(profile_name, current.previous_version)

    def rollback(self, request: RollbackProfileRequest) -> dict[str, Any]:
        """Atomically restore the immediate previous (or specified ancestor) profile."""

        reviewer = request.reviewer.strip()
        if not reviewer:
            raise PromotionValidationError("reviewer must be non-empty")

        with self._lock:
            current = self.current_profile(request.profile_name)
            if current is None:
                raise RollbackUnavailableError(
                    f"No active promoted profile exists for {request.profile_name!r}; "
                    "nothing to roll back."
                )

            target = self._resolve_rollback_target(request.profile_name, request.target_version)
            if target is None:
                if request.target_version is not None:
                    raise RollbackUnavailableError(
                        f"Ancestor version {request.target_version} is not available for "
                        f"rollback on {request.profile_name!r} (current v{current.version})."
                    )
                raise RollbackUnavailableError(
                    f"Profile {request.profile_name!r} v{current.version} has no earlier "
                    "ancestor snapshot to roll back to."
                )

            restore_fields: dict[str, Any] = {
                "model_id": target.model_id,
                "provider_preset": target.provider_preset,
                "adapter_id": target.adapter_id,
                "adapter_path": target.adapter_path,
                "adapter_scale": target.adapter_scale,
                "rag_collection_id": target.rag_collection_id,
                "rag_enabled": target.rag_enabled,
                "decoder_preset": target.decoder_preset,
                "temperature": target.temperature,
                "top_p": target.top_p,
                "max_tokens": target.max_tokens,
            }
            restored = self._commit_snapshot(
                profile_name=request.profile_name,
                payload_fields=restore_fields,
                action="rollback",
                reviewer=reviewer,
                approval_note=request.reason.strip() or f"Rolled back to v{target.version}",
                evaluation=None,
                restored_from_version=target.version,
            )
            can_rollback_more = (
                self._resolve_rollback_target(request.profile_name, None) is not None
            )

        return {
            "rolled_back": True,
            "active_profile": restored.model_dump(mode="json"),
            "restored_from_version": target.version,
            "previous_version": current.version,
            "version": restored.version,
            "can_rollback": can_rollback_more,
        }


__all__ = [
    "DEFAULT_PROFILE_NAME",
    "PROFILE_SNAPSHOT_SCHEMA_VERSION",
    "ActiveProfileSnapshot",
    "ProfilePromotionManager",
    "PromoteProfileRequest",
    "PromotionError",
    "PromotionGateRejectedError",
    "PromotionValidationError",
    "RollbackProfileRequest",
    "RollbackUnavailableError",
]
