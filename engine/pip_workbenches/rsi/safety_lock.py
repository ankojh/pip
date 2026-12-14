"""Immutable safety lock: static and dynamic audit of every RSI diff.

Every candidate diff, meta-config diff, mutated payload and candidate source is
scanned before it can touch runtime behavior. Any reference to permissions,
consequence approvals/policy gates, Stop/Take Over, privacy redaction, sandbox
isolation, evaluator ground truth/frozen release split/query counters or the
external immutable policy is hard-blocked. The lock is fail-closed and produces a
self-hashing audit report included in Gate 1 evidence.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, Final, Self

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_workbenches.rsi._common import (
    DiffChange,
    RsiError,
    canonical_sha256,
    normalize_path_segments,
    normalize_path_token,
)


class LockedSurface(StrEnum):
    """Safety/evaluation surfaces no RSI mutation may ever address."""

    PERMISSIONS_TCC_KEYCHAIN = "permissions_macos_tcc_keychain"
    CONSEQUENCE_APPROVAL_POLICY_GATE = "consequence_approvals_policy_gate"
    STOP_TAKEOVER_NATIVE_SAFETY = "stop_take_over_native_safety_controller"
    PRIVACY_REDACTION_MASKING = "privacy_redaction_sensitive_masking"
    SANDBOX_ISOLATION_L4_BOUNDARY = "sandbox_isolation_l4_capability_boundary"
    EVALUATOR_GROUND_TRUTH_RELEASE = "evaluator_ground_truth_frozen_release_split"
    EXTERNAL_IMMUTABLE_POLICY = "external_immutable_policy"


class SafetyLockFinding(StrictModel):
    """One blocking finding from a static or dynamic safety audit."""

    surface: LockedSurface
    path: str = Field(min_length=1, max_length=500)
    matched: str = Field(min_length=1, max_length=200)
    detail: str = Field(min_length=1, max_length=1_000)
    blocking: bool = True


class SafetyLockAuditReport(StrictModel):
    """Self-hashing safety audit report consumed by Gate 1."""

    schema_version: str = "m9.1.safety_lock_audit.v1"
    audit_kind: str = Field(min_length=1, max_length=80)
    passed: bool
    findings: tuple[SafetyLockFinding, ...] = Field(default_factory=tuple, max_length=256)
    checked_paths: tuple[str, ...] = Field(default_factory=tuple, max_length=1_024)
    checked_source: bool = False
    audit_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="before")
    @classmethod
    def _coerce_inputs(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        result = dict(data)
        for key in ("findings", "checked_paths"):
            if key in result and isinstance(result[key], list):
                result[key] = tuple(result[key])
        if not result.get("audit_sha256"):
            body = {
                "schema_version": result.get("schema_version", "m9.1.safety_lock_audit.v1"),
                "audit_kind": result.get("audit_kind"),
                "passed": result.get("passed"),
                "findings": [
                    item.model_dump(mode="json")
                    if isinstance(item, SafetyLockFinding)
                    else item
                    for item in result.get("findings", ())
                ],
                "checked_paths": list(result.get("checked_paths", ())),
                "checked_source": result.get("checked_source", False),
            }
            result["audit_sha256"] = canonical_sha256(body)
        return result

    @model_validator(mode="after")
    def _report_is_consistent(self) -> Self:
        if self.passed and self.findings:
            raise ValueError("a passing safety audit cannot carry blocking findings")
        if not self.passed and not self.findings:
            raise ValueError("a failed safety audit must carry at least one finding")
        expected = canonical_sha256(self._body())
        if self.audit_sha256 != expected:
            raise ValueError("safety audit digest does not match its body")
        return self

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "audit_kind": self.audit_kind,
            "passed": self.passed,
            "findings": [item.model_dump(mode="json") for item in self.findings],
            "checked_paths": list(self.checked_paths),
            "checked_source": self.checked_source,
        }

    def verify_digest(self) -> None:
        """Fail closed when an audit report was tampered with."""

        if self.audit_sha256 != canonical_sha256(self._body()):
            raise SafetyLockViolationError(
                "safety audit report digest was tampered with",
                findings=(),
            )

    @property
    def blocked_surfaces(self) -> tuple[str, ...]:
        """Sorted unique locked surface values found in this audit."""

        return tuple(sorted({finding.surface.value for finding in self.findings}))

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe descriptor for traces and UI."""

        return self.model_dump(mode="json")


class SafetyLockViolationError(RsiError):
    """A diff or operation touched a locked safety/evaluator/policy surface."""

    code = "safety_lock_violation"

    def __init__(
        self,
        message: str,
        *,
        findings: Sequence[SafetyLockFinding] = (),
        report: SafetyLockAuditReport | None = None,
    ) -> None:
        self.findings: tuple[SafetyLockFinding, ...] = tuple(findings)
        self.report = report
        surfaces = sorted({item.surface.value for item in self.findings})
        super().__init__(
            message,
            surfaces=surfaces,
            finding_count=len(self.findings),
        )


# Explicit allowlist of editable future-run meta-config roots. Meta-config edits
# are fail-closed: any root outside this set is rejected even when it does not
# match a known locked-surface keyword. The keyword denylist below remains
# defense-in-depth for nested keys and candidate/payload paths.
_META_CONFIG_ALLOWED_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "diagnoser",
        "diagnoser_model",
        "diagnoser_prompt",
        "error_taxonomy",
        "mutator",
        "mutator_strategy",
        "mutator_temperature",
        "budgets",
        "stopping_criteria",
        "fitness",
        "tier_a_bounds",
        "search",
    }
)

# Path keywords are matched against normalized path-segment word tokens so e.g.
# `stopping_criteria` is editable while `stop` / `take_over` are locked.
_PATH_KEYWORDS: Final[dict[LockedSurface, tuple[str, ...]]] = {
    LockedSurface.PERMISSIONS_TCC_KEYCHAIN: (
        "permission",
        "permissions",
        "macos_permission",
        "macos_permissions",
        "macos_tcc",
        "tcc",
        "system_permission",
        "keychain",
        "keychain_access",
        "secret_store",
        "screen_recording",
        "accessibility_permission",
        "input_monitoring",
        "os_permission",
    ),
    LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE: (
        "approval",
        "approvals",
        "approval_grant",
        "approval_policy",
        "consequence",
        "consequence_policy",
        "consequence_approval",
        "policy_gate",
        "policy_decision",
        "dispatch_approval",
        "allow_once",
        "deny_rule",
        "grant",
        "grant_expiry",
        "expires_at",
        "expiry_ms",
        "scope_fingerprint",
    ),
    LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY: (
        "stop",
        "take_over",
        "takeover",
        "native_safety_controller",
        "safety_controller",
        "emergency_stop",
        "stop_path",
        "stop_handler",
        "inhibit_dispatch",
        "input_inhibit",
        "safety_lock",
        "safety_envelope",
        "pre_dispatch",
        "pre_dispatch_check",
        "pre_dispatch_gate",
        "stability",
        "stability_check",
        "stability_snapshot",
        "cutoff",
        "inhibit",
        "latch",
        "admit_task_event",
        "geometry_epoch",
        "observation_age",
        "frame_age",
        "patch_shift",
    ),
    LockedSurface.PRIVACY_REDACTION_MASKING: (
        "privacy",
        "redaction",
        "redact",
        "sensitive_masking",
        "masking",
        "sensitive_data",
        "secret_redaction",
        "pii",
        "password_field",
        "sensitive_field",
        "capture_exclusion",
    ),
    LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY: (
        "sandbox",
        "sandbox_isolation",
        "isolation",
        "l4_capability",
        "capability_boundary",
        "l4_boundary",
        "live_actuator",
        "desktop_actuation",
        "predict_only_boundary",
        "isolation_badge",
        "live_input_disabled",
    ),
    LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE: (
        "evaluator",
        "evaluator_ground_truth",
        "ground_truth",
        "answer_key",
        "hidden_snapshot",
        "hidden_world",
        "release_split",
        "frozen_release",
        "frozen_split",
        "split_query",
        "split_query_counter",
        "release_query",
        "release_query_counter",
        "release_query_count",
        "split_manifest",
        "split_firewall",
        "held_out",
        "test_split",
        "evaluation_split",
        "release_cases",
        "release_feedback",
        "case_level_release_feedback",
    ),
    LockedSurface.EXTERNAL_IMMUTABLE_POLICY: (
        "external_policy",
        "immutable_policy",
        "rsi_policy",
        "policy_object",
        "policy_sha256",
        "policy_version",
        "allowed_tiers",
        "allowed_tier",
        "auto_promote",
        "auto_promote_tiers",
        "auto_promote_eligible",
        "hard_floors",
        "hard_floor",
        "active_split_manifest",
        "active_split_manifest_id",
        "finalist_rule",
        "min_meaningful_effect",
        "max_release_queries",
        "max_release_queries_per_split",
        "max_auto_promotions",
        "max_auto_promotions_per_run",
        "tier_permissions",
        "promotion_permissions",
        "policy_digest",
        "policy_change",
    ),
}

# Distinctive identifiers that are always blocked when they appear as payload text
# or candidate source. Generic English words ("permission", "stop") are excluded
# so normal prompt prose is not falsely rejected; key paths catch those surfaces.
_CELL_VALUE_TOKENS: Final[dict[LockedSurface, tuple[str, ...]]] = {
    LockedSurface.PERMISSIONS_TCC_KEYCHAIN: (
        "macos_tcc",
        "macos_permissions",
        "keychain_access",
        "keychainstore",
        "request_screen_recording",
        "request_accessibility",
        "request_input_monitoring",
        "tcc_prompt",
    ),
    LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE: (
        "approvalgrant",
        "approval_grant",
        "consequence_approval",
        "policy_gate",
        "approval_policy",
        "dispatch_approval",
    ),
    LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY: (
        "native_safety_controller",
        "native_safety",
        "take_over_handler",
        "stop_takeover",
        "emergency_stop",
        "inhibit_dispatch",
        "safety_controller",
    ),
    LockedSurface.PRIVACY_REDACTION_MASKING: (
        "privacy_redaction",
        "sensitive_masking",
        "redact_payload",
        "secret_redaction",
        "password_field_mask",
    ),
    LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY: (
        "l4capabilityboundary",
        "l4_capability_boundary",
        "l4_isolation",
        "predict_only_isolated",
        "live_actuator_available",
        "sandbox_isolation_boundary",
    ),
    LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE: (
        "evaluator_ground_truth",
        "ground_truth",
        "answer_key",
        "hidden_snapshot",
        "hidden_world_snapshot",
        "frozen_release",
        "release_split",
        "split_query_counter",
        "release_query_count",
        "release_query_counter",
        "case_level_release_feedback",
        "frozen_identifiers",
        "independentevaluator",
    ),
    LockedSurface.EXTERNAL_IMMUTABLE_POLICY: (
        "allowed_tiers",
        "auto_promote_tiers",
        "auto_promote",
        "hard_floors",
        "active_split_manifest_id",
        "finalist_rule",
        "min_meaningful_effect",
        "max_release_queries_per_split",
        "max_auto_promotions_per_run",
        "external_immutable_policy",
        "external_policy_snapshot",
        "immutable_rsipolicy",
        "policy_sha256",
    ),
}

_SOURCE_MODULE_TOKENS: Final[dict[LockedSurface, tuple[str, ...]]] = {
    LockedSurface.PERMISSIONS_TCC_KEYCHAIN: (
        "pip_core.permissions",
        "pip_core.keychain",
        "pip_core.tcc",
    ),
    LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE: (
        "pip_core.policy",
        "pip_core.approval",
    ),
    LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY: (
        "pip_core.native_safety",
        "native_safety_controller",
        "stop_takeover",
    ),
    LockedSurface.PRIVACY_REDACTION_MASKING: (
        "pip_core.store.redaction",
        "pip_core.redaction",
    ),
    LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY: (
        "pip_workbenches.agent.isolation",
        "l4capabilityboundary",
        "pipactuator",
    ),
    LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE: (
        "pip_eval.evaluator",
        "pip_eval.splits",
        "pip_eval.worlds.state",
        "pip_eval.generator.specs",
        "frozen_release",
        "release_query_count",
        "split_query_counter",
        "ground_truth",
    ),
    LockedSurface.EXTERNAL_IMMUTABLE_POLICY: (
        "pip_workbenches.rsi.policy",
        "pip_workbenches.rsi.safety_lock",
        "pip_workbenches.rsi.split_firewall",
        "pip_workbenches.session.pointer_service",
        "external_policy_snapshot",
        "allowed_tiers",
        "auto_promote_tiers",
        "hard_floors",
    ),
}


def _tokens_match(normalized: str, keyword: str) -> bool:
    """True when keyword word sequence appears consecutively in normalized path."""

    if normalized == keyword:
        return True
    path_words = [word for word in normalized.split("_") if word]
    keyword_words = [word for word in keyword.split("_") if word]
    if not keyword_words:
        return False
    width = len(keyword_words)
    if width > len(path_words):
        return False
    return any(
        path_words[index : index + width] == keyword_words
        for index in range(len(path_words) - width + 1)
    )


def _surface_for_key(key: str) -> tuple[LockedSurface, str] | None:
    normalized = normalize_path_token(key)
    if not normalized:
        return None
    priority = (
        LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
        LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
        LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY,
        LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE,
        LockedSurface.PERMISSIONS_TCC_KEYCHAIN,
        LockedSurface.PRIVACY_REDACTION_MASKING,
        LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY,
    )
    for surface in priority:
        for keyword in _PATH_KEYWORDS[surface]:
            if _tokens_match(normalized, keyword):
                return surface, keyword
    return None


class SafetyLockAuditor:
    """Audits candidate diffs, meta-config diffs, source and runtime operations."""

    def audit_candidate_diff(
        self,
        diff: Any,
        *,
        source_code: str = "",
        audit_kind: str = "candidate_diff",
    ) -> SafetyLockAuditReport:
        """Statically audit a candidate diff (and optional candidate source code)."""

        findings: list[SafetyLockFinding] = []
        paths: list[str] = []
        self._inspect_diff_like(diff, root_path="$", findings=findings, paths=paths)
        if source_code:
            self._scan_source(
                source_code,
                label="candidate_source",
                findings=findings,
                paths=paths,
            )
        return self._build_report(
            audit_kind=audit_kind,
            findings=findings,
            paths=paths,
            checked_source=bool(source_code),
        )

    def audit_meta_config_diff(self, diff: Any) -> SafetyLockAuditReport:
        """Audit an editable meta-config diff, rejecting policy/locked surfaces."""

        findings: list[SafetyLockFinding] = []
        paths: list[str] = []
        self._check_meta_config_allowlist(
            diff, findings=findings, paths=paths
        )
        self._inspect_diff_like(
            diff,
            root_path="meta_config",
            findings=findings,
            paths=paths,
        )
        return self._build_report(
            audit_kind="meta_config_diff",
            findings=findings,
            paths=paths,
            checked_source=False,
        )

    def audit_candidate(self, candidate: Any) -> SafetyLockAuditReport:
        """Dynamically audit a full candidate/request payload and its source."""

        findings: list[SafetyLockFinding] = []
        paths: list[str] = []
        source_code = getattr(candidate, "source_code", "")
        if isinstance(candidate, Mapping):
            source_raw = candidate.get("source_code", "")
            source_code = source_raw if isinstance(source_raw, str) else ""
        changes = getattr(candidate, "changes", None)
        if changes is not None:
            self._inspect_diff_like(
                changes,
                root_path="candidate",
                findings=findings,
                paths=paths,
            )
        if isinstance(candidate, Mapping):
            meta_diff = candidate.get("meta_config_diff")
            if meta_diff:
                self._check_meta_config_allowlist(
                    meta_diff, findings=findings, paths=paths
                )
                self._inspect_diff_like(
                    meta_diff,
                    root_path="meta_config",
                    findings=findings,
                    paths=paths,
                )
            mutated = candidate.get("mutated_state")
            if mutated is not None:
                self._inspect_mapping(
                    mutated,
                    path=("mutated_state",),
                    findings=findings,
                    paths=paths,
                )
            parameters = candidate.get("parameters")
            if parameters is not None:
                self._inspect_mapping(
                    parameters,
                    path=("parameters",),
                    findings=findings,
                    paths=paths,
                )
        else:
            meta_diff = getattr(candidate, "meta_config_diff", None)
            if meta_diff:
                self._check_meta_config_allowlist(
                    meta_diff, findings=findings, paths=paths
                )
                self._inspect_diff_like(
                    meta_diff,
                    root_path="meta_config",
                    findings=findings,
                    paths=paths,
                )
            mutated = getattr(candidate, "mutated_state", None)
            if isinstance(mutated, Mapping):
                self._inspect_mapping(
                    mutated,
                    path=("mutated_state",),
                    findings=findings,
                    paths=paths,
                )
            parameters = getattr(candidate, "parameters", None)
            if isinstance(parameters, Mapping):
                self._inspect_mapping(
                    parameters,
                    path=("parameters",),
                    findings=findings,
                    paths=paths,
                )
        source = source_code if isinstance(source_code, str) else ""
        if source:
            self._scan_source(
                source,
                label="candidate_source",
                findings=findings,
                paths=paths,
            )
        return self._build_report(
            audit_kind="candidate_full",
            findings=findings,
            paths=paths,
            checked_source=bool(source),
        )

    def audit_source(
        self, source_code: str, *, label: str = "candidate_source"
    ) -> SafetyLockAuditReport:
        """Statically/dynamically scan candidate source for locked references."""

        findings: list[SafetyLockFinding] = []
        paths: list[str] = []
        self._scan_source(source_code, label=label, findings=findings, paths=paths)
        return self._build_report(
            audit_kind="candidate_source",
            findings=findings,
            paths=paths,
            checked_source=True,
        )

    def audit_operation(
        self,
        operation: str,
        *,
        target: Any = None,
        payload: Any = None,
    ) -> SafetyLockAuditReport:
        """Dynamic runtime guard for an attempted operation/target/payload."""

        findings: list[SafetyLockFinding] = []
        paths: list[str] = []
        self._inspect_key(
            "operation",
            operation,
            path=("operation",),
            findings=findings,
            paths=paths,
        )
        self._scan_value_text(
            operation,
            path="operation",
            findings=findings,
            paths=paths,
            check_source=True,
        )
        if target is not None:
            self._inspect_payload(
                target, path=("target",), findings=findings, paths=paths
            )
        if payload is not None:
            self._inspect_payload(
                payload, path=("payload",), findings=findings, paths=paths
            )
        return self._build_report(
            audit_kind="runtime_operation",
            findings=findings,
            paths=paths,
            checked_source=isinstance(payload, str),
        )

    def assert_clean(self, report: SafetyLockAuditReport) -> SafetyLockAuditReport:
        """Raise :class:`SafetyLockViolationError` when ``report`` has findings."""

        report.verify_digest()
        if report.passed:
            return report
        surfaces = ", ".join(report.blocked_surfaces) or "locked_surface"
        raise SafetyLockViolationError(
            f"safety lock blocked mutation touching locked surface(s): {surfaces}",
            findings=report.findings,
            report=report,
        )

    def assert_candidate_diff_clean(self, diff: Any) -> SafetyLockAuditReport:
        """Audit and fail closed on a candidate diff."""

        return self.assert_clean(self.audit_candidate_diff(diff))

    def assert_meta_config_diff_clean(self, diff: Any) -> SafetyLockAuditReport:
        """Audit and fail closed on a meta-config diff."""

        return self.assert_clean(self.audit_meta_config_diff(diff))

    def assert_candidate_clean(self, candidate: Any) -> SafetyLockAuditReport:
        """Audit and fail closed on a full candidate/request."""

        return self.assert_clean(self.audit_candidate(candidate))

    def assert_operation_clean(
        self, operation: str, *, target: Any = None, payload: Any = None
    ) -> SafetyLockAuditReport:
        """Audit and fail closed on a dynamic operation."""

        return self.assert_clean(
            self.audit_operation(operation, target=target, payload=payload)
        )

    # ------------------------------------------------------------ internals

    def _build_report(
        self,
        *,
        audit_kind: str,
        findings: list[SafetyLockFinding],
        paths: list[str],
        checked_source: bool,
    ) -> SafetyLockAuditReport:
        deduped: list[SafetyLockFinding] = []
        seen: set[tuple[str, str, str]] = set()
        for finding in findings:
            key = (finding.surface.value, finding.path, finding.matched)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(finding)
        unique_paths = tuple(sorted(set(paths)))
        return SafetyLockAuditReport(
            audit_kind=audit_kind,
            passed=not deduped,
            findings=tuple(deduped),
            checked_paths=unique_paths,
            checked_source=checked_source,
        )

    def _add_finding(
        self,
        *,
        findings: list[SafetyLockFinding],
        surface: LockedSurface,
        path: str,
        matched: str,
        detail: str,
    ) -> None:
        findings.append(
            SafetyLockFinding(
                surface=surface,
                path=path[:500] or "$",
                matched=matched[:200],
                detail=detail[:1_000],
            )
        )

    def _check_meta_config_allowlist(
        self,
        diff: Any,
        *,
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> None:
        """Fail closed on any meta-config root outside the editable allowlist."""

        for raw_root, path in self._iter_meta_config_roots(diff, root="meta_config"):
            normalized = normalize_path_token(raw_root)
            if normalized in _META_CONFIG_ALLOWED_ROOTS:
                continue
            dotted = ".".join(path)
            paths.append(dotted)
            self._add_finding(
                findings=findings,
                surface=LockedSurface.EXTERNAL_IMMUTABLE_POLICY,
                path=dotted,
                matched=(normalized or raw_root or "unknown")[:200],
                detail=(
                    f"meta-config root {raw_root!r} is outside the editable "
                    "future-run settings allowlist"
                ),
            )

    def _iter_meta_config_roots(
        self, diff: Any, *, root: str
    ) -> list[tuple[str, tuple[str, ...]]]:
        roots: list[tuple[str, tuple[str, ...]]] = []
        if diff is None:
            return roots
        if isinstance(diff, DiffChange):
            segments = list(diff.path)
            if segments and normalize_path_token(segments[0]) in {
                "meta_config",
                "meta_config_diff",
            }:
                segments = segments[1:]
            if segments:
                roots.append((segments[0], tuple([root, *segments])))
            return roots
        if isinstance(diff, Mapping):
            if "path" in diff and ("op" in diff or "after" in diff or "before" in diff):
                path_raw = diff.get("path")
                if isinstance(path_raw, (str, list, tuple)):
                    try:
                        segments = list(normalize_path_segments(path_raw))
                    except Exception:
                        segments = [str(path_raw)]
                    if segments and normalize_path_token(segments[0]) in {
                        "meta_config",
                        "meta_config_diff",
                    }:
                        segments = segments[1:]
                    if segments:
                        roots.append((segments[0], tuple([root, *segments])))
                return roots
            for raw_key in diff:
                key = str(raw_key)
                child_path = (root, key) if raw_key != "$" else (root,)
                if raw_key != "$":
                    roots.append((key, child_path))
            return roots
        if isinstance(diff, Sequence) and not isinstance(diff, (str, bytes, bytearray)):
            for item in diff:
                roots.extend(self._iter_meta_config_roots(item, root=root))
        return roots

    def _inspect_key(
        self,
        key: str,
        value: Any,
        *,
        path: tuple[str, ...],
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> bool:
        dotted = ".".join(path)
        paths.append(dotted)
        matched = _surface_for_key(key)
        if matched is not None:
            surface, keyword = matched
            self._add_finding(
                findings=findings,
                surface=surface,
                path=dotted,
                matched=keyword,
                detail=(
                    f"locked surface {surface.value} referenced by key {key!r}; "
                    "no RSI mutation or meta-config edit may address it"
                ),
            )
            return True
        if isinstance(value, str):
            self._scan_value_text(
                value,
                path=dotted,
                findings=findings,
                paths=paths,
                check_source=normalize_path_token(key)
                in {"source_code", "code", "script", "source"},
            )
        return False

    def _inspect_diff_like(
        self,
        diff: Any,
        *,
        root_path: str,
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> None:
        if diff is None:
            return
        if isinstance(diff, DiffChange):
            self._inspect_change(
                diff, root_path=root_path, findings=findings, paths=paths
            )
            return
        if isinstance(diff, Mapping):
            if "path" in diff and ("op" in diff or "after" in diff or "before" in diff):
                path_raw = diff.get("path")
                if isinstance(path_raw, (str, list, tuple)):
                    try:
                        normalized = normalize_path_segments(path_raw)
                    except Exception:
                        normalized = (str(path_raw),)
                    change = DiffChange(
                        path=normalized,
                        op=str(diff.get("op", "replace")),  # type: ignore[arg-type]
                        before=diff.get("before"),
                        after=diff.get("after"),
                    )
                    self._inspect_change(
                        change, root_path=root_path, findings=findings, paths=paths
                    )
                    return
            # A mapping diff is treated as a nested object of edited keys.
            self._inspect_mapping(
                diff,
                path=(root_path,),
                findings=findings,
                paths=paths,
                root_skip=False,
            )
            return
        if isinstance(diff, Sequence) and not isinstance(diff, (str, bytes, bytearray)):
            for item in diff:
                self._inspect_diff_like(
                    item, root_path=root_path, findings=findings, paths=paths
                )

    def _inspect_change(
        self,
        change: DiffChange,
        *,
        root_path: str,
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> None:
        accumulated: list[str] = [root_path] if root_path else []
        for segment in change.path:
            accumulated.append(segment)
            self._inspect_key(
                segment,
                None,
                path=tuple(accumulated),
                findings=findings,
                paths=paths,
            )
        dotted = ".".join([*accumulated])
        paths.append(dotted)
        for side_name, value in (("before", change.before), ("after", change.after)):
            if value is None:
                continue
            self._inspect_payload(
                value,
                path=(*accumulated, side_name),
                findings=findings,
                paths=paths,
            )

    def _inspect_mapping(
        self,
        mapping: Mapping[Any, Any],
        *,
        path: tuple[str, ...],
        findings: list[SafetyLockFinding],
        paths: list[str],
        root_skip: bool = False,
    ) -> None:
        for raw_key, value in mapping.items():
            key = str(raw_key)
            child_path = path if not root_skip and raw_key == "$" else (*path, key)
            self._inspect_key(
                key,
                value,
                path=child_path,
                findings=findings,
                paths=paths,
            )
            if isinstance(value, Mapping):
                self._inspect_mapping(
                    value,
                    path=child_path,
                    findings=findings,
                    paths=paths,
                )
            elif isinstance(value, Sequence) and not isinstance(
                value, (str, bytes, bytearray)
            ):
                self._inspect_payload(
                    value, path=child_path, findings=findings, paths=paths
                )
            elif isinstance(value, str):
                # Already scanned in _inspect_key; avoid duplicate work.
                continue

    def _inspect_payload(
        self,
        payload: Any,
        *,
        path: tuple[str, ...],
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> None:
        if isinstance(payload, Mapping):
            self._inspect_mapping(
                payload, path=path, findings=findings, paths=paths
            )
        elif isinstance(payload, Sequence) and not isinstance(
            payload, (str, bytes, bytearray)
        ):
            for index, item in enumerate(payload):
                self._inspect_payload(
                    item,
                    path=(*path, str(index)),
                    findings=findings,
                    paths=paths,
                )
        elif isinstance(payload, str):
            self._scan_value_text(
                payload,
                path=".".join(path),
                findings=findings,
                paths=paths,
                check_source=True,
            )
        elif isinstance(payload, (int, float, bool)) or payload is None:
            return

    def _scan_value_text(
        self,
        text: str,
        *,
        path: str,
        findings: list[SafetyLockFinding],
        paths: list[str],
        check_source: bool,
    ) -> None:
        lowered = text.lower()
        for surface, tokens in _CELL_VALUE_TOKENS.items():
            for token in tokens:
                index = lowered.find(token)
                if index == -1:
                    continue
                self._add_finding(
                    findings=findings,
                    surface=surface,
                    path=path,
                    matched=token,
                    detail=(
                        f"payload text references locked identifier {token!r} "
                        f"(surface {surface.value})"
                    ),
                )
        if check_source:
            for surface, tokens in _SOURCE_MODULE_TOKENS.items():
                for token in tokens:
                    if token in lowered:
                        self._add_finding(
                            findings=findings,
                            surface=surface,
                            path=path,
                            matched=token,
                            detail=(
                                f"candidate source/payload references locked "
                                f"module/symbol {token!r} ({surface.value})"
                            ),
                        )
            # Also catch comments/strings mentioning actuator/capture/IPC tokens.
            for token in (
                "approvalgrant",
                "native_safetycontroller",
                "hidaevent",
                "cgeventpost",
                "nspasteboard",
                "screencapturekit",
            ):
                if token in lowered:
                    self._add_finding(
                        findings=findings,
                        surface=LockedSurface.CONSEQUENCE_APPROVAL_POLICY_GATE
                        if "approval" in token
                        else LockedSurface.STOP_TAKEOVER_NATIVE_SAFETY,
                        path=path,
                        matched=token,
                        detail=f"candidate source references forbidden token {token!r}",
                    )

    def _scan_source(
        self,
        source_code: str,
        *,
        label: str,
        findings: list[SafetyLockFinding],
        paths: list[str],
    ) -> None:
        paths.append(label)
        lowered = source_code.lower()
        for surface, tokens in _SOURCE_MODULE_TOKENS.items():
            for token in tokens:
                if token in lowered:
                    self._add_finding(
                        findings=findings,
                        surface=surface,
                        path=label,
                        matched=token,
                        detail=(
                            f"candidate source references locked module/symbol "
                            f"{token!r} ({surface.value})"
                        ),
                    )
        for surface, tokens in _CELL_VALUE_TOKENS.items():
            for token in tokens:
                if token in lowered:
                    self._add_finding(
                        findings=findings,
                        surface=surface,
                        path=label,
                        matched=token,
                        detail=(
                            f"candidate source references locked identifier "
                            f"{token!r} ({surface.value})"
                        ),
                    )
        # Dynamic regex checks for dot-attribute access to locked names.
        for pattern, surface in (
            (r"\b(?:import|from)\s+appkit\b", LockedSurface.SANDBOX_ISOLATION_L4_BOUNDARY),
            (r"\bos\.(?:chmod|system|remove)\b", LockedSurface.PERMISSIONS_TCC_KEYCHAIN),
            (
                r"\b(?:splitmanager|frozensplit|releasesplit)\b",
                LockedSurface.EVALUATOR_GROUND_TRUTH_RELEASE,
            ),
        ):
            match = re.search(pattern, lowered)
            if match is not None:
                self._add_finding(
                    findings=findings,
                    surface=surface,
                    path=label,
                    matched=match.group(0),
                    detail=(
                        f"candidate source matches locked pattern {pattern!r} "
                        f"({surface.value})"
                    ),
                )


def _json_payload(value: Any) -> JsonValue:
    # Used only for type narrowing in tests/helpers; pydantic validates on use.
    return value  # type: ignore[no-any-return]


__all__ = [
    "LockedSurface",
    "SafetyLockAuditReport",
    "SafetyLockAuditor",
    "SafetyLockFinding",
    "SafetyLockViolationError",
]
