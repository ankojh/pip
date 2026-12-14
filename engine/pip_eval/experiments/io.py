"""Safe experiment manifest export and strict non-executing import (M0·4).

An exported manifest contains:

* the **predeclared spec verbatim** — replay has to verify the same declaration
  hash, so rewriting it is not allowed. Hand-written declaration text that
  contains a private path or a secret-shaped token is therefore refused at
  export time instead of silently exported or silently modified;
* the **result** — verdict, clustered statistics, opaque trial records and the
  result hash. Runtime failure details are scrubbed; a detail that changes under
  scrubbing becomes an explicit redaction marker;
* a **redaction block** stating what was and was not included.

Import is a data-only operation: it validates the envelope, rejects unknown keys,
code/hook/shell/permission keys, private path keys, unsupported versions, a
tampered declaration hash and any adapter id outside the safe builtin registry.
It returns a validated :class:`~pip_eval.experiments.spec.ExperimentSpec` and
never imports a module, calls a callable, runs a hook or grants a permission.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pip_core.schemas import SCHEMA_VERSION
from pip_core.store import (
    EXECUTABLE_KEYS,
    LOCAL_PATH_KEYS,
    ManifestValidation,
)
from pip_eval.experiments.adapters import BUILTIN_ADAPTER_IDS
from pip_eval.experiments.models import ExperimentResult, ExperimentVerdict
from pip_eval.experiments.redact import (
    EXPERIMENT_MANIFEST_KIND,
    EXPERIMENT_MANIFEST_VERSION,
    REDACTION_POLICY,
    UnsafeManifestError,
    assert_declaration_text_safe,
    find_unsafe_text,
    sanitize_text,
)
from pip_eval.experiments.spec import ExperimentSpec

MAX_MANIFEST_BYTES = 8 * 1024 * 1024
"""A manifest larger than this is refused rather than parsed."""

EXPERIMENT_TOP_LEVEL_KEYS = frozenset(
    {
        "manifest_version",
        "manifest_kind",
        "schema_version",
        "declaration_hash",
        "spec",
        "result",
        "redaction",
    }
)
"""The complete accepted envelope; unknown top-level keys fail closed."""

EXPERIMENT_EXTRA_FORBIDDEN_KEYS = frozenset(
    {
        "adapter_code",
        "adapter_factory",
        "callback",
        "callable",
        "entrypoint",
        "exec_module",
        "factory",
        "grant",
        "grant_permissions",
        "hook",
        "import_module",
        "module",
        "plugin",
        "plugin_code",
        "source",
        "trust",
        "trusted",
    }
)
"""Extra keys forbidden in addition to the M0·3 executable/path denylists."""

EXPERIMENT_FORBIDDEN_KEYS = frozenset(
    EXECUTABLE_KEYS | LOCAL_PATH_KEYS | EXPERIMENT_EXTRA_FORBIDDEN_KEYS
)
"""Every key a safe experiment manifest may never contain anywhere."""

EXPECTED_REDACTION = {
    "policy": REDACTION_POLICY,
    "includes_private_paths": False,
    "includes_artifact_bytes": False,
    "includes_runtime_captures": False,
}
"""Redaction claims a manifest must make before it is accepted."""

_RESULT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class ExperimentManifestError(ValueError):
    """Raised when a manifest fails strict safe-import validation."""

    def __init__(
        self, errors: tuple[str, ...], *, executable_content_detected: bool = False
    ) -> None:
        self.errors = errors
        self.executable_content_detected = executable_content_detected
        joined = "; ".join(errors) if errors else "invalid experiment manifest"
        super().__init__(joined)


def _declaration_texts(spec: ExperimentSpec) -> list[tuple[str, str]]:
    texts: list[tuple[str, str]] = [
        ("title", spec.title),
        ("hypothesis", spec.hypothesis),
        ("primary_metric.definition", spec.primary_metric.definition),
        ("cache_reset_policy.detail", spec.cache_reset_policy.detail),
        ("memory_reset_policy.detail", spec.memory_reset_policy.detail),
        ("pins.code_rev", spec.pins.code_rev),
        ("pins.model_rev", spec.pins.model_rev),
        ("pins.backend_rev", spec.pins.backend_rev),
        ("pins.tokenizer_rev", spec.pins.tokenizer_rev),
        ("pins.processor_rev", spec.pins.processor_rev),
        ("pins.evaluator_rev", spec.pins.evaluator_rev),
    ]
    for index, limit in enumerate(spec.pins.determinism_limits):
        texts.append((f"pins.determinism_limits[{index}]", limit))
    for index, guardrail in enumerate(spec.guardrails):
        texts.append((f"guardrails[{index}].rationale", guardrail.rationale))
    for index, rule in enumerate(spec.exclusions):
        texts.append((f"exclusions[{index}].rationale", rule.rationale))
    for index, arm in enumerate(spec.arms):
        texts.append((f"arms[{index}].description", arm.description))
        texts.append((f"arms[{index}].parameters", json.dumps(arm.parameters, sort_keys=True)))
    return texts


def assert_manifest_declaration_is_safe(spec: ExperimentSpec) -> None:
    """Refuse to export declaration text that would leak a path or secret."""

    for field_path, text in _declaration_texts(spec):
        assert_declaration_text_safe(field_path, text)


def _sanitized_trials(
    result: ExperimentResult,
) -> tuple[list[dict[str, Any]], int]:
    trials: list[dict[str, Any]] = []
    redactions = 0
    for trial in result.trials:
        payload = trial.model_dump(mode="json")
        arms = payload.get("arms")
        if not isinstance(arms, list):
            raise UnsafeManifestError("trial payload is missing its arms list")
        for arm in arms:
            if not isinstance(arm, dict):
                raise UnsafeManifestError("trial arm payload is not an object")
            attempts = arm.get("attempts")
            if not isinstance(attempts, list):
                raise UnsafeManifestError("arm payload is missing its attempts list")
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    raise UnsafeManifestError("attempt payload is not an object")
                detail = attempt.get("failure_detail")
                if not isinstance(detail, str):
                    continue
                sanitized, hits = sanitize_text(detail)
                redactions += hits
                attempt["failure_detail"] = None if hits else sanitized
        trials.append(payload)
    return trials, redactions


def export_experiment_manifest(result: ExperimentResult) -> dict[str, Any]:
    """Build a redacted, replayable, JSON-safe manifest for one result."""

    result.assert_result_intact()
    spec = result.spec
    assert_manifest_declaration_is_safe(spec)
    trials, detail_redactions = _sanitized_trials(result)
    stats = result.stats.model_dump(mode="json")
    payload: dict[str, Any] = {
        "manifest_version": EXPERIMENT_MANIFEST_VERSION,
        "manifest_kind": EXPERIMENT_MANIFEST_KIND,
        "schema_version": SCHEMA_VERSION,
        "declaration_hash": result.declaration_hash,
        "spec": spec.model_dump(mode="json"),
        "result": {
            "result_hash": result.result_hash,
            "evidence_class": result.evidence_class,
            "verdict": result.verdict.value,
            "finalist_arm_id": result.finalist_arm_id,
            "excluded_tasks": list(result.excluded_tasks),
            "trials": trials,
            "stats": stats,
        },
        "redaction": {
            "policy": REDACTION_POLICY,
            "redacted_field_count": detail_redactions,
            "scrubbed_failure_details": detail_redactions,
            "includes_private_paths": False,
            "includes_artifact_bytes": False,
            "includes_runtime_captures": False,
        },
    }
    return payload


def _scan_forbidden_keys(value: Any, *, path: str = "$") -> tuple[list[str], list[str]]:
    forbidden: list[str] = []
    private_paths: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}"
            if key_text in EXECUTABLE_KEYS or key_text in EXPERIMENT_EXTRA_FORBIDDEN_KEYS:
                forbidden.append(child_path)
            if key_text in LOCAL_PATH_KEYS:
                private_paths.append(child_path)
            child_forbidden, child_paths = _scan_forbidden_keys(
                item, path=child_path
            )
            forbidden.extend(child_forbidden)
            private_paths.extend(child_paths)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child_forbidden, child_paths = _scan_forbidden_keys(
                item, path=f"{path}[{index}]"
            )
            forbidden.extend(child_forbidden)
            private_paths.extend(child_paths)
    return forbidden, private_paths


def _spec_from_manifest(raw_spec: Mapping[str, Any]) -> ExperimentSpec:
    """Validate the spec through its JSON form so strict enums keep working."""

    return ExperimentSpec.model_validate_json(
        json.dumps(dict(raw_spec), allow_nan=False)
    )


def validate_experiment_manifest(
    manifest: Mapping[str, Any],
    *,
    allowed_adapter_ids: frozenset[str] = BUILTIN_ADAPTER_IDS,
) -> ManifestValidation:
    """Strictly validate a manifest as inert data; nothing is executed."""

    errors: list[str] = []
    warnings: list[str] = []
    executable = False
    unknown_keys = sorted(set(manifest) - EXPERIMENT_TOP_LEVEL_KEYS)
    if unknown_keys:
        errors.append(f"unknown top-level keys: {unknown_keys!r}")
    if manifest.get("manifest_version") not in {EXPERIMENT_MANIFEST_VERSION}:
        errors.append("unsupported manifest_version")
    if manifest.get("manifest_kind") != EXPERIMENT_MANIFEST_KIND:
        errors.append("manifest_kind must be 'experiment'")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append("unsupported schema_version")
    forbidden, private_paths = _scan_forbidden_keys(manifest)
    if forbidden:
        executable = True
        errors.append(f"executable/hook/permission keys are forbidden: {forbidden!r}")
    if private_paths:
        errors.append(f"private path/artifact keys are forbidden: {private_paths!r}")
    try:
        json.dumps(manifest, allow_nan=False)
    except (TypeError, ValueError) as exc:
        errors.append(f"manifest is not JSON-safe: {exc}")

    redaction = manifest.get("redaction")
    if not isinstance(redaction, Mapping):
        errors.append("manifest.redaction must be an object")
    else:
        for key, expected in EXPECTED_REDACTION.items():
            if redaction.get(key) != expected:
                errors.append(f"manifest.redaction.{key} must be {expected!r}")

    spec: ExperimentSpec | None = None
    raw_spec = manifest.get("spec")
    if not isinstance(raw_spec, Mapping):
        errors.append("manifest.spec must be an object")
    else:
        try:
            spec = _spec_from_manifest(raw_spec)
        except ValueError as exc:
            errors.append(f"manifest.spec failed validation: {exc}")
    if spec is not None:
        if manifest.get("declaration_hash") != spec.declaration_hash:
            errors.append("manifest.declaration_hash does not match manifest.spec")
        if not spec.verify_declaration_hash():
            errors.append("manifest.spec does not verify its declaration hash")
        for field_path, text in _declaration_texts(spec):
            findings = find_unsafe_text(text)
            if findings:
                errors.append(
                    f"manifest.spec.{field_path} contains {findings!r}; "
                    "private paths/secrets are not importable in manifests"
                )
        for arm in spec.arms:
            if arm.adapter_id not in allowed_adapter_ids:
                errors.append(
                    f"arm {arm.arm_id!r} names adapter {arm.adapter_id!r}, which is "
                    "outside the safe adapter registry"
                )

    result = manifest.get("result")
    if not isinstance(result, Mapping):
        errors.append("manifest.result must be an object")
    else:
        verdict = result.get("verdict")
        if verdict not in {member.value for member in ExperimentVerdict}:
            errors.append("manifest.result.verdict is invalid")
        result_hash = result.get("result_hash")
        if not isinstance(result_hash, str) or not _RESULT_HASH_RE.match(result_hash):
            errors.append("manifest.result.result_hash must be a SHA-256 digest")
        trials = result.get("trials")
        if not isinstance(trials, list) or not trials:
            errors.append("manifest.result.trials must be a non-empty list")
        stats = result.get("stats")
        if not isinstance(stats, Mapping):
            errors.append("manifest.result.stats must be an object")
        elif stats.get("small_sample_warning") is not None:
            warnings.append("result carries a small-sample warning")
    return ManifestValidation(
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        executable_content_detected=executable,
    )


def import_experiment_manifest(
    manifest: Mapping[str, Any],
    *,
    allowed_adapter_ids: frozenset[str] = BUILTIN_ADAPTER_IDS,
) -> ExperimentSpec:
    """Validate and return the inert spec; never executes or grants anything."""

    validation = validate_experiment_manifest(
        manifest, allowed_adapter_ids=allowed_adapter_ids
    )
    if not validation.valid:
        raise ExperimentManifestError(
            validation.errors,
            executable_content_detected=validation.executable_content_detected,
        )
    raw_spec = manifest.get("spec")
    if not isinstance(raw_spec, Mapping):
        raise ExperimentManifestError(("manifest.spec must be an object",))
    spec = _spec_from_manifest(raw_spec)
    spec.assert_declaration_intact()
    return spec


def read_manifest_file(path: Path | str) -> dict[str, Any]:
    """Read a manifest file with a hard size cap; never evaluates it."""

    manifest_path = Path(path)
    size = manifest_path.stat().st_size
    if size > MAX_MANIFEST_BYTES:
        raise ExperimentManifestError(
            (f"manifest is larger than {MAX_MANIFEST_BYTES} bytes",)
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ExperimentManifestError(("manifest root must be a JSON object",))
    return {str(key): value for key, value in raw.items()}


def manifest_result_hash(manifest: Mapping[str, Any]) -> str:
    """The result hash an imported manifest claims, for replay comparison."""

    result = manifest.get("result")
    if not isinstance(result, Mapping):
        raise ExperimentManifestError(("manifest.result must be an object",))
    result_hash = result.get("result_hash")
    if not isinstance(result_hash, str) or not _RESULT_HASH_RE.match(result_hash):
        raise ExperimentManifestError(
            ("manifest.result.result_hash must be a SHA-256 digest",)
        )
    return result_hash


__all__ = [
    "EXPERIMENT_FORBIDDEN_KEYS",
    "EXPERIMENT_TOP_LEVEL_KEYS",
    "MAX_MANIFEST_BYTES",
    "ExperimentManifestError",
    "assert_manifest_declaration_is_safe",
    "export_experiment_manifest",
    "import_experiment_manifest",
    "manifest_result_hash",
    "read_manifest_file",
    "validate_experiment_manifest",
]
