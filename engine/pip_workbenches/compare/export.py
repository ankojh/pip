"""Self-contained, redacted reproducible export bundle (M5·4).

One deterministic JSON bundle carries the M0·4 experiment manifest (still
strictly importable by the existing safe import firewall), the Compare
selection's original baseline/input hashes, requested vs effective settings,
stochasticity/cross-model limits, lesson/plugin metadata, trajectory summary and
immutable conclusions. All free text is redacted for secrets/PII and the whole
bundle is verified to contain no raw secrets or private paths before write.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from pip_eval.experiments.io import (
    export_experiment_manifest,
    validate_experiment_manifest,
)
from pip_workbenches.compare.alignment import summarize_experiment_result
from pip_workbenches.compare.conclusions import ConclusionRecord
from pip_workbenches.compare.lesson_plugin import (
    LessonExecution,
    LessonPluginSpec,
)
from pip_workbenches.compare.redaction import (
    COMPARE_REDACTION_POLICY,
    assert_no_unsafe_text,
    canonical_bundle_sha256,
    redact_payload,
)
from pip_workbenches.compare.runner import CompareRunResult
from pip_workbenches.compare.spec import SAFE_COMPARE_ADAPTER_IDS

EXPORT_BUNDLE_VERSION: Final = "1.0"
EXPORT_BUNDLE_KIND: Final = "pip.compare.lesson.bundle"


class ExportBundleError(ValueError):
    """An export bundle failed structural or hash validation."""


def export_compare_bundle(
    *,
    compare_run: CompareRunResult | None = None,
    lesson_execution: LessonExecution | None = None,
    conclusion_records: Sequence[ConclusionRecord] | None = None,
    lesson_spec: LessonPluginSpec | None = None,
) -> dict[str, Any]:
    """Build a deterministic, self-contained, redacted reproducible bundle."""

    resolved_run = compare_run
    if resolved_run is None and lesson_execution is not None:
        resolved_run = lesson_execution.compare_run
    if resolved_run is None:
        raise ExportBundleError(
            "an export bundle needs a CompareRunResult or a LessonExecution with one"
        )
    if (
        compare_run is not None
        and lesson_execution is not None
        and lesson_execution.compare_run is not None
        and lesson_execution.compare_run.result_hash != compare_run.result_hash
    ):
        raise ExportBundleError(
            "compare_run and lesson_execution refer to different M0·4 results"
        )
    resolved_run.assert_intact()
    resolved_lesson_spec = lesson_spec
    if resolved_lesson_spec is None and lesson_execution is not None:
        resolved_lesson_spec = lesson_execution.lesson_spec
    records: tuple[ConclusionRecord, ...]
    if conclusion_records is not None:
        records = tuple(conclusion_records)
    elif lesson_execution is not None:
        records = (lesson_execution.conclusion,)
    else:
        records = ()
    for record in records:
        record.assert_intact()

    manifest = export_experiment_manifest(resolved_run.result)
    compare_spec = resolved_run.compare_spec
    compare_block: dict[str, Any] = {
        "compare_id": compare_spec.compare_id,
        "compare_version": compare_spec.compare_version,
        "compare_hash": compare_spec.compare_hash,
        "experiment_id": resolved_run.experiment_id,
        "title": compare_spec.title,
        "hypothesis": compare_spec.hypothesis,
        "primary_metric": compare_spec.primary_metric.model_dump(mode="json"),
        "minimum_meaningful_effect": compare_spec.minimum_meaningful_effect,
        "declaration_hash": resolved_run.declaration_hash,
        "result_hash": resolved_run.result_hash,
        "manifest_sha256": resolved_run.manifest_sha256,
        "baseline_hash": compare_spec.baseline_hash,
        "input_hash": compare_spec.experiment_spec.pins.input_hash,
        "config_hash": compare_spec.experiment_spec.pins.config_hash,
        "model_rev": compare_spec.experiment_spec.pins.model_rev,
        "backend_rev": compare_spec.experiment_spec.pins.backend_rev,
        "frozen_inputs": [
            {
                "input_id": item.input_id,
                "kind": item.kind.value,
                "sha256": item.sha256,
                "label": item.label,
                "required": item.required,
            }
            for item in compare_spec.frozen_inputs
        ],
        "retained_input_hashes": dict(resolved_run.retained_input_hashes),
        "requested_settings": dict(compare_spec.requested_settings),
        "effective_settings": dict(compare_spec.effective_settings),
        "setting_changes": [
            item.model_dump(mode="json") for item in compare_spec.setting_changes()
        ],
        "stochastic": compare_spec.stochastic,
        "cross_model": compare_spec.cross_model,
        "cross_model_disclosure": (
            compare_spec.cross_model_disclosure.descriptor()
            if compare_spec.cross_model_disclosure is not None
            else None
        ),
        "determinism_limits": list(compare_spec.determinism_limits),
        "limits": list(resolved_run.limits),
    }
    redacted_compare, compare_redactions = redact_payload(compare_block)

    summary = (
        lesson_execution.summary
        if lesson_execution is not None and lesson_execution.summary is not None
        else summarize_experiment_result(resolved_run.result)
    )
    redacted_summary, summary_redactions = redact_payload(
        summary.model_dump(mode="json")
    )

    lesson_block: dict[str, Any] | None = None
    lesson_redactions = 0
    if resolved_lesson_spec is not None:
        lesson_block = resolved_lesson_spec.redacted_export()
    if lesson_execution is not None:
        execution_payload: dict[str, Any] = {
            "lesson_id": lesson_execution.lesson_id,
            "family": lesson_execution.family.value,
            "plugin_version": lesson_execution.plugin_version,
            "evidence_class": lesson_execution.evidence_class,
            "restoration_passed": lesson_execution.restoration_passed,
            "restoration_detail": lesson_execution.restoration_detail,
            "fresh_transfer": lesson_execution.fresh_transfer.model_dump(mode="json"),
            "null_result_observed": lesson_execution.null_result_observed,
            "null_result_is_valid": lesson_execution.null_result_is_valid,
            "limits": list(lesson_execution.limits),
            "lesson_evidence": dict(lesson_execution.lesson_evidence),
            "learner_capture": (
                lesson_execution.learner_capture.model_dump(mode="json")
                if lesson_execution.learner_capture is not None
                else None
            ),
        }
        redacted_execution, execution_redactions = redact_payload(execution_payload)
        lesson_redactions += execution_redactions
        if lesson_block is None:
            lesson_block = {}
        lesson_block = dict(lesson_block)
        lesson_block["execution"] = redacted_execution
    if lesson_execution is not None and lesson_execution.alignment is not None:
        alignment_payload, alignment_redactions = redact_payload(
            lesson_execution.alignment.model_dump(mode="json")
        )
        lesson_redactions += alignment_redactions
        if lesson_block is None:
            lesson_block = {}
        lesson_block = dict(lesson_block)
        lesson_block["trajectory_alignment"] = alignment_payload

    conclusion_payloads: list[dict[str, Any]] = []
    conclusion_redactions = 0
    for record in records:
        redacted_conclusion, count = redact_payload(record.model_dump(mode="json"))
        conclusion_redactions += count
        if not isinstance(redacted_conclusion, dict):
            raise ExportBundleError("conclusion redaction did not produce an object")
        conclusion_payloads.append(redacted_conclusion)

    redaction_count = compare_redactions + summary_redactions + lesson_redactions
    redaction_count += conclusion_redactions
    reproducibility = {
        "manifest_sha256": resolved_run.manifest_sha256,
        "result_hash": resolved_run.result_hash,
        "declaration_hash": resolved_run.declaration_hash,
        "compare_hash": compare_spec.compare_hash,
        "lesson_spec_sha256": (
            resolved_lesson_spec.spec_sha256
            if resolved_lesson_spec is not None
            else None
        ),
        "trial_ids": list(resolved_run.trial_ids),
        "reproducible": True,
    }
    payload: dict[str, Any] = {
        "bundle_version": EXPORT_BUNDLE_VERSION,
        "bundle_kind": EXPORT_BUNDLE_KIND,
        "owned_by": "M5·4",
        "compare": redacted_compare,
        "experiment_manifest": manifest,
        "summary": redacted_summary,
        "lesson": lesson_block,
        "conclusions": conclusion_payloads,
        "reproducibility": reproducibility,
        "redaction": {
            "policy": COMPARE_REDACTION_POLICY,
            "redacted_field_count": redaction_count,
            "experiment_manifest_redaction": manifest.get("redaction", {}),
            "includes_raw_secrets": False,
            "includes_private_paths": False,
            "includes_artifact_bytes": False,
            "includes_runtime_captures": False,
        },
    }
    payload["bundle_sha256"] = canonical_bundle_sha256(payload)
    assert_no_unsafe_text(payload)
    return dict(payload)


def export_lesson_bundle(
    lesson_execution: LessonExecution,
    *,
    conclusion_records: Sequence[ConclusionRecord] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper for exporting one lesson execution bundle."""

    return export_compare_bundle(
        lesson_execution=lesson_execution,
        conclusion_records=conclusion_records,
    )


def validate_export_bundle(bundle: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate bundle structure, hashes, redaction claims and M0·4 manifest."""

    errors: list[str] = []
    if bundle.get("bundle_version") != EXPORT_BUNDLE_VERSION:
        errors.append("unsupported bundle_version")
    if bundle.get("bundle_kind") != EXPORT_BUNDLE_KIND:
        errors.append("bundle_kind must be pip.compare.lesson.bundle")
    required_keys = {
        "bundle_version",
        "bundle_kind",
        "owned_by",
        "compare",
        "experiment_manifest",
        "summary",
        "lesson",
        "conclusions",
        "reproducibility",
        "redaction",
        "bundle_sha256",
    }
    missing = sorted(required_keys - set(bundle))
    if missing:
        errors.append(f"bundle is missing required keys: {missing!r}")
    bundle_sha = bundle.get("bundle_sha256")
    if not isinstance(bundle_sha, str) or len(bundle_sha) != 64:
        errors.append("bundle_sha256 must be a SHA-256 digest")
    elif bundle_sha != canonical_bundle_sha256(bundle):
        errors.append("bundle_sha256 does not match the bundle payload")
    redaction = bundle.get("redaction")
    if not isinstance(redaction, Mapping):
        errors.append("bundle.redaction must be an object")
    else:
        for key, expected in (
            ("includes_raw_secrets", False),
            ("includes_private_paths", False),
            ("includes_artifact_bytes", False),
            ("includes_runtime_captures", False),
        ):
            if redaction.get(key) is not expected:
                errors.append(f"bundle.redaction.{key} must be {expected!r}")
    manifest = bundle.get("experiment_manifest")
    if not isinstance(manifest, Mapping):
        errors.append("bundle.experiment_manifest must be an object")
    else:
        validation = validate_experiment_manifest(
            manifest, allowed_adapter_ids=SAFE_COMPARE_ADAPTER_IDS
        )
        if not validation.valid:
            errors.append(
                "bundle.experiment_manifest is invalid: " + "; ".join(validation.errors)
            )
    compare = bundle.get("compare")
    if not isinstance(compare, Mapping):
        errors.append("bundle.compare must be an object")
    else:
        for key in (
            "baseline_hash",
            "input_hash",
            "config_hash",
            "declaration_hash",
            "result_hash",
            "manifest_sha256",
        ):
            value = compare.get(key)
            if not isinstance(value, str) or len(value) != 64:
                errors.append(f"bundle.compare.{key} must be a SHA-256 digest")
        for key in ("requested_settings", "effective_settings"):
            if not isinstance(compare.get(key), Mapping):
                errors.append(f"bundle.compare.{key} must be an object")
    if not isinstance(bundle.get("conclusions"), list):
        errors.append("bundle.conclusions must be a list")
    try:
        assert_no_unsafe_text(bundle)
    except Exception as exc:
        errors.append(f"bundle contains unsafe text: {exc}")
    return tuple(errors)


def write_export_bundle(path: Path | str, bundle: Mapping[str, Any]) -> Path:
    """Write deterministic canonical JSON for a validated export bundle."""

    errors = validate_export_bundle(bundle)
    if errors:
        raise ExportBundleError("; ".join(errors))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(bundle, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_export_bundle(path: Path | str) -> dict[str, Any]:
    """Load and validate an export bundle JSON file."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ExportBundleError("export bundle root must be a JSON object")
    errors = validate_export_bundle(raw)
    if errors:
        raise ExportBundleError("; ".join(errors))
    return {str(key): value for key, value in raw.items()}


def export_bundle_sha256(bundle: Mapping[str, Any]) -> str:
    """Canonical bundle hash (recomputed for verification)."""

    return hashlib.sha256(
        json.dumps(
            {key: value for key, value in bundle.items() if key != "bundle_sha256"},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


__all__ = [
    "EXPORT_BUNDLE_KIND",
    "EXPORT_BUNDLE_VERSION",
    "ExportBundleError",
    "export_bundle_sha256",
    "export_compare_bundle",
    "export_lesson_bundle",
    "load_export_bundle",
    "validate_export_bundle",
    "write_export_bundle",
]
