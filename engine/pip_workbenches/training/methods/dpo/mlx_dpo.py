"""Local preference-pair capture and the real MLX DPO LoRA trainer (P4·1).

This module turns Pip's forked chat turns, Compare runs and imported JSONL into
validated ``(prompt, chosen, rejected, provenance)`` preference pairs, and runs
the exact Rafailov et al. (2023) DPO objective over MLX LoRA inside the
crash-isolated :mod:`pip_chat.mlx_worker` subprocess.

Reuse, not reimplementation:

* structural pair validation, swapped/duplicate rejection, prompt-masked
  tokenization and the zero-leakage firewall come from
  :mod:`pip_workbenches.training.methods.dpo.pairs` and
  :mod:`pip_workbenches.training.firewall`;
* the exact objective, the honest KL estimators and the frozen reference
  log-prob cache contract come from
  :mod:`pip_workbenches.training.methods.dpo.objective`;
* LoRA layer discovery, LR schedules, grad checkpointing, atomic adapter
  checkpoints, adapter manifests and base-weight immutability fingerprints come
  from :mod:`pip_workbenches.training.mlx_lora`.

**Shared-base memory optimization.** The frozen reference policy is the *same*
base weights with every LoRA module scaled to ``0.0`` — no second copy of the
base checkpoint is ever allocated in unified memory. ``reference_mode`` picks
between recomputing that adapter-off forward every step (``adapter_off``) and
pre-caching per-pair reference log-probabilities once before training starts
(``precache``). Both report exact token log-probabilities, so ``kl_divergence``
is a measured estimator value and never an inferred stand-in for ``beta``.

All ``mlx`` / ``mlx_lm`` imports are lazy so this module stays safe to import on
any host or test backend.
"""

from __future__ import annotations

import contextlib
import fcntl
import gc
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_chat.memory_lease import (
    GIB,
    MIB,
)
from pip_core.memory.redaction import ScrubReport, scrub_text
from pip_core.store import canonical_json
from pip_workbenches.training.datasets import (
    DatasetProvenance,
    PreferencePairExample,
)
from pip_workbenches.training.errors import (
    DatasetCurationError,
    TrainingCancelledError,
    TrainingResumeError,
)
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.methods.dpo.constants import (
    DPO_BETA_IS_MEASURED_KL,
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPO_LOGPROB_AXES,
    DPO_LOGPROB_UNITS,
    DPO_LOSS_DEFINITION,
    DPO_OBJECTIVE_EXPRESSION,
    DPO_OBJECTIVE_NAME,
    KL_ESTIMATOR_NONE,
    KL_ESTIMATOR_SCHULMAN_K3,
    DPOKLReport,
    DPOValidationError,
)
from pip_workbenches.training.methods.dpo.objective import (
    compute_dpo_loss_from_logprobs,
    compute_token_kl_estimator,
)
from pip_workbenches.training.methods.dpo.pairs import (
    tokenize_preference_pair,
    validate_preference_pairs,
)
from pip_workbenches.training.mlx_lora import (
    LORA_ADAPTER_MANIFEST_SCHEMA,
    PRIVATE_DIR_MODE,
    PRIVATE_FILE_MODE,
    MlxLoraConfig,
    _build_firewall,
    _file_sha256,
    _fingerprint_model_dir,
    _global_grad_norm,
    _normalize_text,
    _now_ms,
    _render_messages_for_sft,
    _reversible_grad_checkpoint,
    _save_adapter_config,
    _save_mlx_checkpoint,
    _sha256_text,
    _validate_safe_id,
    _verify_model_dir_untouched,
    compute_learning_rate,
    resolve_lora_keys,
    validate_dataset_import_path,
)

PREFERENCES_SUBDIR = "_preferences"
PREFERENCE_DATASET_MANIFEST_SCHEMA = "pip.preference_dataset.v1"
PREFERENCE_PAIRS_FILENAME = "pairs.jsonl"
PREFERENCE_HELD_OUT_FILENAME = "held_out.jsonl"
PREFERENCE_MANIFEST_FILENAME = "manifest.json"
_PREFERENCE_REVISIONS_DIR = ".revisions"
DPO_METHOD_LABEL = "dpo"
DPO_API_VERSION = "pip.dpo.v1"

#: Acceptance tolerance for adapter-off / pre-cached reference log-probabilities
#: measured against a standalone frozen base forward pass.
REFERENCE_LOGPROB_TOLERANCE = 1e-4

#: Mask/token statistics recorded at capture time use the deterministic byte
#: tokenizer shared with the NumPy reference backend. Real MLX token counts are
#: emitted by a DPO run once the live tokenizer has rendered the batch.
CAPTURE_MASK_TOKENIZER_ID = "byte_tokenizer_v1"
CAPTURE_MAX_SEQ_LEN = 65_536
MAX_PREFERENCE_PREVIEW = 5
MAX_PREVIEW_CHARS = 400

_SOURCE_KINDS: frozenset[str] = frozenset(
    {"forked_thread", "compare_run", "import_jsonl", "manual"}
)

FloatArray = npt.NDArray[np.float64]


class PreferenceCaptureError(DatasetCurationError):
    """A preference-pair capture request is malformed or unsafe to persist."""

    code = "preference_capture_error"


# MARK: - Preference capture records


@dataclass(frozen=True)
class PreferenceCapture:
    """One ``(prompt, chosen, rejected)`` capture before redaction/validation."""

    prompt: str
    chosen: str
    rejected: str
    source_kind: str = "manual"
    source_id: str = ""
    template_family: str = ""
    task_id: str | None = None
    held_out: bool = False
    notes: str = ""
    pair_id: str | None = None

    def lineage_payload(self) -> dict[str, Any]:
        """Canonical payload hashed into the provenance lineage SHA-256."""

        return {
            "kind": "pip_preference_capture",
            "source_kind": self.source_kind,
            "source_id": self.source_id,
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
        }


def default_preferences_dir(datasets_dir: Path) -> Path:
    """Private directory holding captured preference-pair datasets."""

    return Path(datasets_dir).expanduser() / PREFERENCES_SUBDIR


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _clean_text(value: Any, label: str, *, max_chars: int = 8_000) -> str:
    if not isinstance(value, str):
        raise PreferenceCaptureError(f"{label} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise PreferenceCaptureError(f"{label} must be a non-empty string")
    if len(cleaned) > max_chars:
        raise PreferenceCaptureError(
            f"{label} is {len(cleaned)} characters which exceeds the {max_chars} "
            "character preference-pair limit; silent truncation is forbidden"
        )
    return cleaned


def normalize_preference_capture(raw: Mapping[str, Any]) -> PreferenceCapture:
    """Validate one request/JSONL record into a :class:`PreferenceCapture`."""

    if not isinstance(raw, Mapping):
        raise PreferenceCaptureError("each preference pair must be a JSON object")
    prompt = _clean_text(raw.get("prompt"), "prompt")
    chosen = _clean_text(raw.get("chosen"), "chosen")
    rejected = _clean_text(raw.get("rejected"), "rejected")
    if chosen == rejected:
        raise PreferenceCaptureError(
            "chosen and rejected responses are identical (empty preference signal)"
        )
    source_kind_raw = raw.get("source_kind") or "manual"
    source_kind = str(source_kind_raw).strip().lower()
    if source_kind not in _SOURCE_KINDS:
        raise PreferenceCaptureError(
            f"unsupported source_kind {source_kind_raw!r}; expected one of "
            f"{sorted(_SOURCE_KINDS)}"
        )
    source_id = str(raw.get("source_id") or "").strip()[:200]
    template_family = str(raw.get("template_family") or "").strip()[:160]
    task_id_raw = raw.get("task_id")
    task_id = (
        str(task_id_raw).strip()[:120]
        if isinstance(task_id_raw, str) and task_id_raw.strip()
        else None
    )
    pair_id_raw = raw.get("pair_id")
    pair_id = (
        _validate_safe_id(str(pair_id_raw), "pair_id")
        if isinstance(pair_id_raw, str) and pair_id_raw.strip()
        else None
    )
    return PreferenceCapture(
        prompt=prompt,
        chosen=chosen,
        rejected=rejected,
        source_kind=source_kind,
        source_id=source_id,
        template_family=template_family,
        task_id=task_id,
        held_out=bool(raw.get("held_out", False)),
        notes=str(raw.get("notes") or "").strip()[:800],
        pair_id=pair_id,
    )


def load_preference_captures_from_path(
    raw_path: str | Path,
    *,
    source_kind: str = "import_jsonl",
    held_out: bool = False,
) -> list[PreferenceCapture]:
    """Read preference captures from a local JSONL file (one object per line)."""

    resolved = validate_dataset_import_path(raw_path)
    captures: list[PreferenceCapture] = []
    for line_no, raw_line in enumerate(
        resolved.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PreferenceCaptureError(
                f"invalid JSON on line {line_no} of {resolved.name}: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise PreferenceCaptureError(
                f"line {line_no} of {resolved.name} must be a JSON object"
            )
        merged = dict(decoded)
        merged.setdefault("source_kind", source_kind)
        merged.setdefault("source_id", f"{resolved.name}:L{line_no}")
        if held_out:
            merged["held_out"] = True
        try:
            captures.append(normalize_preference_capture(merged))
        except PreferenceCaptureError as exc:
            raise PreferenceCaptureError(
                f"line {line_no} of {resolved.name}: {exc}"
            ) from exc
    if not captures:
        raise PreferenceCaptureError(
            f"JSONL file {resolved.name!r} contained no preference pairs"
        )
    return captures


def _default_template_family(capture: PreferenceCapture) -> str:
    """Derive a stable split key when the caller supplied none.

    The split firewall treats ``template_family`` as the *prompt template*
    identity so a same-template/different-seed held-out leak is caught even when
    the exact content hash differs. A single constant per source kind would make
    every capture collide with every held-out pair, so the default family is
    keyed on the normalized prompt: two captures of the same prompt share a
    family (and a held-out/train overlap is correctly refused), while unrelated
    prompts stay independent.
    """

    if capture.template_family:
        return capture.template_family
    digest = _sha256_text(_normalize_text(capture.prompt).lower())[:16]
    return f"pip_{capture.source_kind}_{digest}"


def _scrub_capture(capture: PreferenceCapture) -> tuple[PreferenceCapture, ScrubReport]:
    report = ScrubReport.empty()
    scrubbed: dict[str, str] = {}
    for name in ("prompt", "chosen", "rejected"):
        text, item_report = scrub_text(getattr(capture, name))
        report = report.merged(item_report)
        scrubbed[name] = text
    if scrubbed["chosen"].strip() == scrubbed["rejected"].strip():
        raise PreferenceCaptureError(
            "redaction collapsed chosen and rejected into identical text; "
            "the pair carries no preference signal after secret removal"
        )
    return (
        PreferenceCapture(
            prompt=scrubbed["prompt"],
            chosen=scrubbed["chosen"],
            rejected=scrubbed["rejected"],
            source_kind=capture.source_kind,
            source_id=capture.source_id,
            template_family=capture.template_family,
            task_id=capture.task_id,
            held_out=capture.held_out,
            notes=capture.notes,
            pair_id=capture.pair_id,
        ),
        report,
    )


def _pair_example(capture: PreferenceCapture, pair_id: str) -> PreferencePairExample:
    return PreferencePairExample(
        pair_id=pair_id,
        prompt=capture.prompt,
        chosen=capture.chosen,
        rejected=capture.rejected,
        provenance=DatasetProvenance(
            source_kind="redacted_run_trace",
            source_id=capture.source_id or pair_id,
            task_id=capture.task_id,
            template_family=_default_template_family(capture),
            provenance_lineage=_canonical_sha256(capture.lineage_payload()),
            approved=True,
            redaction_applied=True,
            notes=capture.notes,
        ),
    )


def _capture_mask_stats(pair: PreferencePairExample) -> dict[str, Any]:
    """Exact prompt-masked / response-supervised token counts for one pair."""

    tokenized = tokenize_preference_pair(pair, max_seq_len=CAPTURE_MAX_SEQ_LEN)
    return {
        "mask_tokenizer": CAPTURE_MASK_TOKENIZER_ID,
        "prompt_tokens": int(tokenized.prompt_token_count),
        "chosen_tokens": int(tokenized.chosen.full_token_ids.shape[0]),
        "rejected_tokens": int(tokenized.rejected.full_token_ids.shape[0]),
        "chosen_supervised_tokens": int(tokenized.chosen.supervised_token_count),
        "rejected_supervised_tokens": int(tokenized.rejected.supervised_token_count),
        "prompt_masked": True,
        "chosen_rejected_distinct": True,
    }


def _record_from_pair(
    pair: PreferencePairExample,
    *,
    capture: PreferenceCapture,
    created_at_ms: int,
) -> dict[str, Any]:
    stats = _capture_mask_stats(pair)
    return {
        "pair_id": pair.pair_id,
        "prompt": pair.prompt,
        "chosen": pair.chosen,
        "rejected": pair.rejected,
        "content_sha256": pair.content_hash,
        "created_at_ms": created_at_ms,
        "held_out": bool(capture.held_out),
        "provenance": {
            **pair.provenance.model_dump(mode="json"),
            "capture_source_kind": capture.source_kind,
        },
        **stats,
    }


def _pair_from_record(record: Mapping[str, Any]) -> PreferencePairExample:
    provenance = record.get("provenance")
    if not isinstance(provenance, Mapping):
        raise PreferenceCaptureError(
            f"stored pair {record.get('pair_id')!r} is missing its provenance block"
        )
    payload = {
        key: value
        for key, value in provenance.items()
        if key != "capture_source_kind"
    }
    return PreferencePairExample(
        pair_id=str(record["pair_id"]),
        prompt=str(record["prompt"]),
        chosen=str(record["chosen"]),
        rejected=str(record["rejected"]),
        provenance=DatasetProvenance.model_validate(payload),
    )


def _read_jsonl_records(path: Path, *, required: bool = False) -> list[dict[str, Any]]:
    if not required and not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        decoded = json.loads(line)
        if isinstance(decoded, dict):
            records.append(decoded)
        elif required:
            raise ValueError(f"expected an object in {path.name}")
    return records


def _write_private_text(path: Path, body: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())


def _write_preference_split(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    body = "".join(
        json.dumps(dict(record), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for record in records
    )
    _write_private_text(path, body)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _preview_record(record: Mapping[str, Any]) -> dict[str, Any]:
    def _cut(text: Any) -> str:
        value = str(text or "")
        if len(value) > MAX_PREVIEW_CHARS:
            return value[: MAX_PREVIEW_CHARS - 1] + "…"
        return value

    provenance = record.get("provenance")
    provenance_map = provenance if isinstance(provenance, Mapping) else {}
    return {
        "pair_id": str(record.get("pair_id", "")),
        "prompt": _cut(record.get("prompt")),
        "chosen": _cut(record.get("chosen")),
        "rejected": _cut(record.get("rejected")),
        "prompt_tokens": int(record.get("prompt_tokens", 0) or 0),
        "chosen_tokens": int(record.get("chosen_tokens", 0) or 0),
        "rejected_tokens": int(record.get("rejected_tokens", 0) or 0),
        "chosen_supervised_tokens": int(record.get("chosen_supervised_tokens", 0) or 0),
        "rejected_supervised_tokens": int(
            record.get("rejected_supervised_tokens", 0) or 0
        ),
        "template_family": str(provenance_map.get("template_family", "")),
        "task_id": str(provenance_map.get("task_id") or ""),
        "lineage_sha256": str(provenance_map.get("provenance_lineage", "")),
        "source_kind": str(provenance_map.get("capture_source_kind", "manual")),
        "held_out": bool(record.get("held_out", False)),
        "firewall_passed": True,
        "chosen_rejected_distinct": True,
    }


def _held_out_leak_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Render held-out pairs as firewall records (both response sides)."""

    rendered: list[dict[str, Any]] = []
    for record in records:
        provenance = record.get("provenance")
        provenance_map = provenance if isinstance(provenance, Mapping) else {}
        base = {
            "task_id": provenance_map.get("task_id"),
            "template_family": provenance_map.get("template_family"),
            "provenance_lineage": provenance_map.get("provenance_lineage"),
        }
        for side in ("chosen", "rejected"):
            rendered.append(
                {
                    "prompt": str(record.get("prompt", "")),
                    "response": str(record.get(side, "")),
                    **{k: v for k, v in base.items() if isinstance(v, str)},
                }
            )
    return rendered


def _preference_dataset_sha256(
    train: Sequence[Mapping[str, Any]], held: Sequence[Mapping[str, Any]]
) -> str:
    def split_text(records: Sequence[Mapping[str, Any]]) -> str:
        return "".join(
            json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        )

    return _sha256_text(split_text(train) + "\n---\n" + split_text(held))


@contextlib.contextmanager
def _preference_dataset_lock(dataset_dir: Path) -> Iterator[None]:
    # Keep lock files outside dataset directories so deletion cannot invalidate a
    # held lock. Bound their number even when datasets are repeatedly deleted.
    root = dataset_dir.parent
    root.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    lock_dir = root / ".locks"
    lock_dir.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    lock_path = lock_dir / _sha256_text(dataset_dir.name.casefold())[:2]
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, PRIVATE_FILE_MODE)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _preference_manifest(dataset_dir: Path) -> dict[str, Any]:
    manifest_path = dataset_dir / PREFERENCE_MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PreferenceCaptureError(f"preference dataset not found: {dataset_dir.name}") from exc
    except (OSError, ValueError) as exc:
        raise PreferenceCaptureError(
            f"invalid preference manifest for {dataset_dir.name!r}"
        ) from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("dataset_id") != dataset_dir.name
        or manifest.get("schema_version") != PREFERENCE_DATASET_MANIFEST_SCHEMA
    ):
        raise PreferenceCaptureError(f"invalid preference manifest for {dataset_dir.name!r}")

    # Older v1 manifests store both splits directly under the dataset directory.
    if "storage_revision" in manifest:
        revision = manifest["storage_revision"]
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{32}", revision) is None:
            raise PreferenceCaptureError(f"invalid preference revision for {dataset_dir.name!r}")
        split_dir = dataset_dir / _PREFERENCE_REVISIONS_DIR / revision
    else:
        split_dir = dataset_dir
    manifest.update(
        dataset_dir=str(dataset_dir),
        pairs_path=str(split_dir / PREFERENCE_PAIRS_FILENAME),
        held_out_path=str(split_dir / PREFERENCE_HELD_OUT_FILENAME),
    )
    return manifest


def _load_preference_revision(
    dataset_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = _preference_manifest(dataset_dir)
    try:
        train = _read_jsonl_records(Path(manifest["pairs_path"]), required=True)
        held = _read_jsonl_records(Path(manifest["held_out_path"]), required=True)
    except (OSError, ValueError) as exc:
        raise PreferenceCaptureError(
            f"incomplete preference revision for {dataset_dir.name!r}"
        ) from exc
    if (
        manifest.get("firewall_passed") is not True
        or manifest.get("pair_count") != len(train)
        or manifest.get("held_out_count") != len(held)
        or manifest.get("dataset_sha256") != _preference_dataset_sha256(train, held)
    ):
        raise PreferenceCaptureError(
            f"preference revision does not match the manifest for {dataset_dir.name!r}"
        )
    return manifest, train, held


def _publish_preference_revision(
    dataset_dir: Path,
    manifest: dict[str, Any],
    train: Sequence[Mapping[str, Any]],
    held: Sequence[Mapping[str, Any]],
) -> None:
    revisions = dataset_dir / _PREFERENCE_REVISIONS_DIR
    revision = uuid.uuid4().hex
    split_dir = revisions / revision
    dataset_dir.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    revisions.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    split_dir.mkdir(mode=PRIVATE_DIR_MODE)
    pending = dataset_dir / f".manifest-{revision}.tmp"
    manifest.update(
        storage_revision=revision,
        pairs_path=str(split_dir / PREFERENCE_PAIRS_FILENAME),
        held_out_path=str(split_dir / PREFERENCE_HELD_OUT_FILENAME),
    )
    try:
        _write_preference_split(split_dir / PREFERENCE_PAIRS_FILENAME, train)
        _write_preference_split(split_dir / PREFERENCE_HELD_OUT_FILENAME, held)
        _sync_directory(split_dir)
        _sync_directory(revisions)
        _write_private_text(pending, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        pending.replace(dataset_dir / PREFERENCE_MANIFEST_FILENAME)
    except Exception:
        pending.unlink(missing_ok=True)
        shutil.rmtree(split_dir, ignore_errors=True)
        raise

    # Commit the pointer before reclaiming old data. A stopped publisher's staging
    # files are invisible to readers and are reclaimed by the next publication.
    _sync_directory(dataset_dir)
    _sync_directory(dataset_dir.parent)
    for entry in revisions.iterdir():
        if entry != split_dir:
            shutil.rmtree(entry, ignore_errors=True)
    for obsolete in (
        dataset_dir / PREFERENCE_PAIRS_FILENAME,
        dataset_dir / PREFERENCE_HELD_OUT_FILENAME,
        *dataset_dir.glob(".manifest-*.tmp"),
    ):
        obsolete.unlink(missing_ok=True)


def _manifest_payload(
    *,
    dataset_id: str,
    name: str,
    dataset_dir: Path,
    train_records: Sequence[Mapping[str, Any]],
    held_out_records: Sequence[Mapping[str, Any]],
    created_at_ms: int,
    redaction_report: ScrubReport,
    firewall_manifest_id: str,
    checked_eval_suites: Sequence[str],
    source_kinds: Sequence[str],
) -> dict[str, Any]:
    supervised = sum(
        int(rec.get("chosen_supervised_tokens", 0) or 0)
        + int(rec.get("rejected_supervised_tokens", 0) or 0)
        for rec in train_records
    )
    return {
        "schema_version": PREFERENCE_DATASET_MANIFEST_SCHEMA,
        "dataset_id": dataset_id,
        "name": name,
        "kind": "preference_dpo",
        "format": "preference_jsonl",
        "created_at_ms": created_at_ms,
        "updated_at_ms": _now_ms(),
        "dataset_sha256": _preference_dataset_sha256(train_records, held_out_records),
        "pair_count": len(train_records),
        "held_out_count": len(held_out_records),
        "total_count": len(train_records) + len(held_out_records),
        "supervised_token_count": supervised,
        "mask_tokenizer": CAPTURE_MASK_TOKENIZER_ID,
        "prompt_tokens_masked": True,
        "redaction_count": redaction_report.total,
        "redaction_by_kind": dict(redaction_report.by_kind),
        "firewall_passed": True,
        "firewall_manifest_id": firewall_manifest_id,
        "checked_eval_suites": list(checked_eval_suites),
        "held_out_excluded_from_training": True,
        "source_kinds": sorted(set(source_kinds)),
        "dataset_dir": str(dataset_dir),
        "sample_preview": [
            _preview_record(rec) for rec in train_records[:MAX_PREFERENCE_PREVIEW]
        ],
    }


def append_preference_pairs(
    *,
    preferences_dir: Path,
    datasets_dir: Path,
    captures: Sequence[PreferenceCapture],
    dataset_id: str | None = None,
    name: str | None = None,
    split_firewall: SplitFirewall | None = None,
    eval_suite_ids: Sequence[str] | None = None,
    eval_suite_path: str | Path | None = None,
) -> dict[str, Any]:
    """Append validated, redacted preference pairs to a local dataset.

    Fails closed on blank/identical/duplicate/swapped pairs, on any overlap with
    the M0·2 frozen release split or a registered held-out eval suite, and on any
    overlap with this dataset's own held-out pairs. Prompt tokens are masked
    ``0`` and response/END tokens masked ``1`` for every stored pair.
    """

    if not captures:
        raise PreferenceCaptureError("at least one preference pair is required")

    resolved_id = (
        _validate_safe_id(dataset_id, "dataset_id")
        if dataset_id
        else f"pref_{uuid.uuid4().hex[:12]}"
    )
    dataset_dir = Path(preferences_dir).expanduser() / resolved_id
    with _preference_dataset_lock(dataset_dir):
        return _append_preference_revision(
            dataset_dir,
            datasets_dir,
            captures,
            name=name,
            split_firewall=split_firewall,
            eval_suite_ids=eval_suite_ids,
            eval_suite_path=eval_suite_path,
        )


def _append_preference_revision(
    dataset_dir: Path,
    datasets_dir: Path,
    captures: Sequence[PreferenceCapture],
    *,
    name: str | None,
    split_firewall: SplitFirewall | None,
    eval_suite_ids: Sequence[str] | None,
    eval_suite_path: str | Path | None,
) -> dict[str, Any]:
    resolved_id = dataset_dir.name
    existing_manifest: dict[str, Any] = {}
    existing_train: list[dict[str, Any]] = []
    existing_held: list[dict[str, Any]] = []
    if (dataset_dir / PREFERENCE_MANIFEST_FILENAME).exists():
        existing_manifest, existing_train, existing_held = _load_preference_revision(dataset_dir)
    elif any(
        (dataset_dir / filename).exists()
        for filename in (PREFERENCE_PAIRS_FILENAME, PREFERENCE_HELD_OUT_FILENAME)
    ):
        raise PreferenceCaptureError(f"incomplete legacy preference dataset {resolved_id!r}")
    created_at_ms = int(existing_manifest.get("created_at_ms") or _now_ms())

    total_report = ScrubReport.empty()
    previous_total = int(existing_manifest.get("redaction_count") or 0)
    previous_by_kind = existing_manifest.get("redaction_by_kind")
    if isinstance(previous_by_kind, Mapping) and previous_total:
        total_report = total_report.merged(
            ScrubReport(
                total=previous_total,
                by_kind={str(k): int(v) for k, v in previous_by_kind.items()},
            )
        )

    used_ids = {str(rec.get("pair_id")) for rec in (*existing_train, *existing_held)}
    new_train: list[dict[str, Any]] = []
    new_held: list[dict[str, Any]] = []
    source_kinds: list[str] = [
        str(k) for k in (existing_manifest.get("source_kinds") or [])
    ]
    now_ms = _now_ms()

    for index, raw_capture in enumerate(captures):
        scrubbed, report = _scrub_capture(raw_capture)
        total_report = total_report.merged(report)
        pair_id = scrubbed.pair_id or f"{resolved_id}-{uuid.uuid4().hex[:10]}"
        if pair_id in used_ids:
            raise PreferenceCaptureError(
                f"preference pair id {pair_id!r} already exists in dataset {resolved_id!r}"
            )
        used_ids.add(pair_id)
        try:
            pair = _pair_example(scrubbed, pair_id)
        except Exception as exc:  # pydantic validation of the public contract
            raise PreferenceCaptureError(
                f"preference pair {index} is invalid: {exc}"
            ) from exc
        record = _record_from_pair(pair, capture=scrubbed, created_at_ms=now_ms)
        source_kinds.append(scrubbed.source_kind)
        if scrubbed.held_out:
            new_held.append(record)
        else:
            new_train.append(record)

    merged_train = [*existing_train, *new_train]
    merged_held = [*existing_held, *new_held]
    if not merged_train and not merged_held:
        raise PreferenceCaptureError("preference dataset would contain zero pairs")

    # 1. Zero-leakage check of the training pairs against this dataset's own
    #    held-out pairs plus every registered held-out eval suite. Runs first so
    #    a held-out example re-submitted for training fails as leakage (409)
    #    rather than as a generic duplicate.
    leak_firewall = _build_firewall(
        Path(datasets_dir).expanduser(),
        split_firewall=split_firewall,
        eval_suite_ids=eval_suite_ids,
        eval_suite_path=eval_suite_path,
        held_out_records=_held_out_leak_records(merged_held),
    )
    leak_firewall.validate_records(
        [
            (
                str(record["pair_id"]),
                {
                    "prompt": str(record["prompt"]),
                    "response": str(record[side]),
                    "task_id": (record.get("provenance") or {}).get("task_id"),
                    "template_family": (record.get("provenance") or {}).get(
                        "template_family"
                    ),
                    "provenance_lineage": (record.get("provenance") or {}).get(
                        "provenance_lineage"
                    ),
                },
            )
            for record in merged_train
            for side in ("chosen", "rejected")
        ]
    )

    # 2. Structural checks (blank / identical / duplicate / swapped pairs) plus
    #    the M0·2 frozen-split firewall over every stored pair.
    all_pairs = [
        _pair_from_record(record) for record in (*merged_train, *merged_held)
    ]
    audit_report = validate_preference_pairs(all_pairs, firewall=split_firewall)

    resolved_name = (
        (name or "").strip()
        or str(existing_manifest.get("name") or "")
        or f"Preference pairs ({resolved_id})"
    )
    manifest = _manifest_payload(
        dataset_id=resolved_id,
        name=resolved_name,
        dataset_dir=dataset_dir,
        train_records=merged_train,
        held_out_records=merged_held,
        created_at_ms=created_at_ms,
        redaction_report=total_report,
        firewall_manifest_id=audit_report.frozen_split_manifest_id,
        checked_eval_suites=leak_firewall.checked_eval_suites,
        source_kinds=source_kinds,
    )
    manifest["appended_pair_ids"] = [str(rec["pair_id"]) for rec in new_train]
    manifest["appended_held_out_pair_ids"] = [str(rec["pair_id"]) for rec in new_held]
    _publish_preference_revision(dataset_dir, manifest, merged_train, merged_held)
    return manifest


def list_preference_datasets(preferences_dir: Path) -> list[dict[str, Any]]:
    """List captured preference datasets, newest first."""

    root = Path(preferences_dir).expanduser()
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        try:
            found.append(get_preference_dataset(root, entry.name))
        except DatasetCurationError:
            continue
    found.sort(
        key=lambda item: (
            -int(item.get("updated_at_ms") or item.get("created_at_ms") or 0),
            str(item.get("dataset_id")),
        )
    )
    return found


def get_preference_dataset(preferences_dir: Path, dataset_id: str) -> dict[str, Any]:
    """Load one preference dataset manifest by id."""

    safe_id = _validate_safe_id(dataset_id, "dataset_id")
    dataset_dir = Path(preferences_dir).expanduser() / safe_id
    with _preference_dataset_lock(dataset_dir):
        return _preference_manifest(dataset_dir)


def get_preference_dataset_detail(preferences_dir: Path, dataset_id: str) -> dict[str, Any]:
    dataset_dir = Path(preferences_dir).expanduser() / _validate_safe_id(dataset_id, "dataset_id")
    with _preference_dataset_lock(dataset_dir):
        manifest, train, held = _load_preference_revision(dataset_dir)
        return {**manifest, "pairs": train, "held_out_pairs": held}


def snapshot_preference_dataset(
    preferences_dir: Path, dataset_id: str, destination: Path
) -> dict[str, Any]:
    """Write both verified splits to a private directory owned by one job."""

    dataset_dir = Path(preferences_dir).expanduser() / _validate_safe_id(dataset_id, "dataset_id")
    with _preference_dataset_lock(dataset_dir):
        manifest, train, held = _load_preference_revision(dataset_dir)
    if not train:
        raise PreferenceCaptureError(f"preference dataset {dataset_id!r} has zero trainable pairs")
    # These records belong to one validated generation. Later appends/deletion
    # can proceed while the copy is written in the job's private directory.
    _write_preference_split(destination / PREFERENCE_PAIRS_FILENAME, train)
    _write_preference_split(destination / PREFERENCE_HELD_OUT_FILENAME, held)
    return manifest


def read_preference_pair_records(
    dataset_dir: Path, *, held_out: bool = False
) -> list[dict[str, Any]]:
    """Read the stored training (or held-out) pair records of a dataset."""

    dataset_dir = Path(dataset_dir).expanduser()
    detail = get_preference_dataset_detail(dataset_dir.parent, dataset_dir.name)
    records: list[dict[str, Any]] = detail["held_out_pairs" if held_out else "pairs"]
    return records


def delete_preference_dataset(preferences_dir: Path, dataset_id: str) -> dict[str, Any]:
    """Delete one captured preference dataset directory."""

    safe_id = _validate_safe_id(dataset_id, "dataset_id")
    target = Path(preferences_dir).expanduser() / safe_id
    with _preference_dataset_lock(target):
        if not (target / PREFERENCE_MANIFEST_FILENAME).is_file():
            raise PreferenceCaptureError(f"preference dataset not found: {dataset_id}")
        shutil.rmtree(target)
    return {"deleted": safe_id, "dataset_id": safe_id, "dataset_dir": str(target)}


# MARK: - DPO hyperparameters


class MlxDpoConfig(MlxLoraConfig):
    """Validated hyperparameters for real MLX LoRA DPO fine-tuning."""

    beta: float = Field(default=0.1, gt=0.0, le=10.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, le=0.49)
    sft_weight: float = Field(default=0.0, ge=0.0, le=10.0)
    reference_mode: Literal["adapter_off", "precache"] = "adapter_off"
    kl_estimator: Literal[
        "none", "schulman_k1_nats", "schulman_k3_nats"
    ] = KL_ESTIMATOR_SCHULMAN_K3
    verify_reference: bool = False
    max_prompt_length: int = Field(default=512, ge=8, le=32_768)
    # A preference pair carries a prompt plus a full response on both sides, so
    # the DPO default sequence budget is wider than plain SFT LoRA's 512 and
    # leaves room above the default ``max_prompt_length``.
    max_seq_length: int = Field(default=1_024, ge=16, le=32_768)

    @model_validator(mode="before")
    @classmethod
    def _accept_dpo_float_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        for float_field in ("beta", "label_smoothing", "sft_weight"):
            value = merged.get(float_field)
            if isinstance(value, int) and not isinstance(value, bool):
                merged[float_field] = float(value)
        return merged

    @model_validator(mode="after")
    def _prompt_fits_sequence(self) -> MlxDpoConfig:
        if self.max_prompt_length >= self.max_seq_length:
            raise ValueError(
                "max_prompt_length must be smaller than max_seq_length so every "
                "preference pair keeps at least one supervised response token"
            )
        return self


def estimate_dpo_training_memory_bytes(
    *,
    config: MlxDpoConfig,
    weight_bytes: int,
) -> int:
    """Estimate steady-state unified memory for shared-base DPO.

    Only one copy of the base weights is ever resident: the frozen reference is
    the same tensors with every LoRA scale set to ``0.0``. The extra budget over
    plain LoRA covers the doubled (chosen + rejected) batch and the reference
    forward's activations. The daemon adds the temporary standalone checkpoint
    separately when reference parity verification is enabled.
    """

    if weight_bytes <= 0:
        raise ValueError("weight_bytes must be positive")
    activation_overhead = int(1.5 * GIB) if config.grad_checkpoint else int(3.25 * GIB)
    # chosen + rejected rows are forwarded together, and the reference pass adds
    # one more forward's worth of activations in adapter_off mode.
    reference_factor = 2 if config.reference_mode == "adapter_off" else 1
    seq_activation = (
        2 * reference_factor * config.batch_size * config.max_seq_length * 512
    )
    lora_state_overhead = max(96 * MIB, config.lora_rank * 6 * MIB)
    return (
        math.ceil(weight_bytes * 1.25)
        + activation_overhead
        + seq_activation
        + lora_state_overhead
    )


# MARK: - Tokenization with exact prompt masking


@dataclass(frozen=True)
class TokenizedDpoPair:
    """One preference pair tokenized for MLX with exact response-only masks."""

    pair_id: str
    prompt_token_count: int
    chosen_input_ids: list[int]
    chosen_target_ids: list[int]
    chosen_mask: list[bool]
    rejected_input_ids: list[int]
    rejected_target_ids: list[int]
    rejected_mask: list[bool]

    @property
    def chosen_supervised_tokens(self) -> int:
        return sum(1 for flag in self.chosen_mask if flag)

    @property
    def rejected_supervised_tokens(self) -> int:
        return sum(1 for flag in self.rejected_mask if flag)

    def to_stats(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "prompt_tokens": self.prompt_token_count,
            "chosen_tokens": len(self.chosen_input_ids) + 1,
            "rejected_tokens": len(self.rejected_input_ids) + 1,
            "chosen_supervised_tokens": self.chosen_supervised_tokens,
            "rejected_supervised_tokens": self.rejected_supervised_tokens,
            "prompt_masked": True,
        }


def _encode_side(
    tokenizer: Any,
    *,
    prompt_ids: Sequence[int],
    response: str,
    max_seq_length: int,
    eos_id: int | None,
) -> tuple[list[int], list[int], list[bool]]:
    response_ids = [int(tok) for tok in tokenizer.encode(response)]
    if not response_ids:
        raise DPOValidationError("response tokenized to zero tokens")
    full = [*(int(t) for t in prompt_ids), *response_ids]
    if eos_id is not None and full[-1] != eos_id:
        full.append(eos_id)
    if len(full) > max_seq_length:
        full = full[:max_seq_length]
    if len(full) <= len(prompt_ids) + 1:
        raise DPOValidationError(
            "preference pair leaves no supervised response token after truncation "
            f"to max_seq_length={max_seq_length}"
        )
    prompt_len = len(prompt_ids)
    input_ids = full[:-1]
    target_ids = full[1:]
    # ``loss_mask[j]`` supervises ``target_ids[j] == full[j + 1]``. The prompt
    # (including the assistant generation marker) occupies ``full[:prompt_len]``,
    # so the first supervised target is ``full[prompt_len]`` at ``j == prompt_len - 1``
    # and prompt targets stay masked 0. This matches the next-token shift used by
    # ``dpo/pairs.py`` and ``mlx_lora._sft_loss``.
    mask = [index + 1 >= prompt_len for index in range(len(target_ids))]
    if any(mask[: max(0, prompt_len - 1)]):
        raise DPOValidationError("supervised mask leaked into prompt positions")
    if not any(mask):
        raise DPOValidationError("preference pair has zero supervised tokens")
    return input_ids, target_ids, mask


def tokenize_preference_records_for_mlx(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_length: int,
    max_prompt_length: int,
) -> list[TokenizedDpoPair]:
    """Tokenize stored preference records with the live MLX chat tokenizer.

    Prompt tokens (including the assistant generation marker) are masked ``0``
    and response/EOS target tokens masked ``1``, exactly as
    :func:`pip_workbenches.training.methods.dpo.pairs.tokenize_preference_pair`
    does for the NumPy reference backend.
    """

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else None
    tokenized: list[TokenizedDpoPair] = []
    for record in records:
        pair_id = str(record.get("pair_id") or f"pair-{len(tokenized)}")
        prompt = str(record.get("prompt", ""))
        prompt_text = _render_messages_for_sft(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )
        prompt_ids = [int(tok) for tok in tokenizer.encode(prompt_text)]
        if len(prompt_ids) > max_prompt_length:
            # Keep the tail of an over-long prompt; never silently drop response.
            prompt_ids = prompt_ids[-max_prompt_length:]
        if not prompt_ids:
            raise DPOValidationError(f"pair {pair_id!r} prompt tokenized to zero tokens")
        chosen_in, chosen_tgt, chosen_mask = _encode_side(
            tokenizer,
            prompt_ids=prompt_ids,
            response=str(record.get("chosen", "")),
            max_seq_length=max_seq_length,
            eos_id=eos_id,
        )
        rejected_in, rejected_tgt, rejected_mask = _encode_side(
            tokenizer,
            prompt_ids=prompt_ids,
            response=str(record.get("rejected", "")),
            max_seq_length=max_seq_length,
            eos_id=eos_id,
        )
        if chosen_in == rejected_in and chosen_tgt == rejected_tgt:
            raise DPOValidationError(
                f"pair {pair_id!r} chosen and rejected tokenize identically "
                "(empty preference signal)"
            )
        tokenized.append(
            TokenizedDpoPair(
                pair_id=pair_id,
                prompt_token_count=len(prompt_ids),
                chosen_input_ids=chosen_in,
                chosen_target_ids=chosen_tgt,
                chosen_mask=chosen_mask,
                rejected_input_ids=rejected_in,
                rejected_target_ids=rejected_tgt,
                rejected_mask=rejected_mask,
            )
        )
    if not tokenized:
        raise DPOValidationError("preference dataset yielded zero tokenizable pairs")
    return tokenized


def _collate_dpo_rows(
    pairs: Sequence[TokenizedDpoPair],
    *,
    pad_token_id: int,
    mx: Any,
) -> tuple[Any, Any, Any, int]:
    """Right-pad chosen rows then rejected rows into one combined MLX batch."""

    rows: list[tuple[list[int], list[int], list[bool]]] = [
        (p.chosen_input_ids, p.chosen_target_ids, p.chosen_mask) for p in pairs
    ] + [(p.rejected_input_ids, p.rejected_target_ids, p.rejected_mask) for p in pairs]
    width = max(len(ids) for ids, _t, _m in rows)
    inputs = [ids + [pad_token_id] * (width - len(ids)) for ids, _t, _m in rows]
    targets = [tgt + [pad_token_id] * (width - len(tgt)) for _i, tgt, _m in rows]
    masks = [
        [1.0 if flag else 0.0 for flag in mask] + [0.0] * (width - len(mask))
        for _i, _t, mask in rows
    ]
    return (
        mx.array(inputs, dtype=mx.int32),
        mx.array(targets, dtype=mx.int32),
        mx.array(masks, dtype=mx.float32),
        len(pairs),
    )


# MARK: - Shared-base reference (LoRA scale 0.0)


def collect_lora_modules(model: Any) -> list[Any]:
    """Every injected LoRA module that exposes a numeric ``scale``."""

    found: list[Any] = []
    for _name, module in model.named_modules():
        if (
            hasattr(module, "lora_a")
            and hasattr(module, "scale")
            and isinstance(module.scale, (int, float))
            and not isinstance(module.scale, bool)
        ):
            found.append(module)
    return found


@contextlib.contextmanager
def adapter_off(model: Any) -> Iterator[int]:
    """Temporarily scale every LoRA module to ``0.0`` (the frozen reference).

    Yields the number of modules that were toggled. The original scales are
    always restored, so the policy adapter is untouched by the reference pass.
    """

    modules = collect_lora_modules(model)
    originals = [float(module.scale) for module in modules]
    for module in modules:
        module.scale = 0.0
    try:
        yield len(modules)
    finally:
        for module, original in zip(modules, originals, strict=True):
            module.scale = original


def _sequence_and_token_logprobs(
    model: Any,
    inputs: Any,
    targets: Any,
    mask: Any,
    *,
    mx: Any,
) -> tuple[Any, Any]:
    """Return ``(sequence_logprob_sums, per_token_logprobs)`` in float32 nats."""

    logits = model(inputs).astype(mx.float32)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    gathered = mx.take_along_axis(
        log_probs, targets.astype(mx.int32)[..., None], axis=-1
    ).squeeze(-1)
    token_logprobs = gathered * mask
    return token_logprobs.sum(axis=-1), token_logprobs


def compute_reference_logprobs(
    model: Any,
    inputs: Any,
    targets: Any,
    mask: Any,
    *,
    mx: Any,
) -> tuple[Any, Any]:
    """Frozen reference log-probabilities from the shared base (adapter off)."""

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with adapter_off(model):
            seq_lp, token_lp = _sequence_and_token_logprobs(
                model, inputs, targets, mask, mx=mx
            )
            mx.eval(seq_lp, token_lp)
    finally:
        if was_training:
            model.train()
    return mx.stop_gradient(seq_lp), mx.stop_gradient(token_lp)


@dataclass(frozen=True)
class ReferenceParityResult:
    """Adapter-off reference vs a standalone frozen base forward pass."""

    mode: str
    pair_count: int
    row_count: int
    max_abs_error: float
    mean_abs_error: float
    tolerance: float
    lora_modules_toggled: int

    @property
    def within_tolerance(self) -> bool:
        return self.max_abs_error <= self.tolerance

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "pair_count": self.pair_count,
            "row_count": self.row_count,
            "max_abs_error": self.max_abs_error,
            "mean_abs_error": self.mean_abs_error,
            "tolerance": self.tolerance,
            "within_tolerance": self.within_tolerance,
            "lora_modules_toggled": self.lora_modules_toggled,
            "units": DPO_LOGPROB_UNITS,
            "axes": list(DPO_LOGPROB_AXES),
        }


def verify_reference_against_standalone_base(
    *,
    model: Any,
    model_path: Path,
    inputs: Any,
    targets: Any,
    mask: Any,
    reference_logprobs: Any,
    mode: str,
    pair_count: int,
    mx: Any,
    tolerance: float = REFERENCE_LOGPROB_TOLERANCE,
) -> ReferenceParityResult:
    """Compare shared-base reference log-probs with a standalone base forward.

    A second, adapter-free copy of the base checkpoint is loaded only for this
    check and released immediately afterwards.
    """

    mlx_lm = importlib.import_module("mlx_lm")
    standalone: Any = None
    try:
        loaded = mlx_lm.load(str(model_path))
        standalone = loaded[0]
        standalone.freeze()
        standalone.eval()
        base_seq, _base_tokens = _sequence_and_token_logprobs(
            standalone, inputs, targets, mask, mx=mx
        )
        mx.eval(base_seq)
        reference = np.asarray(reference_logprobs.tolist(), dtype=np.float64)
        baseline = np.asarray(base_seq.tolist(), dtype=np.float64)
        errors = np.abs(reference - baseline)
        return ReferenceParityResult(
            mode=mode,
            pair_count=pair_count,
            row_count=int(errors.size),
            max_abs_error=float(np.max(errors)) if errors.size else 0.0,
            mean_abs_error=float(np.mean(errors)) if errors.size else 0.0,
            tolerance=float(tolerance),
            lora_modules_toggled=len(collect_lora_modules(model)),
        )
    finally:
        standalone = None
        gc.collect()
        if hasattr(mx, "clear_cache"):
            with contextlib.suppress(Exception):
                mx.clear_cache()


# MARK: - Exact DPO objective in MLX


def dpo_loss_terms(
    *,
    policy_chosen: FloatArray,
    policy_rejected: FloatArray,
    reference_chosen: FloatArray,
    reference_rejected: FloatArray,
    beta: float,
    pair_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Exact DPO loss / implicit rewards for already-evaluated log-probs.

    Delegates to :func:`compute_dpo_loss_from_logprobs` so the reported numbers
    come from the same audited implementation the NumPy reference trainer uses.
    """

    result = compute_dpo_loss_from_logprobs(
        policy_chosen,
        policy_rejected,
        reference_chosen,
        reference_rejected,
        beta=beta,
        pair_ids=pair_ids,
    )
    return {
        "dpo_loss": result.mean_loss,
        "chosen_reward": float(np.mean(result.chosen_implicit_rewards)),
        "rejected_reward": float(np.mean(result.rejected_implicit_rewards)),
        "reward_margin": float(np.mean(result.margins)),
        "win_accuracy": result.accuracy,
        "beta": result.beta,
        "beta_is_measured_kl": DPO_BETA_IS_MEASURED_KL,
    }


def _mlx_dpo_loss_fn(
    mx: Any,
) -> Callable[..., tuple[Any, ...]]:
    """Build the differentiable MLX DPO loss closure."""

    def _loss(
        model: Any,
        inputs: Any,
        targets: Any,
        mask: Any,
        ref_chosen: Any,
        ref_rejected: Any,
        n_pairs: int,
        beta: float,
        label_smoothing: float,
        sft_weight: float,
    ) -> tuple[Any, Any, Any, Any, Any]:
        seq_lp, token_lp = _sequence_and_token_logprobs(
            model, inputs, targets, mask, mx=mx
        )
        policy_chosen = seq_lp[:n_pairs]
        policy_rejected = seq_lp[n_pairs:]
        chosen_reward = beta * (policy_chosen - ref_chosen)
        rejected_reward = beta * (policy_rejected - ref_rejected)
        margins = chosen_reward - rejected_reward
        # -log sigmoid(m) == logaddexp(0, -m), evaluated stably.
        neg_log_sigmoid = mx.logaddexp(mx.zeros_like(margins), -margins)
        if label_smoothing > 0.0:
            neg_log_sigmoid_flipped = mx.logaddexp(mx.zeros_like(margins), margins)
            losses = (
                (1.0 - label_smoothing) * neg_log_sigmoid
                + label_smoothing * neg_log_sigmoid_flipped
            )
        else:
            losses = neg_log_sigmoid
        loss = losses.mean()
        if sft_weight > 0.0:
            chosen_tokens = mx.maximum(mask[:n_pairs].sum(), mx.array(1.0))
            sft_nll = -(policy_chosen.sum() / chosen_tokens)
            loss = loss + sft_weight * sft_nll
        return loss, chosen_reward, rejected_reward, margins, token_lp

    return _loss


def _kl_from_token_logprobs(
    policy_token_logprobs: Any,
    reference_token_logprobs: Any,
    mask: Any,
    *,
    estimator: str,
) -> DPOKLReport:
    """Measured token-level KL with an explicit estimator name and nats units."""

    if estimator == KL_ESTIMATOR_NONE:
        return DPOKLReport.absent(DPO_KL_ABSENT_REASON)
    policy = np.asarray(policy_token_logprobs.tolist(), dtype=np.float64)
    reference = np.asarray(reference_token_logprobs.tolist(), dtype=np.float64)
    mask_arr = np.asarray(mask.tolist(), dtype=np.float64) > 0.5
    delta = (policy - reference)[mask_arr]
    if delta.size == 0:
        return DPOKLReport.absent(
            "KL divergence was not computed: the batch selected zero supervised tokens"
        )
    value = compute_token_kl_estimator(delta, estimator=estimator)
    return DPOKLReport.measured_value(estimator=estimator, value_nats=value)


# MARK: - Training context


@dataclass
class DpoTrainingContext:
    """Parameters passed into the real or reference DPO runners."""

    config: MlxDpoConfig
    pairs_path: Path
    adapters_dir: Path
    adapter_id: str
    adapter_name: str = ""
    dataset_id: str | None = None
    dataset_sha256: str | None = None
    held_out_path: Path | None = None
    resolved_model_path: Path | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)


def _load_training_records(ctx: DpoTrainingContext) -> list[dict[str, Any]]:
    verified = ctx.dataset_sha256 is not None
    if verified and ctx.held_out_path is None:
        raise PreferenceCaptureError("verified DPO inputs require both preference splits")
    try:
        records = _read_jsonl_records(ctx.pairs_path, required=verified)
        held_out = (
            _read_jsonl_records(ctx.held_out_path, required=verified)
            if ctx.held_out_path is not None
            else []
        )
    except (OSError, ValueError) as exc:
        raise PreferenceCaptureError("DPO could not read the preference splits") from exc
    if verified and ctx.dataset_sha256 != _preference_dataset_sha256(records, held_out):
        raise PreferenceCaptureError("DPO inputs do not match the validated preference revision")
    if not records:
        raise PreferenceCaptureError(
            f"preference pairs file is empty: {str(ctx.pairs_path)!r}"
        )
    held_out_ids = {str(rec.get("pair_id")) for rec in held_out}
    kept = [
        rec
        for rec in records
        if not bool(rec.get("held_out", False))
        and str(rec.get("pair_id")) not in held_out_ids
    ]
    if len(kept) != len(records):
        raise PreferenceCaptureError(
            "held-out preference pairs are present in the training split; "
            "refusing to train on held-out examples"
        )
    return kept


def _objective_metadata(cfg: MlxDpoConfig) -> dict[str, Any]:
    return {
        "objective_name": DPO_OBJECTIVE_NAME,
        "objective_expression": DPO_OBJECTIVE_EXPRESSION,
        "loss_definition": DPO_LOSS_DEFINITION,
        "beta": cfg.beta,
        "beta_notice": DPO_BETA_NOTICE,
        "beta_is_measured_kl": DPO_BETA_IS_MEASURED_KL,
        "label_smoothing": cfg.label_smoothing,
        "sft_weight": cfg.sft_weight,
        "reference_mode": cfg.reference_mode,
        "reference_frozen": True,
        "reference_updated_by_optimizer": False,
        "shared_base_weights": True,
        "kl_estimator": cfg.kl_estimator,
        "logprob_axes": list(DPO_LOGPROB_AXES),
        "logprob_units": DPO_LOGPROB_UNITS,
        "api_version": DPO_API_VERSION,
    }


def _dpo_adapter_manifest(
    *,
    ctx: DpoTrainingContext,
    cfg: MlxDpoConfig,
    adapter_dir: Path,
    weights_path: Path,
    resolved_keys: Sequence[str],
    effective_layers: int,
    trainable_param_count: int,
    total_param_count: int,
    steps_completed: int,
    metrics: Mapping[str, Any],
    peak_memory_gb: float,
    provenance: str,
    reference_check: Mapping[str, Any] | None,
) -> dict[str, Any]:
    now = _now_ms()
    base_name = Path(cfg.base_model).name
    return {
        "schema_version": LORA_ADAPTER_MANIFEST_SCHEMA,
        "adapter_id": ctx.adapter_id,
        "name": ctx.adapter_name or f"{base_name}-dpo-{ctx.adapter_id[-6:]}",
        "base_model": cfg.base_model,
        "base_model_path": (
            str(ctx.resolved_model_path) if ctx.resolved_model_path else cfg.base_model
        ),
        "dataset_id": ctx.dataset_id,
        "dataset_sha256": ctx.dataset_sha256,
        "created_at_ms": now,
        "updated_at_ms": now,
        "provenance": provenance,
        "status": "completed",
        "method": DPO_METHOD_LABEL,
        "hyperparameters": cfg.model_dump(mode="json"),
        "objective": _objective_metadata(cfg),
        "resolved_lora_keys": list(resolved_keys),
        "effective_layers": effective_layers,
        "trainable_parameters": trainable_param_count,
        "total_parameters": total_param_count,
        "steps_completed": steps_completed,
        "total_steps": cfg.iters,
        "peak_memory_gb": round(peak_memory_gb, 4),
        "adapter_path": str(adapter_dir),
        "weights_file": "adapters.safetensors",
        "config_file": "adapter_config.json",
        "weights_sha256": _file_sha256(weights_path),
        "base_weights_verified_untouched": True,
        "reference_check": dict(reference_check) if reference_check else None,
        **{f"final_{key}": value for key, value in metrics.items()},
    }


def _emit_pair_stats(
    emit: Callable[[str, dict[str, Any]], None],
    tokenized: Sequence[TokenizedDpoPair],
    *,
    dataset_id: str | None,
    tokenizer_id: str,
) -> None:
    emit(
        "pairs",
        {
            "dataset_id": dataset_id,
            "pair_count": len(tokenized),
            "tokenizer_id": tokenizer_id,
            "prompt_tokens_masked": True,
            "held_out_excluded_from_training": True,
            "pairs": [item.to_stats() for item in tokenized],
        },
    )


# MARK: - Real MLX DPO runner


def run_mlx_dpo_training(
    ctx: DpoTrainingContext,
    *,
    cancel_event: threading.Event,
    pause_event: threading.Event,
    emit: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute real Apple-Silicon MLX LoRA DPO training inside the MLX worker."""

    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    optim = importlib.import_module("mlx.optimizers")
    mlx_lm = importlib.import_module("mlx_lm")
    tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
    mlx_utils = importlib.import_module("mlx.utils")
    tree_flatten = mlx_utils.tree_flatten
    tree_map = mlx_utils.tree_map

    cfg = ctx.config
    if ctx.resolved_model_path is None or not ctx.resolved_model_path.is_dir():
        raise ValueError(
            f"Local MLX base model {cfg.base_model!r} was not found in local caches"
        )
    records = _load_training_records(ctx)

    base_fingerprint = _fingerprint_model_dir(ctx.resolved_model_path)
    adapter_dir = ctx.adapters_dir / ctx.adapter_id
    adapter_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    checkpoint_dir = adapter_dir / "checkpoint"

    if hasattr(mx, "reset_peak_memory"):
        with contextlib.suppress(Exception):
            mx.reset_peak_memory()
    mx.random.seed(cfg.seed)

    model: Any = None
    tokenizer: Any = None
    optimizer: Any = None
    try:
        loaded = mlx_lm.load(str(ctx.resolved_model_path))
        model, tokenizer = loaded[0], loaded[1]
        if cancel_event.is_set():
            raise TrainingCancelledError("cancelled after base model load")

        tokenized = tokenize_preference_records_for_mlx(
            records,
            tokenizer,
            max_seq_length=cfg.max_seq_length,
            max_prompt_length=cfg.max_prompt_length,
        )
        tokenizer_id = str(
            getattr(tokenizer, "name_or_path", None) or Path(cfg.base_model).name
        )
        _emit_pair_stats(
            emit, tokenized, dataset_id=ctx.dataset_id, tokenizer_id=tokenizer_id
        )

        pad_raw = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_raw, int):
            pad_token_id = int(pad_raw)
        else:
            eos_raw = getattr(tokenizer, "eos_token_id", None)
            pad_token_id = int(eos_raw) if isinstance(eos_raw, int) else 0

        model.freeze()
        effective_layers, resolved_keys = resolve_lora_keys(
            model, cfg.num_layers, cfg.target_modules
        )
        tuner_utils.linear_to_lora_layers(
            model,
            effective_layers,
            {
                "rank": cfg.lora_rank,
                "scale": cfg.lora_scale,
                "dropout": cfg.lora_dropout,
                "keys": resolved_keys,
            },
        )
        lora_module_count = len(collect_lora_modules(model))
        if lora_module_count == 0:
            raise ValueError(
                "No LoRA modules were injected; the shared-base reference toggle "
                "needs at least one adapter module to switch off."
            )

        trainable_params = dict(tree_flatten(model.trainable_parameters()))
        trainable_param_count = sum(int(v.size) for v in trainable_params.values())
        total_param_count = sum(
            int(v.size) for v in dict(tree_flatten(model.parameters())).values()
        )
        optimizer = optim.AdamW(
            learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

        batch_size = max(1, min(cfg.batch_size, len(tokenized)))
        reference_cache: dict[str, tuple[Any, Any]] = {}
        reference_check_payload: dict[str, Any] | None = None

        def _batch_for(indices: Sequence[int]) -> tuple[Any, Any, Any, int]:
            return _collate_dpo_rows(
                [tokenized[i] for i in indices], pad_token_id=pad_token_id, mx=mx
            )

        schedule: list[list[int]] = []
        order = list(range(len(tokenized)))
        cursor = 0
        rng_state = np.random.default_rng(cfg.seed)
        rng_state.shuffle(order)
        for _step in range(cfg.iters):
            chunk: list[int] = []
            while len(chunk) < batch_size:
                if cursor >= len(order):
                    rng_state.shuffle(order)
                    cursor = 0
                chunk.append(order[cursor])
                cursor += 1
            schedule.append(chunk)

        if cfg.reference_mode == "precache":
            # One adapter-off pass over the whole dataset before training starts.
            for start in range(0, len(tokenized), batch_size):
                if cancel_event.is_set():
                    raise TrainingCancelledError("cancelled while caching reference")
                indices = list(range(start, min(start + batch_size, len(tokenized))))
                inputs, targets, mask, n_pairs = _batch_for(indices)
                seq_lp, token_lp = compute_reference_logprobs(
                    model, inputs, targets, mask, mx=mx
                )
                for offset, index in enumerate(indices):
                    reference_cache[tokenized[index].pair_id] = (
                        (
                            float(seq_lp[offset].item()),
                            float(seq_lp[offset + n_pairs].item()),
                        ),
                        (
                            np.asarray(token_lp[offset].tolist(), dtype=np.float64),
                            np.asarray(
                                token_lp[offset + n_pairs].tolist(), dtype=np.float64
                            ),
                        ),
                    )
            emit(
                "reference_cache",
                {
                    "mode": "precache",
                    "pair_count": len(reference_cache),
                    "shared_base_weights": True,
                    "lora_modules_toggled": lora_module_count,
                    "units": DPO_LOGPROB_UNITS,
                },
            )

        # Resume exactly where a paused run stopped: adapter weights, optimizer
        # moments and the completed-step counter all come from the checkpoint,
        # so a resumed job never silently replays steps it already took.
        start_step = 0
        initial_margin: float | None = None
        if cfg.resume_from:
            resume_dir = Path(cfg.resume_from).expanduser().resolve()
            if not resume_dir.is_dir():
                raise TrainingResumeError(
                    f"DPO resume checkpoint not found: {cfg.resume_from!r}"
                )
            resume_weights = resume_dir / "adapters.safetensors"
            if not resume_weights.is_file():
                raise TrainingResumeError(
                    f"DPO resume checkpoint missing adapters.safetensors: "
                    f"{str(resume_dir)!r}"
                )
            model.load_weights(list(mx.load(str(resume_weights)).items()), strict=False)
            resume_opt = resume_dir / "optimizer_state.safetensors"
            if resume_opt.is_file():
                loaded_opt = mx.load(str(resume_opt))
                if loaded_opt:
                    optimizer.state = mlx_utils.tree_unflatten(list(loaded_opt.items()))
            state_file = resume_dir / "checkpoint_state.json"
            if state_file.is_file():
                state_data = json.loads(state_file.read_text(encoding="utf-8"))
                start_step = max(0, int(state_data.get("step", 0)))
                raw_initial = state_data.get("initial_reward_margin")
                if isinstance(raw_initial, (int, float)):
                    initial_margin = float(raw_initial)
            mx.eval(model.state, optimizer.state)
            emit(
                "resumed",
                {
                    "step": start_step,
                    "total_steps": cfg.iters,
                    "checkpoint_path": str(resume_dir),
                    "adapter_id": ctx.adapter_id,
                },
            )

        loss_fn = _mlx_dpo_loss_fn(mx)
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        model.train()

        steps_elapsed: list[float] = []
        peak_memory_gb = 0.0
        steps_completed = start_step
        last_metrics: dict[str, Any] = {}

        def _save_checkpoint(step_value: int) -> Path:
            saved = _save_mlx_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model=model,
                optimizer=optimizer,
                effective_layers=effective_layers,
                config=cfg,
                resolved_keys=resolved_keys,
                step=step_value,
                adapter_id=ctx.adapter_id,
                dataset_id=ctx.dataset_id,
                dataset_sha256=ctx.dataset_sha256,
                last_train_loss=(
                    float(last_metrics["dpo_loss"]) if last_metrics else None
                ),
                last_val_loss=None,
                initial_train_loss=initial_margin,
                initial_val_loss=None,
                trained_tokens=0,
            )
            # Carry the DPO-specific metrics alongside the shared LoRA state so
            # a resumed run keeps its reported starting reward margin.
            state_file = saved / "checkpoint_state.json"
            if state_file.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    state = json.loads(state_file.read_text(encoding="utf-8"))
                    if isinstance(state, dict):
                        state["method"] = DPO_METHOD_LABEL
                        state["initial_reward_margin"] = initial_margin
                        state["objective"] = _objective_metadata(cfg)
                        state.update(last_metrics)
                        state_file.write_text(
                            json.dumps(state, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        os.chmod(state_file, PRIVATE_FILE_MODE)
            return saved

        with _reversible_grad_checkpoint(model, cfg.grad_checkpoint):
            for step in range(start_step + 1, cfg.iters + 1):
                if cancel_event.is_set():
                    raise TrainingCancelledError("cancelled during DPO training loop")
                if pause_event.is_set():
                    ckpt = _save_checkpoint(steps_completed)
                    payload = {
                        "status": "paused",
                        "step": steps_completed,
                        "total_steps": cfg.iters,
                        "checkpoint_path": str(ckpt),
                        "adapter_id": ctx.adapter_id,
                        "peak_memory_gb": round(peak_memory_gb, 4),
                        **last_metrics,
                    }
                    emit("paused", payload)
                    return payload

                step_tic = time.perf_counter()
                lr = compute_learning_rate(
                    step,
                    total_steps=cfg.iters,
                    base_lr=cfg.learning_rate,
                    schedule=cfg.lr_schedule,
                    warmup_steps=cfg.warmup_steps,
                )
                optimizer.learning_rate = lr

                indices = schedule[step - 1]
                inputs, targets, mask, n_pairs = _batch_for(indices)

                if cfg.reference_mode == "precache":
                    seq_values: list[float] = []
                    token_rows: list[np.ndarray[Any, Any]] = []
                    width = int(mask.shape[1])
                    for side in (0, 1):
                        for index in indices:
                            cached = reference_cache[tokenized[index].pair_id]
                            seq_values.append(cached[0][side])
                            row = cached[1][side]
                            if row.shape[0] < width:
                                row = np.pad(row, (0, width - row.shape[0]))
                            token_rows.append(row[:width])
                    ref_seq = mx.array(seq_values, dtype=mx.float32)
                    ref_tokens = mx.array(
                        np.stack(token_rows).astype(np.float32), dtype=mx.float32
                    )
                else:
                    ref_seq, ref_tokens = compute_reference_logprobs(
                        model, inputs, targets, mask, mx=mx
                    )

                if step == 1 and cfg.verify_reference:
                    parity = verify_reference_against_standalone_base(
                        model=model,
                        model_path=ctx.resolved_model_path,
                        inputs=inputs,
                        targets=targets,
                        mask=mask,
                        reference_logprobs=ref_seq,
                        mode=cfg.reference_mode,
                        pair_count=n_pairs,
                        mx=mx,
                    )
                    reference_check_payload = parity.to_dict()
                    emit("reference_check", reference_check_payload)

                ref_chosen = ref_seq[:n_pairs]
                ref_rejected = ref_seq[n_pairs:]
                (
                    (loss_val, chosen_reward, rejected_reward, margins, token_lp),
                    grad,
                ) = loss_and_grad(
                    model,
                    inputs,
                    targets,
                    mask,
                    ref_chosen,
                    ref_rejected,
                    n_pairs,
                    cfg.beta,
                    cfg.label_smoothing,
                    cfg.sft_weight,
                )
                mx.eval(loss_val, chosen_reward, rejected_reward, margins, grad)

                grad_norm = _global_grad_norm(grad, mx, tree_flatten)
                if cfg.max_grad_norm is not None and grad_norm > cfg.max_grad_norm:
                    clip = cfg.max_grad_norm / (grad_norm + 1e-6)
                    grad = tree_map(lambda g, s=clip: g * s, grad)
                optimizer.update(model, grad)
                mx.eval(model.state, optimizer.state)

                kl_report = _kl_from_token_logprobs(
                    token_lp, ref_tokens, mask, estimator=cfg.kl_estimator
                )
                margins_np = np.asarray(margins.tolist(), dtype=np.float64)
                metrics = {
                    "dpo_loss": round(float(loss_val.item()), 6),
                    "chosen_reward": round(
                        float(np.mean(np.asarray(chosen_reward.tolist()))), 6
                    ),
                    "rejected_reward": round(
                        float(np.mean(np.asarray(rejected_reward.tolist()))), 6
                    ),
                    "reward_margin": round(float(np.mean(margins_np)), 6),
                    "win_accuracy": round(float(np.mean(margins_np > 0.0)), 6),
                    "kl_divergence": (
                        round(float(kl_report.value_nats), 8)
                        if kl_report.value_nats is not None
                        else None
                    ),
                    "kl_estimator": kl_report.estimator,
                    "kl_units": kl_report.units,
                    "kl_absent_reason": kl_report.absent_reason,
                    "grad_norm": round(grad_norm, 6),
                }
                last_metrics = dict(metrics)
                if initial_margin is None:
                    initial_margin = float(metrics["reward_margin"] or 0.0)
                steps_completed = step

                step_dur = max(1e-6, time.perf_counter() - step_tic)
                steps_elapsed.append(step_dur)
                avg = sum(steps_elapsed[-10:]) / len(steps_elapsed[-10:])
                peak_gb = round(float(mx.get_peak_memory()) / float(GIB), 4)
                active_gb = round(float(mx.get_active_memory()) / float(GIB), 4)
                peak_memory_gb = max(peak_memory_gb, peak_gb)
                emit(
                    "step",
                    {
                        "step": step,
                        "total_steps": cfg.iters,
                        "pair_count": n_pairs,
                        "pair_ids": [tokenized[i].pair_id for i in indices],
                        "learning_rate": round(lr, 8),
                        "peak_memory_gb": peak_gb,
                        "active_memory_gb": active_gb,
                        "eta_seconds": round(max(0, cfg.iters - step) * avg, 2),
                        "progress": round(min(1.0, float(step) / float(cfg.iters)), 4),
                        "beta_is_measured_kl": DPO_BETA_IS_MEASURED_KL,
                        **metrics,
                    },
                )

                if step < cfg.iters and step % cfg.checkpoint_every == 0:
                    ckpt = _save_checkpoint(step)
                    emit(
                        "checkpoint",
                        {
                            "step": step,
                            "checkpoint_path": str(ckpt),
                            "adapter_id": ctx.adapter_id,
                        },
                    )

        weights_path = adapter_dir / "adapters.safetensors"
        mx.save_safetensors(
            str(weights_path), dict(tree_flatten(model.trainable_parameters()))
        )
        os.chmod(weights_path, PRIVATE_FILE_MODE)
        _save_adapter_config(
            adapter_dir,
            effective_layers=effective_layers,
            config=cfg,
            resolved_keys=resolved_keys,
        )
        _verify_model_dir_untouched(ctx.resolved_model_path, base_fingerprint)

        manifest = _dpo_adapter_manifest(
            ctx=ctx,
            cfg=cfg,
            adapter_dir=adapter_dir,
            weights_path=weights_path,
            resolved_keys=resolved_keys,
            effective_layers=effective_layers,
            trainable_param_count=trainable_param_count,
            total_param_count=total_param_count,
            steps_completed=steps_completed,
            metrics=last_metrics,
            peak_memory_gb=peak_memory_gb,
            provenance="live_mlx",
            reference_check=reference_check_payload,
        )
        manifest["initial_reward_margin"] = initial_margin
        manifest["pair_count"] = len(tokenized)
        manifest_path = adapter_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir, ignore_errors=True)

        return {
            "status": "completed",
            "adapter_id": ctx.adapter_id,
            "adapter_path": str(adapter_dir),
            "manifest": manifest,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "pair_count": len(tokenized),
            "initial_reward_margin": initial_margin,
            "peak_memory_gb": round(peak_memory_gb, 4),
            "reference_check": reference_check_payload,
            "base_weights_verified_untouched": True,
            "provenance": "live_mlx",
            **last_metrics,
        }
    finally:
        model = None
        tokenizer = None
        optimizer = None
        gc.collect()
        if hasattr(mx, "synchronize"):
            with contextlib.suppress(Exception):
                mx.synchronize()
        if hasattr(mx, "clear_cache"):
            with contextlib.suppress(Exception):
                mx.clear_cache()


# MARK: - Deterministic NumPy reference DPO runner (fast subprocess tests)


_REFERENCE_FEATURE_DIM = 16


def _token_feature(token_id: int, position: int) -> FloatArray:
    """Deterministic unit-ish feature vector for one (token, position) pair."""

    digest = hashlib.sha256(f"{token_id}:{position}".encode()).digest()
    raw = np.frombuffer(digest[:_REFERENCE_FEATURE_DIM], dtype=np.uint8)
    return (raw.astype(np.float64) / 127.5) - 1.0


def _reference_sequence_features(
    target_ids: Sequence[int], mask: Sequence[bool]
) -> FloatArray:
    rows = [
        _token_feature(int(token), index)
        for index, (token, flag) in enumerate(zip(target_ids, mask, strict=True))
        if flag
    ]
    if not rows:
        raise DPOValidationError("sequence has zero supervised tokens")
    return np.stack(rows)


def _logsigmoid(values: FloatArray) -> FloatArray:
    return -np.logaddexp(0.0, -values)


def _reference_parity_payload(
    *,
    cfg: MlxDpoConfig,
    features: Sequence[tuple[FloatArray, FloatArray]],
    cached: Sequence[tuple[float, float, FloatArray, FloatArray]],
) -> dict[str, Any]:
    """Measure the NumPy runner's cached reference against a re-derived one.

    The analogue of loading a second, standalone copy of the frozen base
    checkpoint: the reference parameter vector is rebuilt from its seed and the
    sequence log-probabilities are recomputed, then compared with the values the
    run actually trained against. The error is measured, never assumed.
    """

    standalone = np.random.default_rng(cfg.seed).normal(
        0.0, 0.25, size=_REFERENCE_FEATURE_DIM
    )
    errors: list[float] = []
    for (chosen_x, rejected_x), entry in zip(features, cached, strict=True):
        chosen_sum = float(np.sum(_logsigmoid(chosen_x @ standalone)))
        rejected_sum = float(np.sum(_logsigmoid(rejected_x @ standalone)))
        errors.append(abs(chosen_sum - entry[0]))
        errors.append(abs(rejected_sum - entry[1]))
    error_array = np.asarray(errors, dtype=np.float64)
    max_error = float(np.max(error_array)) if error_array.size else 0.0
    return {
        "mode": cfg.reference_mode,
        "pair_count": len(features),
        "row_count": int(error_array.size),
        "max_abs_error": max_error,
        "mean_abs_error": float(np.mean(error_array)) if error_array.size else 0.0,
        "tolerance": REFERENCE_LOGPROB_TOLERANCE,
        "within_tolerance": max_error <= REFERENCE_LOGPROB_TOLERANCE,
        "lora_modules_toggled": 0,
        "units": DPO_LOGPROB_UNITS,
        "axes": list(DPO_LOGPROB_AXES),
        "note": (
            "Synthetic NumPy reference runner: the frozen reference parameter "
            "vector was re-derived from its seed and its sequence log-probabilities "
            "recomputed, then compared with the cached values this run trained "
            "against. This measures the runner's own frozen-reference invariant "
            "and is NOT evidence about a real MLX checkpoint."
        ),
    }


def run_reference_dpo_training(
    ctx: DpoTrainingContext,
    *,
    cancel_event: threading.Event,
    pause_event: threading.Event,
    emit: Callable[[str, dict[str, Any]], None],
    on_memory_update: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Deterministic NumPy DPO runner for ``--backend fake`` subprocess tests.

    The *math* is real: byte-tokenizer masks from
    :mod:`pip_workbenches.training.methods.dpo.pairs`, exact per-token
    log-probabilities ``log sigmoid(w · x_t)`` from a tiny differentiable
    parameter vector, the audited DPO objective, exact analytic gradients and
    the real Schulman KL estimators. The *model* is synthetic, so every artifact
    is labelled ``numpy_reference`` and never claims live-MLX evidence.
    """

    cfg = ctx.config
    records = _load_training_records(ctx)
    adapter_dir = ctx.adapters_dir / ctx.adapter_id
    adapter_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)

    simulated_bytes = int(ctx.extra_options.get("simulated_bytes", 384 * MIB))
    step_delay_s = float(ctx.extra_options.get("step_delay_s", 0.002))

    tokenized: list[TokenizedDpoPair] = []
    features: list[tuple[FloatArray, FloatArray]] = []
    for record in records:
        pair = _pair_from_record(record)
        encoded = tokenize_preference_pair(pair, max_seq_len=CAPTURE_MAX_SEQ_LEN)
        chosen_mask = [bool(flag) for flag in encoded.chosen.loss_mask]
        rejected_mask = [bool(flag) for flag in encoded.rejected.loss_mask]
        tokenized.append(
            TokenizedDpoPair(
                pair_id=pair.pair_id,
                prompt_token_count=encoded.prompt_token_count,
                chosen_input_ids=[int(t) for t in encoded.chosen.input_ids],
                chosen_target_ids=[int(t) for t in encoded.chosen.target_ids],
                chosen_mask=chosen_mask,
                rejected_input_ids=[int(t) for t in encoded.rejected.input_ids],
                rejected_target_ids=[int(t) for t in encoded.rejected.target_ids],
                rejected_mask=rejected_mask,
            )
        )
        features.append(
            (
                _reference_sequence_features(
                    [int(t) for t in encoded.chosen.target_ids], chosen_mask
                ),
                _reference_sequence_features(
                    [int(t) for t in encoded.rejected.target_ids], rejected_mask
                ),
            )
        )

    _emit_pair_stats(
        emit, tokenized, dataset_id=ctx.dataset_id, tokenizer_id=CAPTURE_MASK_TOKENIZER_ID
    )

    rng = np.random.default_rng(cfg.seed)
    weights = rng.normal(0.0, 0.25, size=_REFERENCE_FEATURE_DIM)
    reference_weights = weights.copy()

    def _side_logprobs(
        feature_matrix: FloatArray, params: FloatArray
    ) -> tuple[float, FloatArray]:
        scores = feature_matrix @ params
        token_logprobs = _logsigmoid(scores)
        return float(np.sum(token_logprobs)), token_logprobs

    reference_terms: list[tuple[float, float, FloatArray, FloatArray]] = []
    for chosen_x, rejected_x in features:
        chosen_sum, chosen_tokens = _side_logprobs(chosen_x, reference_weights)
        rejected_sum, rejected_tokens = _side_logprobs(rejected_x, reference_weights)
        reference_terms.append((chosen_sum, rejected_sum, chosen_tokens, rejected_tokens))
    emit(
        "reference_cache",
        {
            "mode": cfg.reference_mode,
            "pair_count": len(reference_terms),
            "shared_base_weights": True,
            "lora_modules_toggled": 0,
            "units": DPO_LOGPROB_UNITS,
        },
    )

    batch_size = max(1, min(cfg.batch_size, len(tokenized)))
    order = list(range(len(tokenized)))
    rng.shuffle(order)
    cursor = 0
    peak_gb = round(simulated_bytes / float(GIB), 4)
    start_step = 0
    initial_margin: float | None = None
    last_metrics: dict[str, Any] = {}

    if cfg.resume_from:
        resume_dir = Path(cfg.resume_from).expanduser().resolve()
        state_file = resume_dir / "checkpoint_state.json"
        if not state_file.is_file():
            raise TrainingResumeError(
                f"DPO resume checkpoint_state.json not found in {str(resume_dir)!r}"
            )
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        start_step = max(0, int(state_data.get("step", 0)))
        raw_weights = state_data.get("weights")
        if isinstance(raw_weights, list) and len(raw_weights) == _REFERENCE_FEATURE_DIM:
            weights = np.asarray([float(v) for v in raw_weights], dtype=np.float64)
        raw_initial = state_data.get("initial_reward_margin")
        if isinstance(raw_initial, (int, float)):
            initial_margin = float(raw_initial)
        # Replay the sampler cursor so a resumed run draws the exact next batch.
        for _ in range(start_step):
            for _slot in range(batch_size):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                cursor += 1
        emit(
            "resumed",
            {
                "step": start_step,
                "total_steps": cfg.iters,
                "checkpoint_path": str(resume_dir),
                "adapter_id": ctx.adapter_id,
            },
        )

    steps_completed = start_step

    def _write_checkpoint(step_value: int) -> Path:
        ckpt = adapter_dir / "checkpoint"
        ckpt.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
        _save_adapter_config(
            ckpt,
            effective_layers=max(1, cfg.num_layers),
            config=cfg,
            resolved_keys=list(cfg.target_modules),
        )
        payload = {
            "step": step_value,
            "total_steps": cfg.iters,
            "adapter_id": ctx.adapter_id,
            "base_model": cfg.base_model,
            "dataset_id": ctx.dataset_id,
            "dataset_sha256": ctx.dataset_sha256,
            "weights": [float(value) for value in weights],
            "hyperparameters": cfg.model_dump(mode="json"),
            "method": DPO_METHOD_LABEL,
            "initial_reward_margin": initial_margin,
            "saved_at_ms": _now_ms(),
            **last_metrics,
        }
        state_file = ckpt / "checkpoint_state.json"
        state_file.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(state_file, PRIVATE_FILE_MODE)
        _write_reference_adapter_weights(ckpt / "adapters.safetensors", weights)
        return ckpt

    try:
        if on_memory_update is not None:
            on_memory_update(simulated_bytes, simulated_bytes)

        for step in range(start_step + 1, cfg.iters + 1):
            if cancel_event.is_set():
                raise TrainingCancelledError("cancelled during reference DPO training")
            if pause_event.is_set():
                ckpt = _write_checkpoint(steps_completed)
                payload = {
                    "status": "paused",
                    "step": steps_completed,
                    "total_steps": cfg.iters,
                    "checkpoint_path": str(ckpt),
                    "adapter_id": ctx.adapter_id,
                    "peak_memory_gb": peak_gb,
                    **last_metrics,
                }
                emit("paused", payload)
                return payload
            if step_delay_s > 0 and cancel_event.wait(step_delay_s):
                raise TrainingCancelledError("cancelled during reference DPO step")

            batch: list[int] = []
            while len(batch) < batch_size:
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch.append(order[cursor])
                cursor += 1

            lr = compute_learning_rate(
                step,
                total_steps=cfg.iters,
                base_lr=cfg.learning_rate,
                schedule=cfg.lr_schedule,
                warmup_steps=cfg.warmup_steps,
            )

            policy_chosen: list[float] = []
            policy_rejected: list[float] = []
            deltas: list[FloatArray] = []
            grad = np.zeros(_REFERENCE_FEATURE_DIM, dtype=np.float64)
            per_pair_grads: list[tuple[FloatArray, FloatArray]] = []
            for index in batch:
                chosen_x, rejected_x = features[index]
                chosen_sum, chosen_tokens = _side_logprobs(chosen_x, weights)
                rejected_sum, rejected_tokens = _side_logprobs(rejected_x, weights)
                policy_chosen.append(chosen_sum)
                policy_rejected.append(rejected_sum)
                ref = reference_terms[index]
                deltas.append(chosen_tokens - ref[2])
                deltas.append(rejected_tokens - ref[3])
                # d/dw sum_t logsigmoid(w·x_t) = sum_t sigmoid(-(w·x_t)) x_t
                chosen_scores = chosen_x @ weights
                rejected_scores = rejected_x @ weights
                per_pair_grads.append(
                    (
                        (1.0 / (1.0 + np.exp(chosen_scores)))[:, None] * chosen_x,
                        (1.0 / (1.0 + np.exp(rejected_scores)))[:, None] * rejected_x,
                    )
                )

            objective = compute_dpo_loss_from_logprobs(
                policy_chosen,
                policy_rejected,
                [reference_terms[i][0] for i in batch],
                [reference_terms[i][1] for i in batch],
                beta=cfg.beta,
                pair_ids=tuple(tokenized[i].pair_id for i in batch),
            )
            for position, (chosen_jac, rejected_jac) in enumerate(per_pair_grads):
                grad += objective.gradient_chosen_logprob[position] * chosen_jac.sum(
                    axis=0
                )
                grad += objective.gradient_rejected_logprob[
                    position
                ] * rejected_jac.sum(axis=0)

            grad_norm = float(np.linalg.norm(grad))
            if cfg.max_grad_norm is not None and grad_norm > cfg.max_grad_norm:
                grad = grad * (cfg.max_grad_norm / (grad_norm + 1e-6))
            weights = weights - lr * grad

            kl_delta = np.concatenate(deltas) if deltas else np.zeros(0)
            if cfg.kl_estimator == KL_ESTIMATOR_NONE or kl_delta.size == 0:
                kl_report = DPOKLReport.absent(DPO_KL_ABSENT_REASON)
            else:
                kl_report = DPOKLReport.measured_value(
                    estimator=cfg.kl_estimator,
                    value_nats=compute_token_kl_estimator(
                        kl_delta, estimator=cfg.kl_estimator
                    ),
                )

            metrics = {
                "dpo_loss": round(objective.mean_loss, 6),
                "chosen_reward": round(
                    float(np.mean(objective.chosen_implicit_rewards)), 6
                ),
                "rejected_reward": round(
                    float(np.mean(objective.rejected_implicit_rewards)), 6
                ),
                "reward_margin": round(float(np.mean(objective.margins)), 6),
                "win_accuracy": round(objective.accuracy, 6),
                "kl_divergence": (
                    round(float(kl_report.value_nats), 8)
                    if kl_report.value_nats is not None
                    else None
                ),
                "kl_estimator": kl_report.estimator,
                "kl_units": kl_report.units,
                "kl_absent_reason": kl_report.absent_reason,
                "grad_norm": round(grad_norm, 6),
            }
            last_metrics = dict(metrics)
            if initial_margin is None:
                initial_margin = float(metrics["reward_margin"] or 0.0)
            steps_completed = step

            emit(
                "step",
                {
                    "step": step,
                    "total_steps": cfg.iters,
                    "pair_count": len(batch),
                    "pair_ids": [tokenized[i].pair_id for i in batch],
                    "learning_rate": round(lr, 8),
                    "peak_memory_gb": peak_gb,
                    "active_memory_gb": peak_gb,
                    "eta_seconds": round(
                        max(0, cfg.iters - step) * max(step_delay_s, 0.001), 3
                    ),
                    "progress": round(min(1.0, float(step) / float(cfg.iters)), 4),
                    "beta_is_measured_kl": DPO_BETA_IS_MEASURED_KL,
                    **metrics,
                },
            )

            if step < cfg.iters and step % cfg.checkpoint_every == 0:
                ckpt = _write_checkpoint(step)
                emit(
                    "checkpoint",
                    {
                        "step": step,
                        "checkpoint_path": str(ckpt),
                        "adapter_id": ctx.adapter_id,
                    },
                )

        weights_path = adapter_dir / "adapters.safetensors"
        _write_reference_adapter_weights(weights_path, weights)
        _save_adapter_config(
            adapter_dir,
            effective_layers=max(1, cfg.num_layers),
            config=cfg,
            resolved_keys=list(cfg.target_modules),
        )
        manifest = _dpo_adapter_manifest(
            ctx=ctx,
            cfg=cfg,
            adapter_dir=adapter_dir,
            weights_path=weights_path,
            resolved_keys=list(cfg.target_modules),
            effective_layers=max(1, cfg.num_layers),
            trainable_param_count=_REFERENCE_FEATURE_DIM,
            total_param_count=_REFERENCE_FEATURE_DIM,
            steps_completed=steps_completed,
            metrics=last_metrics,
            peak_memory_gb=peak_gb,
            provenance="numpy_reference",
            reference_check=_reference_parity_payload(
                cfg=cfg, features=features, cached=reference_terms
            ),
        )
        manifest["initial_reward_margin"] = initial_margin
        manifest["pair_count"] = len(tokenized)
        manifest_path = adapter_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)
        shutil.rmtree(adapter_dir / "checkpoint", ignore_errors=True)

        return {
            "status": "completed",
            "adapter_id": ctx.adapter_id,
            "adapter_path": str(adapter_dir),
            "manifest": manifest,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "pair_count": len(tokenized),
            "initial_reward_margin": initial_margin,
            "peak_memory_gb": peak_gb,
            "reference_check": manifest["reference_check"],
            "base_weights_verified_untouched": True,
            "provenance": "numpy_reference",
            **last_metrics,
        }
    finally:
        if on_memory_update is not None:
            on_memory_update(0, simulated_bytes)


def _write_reference_adapter_weights(path: Path, weights: FloatArray) -> None:
    """Write the synthetic reference parameter vector as a safetensors file."""

    # Imported lazily from mlx_lora so the helper stays in one place.
    from pip_workbenches.training.mlx_lora import _write_minimal_safetensors

    _write_minimal_safetensors(
        path,
        {
            "dpo.reference_policy.weight": (
                (int(weights.shape[0]),),
                [float(value) for value in weights],
            )
        },
    )


__all__ = [
    "CAPTURE_MASK_TOKENIZER_ID",
    "DPO_API_VERSION",
    "DPO_METHOD_LABEL",
    "PREFERENCES_SUBDIR",
    "PREFERENCE_DATASET_MANIFEST_SCHEMA",
    "PREFERENCE_HELD_OUT_FILENAME",
    "PREFERENCE_PAIRS_FILENAME",
    "REFERENCE_LOGPROB_TOLERANCE",
    "DpoTrainingContext",
    "MlxDpoConfig",
    "PreferenceCapture",
    "PreferenceCaptureError",
    "ReferenceParityResult",
    "TokenizedDpoPair",
    "adapter_off",
    "append_preference_pairs",
    "collect_lora_modules",
    "compute_reference_logprobs",
    "default_preferences_dir",
    "delete_preference_dataset",
    "dpo_loss_terms",
    "estimate_dpo_training_memory_bytes",
    "get_preference_dataset",
    "get_preference_dataset_detail",
    "list_preference_datasets",
    "load_preference_captures_from_path",
    "normalize_preference_capture",
    "read_preference_pair_records",
    "run_mlx_dpo_training",
    "run_reference_dpo_training",
    "snapshot_preference_dataset",
    "tokenize_preference_records_for_mlx",
    "verify_reference_against_standalone_base",
]
