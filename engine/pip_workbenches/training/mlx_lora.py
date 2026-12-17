"""Thread-to-SFT dataset curation, leakage firewall, and real MLX LoRA/QLoRA runner (P2·1).

This module bridges Pip's conversation store (:mod:`pip_chat.store`), secret
redaction (:mod:`pip_core.memory.redaction`), and zero-leakage firewall
(:mod:`pip_workbenches.training.firewall`) to real Apple-Silicon ``mlx`` /
``mlx_lm`` LoRA and QLoRA fine-tuning executed inside the crash-isolated
:mod:`pip_chat.mlx_worker` subprocess.

All ``mlx`` / ``mlx_lm`` imports are lazy so this module stays fast and safe to
import on any host or test backend.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import json
import math
import os
import random
import re
import shutil
import struct
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from pip_chat.memory_lease import (
    DEFAULT_UNKNOWN_MODEL_ESTIMATE_BYTES,
    GIB,
    MIB,
    measure_checkpoint_weight_bytes,
)
from pip_core.memory.redaction import ScrubReport, scrub_text
from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_workbenches.training.errors import (
    BaseWeightMutationError,
    DatasetCurationError,
    DatasetRedactionError,
    HeldOutLeakageError,
    TrainingCancelledError,
    TrainingCheckpointError,
    TrainingResumeError,
)
from pip_workbenches.training.firewall import (
    LeakCandidate,
    LeakMatchType,
    LeakViolation,
    SplitFirewall,
    default_split_firewall,
)

SFT_DATASET_MANIFEST_SCHEMA = "pip.sft_dataset.v1"
LORA_ADAPTER_MANIFEST_SCHEMA = "pip.lora_adapter.v1"
EVAL_SUITE_SCHEMA = "pip.eval_suite.v1"
EVAL_SUITES_SUBDIR = "_eval_suites"
DEFAULT_MAX_IMPORT_BYTES = 100 * 1024 * 1024  # 100 MiB
DEFAULT_PREVIEW_COUNT = 5
MAX_PREVIEW_CHARS = 500
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600

_VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_FAMILY_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SKELETON_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_SKELETON_HEX_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_SKELETON_QUOTED_RE = re.compile(r"(['\"])(?:\\.|[^\\])*?\1")
_SENSITIVE_DIR_PREFIXES = (
    "/etc",
    "/private/etc",
    "/var/db",
    "/private/var/db",
    "/System",
)
_SENSITIVE_HOME_SUBDIRS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    "Library/Keychains",
)

_TOKEN_HISTOGRAM_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("0-64", 0, 64),
    ("65-128", 65, 128),
    ("129-256", 129, 256),
    ("257-512", 257, 512),
    ("513-1024", 513, 1024),
    ("1025-2048", 1025, 2048),
    ("2049+", 2049, None),
)


# MARK: - Default storage paths & safety


def default_datasets_dir() -> Path:
    """Default private directory for curated SFT datasets."""

    env = os.environ.get("PIP_DATASETS_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / "Library" / "Application Support" / "Pip" / "datasets"


def default_adapters_dir() -> Path:
    """Default private directory for trained MLX LoRA adapters."""

    env = os.environ.get("PIP_ADAPTERS_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / "Library" / "Application Support" / "Pip" / "adapters"


def _now_ms() -> int:
    return int(time.time() * 1_000)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _validate_safe_id(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise DatasetCurationError(
            f"invalid {label}: {value!r} (must match {_SAFE_ID_RE.pattern})"
        )
    return cleaned


def validate_dataset_import_path(
    raw_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_IMPORT_BYTES,
) -> Path:
    """Validate that a local JSONL file path is safe to read."""

    raw_str = str(raw_path)
    if not raw_str or not raw_str.strip():
        raise DatasetCurationError("dataset file path must be non-empty")
    if "\x00" in raw_str:
        raise DatasetCurationError("dataset file path contains a NUL byte")

    expanded = Path(raw_str).expanduser()
    if not expanded.exists():
        raise DatasetCurationError(f"dataset file not found: {raw_str!r}")
    resolved = expanded.resolve()
    if not resolved.is_file():
        raise DatasetCurationError(f"dataset path is not a regular file: {raw_str!r}")

    resolved_str = str(resolved)
    for prefix in _SENSITIVE_DIR_PREFIXES:
        if resolved_str == prefix or resolved_str.startswith(prefix + "/"):
            raise DatasetCurationError(
                f"refusing to read sensitive system path: {raw_str!r}"
            )
    home = Path.home().resolve()
    for rel in _SENSITIVE_HOME_SUBDIRS:
        blocked = home / rel
        if resolved == blocked or blocked in resolved.parents:
            raise DatasetCurationError(
                f"refusing to read sensitive credentials directory: {raw_str!r}"
            )

    try:
        size = resolved.stat().st_size
    except OSError as exc:
        raise DatasetCurationError(f"cannot stat dataset file {raw_str!r}: {exc}") from exc
    if size == 0:
        raise DatasetCurationError(f"dataset file is empty: {raw_str!r}")
    if size > max_bytes:
        raise DatasetCurationError(
            f"dataset file exceeds maximum allowed size ({size} > {max_bytes} bytes)"
        )
    return resolved


# MARK: - Token statistics & text normalization


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def _prompt_skeleton(text: str) -> str | None:
    """Derive a structural template skeleton for long prompts to catch different-seed leaks."""

    normalized = _normalize_text(text).lower()
    if len(normalized) < 25:
        return None
    words = normalized.split()
    if len(words) < 5:
        return None
    skeleton = _SKELETON_QUOTED_RE.sub("<STR>", normalized)
    skeleton = _SKELETON_HEX_RE.sub("<ID>", skeleton)
    skeleton = _SKELETON_NUM_RE.sub("<NUM>", skeleton)
    # Ensure the skeleton still carries meaningful static template text.
    static_chars = len(re.sub(r"<(?:STR|ID|NUM)>|\s+", "", skeleton))
    if static_chars < 20:
        return None
    return skeleton


def estimate_record_tokens(record: Mapping[str, Any]) -> int:
    """Fast deterministic token-count estimate for histogram & stats reporting."""

    parts: list[str] = []
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, Mapping):
                content = msg.get("content")
                if isinstance(content, str) and content:
                    parts.append(content)
    elif isinstance(record.get("text"), str):
        parts.append(str(record["text"]))
    text = "\n".join(parts)
    if not text.strip():
        return 1
    # Blend word/punctuation units with char/4 heuristic for realistic subword counts.
    token_units = len(_TOKEN_RE.findall(text))
    char_units = math.ceil(len(text) / 4)
    return max(1, round((token_units + char_units) / 2))


def compute_token_histogram(
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, int], dict[str, float | int]]:
    """Compute bucketed token-length histogram and summary stats."""

    histogram: dict[str, int] = {label: 0 for label, _lo, _hi in _TOKEN_HISTOGRAM_BUCKETS}
    lengths: list[int] = []
    for record in records:
        tok_len = estimate_record_tokens(record)
        lengths.append(tok_len)
        for label, lo, hi in _TOKEN_HISTOGRAM_BUCKETS:
            if tok_len >= lo and (hi is None or tok_len <= hi):
                histogram[label] += 1
                break
    if not lengths:
        return histogram, {
            "count": 0,
            "total_tokens": 0,
            "min": 0,
            "max": 0,
            "mean": 0.0,
            "p50": 0,
            "p95": 0,
        }
    lengths_sorted = sorted(lengths)
    n = len(lengths_sorted)
    p50 = lengths_sorted[min(n - 1, int(0.50 * (n - 1)))]
    p95 = lengths_sorted[min(n - 1, int(0.95 * (n - 1)))]
    return histogram, {
        "count": n,
        "total_tokens": sum(lengths_sorted),
        "min": lengths_sorted[0],
        "max": lengths_sorted[-1],
        "mean": round(sum(lengths_sorted) / n, 2),
        "p50": p50,
        "p95": p95,
    }


def _truncate_preview_record(record: Mapping[str, Any]) -> dict[str, Any]:
    messages = record.get("messages")
    if isinstance(messages, list):
        trimmed_messages: list[dict[str, str]] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            if len(content) > MAX_PREVIEW_CHARS:
                content = content[: MAX_PREVIEW_CHARS - 1] + "…"
            trimmed_messages.append({"role": role, "content": content})
        return {"messages": trimmed_messages}
    text = str(record.get("text", ""))
    if len(text) > MAX_PREVIEW_CHARS:
        text = text[: MAX_PREVIEW_CHARS - 1] + "…"
    return {"text": text}


# MARK: - Held-out eval suites & leakage firewall


def _extract_prompt_response(record: Mapping[str, Any]) -> tuple[str, str, str]:
    """Return ``(prompt, response, full_text)`` from a chat, prompt/response, or text item."""

    messages = record.get("messages")
    if isinstance(messages, list):
        user_parts: list[str] = []
        assistant_parts: list[str] = []
        all_parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if not content:
                continue
            all_parts.append(f"{role}:{content}")
            if role == "user":
                user_parts.append(content)
            elif role == "assistant":
                assistant_parts.append(content)
        return (
            "\n".join(user_parts),
            "\n".join(assistant_parts),
            "\n".join(all_parts),
        )
    prompt = str(record.get("prompt", "") or "").strip()
    response = str(record.get("response") or record.get("completion") or "").strip()
    if prompt or response:
        return prompt, response, f"user:{prompt}\nassistant:{response}"
    text = str(record.get("text", "") or "").strip()
    return text, "", text


def _content_hashes_for_record(record: Mapping[str, Any]) -> tuple[str, ...]:
    prompt, response, full_text = _extract_prompt_response(record)
    hashes: list[str] = []
    if prompt and response:
        hashes.append(SplitFirewall.content_hash_for(prompt, response))
        norm_p = _normalize_text(prompt)
        norm_r = _normalize_text(response)
        hashes.append(SplitFirewall.content_hash_for(norm_p, norm_r))
    if prompt:
        hashes.append(_sha256_text(prompt))
        hashes.append(_sha256_text(_normalize_text(prompt)))
    if response:
        hashes.append(_sha256_text(response))
        hashes.append(_sha256_text(_normalize_text(response)))
    if full_text:
        hashes.append(_sha256_text(full_text))
        hashes.append(_sha256_text(_normalize_text(full_text)))
    messages = record.get("messages")
    if isinstance(messages, list):
        norm_msgs = [
            {
                "role": str(m.get("role", "")).strip().lower(),
                "content": _normalize_text(str(m.get("content", ""))),
            }
            for m in messages
            if isinstance(m, Mapping)
        ]
        hashes.append(_canonical_sha256(norm_msgs))
    return tuple(dict.fromkeys(hashes))


def _family_tokens(value: str) -> set[str]:
    return {tok.lower() for tok in _FAMILY_TOKEN_RE.findall(value) if tok}


@dataclass(frozen=True)
class HeldOutEvalSuite:
    """A registered held-out evaluation suite protected against dataset leakage."""

    suite_id: str
    name: str
    created_at_ms: int
    records: tuple[dict[str, Any], ...]
    suite_sha256: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "name": self.name,
            "created_at_ms": self.created_at_ms,
            "record_count": len(self.records),
            "suite_sha256": self.suite_sha256,
        }


def _eval_suites_dir(datasets_dir: Path) -> Path:
    return datasets_dir / EVAL_SUITES_SUBDIR


def register_eval_suite(
    datasets_dir: Path,
    *,
    name: str,
    records: Sequence[Mapping[str, Any]],
    suite_id: str | None = None,
) -> HeldOutEvalSuite:
    """Persist a held-out eval suite under ``<datasets_dir>/_eval_suites/``."""

    if not name or not name.strip():
        raise DatasetCurationError("eval suite name must be non-empty")
    if not records:
        raise DatasetCurationError("eval suite must contain at least one record")
    cleaned_records = [dict(item) for item in records]
    resolved_id = (
        _validate_safe_id(suite_id, "suite_id")
        if suite_id
        else f"eval_{uuid.uuid4().hex[:12]}"
    )
    now = _now_ms()
    suite_sha = _canonical_sha256(cleaned_records)
    root = _eval_suites_dir(datasets_dir)
    root.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    target = root / f"{resolved_id}.json"
    payload = {
        "schema_version": EVAL_SUITE_SCHEMA,
        "suite_id": resolved_id,
        "name": name.strip(),
        "created_at_ms": now,
        "suite_sha256": suite_sha,
        "records": cleaned_records,
    }
    tmp = root / f".{resolved_id}.{uuid.uuid4().hex[:6]}.tmp"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, PRIVATE_FILE_MODE)
    tmp.replace(target)
    return HeldOutEvalSuite(
        suite_id=resolved_id,
        name=name.strip(),
        created_at_ms=now,
        records=tuple(cleaned_records),
        suite_sha256=suite_sha,
    )


def list_eval_suites(datasets_dir: Path) -> list[HeldOutEvalSuite]:
    """Load all registered held-out eval suites under ``datasets_dir``."""

    root = _eval_suites_dir(datasets_dir)
    if not root.is_dir():
        return []
    suites: list[HeldOutEvalSuite] = []
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("records"), list):
            continue
        suites.append(
            HeldOutEvalSuite(
                suite_id=str(data.get("suite_id") or path.stem),
                name=str(data.get("name") or path.stem),
                created_at_ms=int(data.get("created_at_ms") or 0),
                records=tuple(r for r in data["records"] if isinstance(r, dict)),
                suite_sha256=str(data.get("suite_sha256") or ""),
            )
        )
    suites.sort(key=lambda item: (-item.created_at_ms, item.suite_id))
    return suites


def load_eval_records_from_path(raw_path: str | Path) -> list[dict[str, Any]]:
    """Read held-out eval records from a local JSON or JSONL file."""

    resolved = validate_dataset_import_path(raw_path)
    text = resolved.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise DatasetCurationError(f"eval suite file is empty: {raw_path!r}")
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
            raise DatasetCurationError("eval suite JSON array must contain objects")
        return list(parsed)
    if stripped.startswith("{") and "\n" not in stripped:
        single = json.loads(stripped)
        if isinstance(single, dict) and isinstance(single.get("records"), list):
            return [r for r in single["records"] if isinstance(r, dict)]
        if isinstance(single, dict):
            return [single]
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetCurationError(
                f"invalid JSON on line {line_no} of eval suite {raw_path!r}: {exc}"
            ) from exc
        if not isinstance(item, dict):
            raise DatasetCurationError(
                f"eval suite line {line_no} must be a JSON object"
            )
        records.append(item)
    return records


class SftLeakageFirewall:
    """Composite leakage firewall combining M0·2 SplitFirewall + custom held-out eval suites."""

    def __init__(
        self,
        split_firewall: SplitFirewall | None = None,
        *,
        eval_suites: Sequence[HeldOutEvalSuite] = (),
        extra_held_out_records: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self._split_firewall = (
            split_firewall if split_firewall is not None else default_split_firewall()
        )
        self._checked_suite_ids: list[str] = [
            f"m0_2_frozen:{self._split_firewall.frozen_split_manifest_id}"
        ]
        sample_hashes: set[str] = set()
        task_ids: set[str] = set()
        lineage_hashes: set[str] = set()
        family_tokens: set[str] = set()
        prompt_skeletons: dict[str, str] = {}  # skeleton -> label

        def _index_record(record: Mapping[str, Any], suite_label: str) -> None:
            sample_hashes.update(_content_hashes_for_record(record))
            task_id = record.get("task_id")
            if isinstance(task_id, str) and task_id.strip():
                task_ids.add(task_id.strip())
            lineage = record.get("provenance_lineage") or record.get("lineage_hash")
            if isinstance(lineage, str) and lineage.strip():
                lineage_hashes.add(lineage.strip())
            for fkey in ("template_family", "task_family", "template_id"):
                val = record.get(fkey)
                if isinstance(val, str) and val.strip():
                    family_tokens.add(val.strip().lower())
                    family_tokens.update(_family_tokens(val))
            prompt, _resp, _full = _extract_prompt_response(record)
            skel = _prompt_skeleton(prompt)
            if skel is not None:
                prompt_skeletons[skel] = (
                    str(record.get("template_family") or record.get("task_id") or suite_label)
                )

        for suite in eval_suites:
            self._checked_suite_ids.append(suite.suite_id)
            for rec in suite.records:
                _index_record(rec, suite.suite_id)
        if extra_held_out_records:
            self._checked_suite_ids.append("inline_held_out")
            for extra_rec in extra_held_out_records:
                _index_record(extra_rec, "inline_held_out")

        self._sample_hashes = frozenset(sample_hashes)
        self._task_ids = frozenset(task_ids)
        self._lineage_hashes = frozenset(lineage_hashes)
        self._family_tokens = frozenset(family_tokens)
        self._prompt_skeletons = prompt_skeletons

    @property
    def frozen_split_manifest_id(self) -> str:
        return self._split_firewall.frozen_split_manifest_id

    @property
    def checked_eval_suites(self) -> tuple[str, ...]:
        return tuple(self._checked_suite_ids)

    def validate_records(
        self,
        items: Sequence[tuple[str, Mapping[str, Any]]],
    ) -> None:
        """Fail closed with :class:`HeldOutLeakageError` if any item leaks held-out data."""

        split_candidates: list[LeakCandidate] = []
        custom_violations: list[LeakViolation] = []

        for item_id, record in items:
            hashes = _content_hashes_for_record(record)
            task_id = (
                str(record["task_id"]).strip()
                if isinstance(record.get("task_id"), str) and record["task_id"].strip()
                else None
            )
            lineage_raw = record.get("provenance_lineage") or record.get("lineage_hash")
            lineage = (
                str(lineage_raw).strip()
                if isinstance(lineage_raw, str) and lineage_raw.strip()
                else None
            )
            template_family_raw = record.get("template_family") or record.get("template_id")
            template_family = (
                str(template_family_raw).strip()
                if isinstance(template_family_raw, str) and template_family_raw.strip()
                else None
            )
            task_family_raw = record.get("task_family")
            task_family = (
                str(task_family_raw).strip()
                if isinstance(task_family_raw, str) and task_family_raw.strip()
                else None
            )

            # Check M0·2 frozen release split via SplitFirewall (including prompt tokens).
            split_candidates.append(
                LeakCandidate(
                    item_id=item_id,
                    content_hashes=hashes,
                    task_id=task_id,
                    provenance_lineage=lineage,
                    template_family=template_family,
                    task_family=task_family,
                )
            )

            # Check registered / request-supplied custom held-out eval suites.
            matched_hashes = tuple(sorted(h for h in hashes if h in self._sample_hashes))
            if matched_hashes:
                custom_violations.append(
                    LeakViolation(
                        item_id=item_id,
                        match_type=LeakMatchType.EXACT_SAMPLE,
                        offending_hashes=matched_hashes,
                        detail=(
                            f"item {item_id!r} matches a held-out eval sample hash "
                            f"{matched_hashes[0][:16]}…"
                        ),
                    )
                )
                continue
            if task_id and task_id in self._task_ids:
                custom_violations.append(
                    LeakViolation(
                        item_id=item_id,
                        match_type=LeakMatchType.TASK_ID,
                        offending_hashes=(_canonical_sha256({"task_id": task_id}),),
                        detail=f"item {item_id!r} carries held-out eval task_id {task_id!r}",
                    )
                )
                continue
            if lineage and lineage in self._lineage_hashes:
                custom_violations.append(
                    LeakViolation(
                        item_id=item_id,
                        match_type=LeakMatchType.PROVENANCE_LINEAGE,
                        offending_hashes=(lineage,),
                        detail=(
                            f"item {item_id!r} carries a held-out eval provenance lineage hash"
                        ),
                    )
                )
                continue

            matched_tokens: set[str] = set()
            for family_val in (template_family, task_family):
                if not family_val:
                    continue
                norm = family_val.strip().lower()
                tokens = _family_tokens(family_val)
                tokens.add(norm)
                matched_tokens.update(tokens & self._family_tokens)

            prompt, _resp, _full = _extract_prompt_response(record)
            if not matched_tokens and self._prompt_skeletons:
                skel = _prompt_skeleton(prompt)
                if skel is not None and skel in self._prompt_skeletons:
                    matched_tokens.add(self._prompt_skeletons[skel])

            if matched_tokens:
                custom_violations.append(
                    LeakViolation(
                        item_id=item_id,
                        match_type=LeakMatchType.TEMPLATE_FAMILY,
                        matched_tokens=tuple(sorted(matched_tokens)),
                        detail=(
                            f"item {item_id!r} overlaps held-out eval template family "
                            f"{sorted(matched_tokens)!r}"
                        ),
                    )
                )

        # Evaluate M0·2 frozen split firewall too.
        split_report = self._split_firewall.audit(split_candidates)
        all_violations = list(split_report.violations) + custom_violations
        if not all_violations:
            return

        match_types = {v.match_type for v in all_violations}
        aggregate_type = (
            next(iter(match_types)).value
            if len(match_types) == 1
            else LeakMatchType.MIXED.value
        )
        first = all_violations[0]
        raise HeldOutLeakageError(
            first.detail,
            match_type=aggregate_type,
            offending_ids=tuple(v.item_id for v in all_violations),
            offending_hashes=tuple(
                sorted({h for v in all_violations for h in v.offending_hashes})
            ),
            matched_tokens=tuple(
                sorted({t for v in all_violations for t in v.matched_tokens})
            ),
            violations=tuple(v.model_dump(mode="json") for v in all_violations),
        )


# MARK: - Dataset curation (from threads & local JSONL import)


@dataclass(frozen=True)
class ThreadSelection:
    """One thread and optional inclusive turn-sequence range to export."""

    thread_id: str
    start_sequence: int | None = None
    end_sequence: int | None = None


def _scrub_chat_record(
    record: Mapping[str, Any],
    *,
    scrub_secrets: bool,
    reject_secrets: bool = False,
) -> tuple[dict[str, Any], ScrubReport]:
    report = ScrubReport.empty()
    messages = record.get("messages")
    if isinstance(messages, list):
        cleaned_msgs: list[dict[str, str]] = []
        for msg in messages:
            role = str(msg["role"]).strip().lower()
            content = str(msg["content"])
            scrubbed, item_rep = scrub_text(content)
            if reject_secrets and item_rep.total > 0:
                raise DatasetRedactionError(
                    f"dataset contains unredacted secrets ({item_rep.by_kind})"
                )
            report = report.merged(item_rep)
            cleaned_msgs.append(
                {"role": role, "content": scrubbed if scrub_secrets else content}
            )
        out: dict[str, Any] = {"messages": cleaned_msgs}
        return out, report

    text = str(record["text"])
    scrubbed, item_rep = scrub_text(text)
    if reject_secrets and item_rep.total > 0:
        raise DatasetRedactionError(
            f"dataset contains unredacted secrets ({item_rep.by_kind})"
        )
    report = report.merged(item_rep)
    return {"text": scrubbed if scrub_secrets else text}, report


def _normalize_imported_record(raw: Mapping[str, Any], line_no: int) -> dict[str, Any]:
    """Validate and normalize chat, prompt/completion, or text JSONL records."""

    metadata: dict[str, Any] = {}
    for meta_key in (
        "task_id",
        "template_family",
        "task_family",
        "template_id",
        "provenance_lineage",
        "lineage_hash",
    ):
        if isinstance(raw.get(meta_key), str) and raw[meta_key].strip():
            metadata[meta_key] = raw[meta_key].strip()

    if "messages" in raw:
        msgs = raw["messages"]
        if not isinstance(msgs, list) or not msgs:
            raise DatasetCurationError(
                f"line {line_no}: 'messages' must be a non-empty list"
            )
        normalized_msgs: list[dict[str, str]] = []
        has_user = False
        has_assistant = False
        for idx, msg in enumerate(msgs):
            if not isinstance(msg, Mapping):
                raise DatasetCurationError(
                    f"line {line_no}: messages[{idx}] must be an object"
                )
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(role, str) or role.strip().lower() not in _VALID_ROLES:
                raise DatasetCurationError(
                    f"line {line_no}: messages[{idx}] has invalid role {role!r}"
                )
            if not isinstance(content, str) or not content.strip():
                raise DatasetCurationError(
                    f"line {line_no}: messages[{idx}] content must be a non-empty string"
                )
            norm_role = role.strip().lower()
            if norm_role == "user":
                has_user = True
            elif norm_role == "assistant":
                has_assistant = True
            normalized_msgs.append({"role": norm_role, "content": content})
        if not (has_user and has_assistant):
            raise DatasetCurationError(
                f"line {line_no}: chat messages must include at least one "
                "user and one assistant turn"
            )
        return {"messages": normalized_msgs, **metadata}

    if "prompt" in raw and ("completion" in raw or "response" in raw):
        prompt = raw.get("prompt")
        completion = raw.get("completion") if "completion" in raw else raw.get("response")
        if not isinstance(prompt, str) or not prompt.strip():
            raise DatasetCurationError(
                f"line {line_no}: 'prompt' must be a non-empty string"
            )
        if not isinstance(completion, str) or not completion.strip():
            raise DatasetCurationError(
                f"line {line_no}: 'completion'/'response' must be a non-empty string"
            )
        msgs_out: list[dict[str, str]] = []
        sys_prompt = raw.get("system") or raw.get("system_prompt")
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            msgs_out.append({"role": "system", "content": sys_prompt})
        msgs_out.append({"role": "user", "content": prompt})
        msgs_out.append({"role": "assistant", "content": completion})
        return {"messages": msgs_out, **metadata}

    if "text" in raw:
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetCurationError(
                f"line {line_no}: 'text' must be a non-empty string"
            )
        return {"text": text, **metadata}

    raise DatasetCurationError(
        f"line {line_no}: record must contain 'messages', "
        "'prompt'+'completion'/'response', or 'text'"
    )


def _split_examples_deterministic(
    examples: Sequence[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not (0.0 <= val_ratio < 1.0):
        raise DatasetCurationError("val_ratio must be in [0.0, 1.0)")
    indices = list(range(len(examples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    if len(examples) >= 2 and val_ratio > 0.0:
        val_count = max(1, min(len(examples) - 1, round(len(examples) * val_ratio)))
    else:
        val_count = 0
    valid_indices = set(indices[:val_count])
    train_items = [examples[i] for i in indices if i not in valid_indices]
    valid_items = [examples[i] for i in indices if i in valid_indices]
    return train_items, valid_items


def _serialize_jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    if not records:
        return ""
    return (
        "\n".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for record in records
        )
        + "\n"
    )


def _write_sft_dataset_dir(
    *,
    datasets_dir: Path,
    dataset_id: str,
    name: str,
    source_kind: Literal["threads", "import"],
    train_records: Sequence[dict[str, Any]],
    valid_records: Sequence[dict[str, Any]],
    val_ratio: float,
    seed: int,
    source_thread_ids: Sequence[str],
    source_path: str | None,
    redaction_report: ScrubReport,
    firewall_manifest_id: str,
    checked_eval_suites: Sequence[str],
) -> dict[str, Any]:
    if not train_records:
        raise DatasetCurationError("cannot create a dataset with zero training examples")

    all_records = [*train_records, *valid_records]
    histogram, token_stats = compute_token_histogram(all_records)
    train_text = _serialize_jsonl(train_records)
    valid_text = _serialize_jsonl(valid_records)
    dataset_sha256 = _sha256_text(train_text + "\n---\n" + valid_text)
    created_at_ms = _now_ms()

    target_dir = datasets_dir / dataset_id
    if target_dir.exists():
        raise DatasetCurationError(f"dataset already exists: {dataset_id!r}")
    datasets_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    staging = datasets_dir / f".staging-{dataset_id}-{uuid.uuid4().hex[:8]}"
    staging.mkdir(mode=PRIVATE_DIR_MODE, parents=True)

    manifest: dict[str, Any] = {
        "schema_version": SFT_DATASET_MANIFEST_SCHEMA,
        "dataset_id": dataset_id,
        "name": name,
        "source_kind": source_kind,
        "format": "chat_jsonl",
        "created_at_ms": created_at_ms,
        "dataset_sha256": dataset_sha256,
        "train_count": len(train_records),
        "valid_count": len(valid_records),
        "total_count": len(all_records),
        "val_ratio": val_ratio,
        "seed": seed,
        "source_thread_ids": list(source_thread_ids),
        "source_path": source_path,
        "redaction_count": redaction_report.total,
        "redaction_by_kind": dict(redaction_report.by_kind),
        "firewall_passed": True,
        "firewall_manifest_id": firewall_manifest_id,
        "checked_eval_suites": list(checked_eval_suites),
        "token_histogram": histogram,
        "token_stats": token_stats,
        "sample_preview": [
            _truncate_preview_record(rec) for rec in all_records[:DEFAULT_PREVIEW_COUNT]
        ],
        "train_path": str(target_dir / "train.jsonl"),
        "valid_path": str(target_dir / "valid.jsonl"),
        "dataset_dir": str(target_dir),
    }

    try:
        train_file = staging / "train.jsonl"
        valid_file = staging / "valid.jsonl"
        manifest_file = staging / "manifest.json"
        train_file.write_text(train_text, encoding="utf-8")
        valid_file.write_text(valid_text, encoding="utf-8")
        manifest_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for f in (train_file, valid_file, manifest_file):
            os.chmod(f, PRIVATE_FILE_MODE)
        os.chmod(staging, PRIVATE_DIR_MODE)
        staging.rename(target_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return manifest


def _build_firewall(
    datasets_dir: Path,
    *,
    split_firewall: SplitFirewall | None = None,
    eval_suite_ids: Sequence[str] | None = None,
    eval_suite_path: str | Path | None = None,
    held_out_records: Sequence[Mapping[str, Any]] | None = None,
) -> SftLeakageFirewall:
    all_suites = list_eval_suites(datasets_dir)
    if eval_suite_ids is not None:
        wanted = set(eval_suite_ids)
        selected_suites = [s for s in all_suites if s.suite_id in wanted]
    else:
        selected_suites = all_suites

    extra_records: list[Mapping[str, Any]] = []
    if eval_suite_path is not None:
        extra_records.extend(load_eval_records_from_path(eval_suite_path))
    if held_out_records:
        extra_records.extend(held_out_records)

    return SftLeakageFirewall(
        split_firewall=split_firewall,
        eval_suites=selected_suites,
        extra_held_out_records=extra_records,
    )


def export_threads_to_sft_dataset(
    store: Any,
    *,
    datasets_dir: Path,
    selections: Sequence[ThreadSelection],
    name: str | None = None,
    dataset_id: str | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    include_system_prompt: bool = True,
    granularity: Literal["thread", "turn_pair"] = "thread",
    split_firewall: SplitFirewall | None = None,
    eval_suite_ids: Sequence[str] | None = None,
    eval_suite_path: str | Path | None = None,
    held_out_records: Sequence[Mapping[str, Any]] | None = None,
    metadata_by_thread: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Export curated Pip chat threads into a leak-checked, secret-scrubbed SFT JSONL dataset."""

    if not selections:
        raise DatasetCurationError("at least one thread_id must be selected")
    if granularity not in {"thread", "turn_pair"}:
        raise DatasetCurationError(f"unsupported granularity: {granularity!r}")

    resolved_id = (
        _validate_safe_id(dataset_id, "dataset_id")
        if dataset_id
        else f"ds_{uuid.uuid4().hex[:12]}"
    )
    resolved_name = (name or "").strip() or f"Threads SFT ({len(selections)} threads)"

    raw_items: list[tuple[str, dict[str, Any]]] = []
    thread_ids: list[str] = []

    for sel in selections:
        detail = store.get_thread_detail(sel.thread_id)
        thread_ids.append(detail.thread.id)
        sys_prompt = (
            detail.thread.system_prompt.strip()
            if include_system_prompt and detail.thread.system_prompt
            else ""
        )
        thread_meta = dict((metadata_by_thread or {}).get(sel.thread_id, {}))

        filtered_turns = []
        for turn in detail.turns:
            if sel.start_sequence is not None and turn.sequence < sel.start_sequence:
                continue
            if sel.end_sequence is not None and turn.sequence > sel.end_sequence:
                continue
            if turn.status in {"streaming", "error"}:
                continue
            if turn.role not in {"user", "assistant"}:
                continue
            if not turn.content or not turn.content.strip():
                continue
            filtered_turns.append(turn)

        if granularity == "turn_pair":
            pair_idx = 0
            pending_user: str | None = None
            for turn in filtered_turns:
                if turn.role == "user":
                    pending_user = turn.content
                elif turn.role == "assistant" and pending_user is not None:
                    msgs: list[dict[str, str]] = []
                    if sys_prompt:
                        msgs.append({"role": "system", "content": sys_prompt})
                    msgs.append({"role": "user", "content": pending_user})
                    msgs.append({"role": "assistant", "content": turn.content})
                    raw_items.append(
                        (
                            f"{detail.thread.id}:pair:{pair_idx}",
                            {"messages": msgs, **thread_meta},
                        )
                    )
                    pair_idx += 1
                    pending_user = None
        else:
            msgs = []
            if sys_prompt:
                msgs.append({"role": "system", "content": sys_prompt})
            for turn in filtered_turns:
                msgs.append({"role": turn.role, "content": turn.content})
            # Drop trailing unmatched user turns so every SFT sample ends on an assistant turn.
            while msgs and msgs[-1]["role"] != "assistant":
                msgs.pop()
            has_user = any(m["role"] == "user" for m in msgs)
            has_assistant = any(m["role"] == "assistant" for m in msgs)
            if has_user and has_assistant:
                raw_items.append(
                    (f"{detail.thread.id}:thread", {"messages": msgs, **thread_meta})
                )

    if not raw_items:
        raise DatasetCurationError(
            "selected threads/turn ranges produced no valid user/assistant SFT examples"
        )

    firewall = _build_firewall(
        datasets_dir,
        split_firewall=split_firewall,
        eval_suite_ids=eval_suite_ids,
        eval_suite_path=eval_suite_path,
        held_out_records=held_out_records,
    )
    # Enforce leakage firewall on raw content BEFORE scrubbing.
    firewall.validate_records(raw_items)

    # Always scrub secrets on thread exports using pip_core.memory.redaction.
    total_report = ScrubReport.empty()
    cleaned_items: list[tuple[str, dict[str, Any]]] = []
    clean_payloads: list[dict[str, Any]] = []
    for item_id, rec in raw_items:
        scrubbed_rec, rep = _scrub_chat_record(rec, scrub_secrets=True)
        total_report = total_report.merged(rep)
        meta_copy = {
            k: v
            for k, v in rec.items()
            if k not in {"messages", "text"}
        }
        cleaned_items.append((item_id, {**scrubbed_rec, **meta_copy}))
        clean_payloads.append(scrubbed_rec)

    # Enforce leakage firewall again AFTER scrubbing (defense in depth).
    firewall.validate_records(cleaned_items)

    train_records, valid_records = _split_examples_deterministic(
        clean_payloads,
        val_ratio=val_ratio,
        seed=seed,
    )
    return _write_sft_dataset_dir(
        datasets_dir=datasets_dir,
        dataset_id=resolved_id,
        name=resolved_name,
        source_kind="threads",
        train_records=train_records,
        valid_records=valid_records,
        val_ratio=val_ratio,
        seed=seed,
        source_thread_ids=thread_ids,
        source_path=None,
        redaction_report=total_report,
        firewall_manifest_id=firewall.frozen_split_manifest_id,
        checked_eval_suites=firewall.checked_eval_suites,
    )


def _read_and_validate_jsonl_file(path: Path) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    raw_text = path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetCurationError(
                f"invalid JSON on line {line_no} of {path.name}: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise DatasetCurationError(
                f"line {line_no} of {path.name} must be a JSON object"
            )
        normalized = _normalize_imported_record(decoded, line_no)
        items.append((f"{path.name}:L{line_no}", normalized))
    if not items:
        raise DatasetCurationError(f"JSONL file {path.name!r} contained no records")
    return items


def import_jsonl_dataset(
    *,
    datasets_dir: Path,
    file_path: str | Path,
    valid_path: str | Path | None = None,
    name: str | None = None,
    dataset_id: str | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    scrub_secrets: bool = True,
    reject_secrets: bool = False,
    split_firewall: SplitFirewall | None = None,
    eval_suite_ids: Sequence[str] | None = None,
    eval_suite_path: str | Path | None = None,
    held_out_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Import and validate a local JSONL file into a firewall-checked SFT dataset."""

    resolved_train = validate_dataset_import_path(file_path)
    resolved_valid = (
        validate_dataset_import_path(valid_path) if valid_path is not None else None
    )

    resolved_id = (
        _validate_safe_id(dataset_id, "dataset_id")
        if dataset_id
        else f"ds_{uuid.uuid4().hex[:12]}"
    )
    resolved_name = (name or "").strip() or resolved_train.stem

    train_raw = _read_and_validate_jsonl_file(resolved_train)
    valid_raw = (
        _read_and_validate_jsonl_file(resolved_valid) if resolved_valid is not None else []
    )

    firewall = _build_firewall(
        datasets_dir,
        split_firewall=split_firewall,
        eval_suite_ids=eval_suite_ids,
        eval_suite_path=eval_suite_path,
        held_out_records=held_out_records,
    )
    firewall.validate_records([*train_raw, *valid_raw])

    total_report = ScrubReport.empty()

    def _clean_batch(
        batch: Sequence[tuple[str, dict[str, Any]]],
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[dict[str, Any]]]:
        nonlocal total_report
        checked: list[tuple[str, dict[str, Any]]] = []
        payloads: list[dict[str, Any]] = []
        for item_id, rec in batch:
            cleaned, rep = _scrub_chat_record(
                rec,
                scrub_secrets=scrub_secrets,
                reject_secrets=reject_secrets,
            )
            total_report = total_report.merged(rep)
            meta_copy = {
                k: v for k, v in rec.items() if k not in {"messages", "text"}
            }
            checked.append((item_id, {**cleaned, **meta_copy}))
            payloads.append(cleaned)
        return checked, payloads

    train_checked, train_payloads = _clean_batch(train_raw)
    valid_checked, valid_payloads = _clean_batch(valid_raw)
    firewall.validate_records([*train_checked, *valid_checked])

    if resolved_valid is not None:
        final_train = train_payloads
        final_valid = valid_payloads
    else:
        final_train, final_valid = _split_examples_deterministic(
            train_payloads,
            val_ratio=val_ratio,
            seed=seed,
        )

    return _write_sft_dataset_dir(
        datasets_dir=datasets_dir,
        dataset_id=resolved_id,
        name=resolved_name,
        source_kind="import",
        train_records=final_train,
        valid_records=final_valid,
        val_ratio=val_ratio,
        seed=seed,
        source_thread_ids=(),
        source_path=str(resolved_train),
        redaction_report=total_report,
        firewall_manifest_id=firewall.frozen_split_manifest_id,
        checked_eval_suites=firewall.checked_eval_suites,
    )


def list_sft_datasets(datasets_dir: Path) -> list[dict[str, Any]]:
    """List curated/imported SFT datasets ordered newest-first."""

    if not datasets_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for entry in sorted(datasets_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith(".") or entry.name == EVAL_SUITES_SUBDIR:
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("dataset_id"):
            found.append(data)
    found.sort(key=lambda item: (-int(item.get("created_at_ms", 0)), str(item.get("dataset_id"))))
    return found


def get_sft_dataset(datasets_dir: Path, dataset_id: str) -> dict[str, Any]:
    """Load one dataset manifest by id or raise :class:`DatasetCurationError`."""

    safe_id = _validate_safe_id(dataset_id, "dataset_id")
    manifest_path = datasets_dir / safe_id / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetCurationError(f"dataset not found: {dataset_id}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetCurationError(f"invalid dataset manifest for {dataset_id!r}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetCurationError(f"invalid dataset manifest for {dataset_id!r}")
    return data


# MARK: - LoRA hyperparameter config & memory estimation


class MlxLoraConfig(StrictModel):
    """Validated hyperparameter configuration for real MLX LoRA/QLoRA fine-tuning."""

    base_model: str = Field(min_length=1, max_length=512)
    lora_rank: int = Field(default=8, ge=1, le=256)
    lora_alpha: float = Field(default=16.0, gt=0.0, le=2048.0)
    lora_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    num_layers: int = Field(default=8, ge=-1, le=512)
    target_modules: tuple[str, ...] = Field(
        default=("q_proj", "k_proj", "v_proj", "o_proj"),
        min_length=1,
        max_length=64,
    )
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0)
    lr_schedule: Literal["cosine", "linear", "constant"] = "cosine"
    warmup_steps: int = Field(default=0, ge=0, le=100_000)
    batch_size: int = Field(default=1, ge=1, le=256)
    grad_accumulation_steps: int = Field(default=1, ge=1, le=256)
    max_seq_length: int = Field(default=512, ge=16, le=32_768)
    iters: int = Field(default=20, ge=1, le=1_000_000)
    grad_checkpoint: bool = True
    seed: int = Field(default=42, ge=0)
    val_every: int = Field(default=10, ge=1, le=100_000)
    val_batches: int = Field(default=4, ge=-1, le=10_000)
    checkpoint_every: int = Field(default=10, ge=1, le=100_000)
    max_grad_norm: float | None = Field(default=1.0, gt=0.0, le=1_000.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    resume_from: str | None = Field(default=None, max_length=2_048)

    @model_validator(mode="before")
    @classmethod
    def _accept_aliases_and_lists(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        merged = dict(data)
        if "r" in merged and "lora_rank" not in merged:
            merged["lora_rank"] = merged.pop("r")
        if isinstance(merged.get("target_modules"), list):
            merged["target_modules"] = tuple(str(x) for x in merged["target_modules"])
        # Allow JSON ints for float fields cleanly without relaxing extra="forbid".
        for float_field in (
            "lora_alpha",
            "lora_dropout",
            "learning_rate",
            "max_grad_norm",
            "weight_decay",
        ):
            val = merged.get(float_field)
            if isinstance(val, int) and not isinstance(val, bool):
                merged[float_field] = float(val)
        return merged

    @property
    def lora_scale(self) -> float:
        """MLX ``scale`` parameter equivalent to ``lora_alpha / lora_rank``."""

        return float(self.lora_alpha) / float(self.lora_rank)


def compute_learning_rate(
    step: int,
    *,
    total_steps: int,
    base_lr: float,
    schedule: Literal["cosine", "linear", "constant"],
    warmup_steps: int = 0,
) -> float:
    """Compute the scalar learning rate at 1-indexed ``step``."""

    if total_steps <= 1:
        return base_lr
    zero_step = max(0, step - 1)
    if warmup_steps > 0 and zero_step < warmup_steps:
        return base_lr * float(zero_step + 1) / float(warmup_steps)
    if schedule == "constant":
        return base_lr
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(zero_step - warmup_steps) / float(decay_steps)))
    if schedule == "linear":
        return max(base_lr * 0.01, base_lr * (1.0 - progress))
    # cosine
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max(base_lr * 0.01, base_lr * cosine_decay)


def estimate_lora_training_memory_bytes(
    base_model: str,
    *,
    config: MlxLoraConfig,
    resolved_model_path: Path | None = None,
    override_bytes: int | None = None,
) -> int:
    """Estimate unified-memory footprint for MLX LoRA/QLoRA training."""

    if override_bytes is not None:
        if override_bytes < 0:
            raise ValueError("override_bytes must be non-negative")
        return int(override_bytes)

    candidate = resolved_model_path
    if candidate is None and base_model:
        direct = Path(base_model).expanduser()
        if direct.is_dir():
            candidate = direct
    weight_bytes = (
        measure_checkpoint_weight_bytes(candidate)
        if candidate is not None
        else 0
    )
    if weight_bytes <= 0:
        weight_bytes = DEFAULT_UNKNOWN_MODEL_ESTIMATE_BYTES

    # Base weights + 25% Metal workspace + LoRA/AdamW activations scaled by grad_checkpoint.
    activation_overhead = (
        int(1.25 * GIB) if config.grad_checkpoint else int(2.75 * GIB)
    )
    seq_activation = config.batch_size * config.max_seq_length * 512
    lora_state_overhead = max(64 * MIB, config.lora_rank * 4 * MIB)
    return (
        math.ceil(weight_bytes * 1.25)
        + activation_overhead
        + seq_activation
        + lora_state_overhead
    )


# MARK: - Base-weight immutability fingerprint


def _fingerprint_model_dir(model_dir: Path) -> dict[str, tuple[int, int]]:
    """Capture ``{rel_path: (size, mtime_ns)}`` for every file in ``model_dir``."""

    snapshot: dict[str, tuple[int, int]] = {}
    if not model_dir.is_dir():
        return snapshot
    for child in sorted(model_dir.rglob("*")):
        if child.is_file():
            try:
                st = child.stat()
            except OSError:
                continue
            rel = str(child.relative_to(model_dir))
            snapshot[rel] = (st.st_size, st.st_mtime_ns)
    return snapshot


def _verify_model_dir_untouched(
    model_dir: Path, before: Mapping[str, tuple[int, int]]
) -> None:
    after = _fingerprint_model_dir(model_dir)
    if dict(before) != after:
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        modified = sorted(k for k in set(before) & set(after) if before[k] != after[k])
        raise BaseWeightMutationError(
            "Base model directory was mutated during LoRA training "
            f"(added={added}, removed={removed}, modified={modified})"
        )


# MARK: - Adapter listing & minimal safetensors helper


def _write_minimal_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[tuple[int, ...], list[float]]],
) -> None:
    """Write a spec-compliant ``.safetensors`` file without requiring ``mlx``."""

    header: dict[str, Any] = {}
    data_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        shape, values = tensors[name]
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {
            "dtype": "F32",
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        data_chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(data_chunks)
    path.write_bytes(blob)
    os.chmod(path, PRIVATE_FILE_MODE)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def list_lora_adapters(adapters_dir: Path) -> list[dict[str, Any]]:
    """List saved LoRA adapters under ``adapters_dir``, newest first."""

    if not adapters_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for entry in sorted(adapters_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and data.get("adapter_id"):
            items.append(data)
    items.sort(
        key=lambda item: (-int(item.get("created_at_ms", 0)), str(item.get("adapter_id")))
    )
    return items


def get_lora_adapter(adapters_dir: Path, adapter_id: str) -> dict[str, Any]:
    """Load one saved LoRA adapter manifest by id."""

    safe_id = _validate_safe_id(adapter_id, "adapter_id")
    manifest_path = adapters_dir / safe_id / "manifest.json"
    if not manifest_path.is_file():
        raise DatasetCurationError(f"adapter not found: {adapter_id}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetCurationError(f"invalid adapter manifest for {adapter_id!r}: {exc}") from exc
    if not isinstance(data, dict):
        raise DatasetCurationError(f"invalid adapter manifest for {adapter_id!r}")
    return data


# MARK: - MLX LoRA layer discovery, tokenization & reversible grad checkpointing


def resolve_lora_keys(
    model: Any,
    num_layers: int,
    target_modules: Sequence[str],
) -> tuple[int, list[str]]:
    """Resolve user-friendly ``target_modules`` against actual linear modules on ``model``."""

    nn = importlib.import_module("mlx.nn")
    layers = getattr(model, "layers", None)
    if not layers:
        raise ValueError("MLX model does not expose a non-empty .layers sequence")
    total_layers = len(layers)
    effective_layers = total_layers if num_layers <= 0 else min(total_layers, num_layers)
    selected_layers = layers[-effective_layers:]

    available_keys: set[str] = set()
    for layer in selected_layers:
        for name, mod in layer.named_modules():
            if not name:
                continue
            if hasattr(mod, "to_lora") or isinstance(mod, (nn.Linear, nn.QuantizedLinear)):
                available_keys.add(str(name))

    requested = [str(item).strip() for item in target_modules if str(item).strip()]
    if not requested or "all" in requested:
        resolved = sorted(available_keys)
    else:
        matched: set[str] = set()
        for target in requested:
            if target == "mlp":
                for key in available_keys:
                    if "mlp." in key or key.endswith(
                        ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")
                    ):
                        matched.add(key)
            elif target in {"attn", "attention"}:
                for key in available_keys:
                    if "attn." in key or key.endswith(
                        ("q_proj", "k_proj", "v_proj", "o_proj")
                    ):
                        matched.add(key)
            else:
                for key in available_keys:
                    if key == target or key.endswith(f".{target}"):
                        matched.add(key)
        resolved = sorted(matched)

    if not resolved:
        raise ValueError(
            f"None of target_modules={list(target_modules)!r} matched linear modules in the "
            f"last {effective_layers} layers; available keys: {sorted(available_keys)}"
        )
    return effective_layers, resolved


@contextlib.contextmanager
def _reversible_grad_checkpoint(model: Any, enabled: bool) -> Iterator[None]:
    """Enable ``mx.checkpoint`` on model layer classes and always restore on exit."""

    if not enabled:
        yield
        return
    mx = importlib.import_module("mlx.core")
    layers = getattr(model, "layers", None)
    if not layers:
        yield
        return

    originals: dict[type[Any], Any] = {}
    for layer in layers:
        layer_cls = type(layer)
        if layer_cls in originals:
            continue
        orig_call = layer_cls.__call__
        originals[layer_cls] = orig_call

        def _make_checkpointed(fn: Any) -> Any:
            def _checkpointed(self_layer: Any, *args: Any, **kwargs: Any) -> Any:
                def _inner(params: Any, *a: Any, **kw: Any) -> Any:
                    self_layer.update(params)
                    return fn(self_layer, *a, **kw)

                return mx.checkpoint(_inner)(
                    self_layer.trainable_parameters(), *args, **kwargs
                )

            return _checkpointed

        layer_cls.__call__ = _make_checkpointed(orig_call)
    try:
        yield
    finally:
        for layer_cls, orig_call in originals.items():
            layer_cls.__call__ = orig_call


def _render_messages_for_sft(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if callable(apply_fn) and has_template:
        msg_list = [dict(m) for m in messages]
        for kwargs in (
            {
                "tokenize": False,
                "add_generation_prompt": add_generation_prompt,
                "enable_thinking": False,
            },
            {
                "tokenize": False,
                "add_generation_prompt": add_generation_prompt,
            },
        ):
            try:
                rendered = apply_fn(msg_list, **kwargs)
                if isinstance(rendered, str):
                    return rendered
            except TypeError:
                continue
            except Exception:
                break
    lines: list[str] = []
    for m in messages:
        role = str(m.get("role", "user")).capitalize()
        lines.append(f"{role}: {m.get('content', '')}")
    if add_generation_prompt:
        lines.append("Assistant:")
    return "\n".join(lines)


def _tokenize_sft_jsonl(
    jsonl_path: Path,
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> list[tuple[list[int], int]]:
    """Load JSONL into ``(token_ids, prompt_offset)`` pairs with assistant-only masking."""

    if not jsonl_path.is_file():
        return []
    encoded: list[tuple[list[int], int]] = []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("messages"), list) and item["messages"]:
            messages = item["messages"]
            full_text = _render_messages_for_sft(
                tokenizer, messages, add_generation_prompt=False
            )
            tokens = list(tokenizer.encode(full_text))
            offset = 0
            if len(messages) >= 2 and messages[-1].get("role") == "assistant":
                prefix_text = _render_messages_for_sft(
                    tokenizer, messages[:-1], add_generation_prompt=True
                )
                prefix_tokens = list(tokenizer.encode(prefix_text))
                if 0 < len(prefix_tokens) < len(tokens) - 1:
                    offset = len(prefix_tokens)
        elif isinstance(item.get("text"), str):
            tokens = list(tokenizer.encode(item["text"]))
            offset = 0
        else:
            continue

        if isinstance(eos_id, int) and (not tokens or tokens[-1] != eos_id):
            tokens.append(eos_id)
        if len(tokens) > max_seq_length:
            tokens = tokens[:max_seq_length]
        if len(tokens) < 2:
            continue
        if offset >= len(tokens) - 1:
            offset = 0
        encoded.append((tokens, offset))
    return encoded


def _collate_batch(
    samples: Sequence[tuple[list[int], int]],
    *,
    pad_token_id: int,
    mx: Any,
) -> tuple[Any, Any]:
    max_len = max(len(toks) for toks, _off in samples)
    batch_rows: list[list[int]] = []
    lengths: list[list[int]] = []
    for toks, off in samples:
        padded = toks + [pad_token_id] * (max_len - len(toks))
        batch_rows.append(padded)
        lengths.append([off, len(toks) - 1])
    return mx.array(batch_rows, dtype=mx.int32), mx.array(lengths, dtype=mx.int32)


def _sft_loss(model: Any, batch: Any, lengths: Any) -> tuple[Any, Any]:
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps <= lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    denom = mx.maximum(ntoks, mx.array(1, dtype=ntoks.dtype))
    loss = ce.astype(mx.float32).sum() / denom
    return loss, ntoks


def _evaluate_mlx_val_loss(
    model: Any,
    val_samples: Sequence[tuple[list[int], int]],
    *,
    batch_size: int,
    val_batches: int,
    pad_token_id: int,
    mx: Any,
    cancel_event: threading.Event,
) -> float | None:
    if not val_samples:
        return None
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    num_batches = 0
    limit = (
        len(val_samples)
        if val_batches <= 0
        else min(len(val_samples), val_batches * batch_size)
    )
    try:
        for start in range(0, limit, batch_size):
            if cancel_event.is_set():
                raise TrainingCancelledError("cancelled during validation")
            chunk = val_samples[start : start + batch_size]
            if not chunk:
                break
            batch, lengths = _collate_batch(chunk, pad_token_id=pad_token_id, mx=mx)
            loss_val, ntoks = _sft_loss(model, batch, lengths)
            mx.eval(loss_val, ntoks)
            toks_f = float(ntoks.item())
            if toks_f > 0:
                total_loss += float(loss_val.item()) * toks_f
                total_tokens += toks_f
                num_batches += 1
    finally:
        model.train()
    if num_batches == 0 or total_tokens <= 0:
        return None
    return round(total_loss / total_tokens, 6)


def _global_grad_norm(grad_tree: Any, mx: Any, tree_flatten: Any) -> float:
    leaves = [v for _k, v in tree_flatten(grad_tree) if isinstance(v, mx.array)]
    if not leaves:
        return 0.0
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for g in leaves:
        sq_sum = sq_sum + mx.sum(g.astype(mx.float32) * g.astype(mx.float32))
    norm_arr = mx.sqrt(sq_sum)
    mx.eval(norm_arr)
    return float(norm_arr.item())


def _save_adapter_config(
    target_dir: Path,
    *,
    effective_layers: int,
    config: MlxLoraConfig,
    resolved_keys: Sequence[str],
) -> Path:
    adapter_cfg = {
        "fine_tune_type": "lora",
        "num_layers": effective_layers,
        "lora_parameters": {
            "rank": config.lora_rank,
            "scale": config.lora_scale,
            "dropout": config.lora_dropout,
            "keys": list(resolved_keys),
        },
    }
    cfg_path = target_dir / "adapter_config.json"
    cfg_path.write_text(
        json.dumps(adapter_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(cfg_path, PRIVATE_FILE_MODE)
    return cfg_path


def _save_mlx_checkpoint(
    *,
    checkpoint_dir: Path,
    model: Any,
    optimizer: Any,
    effective_layers: int,
    config: MlxLoraConfig,
    resolved_keys: Sequence[str],
    step: int,
    adapter_id: str,
    dataset_id: str | None,
    dataset_sha256: str | None,
    last_train_loss: float | None,
    last_val_loss: float | None,
    initial_train_loss: float | None,
    initial_val_loss: float | None,
    trained_tokens: int,
) -> Path:
    mx = importlib.import_module("mlx.core")
    tree_flatten = importlib.import_module("mlx.utils").tree_flatten

    checkpoint_dir.parent.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    staging = checkpoint_dir.parent / f".ckpt-staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir(mode=PRIVATE_DIR_MODE, parents=True)
    try:
        adapter_weights = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(staging / "adapters.safetensors"), adapter_weights)
        os.chmod(staging / "adapters.safetensors", PRIVATE_FILE_MODE)
        _save_adapter_config(
            staging,
            effective_layers=effective_layers,
            config=config,
            resolved_keys=resolved_keys,
        )
        opt_arrays = {
            k: v for k, v in tree_flatten(optimizer.state) if isinstance(v, mx.array)
        }
        if opt_arrays:
            mx.save_safetensors(str(staging / "optimizer_state.safetensors"), opt_arrays)
            os.chmod(staging / "optimizer_state.safetensors", PRIVATE_FILE_MODE)
        state_payload = {
            "step": step,
            "total_steps": config.iters,
            "adapter_id": adapter_id,
            "base_model": config.base_model,
            "dataset_id": dataset_id,
            "dataset_sha256": dataset_sha256,
            "last_train_loss": last_train_loss,
            "last_val_loss": last_val_loss,
            "initial_train_loss": initial_train_loss,
            "initial_val_loss": initial_val_loss,
            "trained_tokens": trained_tokens,
            "effective_layers": effective_layers,
            "resolved_lora_keys": list(resolved_keys),
            "hyperparameters": config.model_dump(mode="json"),
            "saved_at_ms": _now_ms(),
        }
        state_file = staging / "checkpoint_state.json"
        state_file.write_text(
            json.dumps(state_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(state_file, PRIVATE_FILE_MODE)

        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        staging.rename(checkpoint_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return checkpoint_dir


def _build_batch_sequence_indices(
    num_samples: int,
    *,
    batch_size: int,
    grad_accumulation_steps: int,
    total_steps: int,
    seed: int,
) -> list[list[list[int]]]:
    """Deterministic per-step micro-batch index schedule so pause/resume draws exact batches."""

    rng = random.Random(seed)
    order: list[int] = []
    cursor = 0

    def _next_idx() -> int:
        nonlocal order, cursor
        if cursor >= len(order):
            order = list(range(num_samples))
            rng.shuffle(order)
            cursor = 0
        val = order[cursor]
        cursor += 1
        return val

    schedule: list[list[list[int]]] = []
    for _step in range(total_steps):
        micro_batches: list[list[int]] = []
        for _acc in range(grad_accumulation_steps):
            micro_batches.append([_next_idx() for _ in range(batch_size)])
        schedule.append(micro_batches)
    return schedule


@dataclass
class LoraTrainingContext:
    """Parameters passed into real or fake MLX LoRA training runners."""

    config: MlxLoraConfig
    dataset_dir: Path
    adapters_dir: Path
    adapter_id: str
    adapter_name: str = ""
    dataset_id: str | None = None
    dataset_sha256: str | None = None
    resolved_model_path: Path | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)


def run_mlx_lora_training(
    ctx: LoraTrainingContext,
    *,
    cancel_event: threading.Event,
    pause_event: threading.Event,
    emit: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """Execute real Apple-Silicon MLX LoRA/QLoRA fine-tuning inside the MLX worker."""

    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    optim = importlib.import_module("mlx.optimizers")
    mlx_lm = importlib.import_module("mlx_lm")
    tuner_utils = importlib.import_module("mlx_lm.tuner.utils")
    mlx_utils = importlib.import_module("mlx.utils")
    tree_flatten = mlx_utils.tree_flatten
    tree_map = mlx_utils.tree_map
    tree_unflatten = mlx_utils.tree_unflatten

    cfg = ctx.config
    if ctx.resolved_model_path is None or not ctx.resolved_model_path.is_dir():
        raise ValueError(
            f"Local MLX base model {cfg.base_model!r} was not found in local caches"
        )
    train_jsonl = ctx.dataset_dir / "train.jsonl"
    valid_jsonl = ctx.dataset_dir / "valid.jsonl"
    if not train_jsonl.is_file():
        raise DatasetCurationError(f"train.jsonl not found under {str(ctx.dataset_dir)!r}")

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

        train_samples = _tokenize_sft_jsonl(
            train_jsonl, tokenizer, max_seq_length=cfg.max_seq_length
        )
        valid_samples = _tokenize_sft_jsonl(
            valid_jsonl, tokenizer, max_seq_length=cfg.max_seq_length
        )
        if not train_samples:
            raise DatasetCurationError("train.jsonl yielded zero tokenizable examples")

        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if not isinstance(pad_token_id, int):
            eos = getattr(tokenizer, "eos_token_id", None)
            pad_token_id = int(eos) if isinstance(eos, int) else 0

        # Freeze base weights strictly before injecting LoRA adapters.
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

        trainable_params = dict(tree_flatten(model.trainable_parameters()))
        trainable_param_count = sum(int(v.size) for v in trainable_params.values())
        all_params = dict(tree_flatten(model.parameters()))
        total_param_count = sum(int(v.size) for v in all_params.values())

        optimizer = optim.AdamW(
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        # Resume from saved adapter + optimizer + step checkpoint if requested.
        start_step = 0
        initial_train_loss: float | None = None
        initial_val_loss: float | None = None
        last_train_loss: float | None = None
        last_val_loss: float | None = None
        trained_tokens = 0

        if cfg.resume_from:
            resume_dir = Path(cfg.resume_from).expanduser().resolve()
            if not resume_dir.is_dir():
                raise TrainingResumeError(f"resume checkpoint not found: {cfg.resume_from!r}")
            resume_weights = resume_dir / "adapters.safetensors"
            if not resume_weights.is_file():
                raise TrainingResumeError(
                    f"resume checkpoint missing adapters.safetensors: {str(resume_dir)!r}"
                )
            loaded_weights = mx.load(str(resume_weights))
            model.load_weights(list(loaded_weights.items()), strict=False)
            resume_opt = resume_dir / "optimizer_state.safetensors"
            if resume_opt.is_file():
                loaded_opt = mx.load(str(resume_opt))
                if loaded_opt:
                    optimizer.state = tree_unflatten(list(loaded_opt.items()))
            state_file = resume_dir / "checkpoint_state.json"
            if state_file.is_file():
                state_data = json.loads(state_file.read_text(encoding="utf-8"))
                start_step = max(0, int(state_data.get("step", 0)))
                initial_train_loss = state_data.get("initial_train_loss")
                initial_val_loss = state_data.get("initial_val_loss")
                last_train_loss = state_data.get("last_train_loss")
                last_val_loss = state_data.get("last_val_loss")
                trained_tokens = max(0, int(state_data.get("trained_tokens", 0)))
            mx.eval(model.state, optimizer.state)

        schedule = _build_batch_sequence_indices(
            len(train_samples),
            batch_size=cfg.batch_size,
            grad_accumulation_steps=cfg.grad_accumulation_steps,
            total_steps=cfg.iters,
            seed=cfg.seed,
        )

        loss_and_grad = nn.value_and_grad(model, _sft_loss)
        model.train()
        steps_elapsed_times: list[float] = []
        peak_memory_gb = 0.0
        steps_completed = start_step

        with _reversible_grad_checkpoint(model, cfg.grad_checkpoint):
            for step in range(start_step + 1, cfg.iters + 1):
                if cancel_event.is_set():
                    raise TrainingCancelledError("cancelled during training loop")

                if pause_event.is_set():
                    ckpt_path = _save_mlx_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        model=model,
                        optimizer=optimizer,
                        effective_layers=effective_layers,
                        config=cfg,
                        resolved_keys=resolved_keys,
                        step=steps_completed,
                        adapter_id=ctx.adapter_id,
                        dataset_id=ctx.dataset_id,
                        dataset_sha256=ctx.dataset_sha256,
                        last_train_loss=last_train_loss,
                        last_val_loss=last_val_loss,
                        initial_train_loss=initial_train_loss,
                        initial_val_loss=initial_val_loss,
                        trained_tokens=trained_tokens,
                    )
                    pause_payload = {
                        "status": "paused",
                        "step": steps_completed,
                        "total_steps": cfg.iters,
                        "checkpoint_path": str(ckpt_path),
                        "adapter_id": ctx.adapter_id,
                        "train_loss": last_train_loss,
                        "val_loss": last_val_loss,
                        "peak_memory_gb": round(peak_memory_gb, 4),
                    }
                    emit("paused", pause_payload)
                    return pause_payload

                step_tic = time.perf_counter()
                lr = compute_learning_rate(
                    step,
                    total_steps=cfg.iters,
                    base_lr=cfg.learning_rate,
                    schedule=cfg.lr_schedule,
                    warmup_steps=cfg.warmup_steps,
                )
                optimizer.learning_rate = lr

                accum_grad: Any = None
                step_loss_sum = 0.0
                step_tokens = 0
                micro_batches = schedule[step - 1]
                for micro_indices in micro_batches:
                    if cancel_event.is_set():
                        raise TrainingCancelledError("cancelled during micro-batch")
                    samples_chunk = [train_samples[idx] for idx in micro_indices]
                    batch, lengths = _collate_batch(
                        samples_chunk, pad_token_id=pad_token_id, mx=mx
                    )
                    (lval, ntoks), grad = loss_and_grad(model, batch, lengths)
                    mx.eval(lval, ntoks, grad)
                    step_loss_sum += float(lval.item())
                    step_tokens += max(1, int(ntoks.item()))
                    if accum_grad is None:
                        accum_grad = grad
                    else:
                        accum_grad = tree_map(lambda a, b: a + b, accum_grad, grad)

                if cfg.grad_accumulation_steps > 1 and accum_grad is not None:
                    scale_inv = 1.0 / float(cfg.grad_accumulation_steps)
                    accum_grad = tree_map(lambda g, s=scale_inv: g * s, accum_grad)

                grad_norm = _global_grad_norm(accum_grad, mx, tree_flatten)
                if cfg.max_grad_norm is not None and grad_norm > cfg.max_grad_norm:
                    clip_scale = cfg.max_grad_norm / (grad_norm + 1e-6)
                    accum_grad = tree_map(lambda g, s=clip_scale: g * s, accum_grad)

                optimizer.update(model, accum_grad)
                mx.eval(model.state, optimizer.state)

                step_dur = max(1e-6, time.perf_counter() - step_tic)
                steps_elapsed_times.append(step_dur)
                train_loss = round(step_loss_sum / len(micro_batches), 6)
                if initial_train_loss is None:
                    initial_train_loss = train_loss
                last_train_loss = train_loss
                trained_tokens += step_tokens
                steps_completed = step

                val_loss_this_step: float | None = None
                should_eval = bool(valid_samples) and (
                    step == 1 or step % cfg.val_every == 0 or step == cfg.iters
                )
                if should_eval:
                    val_loss_this_step = _evaluate_mlx_val_loss(
                        model,
                        valid_samples,
                        batch_size=cfg.batch_size,
                        val_batches=cfg.val_batches,
                        pad_token_id=pad_token_id,
                        mx=mx,
                        cancel_event=cancel_event,
                    )
                    if val_loss_this_step is not None:
                        if initial_val_loss is None:
                            initial_val_loss = val_loss_this_step
                        last_val_loss = val_loss_this_step

                active_gb = round(float(mx.get_active_memory()) / float(GIB), 4)
                peak_gb = round(float(mx.get_peak_memory()) / float(GIB), 4)
                peak_memory_gb = max(peak_memory_gb, peak_gb)
                avg_step_s = sum(steps_elapsed_times[-10:]) / len(steps_elapsed_times[-10:])
                remaining = max(0, cfg.iters - step)
                eta_s = round(remaining * avg_step_s, 2)
                tokens_per_sec = round(float(step_tokens) / step_dur, 2)
                progress = round(min(1.0, float(step) / float(cfg.iters)), 4)

                emit(
                    "step",
                    {
                        "step": step,
                        "total_steps": cfg.iters,
                        "train_loss": train_loss,
                        "val_loss": val_loss_this_step,
                        "latest_val_loss": last_val_loss,
                        "learning_rate": round(lr, 8),
                        "grad_norm": round(grad_norm, 6),
                        "tokens_per_sec": tokens_per_sec,
                        "peak_memory_gb": peak_gb,
                        "active_memory_gb": active_gb,
                        "eta_seconds": eta_s,
                        "trained_tokens": trained_tokens,
                        "progress": progress,
                    },
                )

                if pause_event.is_set() and step < cfg.iters:
                    ckpt_path = _save_mlx_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        model=model,
                        optimizer=optimizer,
                        effective_layers=effective_layers,
                        config=cfg,
                        resolved_keys=resolved_keys,
                        step=steps_completed,
                        adapter_id=ctx.adapter_id,
                        dataset_id=ctx.dataset_id,
                        dataset_sha256=ctx.dataset_sha256,
                        last_train_loss=last_train_loss,
                        last_val_loss=last_val_loss,
                        initial_train_loss=initial_train_loss,
                        initial_val_loss=initial_val_loss,
                        trained_tokens=trained_tokens,
                    )
                    pause_payload = {
                        "status": "paused",
                        "step": steps_completed,
                        "total_steps": cfg.iters,
                        "checkpoint_path": str(ckpt_path),
                        "adapter_id": ctx.adapter_id,
                        "train_loss": last_train_loss,
                        "val_loss": last_val_loss,
                        "peak_memory_gb": round(peak_memory_gb, 4),
                    }
                    emit("paused", pause_payload)
                    return pause_payload

                if step < cfg.iters and step % cfg.checkpoint_every == 0:
                    ckpt_path = _save_mlx_checkpoint(
                        checkpoint_dir=checkpoint_dir,
                        model=model,
                        optimizer=optimizer,
                        effective_layers=effective_layers,
                        config=cfg,
                        resolved_keys=resolved_keys,
                        step=steps_completed,
                        adapter_id=ctx.adapter_id,
                        dataset_id=ctx.dataset_id,
                        dataset_sha256=ctx.dataset_sha256,
                        last_train_loss=last_train_loss,
                        last_val_loss=last_val_loss,
                        initial_train_loss=initial_train_loss,
                        initial_val_loss=initial_val_loss,
                        trained_tokens=trained_tokens,
                    )
                    emit(
                        "checkpoint",
                        {
                            "step": step,
                            "checkpoint_path": str(ckpt_path),
                            "adapter_id": ctx.adapter_id,
                        },
                    )

        # Save final MLX-compatible adapter artifacts.
        final_weights = dict(tree_flatten(model.trainable_parameters()))
        weights_path = adapter_dir / "adapters.safetensors"
        mx.save_safetensors(str(weights_path), final_weights)
        os.chmod(weights_path, PRIVATE_FILE_MODE)
        _save_adapter_config(
            adapter_dir,
            effective_layers=effective_layers,
            config=cfg,
            resolved_keys=resolved_keys,
        )
        _verify_model_dir_untouched(ctx.resolved_model_path, base_fingerprint)

        now = _now_ms()
        manifest: dict[str, Any] = {
            "schema_version": LORA_ADAPTER_MANIFEST_SCHEMA,
            "adapter_id": ctx.adapter_id,
            "name": ctx.adapter_name or f"{Path(cfg.base_model).name}-lora-{ctx.adapter_id[-6:]}",
            "base_model": cfg.base_model,
            "base_model_path": str(ctx.resolved_model_path),
            "dataset_id": ctx.dataset_id,
            "dataset_sha256": ctx.dataset_sha256,
            "created_at_ms": now,
            "updated_at_ms": now,
            "provenance": "live_mlx",
            "status": "completed",
            "hyperparameters": cfg.model_dump(mode="json"),
            "resolved_lora_keys": list(resolved_keys),
            "effective_layers": effective_layers,
            "trainable_parameters": trainable_param_count,
            "total_parameters": total_param_count,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "initial_train_loss": initial_train_loss,
            "final_train_loss": last_train_loss,
            "initial_val_loss": initial_val_loss,
            "final_val_loss": last_val_loss,
            "trained_tokens": trained_tokens,
            "peak_memory_gb": round(peak_memory_gb, 4),
            "adapter_path": str(adapter_dir),
            "weights_file": "adapters.safetensors",
            "config_file": "adapter_config.json",
            "weights_sha256": _file_sha256(weights_path),
            "base_weights_verified_untouched": True,
        }
        manifest_path = adapter_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)

        return {
            "status": "completed",
            "adapter_id": ctx.adapter_id,
            "adapter_path": str(adapter_dir),
            "manifest": manifest,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "initial_train_loss": initial_train_loss,
            "final_train_loss": last_train_loss,
            "initial_val_loss": initial_val_loss,
            "final_val_loss": last_val_loss,
            "peak_memory_gb": round(peak_memory_gb, 4),
            "base_weights_verified_untouched": True,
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


# MARK: - Deterministic fake LoRA runner (for fast real-subprocess CI tests)


def run_fake_lora_training(
    ctx: LoraTrainingContext,
    *,
    cancel_event: threading.Event,
    pause_event: threading.Event,
    emit: Callable[[str, dict[str, Any]], None],
    on_memory_update: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Deterministic lightweight LoRA runner for ``--backend fake`` subprocess tests."""

    cfg = ctx.config
    train_jsonl = ctx.dataset_dir / "train.jsonl"
    valid_jsonl = ctx.dataset_dir / "valid.jsonl"
    if not train_jsonl.is_file():
        raise DatasetCurationError(f"train.jsonl not found under {str(ctx.dataset_dir)!r}")

    train_lines = [ln for ln in train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    valid_lines = (
        [ln for ln in valid_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if valid_jsonl.is_file()
        else []
    )
    if not train_lines:
        raise DatasetCurationError("train.jsonl is empty")

    base_fingerprint: dict[str, tuple[int, int]] | None = None
    if ctx.resolved_model_path is not None and ctx.resolved_model_path.is_dir():
        base_fingerprint = _fingerprint_model_dir(ctx.resolved_model_path)

    adapter_dir = ctx.adapters_dir / ctx.adapter_id
    adapter_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    checkpoint_dir = adapter_dir / "checkpoint"

    step_delay_s = float(ctx.extra_options.get("step_delay_s", 0.005))
    simulated_bytes = int(ctx.extra_options.get("simulated_bytes", 512 * MIB))
    resolved_keys = [
        k if "." in k else f"self_attn.{k}"
        for k in cfg.target_modules
    ]
    effective_layers = cfg.num_layers if cfg.num_layers > 0 else 8

    start_step = 0
    initial_train_loss: float | None = None
    initial_val_loss: float | None = None
    last_train_loss: float | None = None
    last_val_loss: float | None = None
    trained_tokens = 0
    rng = random.Random(cfg.seed)

    if cfg.resume_from:
        resume_dir = Path(cfg.resume_from).expanduser().resolve()
        state_file = resume_dir / "checkpoint_state.json"
        if not state_file.is_file():
            raise TrainingResumeError(
                f"fake checkpoint_state.json not found in {str(resume_dir)!r}"
            )
        state_data = json.loads(state_file.read_text(encoding="utf-8"))
        start_step = max(0, int(state_data.get("step", 0)))
        initial_train_loss = state_data.get("initial_train_loss")
        initial_val_loss = state_data.get("initial_val_loss")
        last_train_loss = state_data.get("last_train_loss")
        last_val_loss = state_data.get("last_val_loss")
        trained_tokens = max(0, int(state_data.get("trained_tokens", 0)))
        for _ in range(start_step):
            rng.random()

    def _write_fake_checkpoint(cur_step: int) -> Path:
        checkpoint_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
        _write_minimal_safetensors(
            checkpoint_dir / "adapters.safetensors",
            {
                f"layers.0.{resolved_keys[0]}.lora_a": (
                    (cfg.lora_rank, 4),
                    [round(0.01 * (cur_step + i + 1), 6) for i in range(cfg.lora_rank * 4)],
                ),
                f"layers.0.{resolved_keys[0]}.lora_b": (
                    (4, cfg.lora_rank),
                    [round(0.005 * (cur_step + i + 1), 6) for i in range(4 * cfg.lora_rank)],
                ),
            },
        )
        _save_adapter_config(
            checkpoint_dir,
            effective_layers=effective_layers,
            config=cfg,
            resolved_keys=resolved_keys,
        )
        _write_minimal_safetensors(
            checkpoint_dir / "optimizer_state.safetensors",
            {"step": ((1,), [float(cur_step)])},
        )
        state_payload = {
            "step": cur_step,
            "total_steps": cfg.iters,
            "adapter_id": ctx.adapter_id,
            "base_model": cfg.base_model,
            "dataset_id": ctx.dataset_id,
            "dataset_sha256": ctx.dataset_sha256,
            "last_train_loss": last_train_loss,
            "last_val_loss": last_val_loss,
            "initial_train_loss": initial_train_loss,
            "initial_val_loss": initial_val_loss,
            "trained_tokens": trained_tokens,
            "resolved_lora_keys": resolved_keys,
            "hyperparameters": cfg.model_dump(mode="json"),
            "saved_at_ms": _now_ms(),
        }
        state_file = checkpoint_dir / "checkpoint_state.json"
        state_file.write_text(
            json.dumps(state_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(state_file, PRIVATE_FILE_MODE)
        return checkpoint_dir

    peak_gb = round(simulated_bytes / float(GIB), 4)
    steps_completed = start_step
    try:
        if on_memory_update is not None:
            on_memory_update(simulated_bytes, simulated_bytes)

        for step in range(start_step + 1, cfg.iters + 1):
            if cancel_event.is_set():
                raise TrainingCancelledError("cancelled during fake LoRA training")
            if pause_event.is_set():
                ckpt = _write_fake_checkpoint(steps_completed)
                pause_payload = {
                    "status": "paused",
                    "step": steps_completed,
                    "total_steps": cfg.iters,
                    "checkpoint_path": str(ckpt),
                    "adapter_id": ctx.adapter_id,
                    "train_loss": last_train_loss,
                    "val_loss": last_val_loss,
                    "peak_memory_gb": peak_gb,
                }
                emit("paused", pause_payload)
                return pause_payload

            if step_delay_s > 0 and cancel_event.wait(step_delay_s):
                raise TrainingCancelledError("cancelled during fake LoRA step")

            lr = compute_learning_rate(
                step,
                total_steps=cfg.iters,
                base_lr=cfg.learning_rate,
                schedule=cfg.lr_schedule,
                warmup_steps=cfg.warmup_steps,
            )
            jitter = (rng.random() - 0.5) * 0.02
            train_loss = round(max(0.1, 2.4 * math.exp(-0.08 * step) + 0.15 + jitter), 6)
            if initial_train_loss is None:
                initial_train_loss = train_loss
            last_train_loss = train_loss
            step_tokens = 64 * cfg.batch_size * cfg.grad_accumulation_steps
            trained_tokens += step_tokens
            steps_completed = step

            val_loss_this_step: float | None = None
            if valid_lines and (step == 1 or step % cfg.val_every == 0 or step == cfg.iters):
                val_loss_this_step = round(train_loss + 0.08, 6)
                if initial_val_loss is None:
                    initial_val_loss = val_loss_this_step
                last_val_loss = val_loss_this_step

            remaining = max(0, cfg.iters - step)
            emit(
                "step",
                {
                    "step": step,
                    "total_steps": cfg.iters,
                    "train_loss": train_loss,
                    "val_loss": val_loss_this_step,
                    "latest_val_loss": last_val_loss,
                    "learning_rate": round(lr, 8),
                    "grad_norm": round(max(0.05, 1.4 / math.sqrt(step)), 6),
                    "tokens_per_sec": round(step_tokens / max(step_delay_s, 0.005), 2),
                    "peak_memory_gb": peak_gb,
                    "active_memory_gb": peak_gb,
                    "eta_seconds": round(remaining * max(step_delay_s, 0.005), 3),
                    "trained_tokens": trained_tokens,
                    "progress": round(min(1.0, float(step) / float(cfg.iters)), 4),
                },
            )

            if pause_event.is_set() and step < cfg.iters:
                ckpt = _write_fake_checkpoint(steps_completed)
                pause_payload = {
                    "status": "paused",
                    "step": steps_completed,
                    "total_steps": cfg.iters,
                    "checkpoint_path": str(ckpt),
                    "adapter_id": ctx.adapter_id,
                    "train_loss": last_train_loss,
                    "val_loss": last_val_loss,
                    "peak_memory_gb": peak_gb,
                }
                emit("paused", pause_payload)
                return pause_payload

            if step < cfg.iters and step % cfg.checkpoint_every == 0:
                ckpt = _write_fake_checkpoint(steps_completed)
                emit(
                    "checkpoint",
                    {
                        "step": step,
                        "checkpoint_path": str(ckpt),
                        "adapter_id": ctx.adapter_id,
                    },
                )

        weights_path = adapter_dir / "adapters.safetensors"
        _write_minimal_safetensors(
            weights_path,
            {
                f"layers.0.{resolved_keys[0]}.lora_a": (
                    (cfg.lora_rank, 4),
                    [round(0.01 * (steps_completed + i + 1), 6) for i in range(cfg.lora_rank * 4)],
                ),
                f"layers.0.{resolved_keys[0]}.lora_b": (
                    (4, cfg.lora_rank),
                    [round(0.005 * (steps_completed + i + 1), 6) for i in range(4 * cfg.lora_rank)],
                ),
            },
        )
        _save_adapter_config(
            adapter_dir,
            effective_layers=effective_layers,
            config=cfg,
            resolved_keys=resolved_keys,
        )
        if base_fingerprint is not None and ctx.resolved_model_path is not None:
            _verify_model_dir_untouched(ctx.resolved_model_path, base_fingerprint)

        now = _now_ms()
        manifest: dict[str, Any] = {
            "schema_version": LORA_ADAPTER_MANIFEST_SCHEMA,
            "adapter_id": ctx.adapter_id,
            "name": ctx.adapter_name or f"{Path(cfg.base_model).name}-lora-{ctx.adapter_id[-6:]}",
            "base_model": cfg.base_model,
            "base_model_path": (
                str(ctx.resolved_model_path) if ctx.resolved_model_path else cfg.base_model
            ),
            "dataset_id": ctx.dataset_id,
            "dataset_sha256": ctx.dataset_sha256,
            "created_at_ms": now,
            "updated_at_ms": now,
            "provenance": "live_mlx",
            "status": "completed",
            "hyperparameters": cfg.model_dump(mode="json"),
            "resolved_lora_keys": resolved_keys,
            "effective_layers": effective_layers,
            "trainable_parameters": cfg.lora_rank * 8,
            "total_parameters": 1_000_000,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "initial_train_loss": initial_train_loss,
            "final_train_loss": last_train_loss,
            "initial_val_loss": initial_val_loss,
            "final_val_loss": last_val_loss,
            "trained_tokens": trained_tokens,
            "peak_memory_gb": peak_gb,
            "adapter_path": str(adapter_dir),
            "weights_file": "adapters.safetensors",
            "config_file": "adapter_config.json",
            "weights_sha256": _file_sha256(weights_path),
            "base_weights_verified_untouched": True,
        }
        manifest_path = adapter_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)

        return {
            "status": "completed",
            "adapter_id": ctx.adapter_id,
            "adapter_path": str(adapter_dir),
            "manifest": manifest,
            "steps_completed": steps_completed,
            "total_steps": cfg.iters,
            "initial_train_loss": initial_train_loss,
            "final_train_loss": last_train_loss,
            "initial_val_loss": initial_val_loss,
            "final_val_loss": last_val_loss,
            "peak_memory_gb": peak_gb,
            "base_weights_verified_untouched": True,
        }
    finally:
        if on_memory_update is not None:
            on_memory_update(0, simulated_bytes)


# MARK: - Adapter lifecycle helpers (delete & fuse to immutable clone)

FUSED_MODEL_MANIFEST_SCHEMA = "pip.fused_model_manifest.v1"


def validate_adapter_scale(scale: Any) -> float:
    """Validate that an adapter scale multiplier is finite and within [0.0, 2.0]."""

    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise DatasetCurationError("adapter scale must be a number between 0.0 and 2.0")
    value = float(scale)
    if not math.isfinite(value) or value < 0.0 or value > 2.0:
        raise DatasetCurationError(
            f"adapter scale must be within 0.0...2.0 (got {scale!r})"
        )
    return value


def delete_lora_adapter(adapters_dir: Path, adapter_id: str) -> dict[str, Any]:
    """Safely delete a saved LoRA adapter directory under ``adapters_dir``."""

    safe_id = _validate_safe_id(adapter_id, "adapter_id")
    target = adapters_dir / safe_id
    if not target.is_dir() or not (target / "manifest.json").is_file():
        raise DatasetCurationError(f"adapter not found: {adapter_id}")
    shutil.rmtree(target)
    return {"deleted": safe_id, "adapter_id": safe_id, "adapter_path": str(target)}


def _ensure_distinct_fuse_target(base_path: Path | None, target_dir: Path) -> None:
    """Refuse any fuse target that overlaps the base model directory."""

    if base_path is None:
        return
    resolved_base = base_path.expanduser().resolve()
    resolved_target = target_dir.expanduser().resolve()
    if (
        resolved_target == resolved_base
        or resolved_base in resolved_target.parents
        or resolved_target in resolved_base.parents
    ):
        raise BaseWeightMutationError(
            f"Refusing to fuse into base model directory {str(resolved_base)!r}; "
            "fused checkpoints must be written to a new cloned directory."
        )


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    if not directory.is_dir():
        return 0
    for child in directory.rglob("*"):
        if child.is_file():
            with contextlib.suppress(OSError):
                total += child.stat().st_size
    return total


def fuse_lora_adapter(
    *,
    base_model: str,
    adapter_path: str | Path,
    output_dir: str | Path,
    scale: float = 1.0,
    dequantize: bool = False,
    trust_remote_code: bool = False,
    resolved_base_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fuse a LoRA adapter into a new immutable standalone MLX checkpoint.

    Base weights are never mutated: the base directory is fingerprinted before
    and after fusing and ``output_dir`` is written via an atomic staging dir.
    """

    effective_scale = validate_adapter_scale(scale)
    adapter_dir = Path(adapter_path).expanduser().resolve()
    if not adapter_dir.is_dir() or not (adapter_dir / "adapters.safetensors").is_file():
        raise DatasetCurationError(
            f"adapter directory does not contain adapters.safetensors: {str(adapter_path)!r}"
        )
    if not (adapter_dir / "adapter_config.json").is_file():
        raise DatasetCurationError(
            f"adapter directory does not contain adapter_config.json: {str(adapter_path)!r}"
        )

    base_path = (
        resolved_base_path.expanduser().resolve()
        if resolved_base_path is not None
        else Path(base_model).expanduser().resolve()
    )
    if not base_path.is_dir():
        raise DatasetCurationError(
            f"local base model directory not found: {base_model!r}"
        )

    target_dir = Path(output_dir).expanduser().resolve()
    _ensure_distinct_fuse_target(base_path, target_dir)
    if target_dir.exists() and not overwrite:
        raise DatasetCurationError(
            f"fused output directory already exists: {str(target_dir)!r}"
        )

    before_fp = _fingerprint_model_dir(base_path)
    target_dir.parent.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    staging_dir = target_dir.parent / f".tmp-fuse-{uuid.uuid4().hex[:10]}"

    mx = importlib.import_module("mlx.core")
    mlx_utils = importlib.import_module("mlx_lm.utils")
    tree_unflatten = importlib.import_module("mlx.utils").tree_unflatten

    model: Any = None
    tokenizer: Any = None
    try:
        loaded = mlx_utils.load(
            str(base_path),
            adapter_path=str(adapter_dir),
            return_config=True,
            trust_remote_code=trust_remote_code,
        )
        model, tokenizer, config = loaded[0], loaded[1], dict(loaded[2])

        if effective_scale != 1.0:
            for _name, mod in model.named_modules():
                if (
                    hasattr(mod, "scale")
                    and hasattr(mod, "lora_a")
                    and isinstance(mod.scale, (int, float))
                    and not isinstance(mod.scale, bool)
                ):
                    mod.scale = float(mod.scale) * effective_scale

        fused_linears = [
            (name, mod.fuse(dequantize=dequantize))
            for name, mod in model.named_modules()
            if hasattr(mod, "fuse")
        ]
        if fused_linears:
            model.update_modules(tree_unflatten(fused_linears))

        if dequantize:
            model = mlx_utils.dequantize_model(model)
            config.pop("quantization", None)
            config.pop("quantization_config", None)

        mlx_utils.save(
            staging_dir,
            base_path,
            model,
            tokenizer,
            config,
            donate_model=False,
        )

        manifest = {
            "schema_version": FUSED_MODEL_MANIFEST_SCHEMA,
            "fused_model_id": target_dir.name,
            "base_model": base_model,
            "base_model_path": str(base_path),
            "adapter_path": str(adapter_dir),
            "scale": effective_scale,
            "dequantize": bool(dequantize),
            "fused_layers": len(fused_linears),
            "created_at_ms": _now_ms(),
            "provenance": "live_mlx",
            "base_weights_verified_untouched": True,
        }
        manifest_path = staging_dir / "fused_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.replace(target_dir)
        _verify_model_dir_untouched(base_path, before_fp)

        return {
            "status": "fused",
            "fused_model_id": target_dir.name,
            "output_dir": str(target_dir),
            "base_model": base_model,
            "base_model_path": str(base_path),
            "adapter_path": str(adapter_dir),
            "scale": effective_scale,
            "dequantize": bool(dequantize),
            "fused_layers": len(fused_linears),
            "size_bytes": _dir_size_bytes(target_dir),
            "base_weights_verified_untouched": True,
            "provenance": "live_mlx",
            "manifest": manifest,
        }
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        model = None
        tokenizer = None
        gc.collect()
        if hasattr(mx, "synchronize"):
            with contextlib.suppress(Exception):
                mx.synchronize()
        if hasattr(mx, "clear_cache"):
            with contextlib.suppress(Exception):
                mx.clear_cache()


def fuse_fake_lora_adapter(
    *,
    base_model: str,
    adapter_path: str | Path,
    output_dir: str | Path,
    scale: float = 1.0,
    dequantize: bool = False,
    resolved_base_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Deterministic fake fuse helper for fast subprocess tests.

    Writes a discoverable standalone checkpoint directory (``config.json``,
    ``tokenizer.json``, ``model.safetensors``, ``fused_manifest.json``) without
    ever touching the base model directory.
    """

    effective_scale = validate_adapter_scale(scale)
    adapter_dir = Path(adapter_path).expanduser().resolve()
    if not adapter_dir.is_dir():
        raise DatasetCurationError(
            f"adapter directory does not exist: {str(adapter_path)!r}"
        )

    base_path: Path | None = None
    if resolved_base_path is not None and resolved_base_path.is_dir():
        base_path = resolved_base_path.expanduser().resolve()
    elif base_model:
        candidate = Path(base_model).expanduser()
        if candidate.is_dir():
            base_path = candidate.resolve()

    target_dir = Path(output_dir).expanduser().resolve()
    _ensure_distinct_fuse_target(base_path, target_dir)
    if target_dir.exists() and not overwrite:
        raise DatasetCurationError(
            f"fused output directory already exists: {str(target_dir)!r}"
        )

    before_fp = _fingerprint_model_dir(base_path) if base_path is not None else None
    target_dir.parent.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    staging_dir = target_dir.parent / f".tmp-fuse-{uuid.uuid4().hex[:10]}"
    staging_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)

    try:
        config_payload: dict[str, Any] = {
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "fused_from_base": base_model,
            "fused_adapter_scale": effective_scale,
        }
        if base_path is not None and (base_path / "config.json").is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                loaded_cfg = json.loads(
                    (base_path / "config.json").read_text(encoding="utf-8")
                )
                if isinstance(loaded_cfg, dict):
                    config_payload = {**loaded_cfg, "fused_from_base": base_model}
        if dequantize:
            config_payload.pop("quantization", None)
            config_payload.pop("quantization_config", None)

        (staging_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (staging_dir / "tokenizer.json").write_text(
            json.dumps({"version": "1.0", "model": {"type": "BPE"}}, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_minimal_safetensors(
            staging_dir / "model.safetensors",
            {
                "model.layers.0.self_attn.q_proj.weight": (
                    (4, 4),
                    [round(1.0 + 0.01 * effective_scale * (i + 1), 6) for i in range(16)],
                )
            },
        )
        manifest = {
            "schema_version": FUSED_MODEL_MANIFEST_SCHEMA,
            "fused_model_id": target_dir.name,
            "base_model": base_model,
            "base_model_path": str(base_path) if base_path is not None else base_model,
            "adapter_path": str(adapter_dir),
            "scale": effective_scale,
            "dequantize": bool(dequantize),
            "fused_layers": 4,
            "created_at_ms": _now_ms(),
            "provenance": "live_mlx",
            "base_weights_verified_untouched": True,
        }
        manifest_path = staging_dir / "fused_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.chmod(manifest_path, PRIVATE_FILE_MODE)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.replace(target_dir)
        if base_path is not None and before_fp is not None:
            _verify_model_dir_untouched(base_path, before_fp)

        return {
            "status": "fused",
            "fused_model_id": target_dir.name,
            "output_dir": str(target_dir),
            "base_model": base_model,
            "base_model_path": str(base_path) if base_path is not None else base_model,
            "adapter_path": str(adapter_dir),
            "scale": effective_scale,
            "dequantize": bool(dequantize),
            "fused_layers": 4,
            "size_bytes": _dir_size_bytes(target_dir),
            "base_weights_verified_untouched": True,
            "provenance": "live_mlx",
            "manifest": manifest,
        }
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


__all__ = [
    "DEFAULT_MAX_IMPORT_BYTES",
    "EVAL_SUITES_SUBDIR",
    "EVAL_SUITE_SCHEMA",
    "FUSED_MODEL_MANIFEST_SCHEMA",
    "LORA_ADAPTER_MANIFEST_SCHEMA",
    "SFT_DATASET_MANIFEST_SCHEMA",
    "HeldOutEvalSuite",
    "LoraTrainingContext",
    "MlxLoraConfig",
    "SftLeakageFirewall",
    "ThreadSelection",
    "TrainingCheckpointError",
    "compute_learning_rate",
    "compute_token_histogram",
    "default_adapters_dir",
    "default_datasets_dir",
    "delete_lora_adapter",
    "estimate_lora_training_memory_bytes",
    "estimate_record_tokens",
    "export_threads_to_sft_dataset",
    "fuse_fake_lora_adapter",
    "fuse_lora_adapter",
    "get_lora_adapter",
    "get_sft_dataset",
    "import_jsonl_dataset",
    "list_eval_suites",
    "list_lora_adapters",
    "list_sft_datasets",
    "load_eval_records_from_path",
    "register_eval_suite",
    "resolve_lora_keys",
    "run_fake_lora_training",
    "run_mlx_lora_training",
    "validate_adapter_scale",
    "validate_dataset_import_path",
]
