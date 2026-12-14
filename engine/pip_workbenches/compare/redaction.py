"""Secret/PII redaction for Compare manifests, conclusions and exports (M5·4).

Every exported compare/lesson artifact must be safe to share: API keys, bearer
tokens, passwords, authorization headers, private filesystem paths, email
addresses and social-security-number-shaped strings are replaced with an
explicit ``<redacted>`` marker. Successful comparisons still preserve exact
hashes and predeclared declarations; a declaration that cannot be exported
verbatim is refused by the M0·4 manifest firewall upstream rather than silently
rewritten.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from pip_core.store import SENSITIVE_KEYS
from pip_core.store.redaction import absent_marker, canonical_json
from pip_eval.experiments.redact import REDACTED_MARKER
from pip_eval.experiments.redact import find_unsafe_text as _m04_find_unsafe_text
from pip_eval.experiments.redact import sanitize_text as _m04_sanitize_text

COMPARE_REDACTION_POLICY = "compare_bundle_v1"

_EXTRA_UNSAFE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Email, SSN, bare secret tokens and extended private-path roots are
    # inherited from the M0·4 firewall; these remain defense-in-depth duplicates
    # for direct Compare callers and classify PII findings explicitly.
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    re.compile(
        r"(?i)\b(?:token|api[_-]?token|auth[_-]?token|passphrase|credential|"
        r"private[_-]?key|secret[_-]?key)\s*[:=]\s*\S+"
    ),
)
"""Additional PII/secret shapes beyond the M0·4 firewall patterns."""


class UnsafeExportError(RuntimeError):
    """An export still contains a secret-shaped token or private path."""


def find_unsafe_text(text: str) -> list[str]:
    """Describe every secret/PII/private-path finding in ``text`` without echoing it."""

    findings = list(_m04_find_unsafe_text(text))
    for pattern in _EXTRA_UNSAFE_PATTERNS:
        if pattern.search(text):
            if "pii" not in findings:
                findings.append("pii")
            break
    return findings


def sanitize_text(text: str) -> tuple[str, int]:
    """Replace M0·4 secret/path shapes and extra PII shapes; return text and hits."""

    sanitized, replacements = _m04_sanitize_text(text)
    for pattern in _EXTRA_UNSAFE_PATTERNS:
        sanitized, count = pattern.subn(REDACTED_MARKER, sanitized)
        replacements += count
    return sanitized, replacements


def redact_text(text: str) -> str:
    """Redacted text with no replacement count."""

    sanitized, _hits = sanitize_text(text)
    return sanitized


def _redact_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        count = 0
        for key, item in value.items():
            key_text = sanitize_text(str(key))[0]
            if key_text in SENSITIVE_KEYS:
                redacted[key_text] = absent_marker(type_hint=type(item).__name__)
                count += 1
                continue
            item_value, item_count = _redact_value(item)
            redacted[key_text] = item_value
            count += item_count
        return redacted, count
    if isinstance(value, (list, tuple)):
        items: list[Any] = []
        count = 0
        for item in value:
            item_value, item_count = _redact_value(item)
            items.append(item_value)
            count += item_count
        return items, count
    if isinstance(value, str):
        return sanitize_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return _redact_value(dumped)
    sanitized, hits = sanitize_text(str(value))
    return sanitized, hits + 1


def redact_payload(value: Any) -> tuple[Any, int]:
    """Recursively redact a JSON-shaped payload; return ``(value, redaction_count)``."""

    return _redact_value(value)


def assert_no_unsafe_text(value: Any, *, path: str = "$") -> None:
    """Fail closed when any string (or key) in ``value`` still matches unlike-safe text."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            findings = find_unsafe_text(key_text)
            if findings:
                raise UnsafeExportError(
                    f"export key at {path} contains {findings!r}; refusing to emit"
                )
            assert_no_unsafe_text(item, path=f"{path}.{key_text}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            assert_no_unsafe_text(item, path=f"{path}[{index}]")
        return
    if isinstance(value, str):
        findings = find_unsafe_text(value)
        if findings:
            raise UnsafeExportError(
                f"export field at {path} contains {findings!r}; refusing to emit"
            )


def canonical_bundle_sha256(payload: Mapping[str, Any]) -> str:
    """Canonical SHA-256 over a JSON-safe bundle payload (excluding its hash)."""

    import hashlib

    body = {key: value for key, value in payload.items() if key != "bundle_sha256"}
    return hashlib.sha256(canonical_json(body)).hexdigest()


__all__ = [
    "COMPARE_REDACTION_POLICY",
    "UnsafeExportError",
    "assert_no_unsafe_text",
    "canonical_bundle_sha256",
    "find_unsafe_text",
    "redact_payload",
    "redact_text",
    "sanitize_text",
]
