"""Redaction and unsafe-text screening for experiment manifests (M0·4).

A redacted experiment manifest may carry the predeclared declaration verbatim
(it has to, or the declaration hash would stop verifying) plus result records
with opaque task tokens. Two kinds of text can still leak private data:

* a declaration field written by hand (title, hypothesis, rationales, reset
  details, determinism limits, arm parameters), and
* a free-text adapter failure detail produced at runtime.

Declaration text is *refused* rather than rewritten when it contains a private
path or a secret-shaped token, because rewriting it would silently invalidate the
predeclared hash. Runtime failure details are *scrubbed*; when scrubbing changes
the text the value is replaced with an explicit redaction marker instead of a
half-redacted string.
"""

from __future__ import annotations

import re

EXPERIMENT_MANIFEST_VERSION = "1.0"
"""Version of the safe experiment manifest envelope."""

EXPERIMENT_MANIFEST_KIND = "experiment"
"""Manifest kind marker; anything else is refused."""

REDACTION_POLICY = "experiment_manifest_v1"
"""Name of the redaction policy recorded in every exported manifest."""

REDACTED_MARKER = "<redacted>"
"""Replacement for a runtime free-text value that could not be exported."""

_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[\s\"'(=:,])[A-Za-z]:\\\S*"),
    re.compile(
        r"(?<![A-Za-z0-9_\\])/(?:Users|home|var|private|tmp|etc|opt|root|"
        r"Library|Volumes|Applications|mnt|media|srv|data)/\S*"
    ),
    re.compile(r"(?:^|[\s\"'(=:,])~[/\\]\S*"),
    re.compile(r"\bfile://\S+"),
    re.compile(r"\bartifact://\S+"),
    re.compile(r"\bblob://\S+"),
)
"""Private path shapes that must never appear in an exported declaration."""

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|access[_-]?token|token|api[_-]?token|"
        r"auth[_-]?token|passphrase|credential|private[_-]?key|secret[_-]?key|"
        r"password|passwd|secret|bearer)"
        r"\s*[:=]\s*\S+"
    ),
    re.compile(r"(?i)\bauthorization\s*:\s*\S+"),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
)
"""Secret/PII-shaped tokens that must never appear in an exported declaration."""


class UnsafeManifestError(RuntimeError):
    """Raised when a declaration carries text that cannot be exported safely."""


def find_unsafe_text(text: str) -> list[str]:
    """Describe every private-path or secret match in ``text`` without echoing it."""

    findings: list[str] = []
    for pattern in _PATH_PATTERNS:
        if pattern.search(text):
            findings.append("private_path")
            break
    for pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            findings.append("secret_shaped_token")
            break
    return findings


def sanitize_text(text: str) -> tuple[str, int]:
    """Replace path/secret matches; return the text and the replacement count."""

    sanitized = text
    replacements = 0
    for pattern in _PATH_PATTERNS + _SECRET_PATTERNS:
        sanitized, count = pattern.subn(REDACTED_MARKER, sanitized)
        replacements += count
    return sanitized, replacements


def assert_declaration_text_safe(field_path: str, text: str) -> None:
    """Fail closed when predeclared text cannot be exported verbatim."""

    findings = find_unsafe_text(text)
    if findings:
        raise UnsafeManifestError(
            f"declaration field {field_path!r} contains {findings!r}; remove the "
            "private path/secret before declaring the experiment (rewriting it would "
            "invalidate the declaration hash)"
        )


__all__ = [
    "EXPERIMENT_MANIFEST_KIND",
    "EXPERIMENT_MANIFEST_VERSION",
    "REDACTED_MARKER",
    "REDACTION_POLICY",
    "UnsafeManifestError",
    "assert_declaration_text_safe",
    "find_unsafe_text",
    "sanitize_text",
]
