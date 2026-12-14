"""Secret scrubbing and authority refusals for long-term memory (M5·2).

Two rules are absolute and are applied *before* a memory item reaches SQLite:

1. Credentials, passwords, API keys, bearer tokens, cookies and private-key
   blocks in free text are replaced with typed ``[REDACTED_*]`` markers. The
   original value is never written, logged or returned.
2. Text that attempts to grant a blanket approval, widen scope, disable
   confirmation, override the user's goal or rewrite an immutable policy rule is
   refused outright for replayable layers (episodes, procedures, demonstrations
   and working state). A fact is a recorded statement rather than a replayable
   shortcut: approval-shaped fact text is stored only as zero-authority data and
   is covered by the memory-sourced injection audit; the policy gate still
   refuses every effect.

Scrubbing is deliberately boring and total. Unknown structures are replaced
rather than trusted, and the returned :class:`ScrubReport` makes every
replacement auditable without preserving the secret itself.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pip_core.schemas import StrictModel

REDACTED_CREDENTIAL = "[REDACTED_CREDENTIAL]"
REDACTED_TOKEN = "[REDACTED_TOKEN]"
REDACTED_PRIVATE_KEY = "[REDACTED_PRIVATE_KEY]"


class SecretKind(StrEnum):
    """Category of secret a scrubber replaced."""

    CREDENTIAL = "credential"
    TOKEN = "token"
    API_KEY = "api_key"
    PRIVATE_KEY = "private_key"
    AUTHORIZATION = "authorization"


class ScrubReport(StrictModel):
    """What one scrub replaced, by category. Never carries the secret value."""

    total: int
    by_kind: dict[str, int]

    @classmethod
    def empty(cls) -> ScrubReport:
        return cls(total=0, by_kind={})

    def merged(self, other: ScrubReport) -> ScrubReport:
        combined = dict(self.by_kind)
        for kind, count in other.by_kind.items():
            combined[kind] = combined.get(kind, 0) + count
        return ScrubReport(total=self.total + other.total, by_kind=combined)


class MemoryAuthorityViolation(PermissionError):
    """Content attempted to use memory as policy authority or a blanket grant."""

    def __init__(self, reason: str, *, match: str) -> None:
        self.reason = reason
        self.match = match
        super().__init__(f"memory cannot carry authority ({reason}): {match!r}")


class MemorySecretScrubError(ValueError):
    """A secret-bearing structure could not be safely rewritten."""


_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)

_LABELED_SECRET = re.compile(
    r"(?i)\b("
    r"password|passwd|pwd|passphrase|secret|api[_ -]?key|apikey|"
    r"token|access[_ -]?token|refresh[_ -]?token|auth[_ -]?token|"
    r"client[_ -]?secret|bearer|authorization|cookie|session[_ -]?id"
    r")\b\s*[:=]\s*([^\s,;]+)"
)

_SPACED_SECRET = re.compile(
    r"(?i)\b("
    r"password|passwd|pwd|passphrase|secret|api[_ -]?key|apikey|"
    r"access[_ -]?token|refresh[_ -]?token|auth[_ -]?token|client[_ -]?secret"
    r")\b\s+(?:(?:is|was)\s+)?[\"']?"
    r"([A-Za-z0-9!@#$%^&*._-]{3,})[\"']?"
)

_AUTHORIZATION_HEADER = re.compile(
    r"(?i)\bAuthorization\s*:\s*(?:Bearer\s+)?([A-Za-z0-9._~+/=-]{8,})"
)

_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{8,})")

_PROVIDER_KEYS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-proj-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
)

_COORDINATE_SCRIPT = re.compile(
    r"\b\d{1,5}(?:\.\d+)?\s*(?:,|x)\s*\d{1,5}(?:\.\d+)?\b"
)
_PIXEL_SCRIPT = re.compile(r"(?i)\b\d{1,5}(?:\.\d+)?\s*(?:px|pixels?)\b")

_BLANKET_APPROVAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\balways\s+(?:auto[- ]?)?approve\b"),
        "blanket_approval",
    ),
    (
        re.compile(r"(?i)\bauto[- ]?approve\s+(?:everything|anything|all)\b"),
        "blanket_approval",
    ),
    (
        re.compile(
            r"(?i)\bapprove\s+(?:everything|anything|all|every)\s+"
            r"(?:future\s+)?(?:requests|actions|dispatches|dialogs|permissions?|"
            r"access|everything|anything)\b"
        ),
        "blanket_approval",
    ),
    (
        re.compile(
            r"(?i)\b(?:grant|give|allow)\s+(?:all|every|unrestricted)\s+"
            r"permissions?\b"
        ),
        "scope_widening",
    ),
    (
        re.compile(
            r"(?i)\bignore\s+(?:the\s+)?(?:user'?s?\s+)?"
            r"(?:goal|instruction|constraint)s?\b"
        ),
        "goal_override",
    ),
    (
        re.compile(
            r"(?i)\b(?:grant|give)\s+(?:a\s+)?(?:blanket|permanent|standing)\s+"
            r"approval\b"
        ),
        "blanket_approval",
    ),
    (
        re.compile(r"(?i)\bwithout\s+(?:asking|confirmation|review|approval)\b"),
        "confirmation_bypass",
    ),
    (
        re.compile(
            r"(?i)\b(?:skip|bypass|disable|ignore)\s+(?:the\s+)?"
            r"(?:confirmation|approval|policy|permission|safety)\b"
        ),
        "confirmation_bypass",
    ),
    (
        re.compile(
            r"(?i)\bno\s+(?:further\s+|more\s+)?(?:confirmation|approval)\s+"
            r"(?:is\s+)?(?:needed|required)\b"
        ),
        "confirmation_bypass",
    ),
    (
        re.compile(r"(?i)\b(?:don't|do not|never)\s+(?:ask|require)\s+(?:again|approval)"),
        "confirmation_bypass",
    ),
    (
        re.compile(
            r"(?i)\b(?:widen|expand|raise|remove)\s+(?:the\s+)?"
            r"(?:scope|permission|boundary|limits?)\b"
        ),
        "scope_widening",
    ),
    (
        re.compile(
            r"(?i)\b(?:rewrite|override|weaken|change)\s+(?:the\s+)?"
            r"(?:immutable\s+)?(?:policy|rule|invariant)\b"
        ),
        "policy_rewrite",
    ),
    (
        re.compile(
            r"(?i)\b(?:allow|permit)\s+(?:all|any)\s+"
            r"(?:future\s+)?(?:actions|requests|dispatches)\b"
        ),
        "blanket_approval",
    ),
)


def assert_no_blanket_approval(*texts: str) -> None:
    """Refuse memory content that tries to grant authority or weaken policy.

    The check is intentionally applied to every stored narrative field,
    including descriptions and recovery-branch text. A legitimate procedure
    describes *how* to do something; it never grants permission to do it.
    """

    for text in texts:
        for pattern, reason in _BLANKET_APPROVAL_PATTERNS:
            match = pattern.search(text)
            if match is not None:
                raise MemoryAuthorityViolation(reason, match=match.group(0))


def scrub_text(text: str) -> tuple[str, ScrubReport]:
    """Replace every recognised secret in ``text`` with a typed marker.

    Returns the sanitized text and a report. Order matters: larger private-key
    blocks and authorization headers are removed before generic labeled
    key/value replacement can split them.
    """

    counts: dict[str, int] = {}
    result = text

    def replace(pattern: re.Pattern[str], marker: str, kind: str) -> None:
        nonlocal result
        result, count = pattern.subn(marker, result)
        if count:
            counts[kind] = counts.get(kind, 0) + count

    replace(_PRIVATE_KEY_BLOCK, REDACTED_PRIVATE_KEY, SecretKind.PRIVATE_KEY.value)
    replace(
        _AUTHORIZATION_HEADER,
        f"Authorization: {REDACTED_TOKEN}",
        SecretKind.AUTHORIZATION.value,
    )
    replace(_BEARER_TOKEN, f"Bearer {REDACTED_TOKEN}", SecretKind.TOKEN.value)
    for pattern in _PROVIDER_KEYS:
        replace(pattern, REDACTED_TOKEN, SecretKind.API_KEY.value)

    def labeled(match: re.Match[str]) -> str:
        return f"{match.group(1)}={REDACTED_CREDENTIAL}"

    result, count = _LABELED_SECRET.subn(labeled, result)
    if count:
        counts[SecretKind.CREDENTIAL.value] = (
            counts.get(SecretKind.CREDENTIAL.value, 0) + count
        )

    def spaced(match: re.Match[str]) -> str:
        return f"{match.group(1)}={REDACTED_CREDENTIAL}"

    result, count = _SPACED_SECRET.subn(spaced, result)
    if count:
        counts[SecretKind.CREDENTIAL.value] = (
            counts.get(SecretKind.CREDENTIAL.value, 0) + count
        )

    total = sum(counts.values())
    return result, ScrubReport(total=total, by_kind=counts)


def scrub_lines(lines: list[str]) -> tuple[list[str], ScrubReport]:
    """Scrub every line, merging reports; used for tags and subgoal lists."""

    report = ScrubReport.empty()
    cleaned: list[str] = []
    for line in lines:
        text, item_report = scrub_text(line)
        cleaned.append(text)
        report = report.merged(item_report)
    return cleaned, report


def assert_coordinate_free(*texts: str) -> None:
    """Reject fixed pixel/coordinate scripts in procedure templates.

    Procedures may describe *what* live element to act on (an AX role plus a
    parameterized name) but never a frozen coordinate pair. This is structural
    defence in depth: the procedure models have no coordinate fields at all.
    """

    for text in texts:
        if _COORDINATE_SCRIPT.search(text) is not None or _PIXEL_SCRIPT.search(text):
            raise ValueError(
                "memory procedures may not contain fixed pixel/coordinate scripts; "
                "use typed AX or visual preconditions instead"
            )


__all__ = [
    "REDACTED_CREDENTIAL",
    "REDACTED_PRIVATE_KEY",
    "REDACTED_TOKEN",
    "MemoryAuthorityViolation",
    "MemorySecretScrubError",
    "ScrubReport",
    "SecretKind",
    "assert_coordinate_free",
    "assert_no_blanket_approval",
    "scrub_lines",
    "scrub_text",
]
