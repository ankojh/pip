"""Inspectable document chunkers, secret redaction, and safe local file scanning.

Three chunking strategies are supported:

* ``recursive_text`` — recursive separator splitting with configurable
  ``chunk_size`` (characters) and ``chunk_overlap``, preserving exact 1-based
  ``line_start`` and ``line_end``.
* ``markdown_heading`` — heading-aware Markdown splitting that tracks fenced
  code blocks and records the full heading hierarchy (e.g.
  ``"Guide > Retrieval > Hybrid RRF"``) on every chunk.
* ``code_aware`` — top-level symbol splitting for Python (AST-backed with regex
  fallback), Swift, JavaScript, and TypeScript with accurate line ranges and
  symbol metadata in ``heading_path``.

Every extracted chunk (and its ``heading_path``) is scrubbed through
:func:`pip_core.memory.redaction.scrub_text` plus an ``.env``-style uppercase
assignment scrubber *before* it can be stored in SQLite or sent to an embedder.
"""

from __future__ import annotations

import ast
import bisect
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from pip_chat.errors import ChatError
from pip_core.memory.redaction import (
    REDACTED_CREDENTIAL,
    ScrubReport,
    SecretKind,
    scrub_text,
)

DEFAULT_CHUNK_SIZE = 1_000
DEFAULT_CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 64
MAX_CHUNK_SIZE = 32_000
DEFAULT_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
BINARY_SNIFF_BYTES = 8_192

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".build",
        ".swiftpm",
        "DerivedData",
        ".tox",
        ".nox",
        ".idea",
        ".vscode",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".ico",
        ".icns",
        ".tiff",
        ".tif",
        ".heic",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".dmg",
        ".pkg",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".db-wal",
        ".db-shm",
        ".pyc",
        ".pyo",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".o",
        ".a",
        ".bin",
        ".safetensors",
        ".gguf",
        ".npz",
        ".npy",
        ".pt",
        ".pth",
        ".onnx",
        ".mp3",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".wav",
        ".flac",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".class",
        ".jar",
        ".wasm",
    }
)

_ENV_ASSIGNMENT_RE = re.compile(
    r"(?m)^([ \t]*(?:export[ \t]+)?)"
    r"([A-Z][A-Z0-9_]*(?:SECRET|PASSWORD|PASSWD|TOKEN|API_KEY|APIKEY|"
    r"ACCESS_KEY|PRIVATE_KEY|CREDENTIAL|CLIENT_SECRET|AUTH_KEY)[A-Z0-9_]*)"
    r"([ \t]*=[ \t]*)"
    r"(?!\[REDACTED_)"
    r"(?:\"[^\"\n]+\"|'[^'\n]+'|[^\s#]+)"
)

_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#*)?$")
_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

_PYTHON_DEF_RE = re.compile(
    r"^(?:async[ \t]+)?(def|class)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_SWIFT_DECL_RE = re.compile(
    r"^(?:(?:public|private|internal|fileprivate|open|final|indirect|"
    r"nonisolated|isolated|convenience|override|required|mutating|static|"
    r"class(?=[ \t]+func)|@[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?)[ \t]+)*"
    r"(class|struct|enum|protocol|extension|actor|func)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_JS_TS_DECL_RE = re.compile(
    r"^(?:export[ \t]+(?:default[ \t]+)?)?"
    r"(?:declare[ \t]+)?"
    r"(?:abstract[ \t]+)?"
    r"(?:async[ \t]+)?"
    r"(?:(function\*?|class|interface|type|enum)[ \t]+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(const|let|var)[ \t]+([A-Za-z_$][A-Za-z0-9_$]*)[ \t]*="
    r"[ \t]*(?:async[ \t]*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)[ \t]*=>)"
)


class RagError(ChatError):
    """Base typed error for RAG storage, indexing, embedding, and retrieval."""

    code = "rag_error"


class RagNotFoundError(RagError):
    """Requested RAG collection, document, or chunk does not exist."""

    code = "rag_not_found"


class RagPathError(RagError):
    """A requested local path is missing, malformed, or escapes its root."""

    code = "rag_invalid_path"


class ChunkStrategy(StrEnum):
    """Supported document chunking strategies."""

    RECURSIVE_TEXT = "recursive_text"
    MARKDOWN_HEADING = "markdown_heading"
    CODE_AWARE = "code_aware"


@dataclass(frozen=True)
class ChunkDraft:
    """One scrubbed, line-anchored chunk ready for embedding and SQLite storage."""

    chunk_index: int
    heading_path: str
    line_start: int
    line_end: int
    text: str
    token_estimate: int
    redaction_count: int = 0
    redactions_by_kind: dict[str, int] = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Deterministic ~4-chars-per-token budget estimate."""

    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def scrub_chunk_text(text: str) -> tuple[str, ScrubReport]:
    """Scrub secrets via Pip's core redactor plus uppercase ``.env`` patterns.

    Returns ``(sanitized_text, ScrubReport)`` with zero secret values retained.
    """

    cleaned, report = scrub_text(text)

    def _replace_env(match: re.Match[str]) -> str:
        prefix, name, equals = match.group(1), match.group(2), match.group(3)
        return f"{prefix}{name}{equals}{REDACTED_CREDENTIAL}"

    cleaned, env_count = _ENV_ASSIGNMENT_RE.subn(_replace_env, cleaned)
    if env_count:
        extra = ScrubReport(
            total=env_count,
            by_kind={SecretKind.CREDENTIAL.value: env_count},
        )
        report = report.merged(extra)
    return cleaned, report


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _line_start_offsets(text: str) -> list[int]:
    """Return 0-based character offsets for the start of each 1-based line."""

    starts = [0]
    idx = text.find("\n")
    while idx != -1:
        starts.append(idx + 1)
        idx = text.find("\n", idx + 1)
    return starts


def _char_span_to_lines(
    line_starts: list[int], start_char: int, end_char: int
) -> tuple[int, int]:
    """Convert a non-empty ``[start_char, end_char)`` span to 1-based lines."""

    line_start = bisect.bisect_right(line_starts, start_char)
    line_end = bisect.bisect_right(line_starts, max(start_char, end_char - 1))
    return max(1, line_start), max(1, line_end)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Shrink ``[start, end)`` to exclude leading/trailing whitespace."""

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or chunk_size < MIN_CHUNK_SIZE or chunk_size > MAX_CHUNK_SIZE:
        raise RagError(
            f"chunk_size must be an integer between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE}"
        )
    if isinstance(chunk_overlap, bool) or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise RagError(
            f"chunk_overlap must be an integer in [0, {chunk_size - 1}]"
        )


def _split_span_recursive(
    text: str,
    start: int,
    end: int,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into overlapping ``(s, e)`` spans <= ``chunk_size``."""

    trimmed = _trim_span(text, start, end)
    if trimmed is None:
        return []
    s0, e0 = trimmed
    if e0 - s0 <= chunk_size:
        return [(s0, e0)]

    separators = ("\n\n", "\n", ". ", " ")
    spans: list[tuple[int, int]] = []
    pos = s0
    min_advance = max(1, chunk_size - chunk_overlap)

    while pos < e0:
        while pos < e0 and text[pos].isspace():
            pos += 1
        if pos >= e0:
            break
        window_end = min(e0, pos + chunk_size)
        chunk_end = (
            e0 if window_end == e0 else _pick_split_point(text, pos, window_end, separators)
        )

        trimmed_chunk = _trim_span(text, pos, chunk_end)
        if trimmed_chunk is not None:
            spans.append(trimmed_chunk)

        if chunk_end >= e0:
            break

        next_pos = max(pos + 1, chunk_end - chunk_overlap)
        # Snap overlap start forward to a clean newline/word boundary if nearby.
        if chunk_overlap > 0 and next_pos < chunk_end:
            nl = text.find("\n", next_pos, chunk_end)
            if nl != -1 and nl + 1 < chunk_end:
                next_pos = nl + 1
            else:
                sp = text.find(" ", next_pos, chunk_end)
                if sp != -1 and sp + 1 < chunk_end:
                    next_pos = sp + 1
        if next_pos <= pos:
            next_pos = min(e0, pos + min_advance)
        pos = next_pos

    return spans


def _pick_split_point(
    text: str, start: int, window_end: int, separators: Sequence[str]
) -> int:
    """Choose the rightmost separator inside ``text[start:window_end]``."""

    min_break = start + max(1, (window_end - start) // 3)
    for sep in separators:
        idx = text.rfind(sep, min_break, window_end)
        if idx != -1:
            return idx + len(sep)
    return window_end


def _finalize_spans(
    text: str,
    line_starts: list[int],
    raw_items: Sequence[tuple[int, int, str]],
) -> list[ChunkDraft]:
    """Convert ``(start_char, end_char, heading_path)`` items into scrubbed chunks."""

    drafts: list[ChunkDraft] = []
    for start_char, end_char, raw_heading in raw_items:
        trimmed = _trim_span(text, start_char, end_char)
        if trimmed is None:
            continue
        s, e = trimmed
        line_start, line_end = _char_span_to_lines(line_starts, s, e)
        raw_chunk = text[s:e]
        cleaned_text, report = scrub_chunk_text(raw_chunk)
        cleaned_heading, heading_report = scrub_chunk_text(raw_heading)
        total_report = report.merged(heading_report)
        if not cleaned_text.strip():
            continue
        drafts.append(
            ChunkDraft(
                chunk_index=len(drafts),
                heading_path=cleaned_heading.strip(),
                line_start=line_start,
                line_end=line_end,
                text=cleaned_text,
                token_estimate=estimate_tokens(cleaned_text),
                redaction_count=total_report.total,
                redactions_by_kind=dict(total_report.by_kind),
            )
        )
    return drafts


def _chunk_recursive_text(
    text: str,
    line_starts: list[int],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkDraft]:
    spans = _split_span_recursive(
        text, 0, len(text), chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return _finalize_spans(text, line_starts, [(s, e, "") for s, e in spans])


def _chunk_markdown_heading(
    text: str,
    line_starts: list[int],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkDraft]:
    lines = text.split("\n")
    sections: list[tuple[int, int, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_start = 0
    current_heading = ""
    in_fence_char: str | None = None
    in_fence_len = 0

    for idx, line in enumerate(lines):
        offset = line_starts[idx]
        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match is not None:
            marker = fence_match.group(1)
            ch = marker[0]
            if in_fence_char is None:
                in_fence_char = ch
                in_fence_len = len(marker)
            elif ch == in_fence_char and len(marker) >= in_fence_len:
                in_fence_char = None
                in_fence_len = 0
            continue

        if in_fence_char is not None:
            continue

        heading_match = _MARKDOWN_HEADING_RE.match(line)
        if heading_match is not None:
            if offset > current_start:
                sections.append((current_start, offset, current_heading))
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading = " > ".join(item[1] for item in heading_stack)
            current_start = offset

    if len(text) > current_start:
        sections.append((current_start, len(text), current_heading))

    expanded: list[tuple[int, int, str]] = []
    for sec_start, sec_end, heading in sections:
        sub_spans = _split_span_recursive(
            text,
            sec_start,
            sec_end,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for s, e in sub_spans:
            expanded.append((s, e, heading))

    return _finalize_spans(text, line_starts, expanded)


def _line_to_char_range(
    text: str, line_starts: list[int], start_line: int, end_line: int
) -> tuple[int, int]:
    """Convert 1-based inclusive line range to 0-based ``[start_char, end_char)``."""

    total_lines = len(line_starts)
    s_idx = max(0, min(total_lines - 1, start_line - 1))
    e_idx = max(s_idx, min(total_lines - 1, end_line - 1))
    start_char = line_starts[s_idx]
    end_char = line_starts[e_idx + 1] if e_idx + 1 < total_lines else len(text)
    return start_char, end_char


def _python_ast_sections(
    text: str,
    line_starts: list[int],
    *,
    chunk_size: int,
) -> list[tuple[int, int, str]] | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None

    sections: list[tuple[int, int, str]] = []
    total_lines = len(line_starts)
    cursor_line = 1

    def _emit_preamble(up_to_line: int) -> None:
        nonlocal cursor_line
        if up_to_line > cursor_line:
            s, e = _line_to_char_range(text, line_starts, cursor_line, up_to_line - 1)
            if _trim_span(text, s, e) is not None:
                sections.append((s, e, "module"))
            cursor_line = up_to_line

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start_line = node.lineno
            if node.decorator_list:
                start_line = min(
                    start_line, min(dec.lineno for dec in node.decorator_list)
                )
            end_line = node.end_lineno or node.lineno
            _emit_preamble(start_line)

            s, e = _line_to_char_range(text, line_starts, start_line, end_line)
            if isinstance(node, ast.ClassDef):
                label = f"class {node.name}"
                if (e - s) > chunk_size:
                    methods = [
                        child
                        for child in node.body
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    ]
                    if methods:
                        first_method_line = min(
                            min(
                                [m.lineno, *(d.lineno for d in m.decorator_list)]
                            )
                            for m in methods
                        )
                        if first_method_line > start_line:
                            hs, he = _line_to_char_range(
                                text, line_starts, start_line, first_method_line - 1
                            )
                            if _trim_span(text, hs, he) is not None:
                                sections.append((hs, he, label))
                        m_cursor = first_method_line
                        for method in methods:
                            ms_line = min(
                                [method.lineno, *(d.lineno for d in method.decorator_list)]
                            )
                            me_line = method.end_lineno or method.lineno
                            if ms_line > m_cursor:
                                gs, ge = _line_to_char_range(
                                    text, line_starts, m_cursor, ms_line - 1
                                )
                                if _trim_span(text, gs, ge) is not None:
                                    sections.append((gs, ge, label))
                            ms, me = _line_to_char_range(
                                text, line_starts, ms_line, me_line
                            )
                            sections.append((ms, me, f"{label} > def {method.name}"))
                            m_cursor = me_line + 1
                        if m_cursor <= end_line:
                            ts, te = _line_to_char_range(
                                text, line_starts, m_cursor, end_line
                            )
                            if _trim_span(text, ts, te) is not None:
                                sections.append((ts, te, label))
                        cursor_line = end_line + 1
                        continue
                sections.append((s, e, label))
            else:
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                sections.append((s, e, f"{prefix} {node.name}"))
            cursor_line = end_line + 1

    if cursor_line <= total_lines:
        s, e = _line_to_char_range(text, line_starts, cursor_line, total_lines)
        if _trim_span(text, s, e) is not None:
            sections.append((s, e, "module"))

    return sections


def _regex_code_sections(
    text: str,
    line_starts: list[int],
    *,
    extension: str,
) -> list[tuple[int, int, str]]:
    lines = text.split("\n")
    ext = extension.lower()
    if ext in {".py", ".pyi"}:
        patterns: tuple[re.Pattern[str], ...] = (_PYTHON_DEF_RE,)
    elif ext == ".swift":
        patterns = (_SWIFT_DECL_RE,)
    elif ext in {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}:
        patterns = (_JS_TS_DECL_RE,)
    else:
        patterns = (_PYTHON_DEF_RE, _SWIFT_DECL_RE, _JS_TS_DECL_RE)

    boundaries: list[tuple[int, str]] = []
    brace_depth = 0
    track_braces = ext not in {".py", ".pyi"}

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        is_top_level = (
            (not line.startswith((" ", "\t")))
            if not track_braces
            else (brace_depth == 0 and not line.startswith((" ", "\t")))
        )
        if is_top_level and stripped and not stripped.startswith(("//", "#", "/*", "*")):
            for pat in patterns:
                match = pat.match(line)
                if match is not None:
                    groups = [g for g in match.groups() if g is not None]
                    kind = groups[0] if groups else "symbol"
                    name = groups[1] if len(groups) > 1 else ""
                    label = f"{kind} {name}".strip()
                    boundaries.append((line_starts[idx], label))
                    break
        if track_braces:
            brace_depth = max(0, brace_depth + line.count("{") - line.count("}"))

    if not boundaries:
        return [(0, len(text), "")]

    sections: list[tuple[int, int, str]] = []
    first_offset = boundaries[0][0]
    if first_offset > 0:
        sections.append((0, first_offset, "module"))
    for i, (start_off, label) in enumerate(boundaries):
        end_off = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        sections.append((start_off, end_off, label))
    return sections


def _chunk_code_aware(
    text: str,
    line_starts: list[int],
    *,
    chunk_size: int,
    chunk_overlap: int,
    file_path: str,
) -> list[ChunkDraft]:
    ext = Path(file_path).suffix.lower() if file_path else ""
    sections: list[tuple[int, int, str]] | None = None
    if ext in {".py", ".pyi"} or (not ext and _PYTHON_DEF_RE.search(text)):
        sections = _python_ast_sections(text, line_starts, chunk_size=chunk_size)
    if sections is None:
        sections = _regex_code_sections(text, line_starts, extension=ext)

    expanded: list[tuple[int, int, str]] = []
    for sec_start, sec_end, heading in sections:
        sub_spans = _split_span_recursive(
            text,
            sec_start,
            sec_end,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for s, e in sub_spans:
            expanded.append((s, e, heading))
    return _finalize_spans(text, line_starts, expanded)


def chunk_text(
    text: str,
    *,
    strategy: ChunkStrategy | str = ChunkStrategy.RECURSIVE_TEXT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    file_path: str = "",
) -> list[ChunkDraft]:
    """Chunk ``text`` with ``strategy`` and scrub all secrets from every chunk."""

    try:
        resolved_strategy = (
            strategy if isinstance(strategy, ChunkStrategy) else ChunkStrategy(strategy)
        )
    except ValueError:
        raise RagError(f"unsupported chunk strategy: {strategy!r}") from None
    _validate_chunk_params(chunk_size, chunk_overlap)
    normalized = _normalize_newlines(text)
    if not normalized.strip():
        return []
    line_starts = _line_start_offsets(normalized)

    if resolved_strategy is ChunkStrategy.RECURSIVE_TEXT:
        return _chunk_recursive_text(
            normalized,
            line_starts,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if resolved_strategy is ChunkStrategy.MARKDOWN_HEADING:
        return _chunk_markdown_heading(
            normalized,
            line_starts,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    return _chunk_code_aware(
        normalized,
        line_starts,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        file_path=file_path,
    )


# MARK: - Safe path validation, .gitignore matching, and directory scanning


def validate_local_path(
    raw: str,
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> Path:
    """Validate and canonicalize a caller-supplied local file or directory path.

    Rejects empty strings, NUL bytes, ``..`` traversal components, missing
    paths, and symlinks that escape ``allowed_roots`` when provided.
    """

    if not isinstance(raw, str) or not raw.strip():
        raise RagPathError("path must be a non-empty string")
    if "\x00" in raw:
        raise RagPathError("path contains a NUL byte")
    stripped = raw.strip()
    raw_path = Path(stripped)
    if ".." in raw_path.parts:
        raise RagPathError(f"path traversal ('..') is not allowed: {raw}")

    expanded = raw_path.expanduser()
    if not expanded.is_absolute():
        if allowed_roots:
            matched_root: Path | None = None
            for root in allowed_roots:
                candidate = root / expanded
                if candidate.exists() or candidate.is_symlink():
                    matched_root = root
                    expanded = candidate
                    break
            if matched_root is None:
                expanded = allowed_roots[0] / expanded
        else:
            raise RagPathError(
                f"path must be absolute when no collection root is configured: {raw}"
            )

    if not expanded.exists():
        raise RagPathError(f"path does not exist: {raw}")
    if not (expanded.is_file() or expanded.is_dir()):
        raise RagPathError(f"path must be a regular file or directory: {raw}")

    try:
        resolved = expanded.resolve(strict=True)
    except OSError as exc:
        raise RagPathError(f"path could not be resolved: {exc}") from None

    if allowed_roots:
        lex_abs = Path(os.path.abspath(str(expanded)))
        lex_under_root = any(
            lex_abs == root
            or root in lex_abs.parents
            or lex_abs == root.resolve()
            or root.resolve() in lex_abs.parents
            for root in allowed_roots
        )
        if (not raw_path.expanduser().is_absolute() or lex_under_root) and not any(
            resolved == root.resolve() or root.resolve() in resolved.parents
            for root in allowed_roots
        ):
            raise RagPathError(
                f"path escapes allowed collection root via symlink: {raw}"
            )

    return resolved


def _is_dotenv_file(name: str) -> bool:
    lowered = name.lower()
    return lowered == ".env" or lowered.startswith(".env.")


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as handle:
            sample = handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return True
    return b"\x00" in sample


@dataclass(frozen=True)
class _GitIgnoreRule:
    base_rel: str
    pattern: re.Pattern[str]
    negated: bool
    dir_only: bool
    anchored: bool


def _gitignore_glob_to_regex(pattern: str) -> str:
    """Translate one gitignore glob fragment to a regex string."""

    i = 0
    n = len(pattern)
    out: list[str] = []
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            end = pattern.find("]", i + 1)
            if end == -1:
                out.append(re.escape(ch))
                i += 1
            else:
                body = pattern[i + 1 : end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append(f"[{body}]")
                i = end + 1
        else:
            out.append(re.escape(ch))
            i += 1
    return "".join(out)


def _parse_gitignore_file(gitignore_path: Path, base_rel: str) -> list[_GitIgnoreRule]:
    rules: list[_GitIgnoreRule] = []
    try:
        raw_lines = gitignore_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return rules
    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
            if not line:
                continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = "/" in line
        if line.startswith("/"):
            line = line.lstrip("/")
        regex_body = _gitignore_glob_to_regex(line)
        if anchored:
            compiled = re.compile(f"^{regex_body}(?:/.*)?$")
        else:
            compiled = re.compile(f"^(?:.+/)?{regex_body}(?:/.*)?$")
        rules.append(
            _GitIgnoreRule(
                base_rel=base_rel,
                pattern=compiled,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
            )
        )
    return rules


def _matches_gitignore(
    rel_posix: str, is_dir: bool, rules: Sequence[_GitIgnoreRule]
) -> bool:
    ignored = False
    for rule in rules:
        if rule.base_rel:
            prefix = rule.base_rel + "/"
            if not rel_posix.startswith(prefix):
                continue
            target = rel_posix[len(prefix) :]
        else:
            target = rel_posix
        if not target:
            continue
        if rule.dir_only and not is_dir:
            if "/" not in target:
                continue
            parent_rel = target.rsplit("/", 1)[0]
            if rule.pattern.match(parent_rel) is not None:
                ignored = not rule.negated
            continue
        if rule.pattern.match(target) is not None:
            ignored = not rule.negated
    return ignored


@dataclass(frozen=True)
class ScannedFile:
    """One validated, non-ignored, non-binary local file eligible for indexing."""

    path: Path
    mtime_ns: int
    byte_size: int


@dataclass
class ScanResult:
    """Outcome of scanning one or more local roots for indexable text files."""

    files: list[ScannedFile] = field(default_factory=list)
    skipped_reasons: dict[str, int] = field(default_factory=dict)

    def note_skipped(self, reason: str) -> None:
        self.skipped_reasons[reason] = self.skipped_reasons.get(reason, 0) + 1


def scan_local_paths(
    roots: Sequence[Path],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ScanResult:
    """Scan local files/directories respecting ``.gitignore`` and safety filters."""

    result = ScanResult()
    seen_paths: set[str] = set()

    def _consider_file(file_path: Path, root: Path) -> None:
        try:
            resolved = file_path.resolve(strict=True)
        except OSError:
            result.note_skipped("unreadable")
            return
        if resolved != root and root not in resolved.parents:
            result.note_skipped("symlink_escape")
            return
        canon = str(resolved)
        if canon in seen_paths:
            return
        seen_paths.add(canon)

        if _is_dotenv_file(resolved.name):
            result.note_skipped("dotenv")
            return
        try:
            stat = resolved.stat()
        except OSError:
            result.note_skipped("unreadable")
            return
        if stat.st_size > max_file_bytes:
            result.note_skipped("oversized")
            return
        if _is_binary_file(resolved):
            result.note_skipped("binary")
            return
        result.files.append(
            ScannedFile(path=resolved, mtime_ns=stat.st_mtime_ns, byte_size=stat.st_size)
        )

    for root in roots:
        resolved_root = root.resolve(strict=True)
        if resolved_root.is_file():
            _consider_file(resolved_root, resolved_root)
            continue

        def _walk_dir(
            scan_root: Path, current_dir: Path, inherited_rules: list[_GitIgnoreRule]
        ) -> None:
            rel_dir = (
                ""
                if current_dir == scan_root
                else current_dir.relative_to(scan_root).as_posix()
            )
            local_rules = list(inherited_rules)
            gitignore_file = current_dir / ".gitignore"
            if gitignore_file.is_file() and not gitignore_file.is_symlink():
                local_rules.extend(_parse_gitignore_file(gitignore_file, rel_dir))

            try:
                entries = sorted(current_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                return

            for entry in entries:
                name = entry.name
                if name in {".DS_Store", ".gitignore"}:
                    continue
                if entry.is_symlink():
                    try:
                        target = entry.resolve(strict=True)
                    except OSError:
                        result.note_skipped("symlink_escape")
                        continue
                    if target != scan_root and scan_root not in target.parents:
                        result.note_skipped("symlink_escape")
                        continue

                rel_entry = entry.relative_to(scan_root).as_posix()
                is_dir = entry.is_dir()
                if is_dir:
                    if name in DEFAULT_SKIP_DIRS:
                        continue
                    if _matches_gitignore(rel_entry, True, local_rules):
                        result.note_skipped("gitignore")
                        continue
                    _walk_dir(scan_root, entry, local_rules)
                elif entry.is_file():
                    if _matches_gitignore(rel_entry, False, local_rules):
                        result.note_skipped("gitignore")
                        continue
                    _consider_file(entry, scan_root)

        _walk_dir(resolved_root, resolved_root, [])

    result.files.sort(key=lambda item: str(item.path))
    return result


__all__ = [
    "BINARY_EXTENSIONS",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_SKIP_DIRS",
    "MAX_CHUNK_SIZE",
    "MIN_CHUNK_SIZE",
    "ChunkDraft",
    "ChunkStrategy",
    "RagError",
    "RagNotFoundError",
    "RagPathError",
    "ScanResult",
    "ScannedFile",
    "chunk_text",
    "estimate_tokens",
    "scan_local_paths",
    "scrub_chunk_text",
    "validate_local_path",
]
