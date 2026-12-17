"""Built-in tool registry and workspace sandbox.

Every filesystem tool resolves through :class:`WorkspaceSandbox`, which canonicalizes
with ``Path.resolve()`` (following symlinks) and rejects any path that escapes the
workspace root. Risk tiers drive the approval gate:

===========  ==============  ==========================================
tool         risk / policy   approval
===========  ==============  ==========================================
read_file    read / auto     none
list_dir     read / auto     none
search_files read / auto     none
calculate    read / auto     none
get_time     read / auto     none
write_file   write / ask     verbatim path + byte count + preview
edit_file    write / ask     verbatim path + unified diff
run_shell    shell / ask     verbatim command
http_fetch   network / off   verbatim URL (opt-in)
===========  ==============  ==========================================
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import fnmatch
import hashlib
import ipaddress
import json
import math
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from pip_chat.contracts import (
    MAX_TOOL_OUTPUT_CHARS,
    ToolCall,
    ToolDefinition,
    ToolPolicy,
    ToolRiskLevel,
)
from pip_chat.errors import (
    RunCancelled,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPolicyError,
    WorkspacePathError,
)

MAX_READ_BYTES = 512 * 1024
MAX_READ_LINES = 2_000
MAX_SEARCH_FILE_BYTES = 1024 * 1024
SKIP_DIRECTORIES = frozenset(
    {".git", ".venv", "node_modules", ".build", "__pycache__", ".mypy_cache"}
)
SHELL_OUTPUT_CHARS = MAX_TOOL_OUTPUT_CHARS // 2
DEFAULT_SHELL_TIMEOUT_S = 30.0
MAX_SHELL_TIMEOUT_S = 300.0

ALLOWED_MATH_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: getattr(math, name)
    for name in (
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "comb",
        "cos",
        "degrees",
        "exp",
        "fabs",
        "factorial",
        "floor",
        "fmod",
        "gcd",
        "hypot",
        "isfinite",
        "isinf",
        "isnan",
        "lcm",
        "log",
        "log10",
        "log2",
        "perm",
        "pow",
        "radians",
        "sin",
        "sqrt",
        "tan",
        "trunc",
    )
}
ALLOWED_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


# MARK: - Sandbox


class WorkspaceSandbox:
    """Canonical workspace root for every filesystem tool."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, raw: str) -> Path:
        """Resolve ``raw`` inside the workspace or raise a typed escape error."""

        if "\x00" in raw:
            raise WorkspacePathError("path contains a NUL byte")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self._root / candidate
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise WorkspacePathError(f"path could not be resolved: {exc}") from None
        if resolved != self._root and self._root not in resolved.parents:
            raise WorkspacePathError(f"path escapes the workspace root: {raw}")
        return resolved

    def display(self, path: Path) -> str:
        try:
            return path.relative_to(self._root).as_posix() or "."
        except ValueError:
            return path.as_posix()


# MARK: - Tool plumbing


@dataclass(frozen=True)
class ToolExecutionResult:
    output_text: str
    is_error: bool = False
    approval_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    sandbox: WorkspaceSandbox
    cancel: threading.Event = field(default_factory=threading.Event)
    clock: Callable[[], float] = time.perf_counter


ToolHandler = Callable[[dict[str, Any], ToolContext], ToolExecutionResult]
ToolPreview = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class Tool:
    definition: ToolDefinition
    handler: ToolHandler
    preview: ToolPreview | None = None


def _require_str(arguments: dict[str, Any], key: str) -> str:
    value = arguments.get(key)
    if not isinstance(value, str):
        raise ToolExecutionError(f"argument '{key}' must be a string")
    return value


def _optional_int(arguments: dict[str, Any], key: str, default: int | None) -> int | None:
    value = arguments.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolExecutionError(f"argument '{key}' must be an integer")
    return value


def _error(message: str) -> ToolExecutionResult:
    return ToolExecutionResult(output_text=message, is_error=True)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n… [truncated]"


# MARK: - Read-only tools


def _read_file(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    raw_path = _require_str(arguments, "path")
    path = context.sandbox.resolve(raw_path)
    if not path.exists():
        return _error(f"File not found: {context.sandbox.display(path)}")
    if not path.is_file():
        return _error(f"Not a file: {context.sandbox.display(path)}")
    size = path.stat().st_size
    if size > MAX_READ_BYTES:
        return _error(
            f"File is {size} bytes, larger than the {MAX_READ_BYTES}-byte read cap"
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    start = _optional_int(arguments, "start_line", 1) or 1
    end = _optional_int(arguments, "end_line", None)
    start = max(1, start)
    end = len(lines) if end is None else min(len(lines), max(start, end))
    selected = lines[start - 1 : end]
    truncated = len(selected) > MAX_READ_LINES
    if truncated:
        selected = selected[:MAX_READ_LINES]
    numbered = "\n".join(
        f"{number:>6} | {line}" for number, line in enumerate(selected, start=start)
    )
    header = (
        f"{context.sandbox.display(path)} · lines {start}-{start + len(selected) - 1} "
        f"of {len(lines)} · {size} bytes"
    )
    if truncated:
        header += f" · showing first {MAX_READ_LINES} lines"
    return ToolExecutionResult(output_text=f"{header}\n{numbered}" if numbered else header)


def _list_directory(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    raw_path = arguments.get("path", ".")
    if not isinstance(raw_path, str):
        raise ToolExecutionError("argument 'path' must be a string")
    max_entries = _optional_int(arguments, "max_entries", 200) or 200
    max_entries = max(1, min(max_entries, 1_000))
    path = context.sandbox.resolve(raw_path)
    if not path.exists():
        return _error(f"Directory not found: {context.sandbox.display(path)}")
    if not path.is_dir():
        return _error(f"Not a directory: {context.sandbox.display(path)}")
    entries = sorted(path.iterdir(), key=lambda entry: (not entry.is_dir(), entry.name.lower()))
    lines: list[str] = []
    for entry in entries[:max_entries]:
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{context.sandbox.display(entry)}{suffix}")
    header = f"{context.sandbox.display(path)}/ · {len(entries)} entries"
    if len(entries) > max_entries:
        header += f" · showing first {max_entries}"
    return ToolExecutionResult(output_text="\n".join([header, *lines]))


def _search_files(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    pattern = _require_str(arguments, "pattern")
    raw_path = arguments.get("path", ".")
    if not isinstance(raw_path, str):
        raise ToolExecutionError("argument 'path' must be a string")
    glob_filter = arguments.get("glob")
    if glob_filter is not None and not isinstance(glob_filter, str):
        raise ToolExecutionError("argument 'glob' must be a string")
    max_matches = _optional_int(arguments, "max_matches", 100) or 100
    max_matches = max(1, min(max_matches, 500))
    root = context.sandbox.resolve(raw_path)
    if not root.exists():
        return _error(f"Path not found: {context.sandbox.display(root)}")
    try:
        regex = re.compile(pattern)
    except re.error:
        regex = None
    matches: list[str] = []
    for path in _walk_files(root):
        if context.cancel.is_set():
            raise RunCancelled("cancelled while searching")
        relative = context.sandbox.display(path)
        if glob_filter and not (
            fnmatch.fnmatch(path.name, glob_filter) or fnmatch.fnmatch(relative, glob_filter)
        ):
            continue
        try:
            if path.stat().st_size > MAX_SEARCH_FILE_BYTES:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in data:
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            hit = bool(regex.search(line)) if regex is not None else pattern in line
            if hit:
                matches.append(f"{relative}:{number}: {line.strip()[:240]}")
                if len(matches) >= max_matches:
                    header = f"{len(matches)} matches (limit {max_matches}) for {pattern!r}"
                    return ToolExecutionResult(output_text="\n".join([header, *matches]))
    header = f"{len(matches)} matches for {pattern!r}"
    return ToolExecutionResult(output_text="\n".join([header, *matches]))


def _walk_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRECTORIES)
        for name in sorted(filenames):
            yield Path(dirpath) / name


class _ExpressionEvaluator:
    """Safe arithmetic evaluator: no names beyond math constants, no attributes."""

    MAX_NODES = 200

    def __init__(self, expression: str) -> None:
        if len(expression) > 1_000:
            raise ToolExecutionError("expression is too long")
        self._expression = expression

    def evaluate(self) -> float:
        try:
            tree = ast.parse(self._expression, mode="eval")
        except SyntaxError as exc:
            raise ToolExecutionError(f"invalid expression: {exc.msg}") from None
        if sum(1 for _ in ast.walk(tree)) > self.MAX_NODES:
            raise ToolExecutionError("expression is too complex")
        value = self._node(tree.body)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolExecutionError("expression did not produce a number")
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise ToolExecutionError("expression produced a non-finite value")
        return value

    def _node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ToolExecutionError("only numeric literals are allowed")
            return value
        if isinstance(node, ast.Name):
            if node.id in ALLOWED_MATH_CONSTANTS:
                return ALLOWED_MATH_CONSTANTS[node.id]
            raise ToolExecutionError(f"unknown name: {node.id}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self._node(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left = self._node(node.left)
            right = self._node(node.right)
            return self._binary(node.op, left, right)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_MATH_FUNCTIONS:
                raise ToolExecutionError("only whitelisted math functions may be called")
            if node.keywords:
                raise ToolExecutionError("keyword arguments are not supported")
            args = [self._node(argument) for argument in node.args]
            try:
                result = ALLOWED_MATH_FUNCTIONS[node.func.id](*args)
                return float(result)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ToolExecutionError(f"math error: {exc}") from None
        raise ToolExecutionError(f"unsupported expression element: {type(node).__name__}")

    def _binary(self, op: ast.operator, left: float, right: float) -> float:
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            if right == 0:
                raise ToolExecutionError("division by zero")
            return left / right
        if isinstance(op, ast.FloorDiv):
            if right == 0:
                raise ToolExecutionError("division by zero")
            return left // right
        if isinstance(op, ast.Mod):
            if right == 0:
                raise ToolExecutionError("division by zero")
            return left % right
        if isinstance(op, ast.Pow):
            if abs(right) > 1_000 or abs(left) > 1e12:
                raise ToolExecutionError("exponent or base is out of range")
            power = left**right
            if isinstance(power, complex):
                raise ToolExecutionError("expression produced a complex number")
            return float(power)
        raise ToolExecutionError(f"unsupported operator: {type(op).__name__}")


def _calculate(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    expression = _require_str(arguments, "expression")
    value = _ExpressionEvaluator(expression).evaluate()
    if value.is_integer():
        return ToolExecutionResult(output_text=str(int(value)))
    return ToolExecutionResult(output_text=f"{value:.12g}")


def _get_current_time(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    now_utc = datetime.now(UTC)
    local = now_utc.astimezone()
    return ToolExecutionResult(
        output_text=(
            f"local: {local.isoformat(timespec='seconds')}\n"
            f"utc:   {now_utc.isoformat(timespec='seconds')}\n"
            f"epoch: {int(now_utc.timestamp())}"
        )
    )


# MARK: - Mutating tools


def _write_file_preview(arguments: dict[str, Any]) -> dict[str, Any]:
    path = arguments.get("path")
    content = arguments.get("content")
    if not isinstance(path, str) or not isinstance(content, str):
        return {}
    return {
        "path": path,
        "bytes": len(content.encode("utf-8")),
        "preview": content[:400],
        "preview_truncated": len(content) > 400,
    }


def _write_file(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    raw_path = _require_str(arguments, "path")
    content = _require_str(arguments, "content")
    path = context.sandbox.resolve(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.is_dir():
        return _error(f"Path is a directory: {context.sandbox.display(path)}")
    path.write_text(content, encoding="utf-8")
    return ToolExecutionResult(
        output_text=(
            f"Wrote {len(content.encode('utf-8'))} bytes to "
            f"{context.sandbox.display(path)}"
        )
    )


def _edit_file_preview(arguments: dict[str, Any]) -> dict[str, Any]:
    path = arguments.get("path")
    old_text = arguments.get("old_text")
    new_text = arguments.get("new_text")
    if not isinstance(path, str) or not isinstance(old_text, str) or not isinstance(new_text, str):
        return {}
    return {"path": path, "old_text": old_text, "new_text": new_text}


def _edit_file(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    raw_path = _require_str(arguments, "path")
    old_text = _require_str(arguments, "old_text")
    new_text = _require_str(arguments, "new_text")
    if not old_text:
        raise ToolExecutionError("old_text must not be empty")
    path = context.sandbox.resolve(raw_path)
    if not path.is_file():
        return _error(f"File not found: {context.sandbox.display(path)}")
    original = path.read_text(encoding="utf-8", errors="replace")
    occurrences = original.count(old_text)
    if occurrences == 0:
        return _error(f"old_text was not found in {context.sandbox.display(path)}")
    if occurrences > 1:
        return _error(
            f"old_text appears {occurrences} times in {context.sandbox.display(path)}; "
            "include more context so the replacement is unique"
        )
    updated = original.replace(old_text, new_text, 1)
    path.write_text(updated, encoding="utf-8")
    diff = list(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=context.sandbox.display(path),
            tofile=context.sandbox.display(path),
            lineterm="",
            n=2,
        )
    )
    return ToolExecutionResult(
        output_text=f"Edited {context.sandbox.display(path)}\n" + _truncate("\n".join(diff), 4_000)
    )


def _run_shell_preview(arguments: dict[str, Any]) -> dict[str, Any]:
    command = arguments.get("command")
    timeout_s = arguments.get("timeout_s", DEFAULT_SHELL_TIMEOUT_S)
    if not isinstance(command, str):
        return {}
    return {"command": command, "timeout_s": timeout_s}


def _terminate(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (OSError, ProcessLookupError):
        return
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError, ProcessLookupError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)


def _run_shell(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
    command = _require_str(arguments, "command")
    timeout_value = arguments.get("timeout_s", DEFAULT_SHELL_TIMEOUT_S)
    if isinstance(timeout_value, bool) or not isinstance(timeout_value, (int, float)):
        raise ToolExecutionError("argument 'timeout_s' must be a number")
    timeout_s = max(1.0, min(float(timeout_value), MAX_SHELL_TIMEOUT_S))
    if context.cancel.is_set():
        raise RunCancelled("cancelled before the command started")
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=str(context.sandbox.root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = context.clock() + timeout_s
    while process.poll() is None:
        if context.cancel.is_set():
            _terminate(process)
            return _error(f"Command cancelled: {command}")
        if context.clock() >= deadline:
            _terminate(process)
            return _error(f"Command timed out after {timeout_s:g}s: {command}")
        time.sleep(0.02)
    stdout, stderr = process.communicate()
    sections = [f"$ {command}"]
    if stdout:
        sections.append(_truncate(stdout.rstrip(), SHELL_OUTPUT_CHARS))
    if stderr:
        sections.append("stderr:\n" + _truncate(stderr.rstrip(), SHELL_OUTPUT_CHARS))
    sections.append(f"exit code: {process.returncode}")
    return ToolExecutionResult(
        output_text="\n".join(sections),
        is_error=process.returncode != 0,
    )


# MARK: - Network tool


class _HTMLToText(HTMLParser):
    BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "br",
            "li",
            "tr",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "section",
            "article",
            "header",
            "footer",
            "pre",
            "blockquote",
        }
    )
    SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "head"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def html_to_text(markup: str) -> str:
    parser = _HTMLToText()
    parser.feed(markup)
    parser.close()
    return parser.text()


def validate_fetch_url(url: str) -> str:
    """Reject non-http(s) and non-global addresses (SSRF guard, fail-closed)."""

    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise ToolExecutionError("only http:// and https:// URLs can be fetched")
    host = parts.hostname
    if not host:
        raise ToolExecutionError("URL has no host")
    try:
        infos = socket.getaddrinfo(host, parts.port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ToolExecutionError(f"host could not be resolved: {exc}") from None
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            raise ToolExecutionError("host resolved to an invalid address") from None
        if not ip.is_global:
            raise ToolExecutionError(
                "refusing to fetch a private, loopback, link-local or metadata address"
            )
    return url


HttpFetcher = Callable[[str, float], tuple[int, str, str]]


def default_http_fetcher(url: str, timeout_s: float) -> tuple[int, str, str]:
    validate_fetch_url(url)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PipChat/0.3 (+local agent)", "Accept": "text/html,text/plain"},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read(MAX_TOOL_OUTPUT_CHARS * 4)
        content_type = response.headers.get_content_type()
    return response.status, content_type, raw.decode("utf-8", errors="replace")


def _http_fetch_factory(fetcher: HttpFetcher) -> ToolHandler:
    def _http_fetch(arguments: dict[str, Any], context: ToolContext) -> ToolExecutionResult:
        url = _require_str(arguments, "url")
        requested = _optional_int(arguments, "max_chars", MAX_TOOL_OUTPUT_CHARS)
        max_chars = requested or MAX_TOOL_OUTPUT_CHARS
        max_chars = max(200, min(max_chars, MAX_TOOL_OUTPUT_CHARS))
        try:
            status, content_type, body = fetcher(url, 20.0)
        except ToolExecutionError:
            raise
        except Exception as exc:
            return _error(f"Fetch failed: {type(exc).__name__}: {exc}")
        text = html_to_text(body) if "html" in content_type else body
        header = f"HTTP {status} · {content_type} · {len(text)} chars"
        return ToolExecutionResult(output_text=f"{header}\n{_truncate(text, max_chars)}")

    return _http_fetch


# MARK: - Registry


class ToolRegistry:
    """Extensible registry exporting OpenAI schemas and enforcing per-tool policy."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._policies: dict[str, ToolPolicy] = {}

    def register(self, tool: Tool) -> None:
        name = tool.definition.name
        if name in self._tools:
            raise ValueError(f"tool already registered: {name}")
        self._tools[name] = tool
        self._policies[name] = tool.definition.default_policy

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"unknown tool: {name}")
        return tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def definitions(self) -> list[ToolDefinition]:
        return [self._tools[name].definition for name in self.names()]

    def policy(self, name: str) -> ToolPolicy:
        self.get(name)
        return self._policies[name]

    def set_policy(self, name: str, policy: ToolPolicy) -> None:
        self.get(name)
        if not isinstance(policy, ToolPolicy):
            raise ToolPolicyError(f"invalid tool policy: {policy!r}")
        self._policies[name] = policy

    def policies(self) -> dict[str, ToolPolicy]:
        return dict(self._policies)

    def apply_policies(self, policies: dict[str, ToolPolicy]) -> None:
        for name, policy in policies.items():
            self.set_policy(name, policy)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            self._tools[name].definition.to_openai()
            for name in self.names()
            if self._policies[name] is not ToolPolicy.DISABLED
        ]

    def preview(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        tool = self.get(name)
        if tool.preview is None:
            return {}
        try:
            return tool.preview(arguments)
        except (ToolExecutionError, WorkspacePathError):
            return {}

    def execute(
        self, name: str, arguments: dict[str, Any], context: ToolContext
    ) -> ToolExecutionResult:
        tool = self.get(name)
        if self._policies[name] is ToolPolicy.DISABLED:
            raise ToolPolicyError(f"tool '{name}' is disabled by policy")
        return tool.handler(arguments, context)


def _definition(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
    risk: ToolRiskLevel,
    policy: ToolPolicy,
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=description,
        parameters={"type": "object", "properties": properties, "required": required},
        risk_level=risk,
        default_policy=policy,
    )


def default_registry(
    sandbox: WorkspaceSandbox,
    *,
    fetcher: HttpFetcher | None = None,
) -> ToolRegistry:
    """Build the eight built-in tools with their documented default policies."""

    registry = ToolRegistry()
    registry.register(
        Tool(
            definition=_definition(
                "read_file",
                "Read a UTF-8 text file inside the workspace with line numbers.",
                {
                    "path": {"type": "string", "description": "Workspace-relative file path"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                ["path"],
                ToolRiskLevel.READ,
                ToolPolicy.AUTO,
            ),
            handler=_read_file,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "list_directory",
                "List files and directories inside the workspace.",
                {
                    "path": {"type": "string"},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 1000},
                },
                [],
                ToolRiskLevel.READ,
                ToolPolicy.AUTO,
            ),
            handler=_list_directory,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "search_files",
                "Search workspace files for a regex or substring, skipping .git/.venv/build dirs.",
                {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "glob": {"type": "string"},
                    "max_matches": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                ["pattern"],
                ToolRiskLevel.READ,
                ToolPolicy.AUTO,
            ),
            handler=_search_files,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "calculate",
                "Evaluate arithmetic and math functions safely (no variables or attributes).",
                {"expression": {"type": "string"}},
                ["expression"],
                ToolRiskLevel.READ,
                ToolPolicy.AUTO,
            ),
            handler=_calculate,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "get_current_time",
                "Return the current local and UTC ISO-8601 time.",
                {},
                [],
                ToolRiskLevel.READ,
                ToolPolicy.AUTO,
            ),
            handler=_get_current_time,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "write_file",
                "Create or overwrite a UTF-8 file inside the workspace. Requires approval.",
                {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                ["path", "content"],
                ToolRiskLevel.WRITE,
                ToolPolicy.ASK,
            ),
            handler=_write_file,
            preview=_write_file_preview,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "edit_file",
                "Replace one exact unique occurrence of old_text in a workspace file. "
                "Requires approval and shows a unified diff.",
                {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                ["path", "old_text", "new_text"],
                ToolRiskLevel.WRITE,
                ToolPolicy.ASK,
            ),
            handler=_edit_file,
            preview=_edit_file_preview,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "run_shell",
                "Run a shell command with cwd set to the workspace root. Requires approval.",
                {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "number", "minimum": 1, "maximum": 300},
                },
                ["command"],
                ToolRiskLevel.SHELL,
                ToolPolicy.ASK,
            ),
            handler=_run_shell,
            preview=_run_shell_preview,
        )
    )
    registry.register(
        Tool(
            definition=_definition(
                "http_fetch",
                "Fetch an http(s) URL and return cleaned text. Disabled by default.",
                {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "minimum": 200},
                },
                ["url"],
                ToolRiskLevel.NETWORK,
                ToolPolicy.DISABLED,
            ),
            handler=_http_fetch_factory(fetcher or default_http_fetcher),
            preview=lambda arguments: {"url": arguments.get("url", "")},
        )
    )
    return registry


def describe_tools(registry: ToolRegistry) -> list[dict[str, Any]]:
    """The ``GET /tools`` payload."""

    descriptions: list[dict[str, Any]] = []
    for definition in registry.definitions():
        descriptions.append(
            {
                "name": definition.name,
                "description": definition.description,
                "risk_level": definition.risk_level.value,
                "policy": registry.policy(definition.name).value,
                "parameters": definition.parameters,
            }
        )
    return descriptions


# MARK: - Fallback tool-call parsing


TOOL_CALL_FENCE = re.compile(r"```tool_call\s*\n(?P<body>.*?)```", re.DOTALL)


def parse_fallback_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Parse fenced ``tool_call`` JSON blocks for models without native calls.

    Returns the parsed calls plus the content with the fences removed, so the
    assistant's visible prose stays clean.
    """

    calls: list[ToolCall] = []
    for index, match in enumerate(TOOL_CALL_FENCE.finditer(content)):
        body = match.group("body").strip()
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            continue
        entries = payload if isinstance(payload, list) else [payload]
        for entry_index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("tool")
            arguments = entry.get("arguments", entry.get("args", {}))
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if not isinstance(name, str) or not name:
                continue
            digest = hashlib.sha1(body.encode("utf-8")).hexdigest()[:8]
            calls.append(
                ToolCall(
                    call_id=f"call_fallback_{index}_{entry_index}_{digest}",
                    tool_name=name,
                    arguments=arguments if isinstance(arguments, dict) else {},
                )
            )
    cleaned = TOOL_CALL_FENCE.sub("", content).strip()
    return calls, cleaned
