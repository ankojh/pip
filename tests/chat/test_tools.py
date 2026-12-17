"""Workspace sandbox, built-in tool registry, policy and SSRF tests."""

from __future__ import annotations

import socket
import threading
from pathlib import Path

import pytest

from pip_chat.contracts import ToolDefinition, ToolPolicy, ToolRiskLevel
from pip_chat.errors import (
    RunCancelled,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPolicyError,
    WorkspacePathError,
)
from pip_chat.tools import (
    Tool,
    ToolContext,
    ToolExecutionResult,
    ToolRegistry,
    WorkspaceSandbox,
    default_registry,
    describe_tools,
    html_to_text,
    parse_fallback_tool_calls,
    validate_fetch_url,
)


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("import os\nprint('hello')\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("alpha = secret\n", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "lib.py").write_text("alpha = vendored\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "pkg.js").write_text("alpha = npm\n", encoding="utf-8")
    (root / ".build").mkdir()
    (root / ".build" / "out.o").write_text("alpha = built\n", encoding="utf-8")
    return root


@pytest.fixture()
def sandbox(workspace: Path) -> WorkspaceSandbox:
    return WorkspaceSandbox(workspace)


@pytest.fixture()
def context(sandbox: WorkspaceSandbox) -> ToolContext:
    return ToolContext(sandbox=sandbox)


# MARK: - Sandbox


def test_sandbox_resolves_relative_and_absolute_inside_paths(
    sandbox: WorkspaceSandbox, workspace: Path
) -> None:
    assert sandbox.resolve("notes.txt") == workspace / "notes.txt"
    assert sandbox.resolve(".") == workspace
    assert sandbox.resolve(str(workspace / "src" / "app.py")) == workspace / "src" / "app.py"
    assert sandbox.display(workspace / "notes.txt") == "notes.txt"
    assert sandbox.display(workspace) == "."


@pytest.mark.parametrize(
    "raw",
    [
        "../outside.txt",
        "../../etc/passwd",
        "../../../etc/passwd",
        "/etc/passwd",
        "src/../../outside.txt",
    ],
)
def test_sandbox_rejects_traversal(sandbox: WorkspaceSandbox, raw: str) -> None:
    with pytest.raises(WorkspacePathError) as caught:
        sandbox.resolve(raw)
    assert caught.value.code == "workspace_path_escape"


def test_sandbox_rejects_symlink_escape(
    sandbox: WorkspaceSandbox, tmp_path: Path, workspace: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret\n", encoding="utf-8")
    (workspace / "escape").symlink_to(outside)
    (workspace / "escape-file").symlink_to(outside / "secret.txt")

    with pytest.raises(WorkspacePathError):
        sandbox.resolve("escape/secret.txt")
    with pytest.raises(WorkspacePathError):
        sandbox.resolve("escape-file")
    with pytest.raises(WorkspacePathError):
        sandbox.resolve("escape")


def test_sandbox_allows_a_symlink_that_stays_inside(
    sandbox: WorkspaceSandbox, workspace: Path
) -> None:
    (workspace / "alias.txt").symlink_to(workspace / "notes.txt")
    assert sandbox.resolve("alias.txt") == workspace / "notes.txt"


def test_sandbox_rejects_a_nul_byte(sandbox: WorkspaceSandbox) -> None:
    with pytest.raises(WorkspacePathError):
        sandbox.resolve("notes\x00.txt")


# MARK: - Read-only tools


def test_read_file_returns_numbered_lines_and_header(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute("read_file", {"path": "notes.txt"}, context)
    assert result.is_error is False
    assert "notes.txt · lines 1-3 of 3 · " in result.output_text
    assert "     1 | alpha" in result.output_text
    assert "     3 | gamma" in result.output_text


def test_read_file_honours_a_line_window(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "read_file", {"path": "notes.txt", "start_line": 2, "end_line": 2}, context
    )
    assert "lines 2-2 of 3" in result.output_text
    assert "beta" in result.output_text
    assert "alpha" not in result.output_text


def test_read_file_rejects_directories_and_missing_files(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    directory = registry.execute("read_file", {"path": "src"}, context)
    missing = registry.execute("read_file", {"path": "nope.txt"}, context)
    assert directory.is_error is True
    assert directory.output_text == "Not a file: src"
    assert missing.is_error is True
    assert missing.output_text == "File not found: nope.txt"


def test_read_file_caps_oversized_files(
    sandbox: WorkspaceSandbox, workspace: Path, context: ToolContext
) -> None:
    (workspace / "huge.txt").write_text("x" * (513 * 1024), encoding="utf-8")
    result = default_registry(sandbox).execute("read_file", {"path": "huge.txt"}, context)
    assert result.is_error is True
    assert "read cap" in result.output_text


def test_read_file_escapes_are_rejected_fail_closed(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    with pytest.raises(WorkspacePathError):
        default_registry(sandbox).execute("read_file", {"path": "../../etc/passwd"}, context)
    with pytest.raises(WorkspacePathError):
        default_registry(sandbox).execute("read_file", {"path": "/etc/passwd"}, context)


def test_list_directory_sorts_directories_first(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute("list_directory", {"path": "."}, context)
    lines = result.output_text.splitlines()
    assert lines[0].startswith("./ · ")
    assert lines[1:6] == [".build/", ".git/", ".venv/", "node_modules/", "src/"]
    assert lines[6] == "notes.txt"


def test_list_directory_marks_files_and_missing_paths(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    missing = registry.execute("list_directory", {"path": "ghost"}, context)
    as_file = registry.execute("list_directory", {"path": "notes.txt"}, context)
    assert missing.output_text == "Directory not found: ghost"
    assert as_file.output_text == "Not a directory: notes.txt"


def test_search_files_skips_build_and_dependency_directories(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "search_files", {"pattern": "alpha"}, context
    )
    lines = result.output_text.splitlines()
    assert lines[0] == "1 matches for 'alpha'"
    assert lines[1].startswith("notes.txt:1: alpha")


def test_search_files_supports_glob_filters_and_limits(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    python_only = registry.execute(
        "search_files", {"pattern": "hello", "glob": "*.py"}, context
    )
    assert "src/app.py:2:" in python_only.output_text
    limited = registry.execute(
        "search_files", {"pattern": "alpha", "path": ".", "max_matches": 1}, context
    )
    assert "limit 1" in limited.output_text


def test_search_files_treats_invalid_regex_as_a_substring(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "search_files", {"pattern": "beta[", "path": "."}, context
    )
    assert result.output_text == "0 matches for 'beta['"


def test_search_files_reports_a_missing_root(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "search_files", {"pattern": "x", "path": "ghost"}, context
    )
    assert result.output_text == "Path not found: ghost"


# MARK: - calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", "7"),
        ("(1 + 2) * 3", "9"),
        ("sqrt(16)", "4"),
        ("pow(2, 10)", "1024"),
        ("floor(2.9)", "2"),
        ("max_pi", None),
    ],
)
def test_calculate_evaluates_arithmetic(
    expression: str, expected: str | None, sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    if expected is None:
        with pytest.raises(ToolExecutionError):
            registry.execute("calculate", {"expression": expression}, context)
        return
    result = registry.execute("calculate", {"expression": expression}, context)
    assert result.output_text == expected


def test_calculate_formats_fractional_results(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute("calculate", {"expression": "1/3"}, context)
    assert result.output_text.startswith("0.3333333333")


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "open('/etc/passwd')",
        "pi.real",
        "(1).__class__",
        "1/0",
        "1 +",
        "True",
        "'text'",
        "x + 1",
        "(-8) ** 0.5",
        "factorial(1.5)",
    ],
)
def test_calculate_refuses_unsafe_expressions(
    expression: str, sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry(sandbox).execute("calculate", {"expression": expression}, context)


def test_calculate_refuses_keyword_arguments(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    with pytest.raises(ToolExecutionError) as caught:
        default_registry(sandbox).execute(
            "calculate", {"expression": "pow(x=2, y=3)"}, context
        )
    assert "keyword" in caught.value.message


def test_calculate_bounds_the_expression(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    registry = default_registry(sandbox)
    with pytest.raises(ToolExecutionError):
        registry.execute("calculate", {"expression": "1" * 1_001}, context)
    with pytest.raises(ToolExecutionError):
        registry.execute("calculate", {"expression": "+".join(["1"] * 200)}, context)


def test_get_current_time_reports_local_utc_and_epoch(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute("get_current_time", {}, context)
    assert result.output_text.splitlines()[0].startswith("local: ")
    assert result.output_text.splitlines()[1].startswith("utc:   ")
    assert result.output_text.splitlines()[2].startswith("epoch: ")


# MARK: - Mutating tools


def test_write_file_creates_parents_and_reports_bytes(
    sandbox: WorkspaceSandbox, workspace: Path, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "write_file", {"path": "deep/nested/file.txt", "content": "héllo"}, context
    )
    assert result.is_error is False
    assert result.output_text == "Wrote 6 bytes to deep/nested/file.txt"
    assert (workspace / "deep" / "nested" / "file.txt").read_text(encoding="utf-8") == "héllo"


def test_write_file_preview_reports_bytes_and_truncation(sandbox: WorkspaceSandbox) -> None:
    registry = default_registry(sandbox)
    preview = registry.preview("write_file", {"path": "a.txt", "content": "x" * 500})
    assert preview["path"] == "a.txt"
    assert preview["bytes"] == 500
    assert preview["preview"] == "x" * 400
    assert preview["preview_truncated"] is True

    small = registry.preview("write_file", {"path": "a.txt", "content": "hi"})
    assert small["preview_truncated"] is False


def test_write_file_refuses_an_escape(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    with pytest.raises(WorkspacePathError):
        default_registry(sandbox).execute(
            "write_file", {"path": "../escape.txt", "content": "nope"}, context
        )


def test_write_file_refuses_a_directory(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    result = default_registry(sandbox).execute(
        "write_file", {"path": "src", "content": "x"}, context
    )
    assert result.is_error is True
    assert result.output_text == "Path is a directory: src"


def test_edit_file_replaces_one_unique_occurrence(
    sandbox: WorkspaceSandbox, workspace: Path, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute(
        "edit_file", {"path": "notes.txt", "old_text": "beta", "new_text": "BETA"}, context
    )
    assert result.is_error is False
    assert "-beta" in result.output_text
    assert "+BETA" in result.output_text
    assert (workspace / "notes.txt").read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"


def test_edit_file_refuses_ambiguous_or_missing_text(
    sandbox: WorkspaceSandbox, workspace: Path, context: ToolContext
) -> None:
    (workspace / "dup.txt").write_text("same\nsame\n", encoding="utf-8")
    registry = default_registry(sandbox)
    ambiguous = registry.execute(
        "edit_file", {"path": "dup.txt", "old_text": "same", "new_text": "other"}, context
    )
    missing = registry.execute(
        "edit_file", {"path": "notes.txt", "old_text": "delta", "new_text": "x"}, context
    )
    assert ambiguous.is_error is True
    assert "appears 2 times" in ambiguous.output_text
    assert missing.is_error is True
    assert "was not found" in missing.output_text


def test_edit_file_requires_text_and_an_existing_file(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    with pytest.raises(ToolExecutionError):
        registry.execute(
            "edit_file", {"path": "notes.txt", "old_text": "", "new_text": "x"}, context
        )
    missing = registry.execute(
        "edit_file", {"path": "ghost.txt", "old_text": "a", "new_text": "b"}, context
    )
    assert missing.is_error is True
    assert missing.output_text == "File not found: ghost.txt"


def test_edit_file_preview_carries_the_replacement(sandbox: WorkspaceSandbox) -> None:
    preview = default_registry(sandbox).preview(
        "edit_file", {"path": "notes.txt", "old_text": "a", "new_text": "b"}
    )
    assert preview == {"path": "notes.txt", "old_text": "a", "new_text": "b"}
    assert default_registry(sandbox).preview("write_file", {"path": 1}) == {}


# MARK: - run_shell


def test_run_shell_runs_in_the_workspace_root(
    sandbox: WorkspaceSandbox, workspace: Path, context: ToolContext
) -> None:
    result = default_registry(sandbox).execute("run_shell", {"command": "pwd"}, context)
    assert result.is_error is False
    assert result.output_text.splitlines()[1] == str(sandbox.root)


def test_run_shell_captures_stdout_stderr_and_exit_code(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    out = registry.execute("run_shell", {"command": "printf 'hi\\n'"}, context)
    err = registry.execute("run_shell", {"command": "echo oops >&2"}, context)
    failing = registry.execute("run_shell", {"command": "exit 3"}, context)
    assert out.output_text.splitlines()[1] == "hi"
    assert "stderr:\noops" in err.output_text
    assert failing.is_error is True
    assert failing.output_text.splitlines()[-1] == "exit code: 3"


def test_run_shell_terminates_on_timeout(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    result = default_registry(sandbox).execute(
        "run_shell", {"command": "sleep 30", "timeout_s": 1}, context
    )
    assert result.is_error is True
    assert "timed out after 1s" in result.output_text


def test_run_shell_terminates_on_cancel(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RunCancelled):
        default_registry(sandbox).execute(
            "run_shell",
            {"command": "sleep 30"},
            ToolContext(sandbox=sandbox, cancel=cancel),
        )


def test_run_shell_stops_a_running_command_when_cancelled(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    cancel = threading.Event()
    timer = threading.Timer(0.2, cancel.set)
    timer.start()
    try:
        result = default_registry(sandbox).execute(
            "run_shell",
            {"command": "sleep 30"},
            ToolContext(sandbox=sandbox, cancel=cancel),
        )
    finally:
        timer.cancel()
    assert result.is_error is True
    assert "Command cancelled" in result.output_text


def test_run_shell_rejects_a_bad_timeout(sandbox: WorkspaceSandbox, context: ToolContext) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry(sandbox).execute(
            "run_shell", {"command": "true", "timeout_s": "soon"}, context
        )


def test_run_shell_preview_carries_the_verbatim_command(sandbox: WorkspaceSandbox) -> None:
    preview = default_registry(sandbox).preview("run_shell", {"command": "rm -rf build"})
    assert preview == {"command": "rm -rf build", "timeout_s": 30.0}


# MARK: - http_fetch and SSRF


def test_http_fetch_is_disabled_by_default(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    assert registry.policy("http_fetch") is ToolPolicy.DISABLED
    assert "http_fetch" not in [tool["function"]["name"] for tool in registry.openai_tools()]
    with pytest.raises(ToolPolicyError):
        registry.execute("http_fetch", {"url": "https://example.com"}, context)


def test_http_fetch_cleans_html_with_an_injected_fetcher(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    calls: list[tuple[str, float]] = []

    def fetcher(url: str, timeout_s: float) -> tuple[int, str, str]:
        calls.append((url, timeout_s))
        return (
            200,
            "text/html",
            "<html><head><title>T</title><style>b{}</style></head>"
            "<body><h1>Heading</h1><script>evil()</script><p>Hello   world</p></body></html>",
        )

    registry = default_registry(sandbox, fetcher=fetcher)
    registry.set_policy("http_fetch", ToolPolicy.AUTO)
    result = registry.execute("http_fetch", {"url": "https://example.com/page"}, context)

    assert calls == [("https://example.com/page", 20.0)]
    assert result.output_text.startswith("HTTP 200 · text/html")
    assert "Heading" in result.output_text
    assert "Hello world" in result.output_text
    assert "evil()" not in result.output_text
    assert "b{}" not in result.output_text


def test_http_fetch_truncates_and_reports_failures(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    def big(url: str, timeout_s: float) -> tuple[int, str, str]:
        return 200, "text/plain", "y" * 5_000

    registry = default_registry(sandbox, fetcher=big)
    registry.set_policy("http_fetch", ToolPolicy.ASK)
    short = registry.execute(
        "http_fetch", {"url": "https://example.com", "max_chars": 200}, context
    )
    assert "[truncated]" in short.output_text

    def broken(url: str, timeout_s: float) -> tuple[int, str, str]:
        raise RuntimeError("connection refused")

    failing = default_registry(sandbox, fetcher=broken)
    failing.set_policy("http_fetch", ToolPolicy.AUTO)
    result = failing.execute("http_fetch", {"url": "https://example.com"}, context)
    assert result.is_error is True
    assert "Fetch failed: RuntimeError: connection refused" in result.output_text


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/x",
        "http://127.0.0.1:11434/v1",
        "http://localhost:8080/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "not-a-url",
    ],
)
def test_validate_fetch_url_blocks_private_and_metadata_targets(url: str) -> None:
    with pytest.raises(ToolExecutionError):
        validate_fetch_url(url)


def test_validate_fetch_url_rejects_an_unresolvable_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_lookup(*args: object, **kwargs: object) -> list[object]:
        raise socket.gaierror("nodename nor servname provided")

    monkeypatch.setattr("pip_chat.tools.socket.getaddrinfo", fail_lookup)
    with pytest.raises(ToolExecutionError) as caught:
        validate_fetch_url("https://chat.example.com/")
    assert "could not be resolved" in caught.value.message


def test_html_to_text_keeps_block_structure() -> None:
    assert html_to_text("<p>one</p><p>two</p>") == "one\ntwo"
    assert html_to_text("<div>  spaced   out  </div>") == "spaced out"


# MARK: - Registry and policy


def test_registry_exports_nine_tools_with_documented_defaults(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    assert registry.names() == [
        "calculate",
        "edit_file",
        "get_current_time",
        "http_fetch",
        "list_directory",
        "read_file",
        "run_shell",
        "search_files",
        "write_file",
    ]
    policies = registry.policies()
    for name in ["read_file", "list_directory", "search_files", "calculate", "get_current_time"]:
        assert policies[name] is ToolPolicy.AUTO
    for name in ["write_file", "edit_file", "run_shell"]:
        assert policies[name] is ToolPolicy.ASK
    assert policies["http_fetch"] is ToolPolicy.DISABLED
    assert len(registry.openai_tools()) == 8
    assert len(describe_tools(registry)) == 9


def test_registry_exposes_risk_levels_and_schemas(sandbox: WorkspaceSandbox) -> None:
    descriptions = {entry["name"]: entry for entry in describe_tools(default_registry(sandbox))}
    assert descriptions["read_file"]["risk_level"] == ToolRiskLevel.READ.value
    assert descriptions["write_file"]["risk_level"] == ToolRiskLevel.WRITE.value
    assert descriptions["run_shell"]["risk_level"] == ToolRiskLevel.SHELL.value
    assert descriptions["http_fetch"]["risk_level"] == ToolRiskLevel.NETWORK.value
    assert descriptions["read_file"]["parameters"]["required"] == ["path"]
    assert descriptions["write_file"]["policy"] == ToolPolicy.ASK.value


def test_registry_rejects_duplicates_unknown_tools_and_bad_policies(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    with pytest.raises(ToolNotFoundError):
        registry.get("ghost")
    with pytest.raises(ToolNotFoundError):
        registry.set_policy("ghost", ToolPolicy.AUTO)
    with pytest.raises(ToolPolicyError):
        registry.set_policy("read_file", "auto")  # type: ignore[arg-type]
    with pytest.raises(ToolNotFoundError):
        registry.execute("ghost", {}, context)


def test_registry_refuses_a_second_registration_of_the_same_tool(
    sandbox: WorkspaceSandbox,
) -> None:
    registry = default_registry(sandbox)
    existing = registry.get("read_file")
    with pytest.raises(ValueError):
        registry.register(Tool(definition=existing.definition, handler=existing.handler))


def test_registry_bulk_policies_and_disabled_execution(
    sandbox: WorkspaceSandbox, context: ToolContext
) -> None:
    registry = default_registry(sandbox)
    registry.apply_policies({"read_file": ToolPolicy.DISABLED, "http_fetch": ToolPolicy.ASK})
    assert registry.policy("read_file") is ToolPolicy.DISABLED
    assert "read_file" not in [tool["function"]["name"] for tool in registry.openai_tools()]
    with pytest.raises(ToolPolicyError):
        registry.execute("read_file", {"path": "notes.txt"}, context)


def test_registry_dispatches_a_custom_registered_tool(sandbox: WorkspaceSandbox) -> None:
    registry = ToolRegistry()
    registry.register(
        Tool(
            definition=ToolDefinition(
                name="echo",
                description="Echo a value.",
                parameters={"type": "object", "properties": {"value": {"type": "string"}}},
                risk_level=ToolRiskLevel.READ,
                default_policy=ToolPolicy.AUTO,
            ),
            handler=lambda arguments, context: ToolExecutionResult(
                output_text=str(arguments.get("value", ""))
            ),
        )
    )
    result = registry.execute("echo", {"value": "hi"}, ToolContext(sandbox=sandbox))
    assert result.output_text == "hi"
    assert registry.preview("echo", {}) == {}


# MARK: - Fallback tool-call parsing


def test_parse_fallback_tool_calls_accepts_one_object() -> None:
    content = (
        "Let me look.\n"
        '```tool_call\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```'
    )
    calls, cleaned = parse_fallback_tool_calls(content)
    assert len(calls) == 1
    assert calls[0].tool_name == "read_file"
    assert calls[0].arguments == {"path": "a.txt"}
    assert calls[0].call_id.startswith("call_fallback_0_0_")
    assert cleaned == "Let me look."


def test_parse_fallback_tool_calls_accepts_a_list_and_string_arguments() -> None:
    content = (
        "```tool_call\n"
        '[{"name": "read_file", "arguments": "{\\"path\\": \\"a\\"}"},'
        ' {"tool": "calculate", "args": {"expression": "1+1"}}]\n'
        "```"
    )
    calls, cleaned = parse_fallback_tool_calls(content)
    assert [call.tool_name for call in calls] == ["read_file", "calculate"]
    assert calls[0].arguments == {"path": "a"}
    assert calls[1].arguments == {"expression": "1+1"}
    assert calls[0].call_id.startswith("call_fallback_0_0_")
    assert calls[1].call_id.startswith("call_fallback_0_1_")
    assert cleaned == ""


def test_parse_fallback_tool_calls_ignores_broken_blocks() -> None:
    content = "no calls here"
    assert parse_fallback_tool_calls(content) == ([], content)
    broken = "x\n```tool_call\n{not json}\n```"
    calls, cleaned = parse_fallback_tool_calls(broken)
    assert calls == []
    assert cleaned == "x"
