"""Loopback chat daemon: auth, REST, SSE streaming, approvals, cancel, shutdown."""

from __future__ import annotations

import http.client
import json
import os
import select
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fake_llm import FakeLLMServer, frame, tool_call_delta

from pip_chat.contracts import (
    ApprovalDecision,
    ProviderPreset,
    ReasoningEffort,
    RuntimeConfig,
    ToolCall,
    ToolPolicy,
    ToolRiskLevel,
    TurnStatus,
)
from pip_chat.daemon import (
    API_KEY_HEADER,
    READY_PREFIX,
    TOKEN_HEADER,
    ActiveRun,
    ChatDaemon,
    build_parser,
    main,
    parent_is_gone,
)
from pip_chat.errors import DaemonError
from pip_chat.store import ChatStore

REPO_ROOT = Path(__file__).resolve().parents[2]
STREAM_TIMEOUT_S = 30.0


# MARK: - Harness


@dataclass
class DaemonEnv:
    """One running daemon wired to a scripted loopback provider."""

    daemon: ChatDaemon
    llm: FakeLLMServer
    workspace: Path
    db_path: Path

    @property
    def token(self) -> str:
        return self.daemon.token

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        token: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
    ) -> tuple[int, Any]:
        return http_request(
            self.daemon.port, method, path, body, token=token, headers=headers, timeout=timeout
        )

    def authed(
        self, method: str, path: str, body: Any = None, **kwargs: Any
    ) -> tuple[int, Any]:
        return self.request(method, path, body, token=self.token, **kwargs)

    def create_thread(self, title: str = "Test chat", workspace: Path | None = None) -> dict:
        status, payload = self.authed(
            "POST",
            "/threads",
            {"title": title, "workspace_path": str(workspace or self.workspace)},
        )
        assert status == 201, payload
        return payload

    def detail(self, thread_id: str) -> dict:
        status, payload = self.authed("GET", f"/threads/{thread_id}")
        assert status == 200, payload
        return payload

    def start_stream(
        self,
        thread_id: str,
        content: str = "hello",
        *,
        api_key: str | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> tuple[StreamCollector, threading.Thread]:
        payload: dict[str, Any] = {"content": content} if body is None else dict(body)
        return start_message_stream(self, thread_id, payload, api_key=api_key)

    def run_stream(
        self,
        thread_id: str,
        content: str = "hello",
        *,
        api_key: str | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> StreamCollector:
        collector, thread = self.start_stream(
            thread_id, content, api_key=api_key, body=body
        )
        thread.join(timeout=STREAM_TIMEOUT_S)
        assert not thread.is_alive(), "the SSE stream did not finish"
        return collector


def http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    token: str | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        request_headers = {"Content-Type": "application/json"}
        if token is not None:
            request_headers[TOKEN_HEADER] = token
        request_headers.update(headers or {})
        connection.request(method, path, body=payload, headers=request_headers)
        response = connection.getresponse()
        raw = response.read()
        content_type = response.getheader("Content-Type") or ""
        status = response.status
    finally:
        connection.close()
    if raw and "application/json" in content_type:
        return status, json.loads(raw)
    return status, raw


class StreamCollector:
    """Ordered SSE events plus a way to wait for one from the test thread."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.done = False
        self.failure: BaseException | None = None
        self.content_type: str | None = None
        self.http_status: int | None = None
        self.http_body: bytes = b""

    def add(self, name: str, payload: dict[str, Any]) -> None:
        with self._condition:
            self.events.append((name, payload))
            self._condition.notify_all()

    def finish(self) -> None:
        with self._condition:
            self.done = True
            self._condition.notify_all()

    def fail(self, exc: BaseException) -> None:
        with self._condition:
            self.failure = exc
            self.done = True
            self._condition.notify_all()

    def names(self) -> list[str]:
        with self._condition:
            return [name for name, _ in self.events]

    def of(self, name: str) -> list[dict[str, Any]]:
        with self._condition:
            return [payload for event, payload in self.events if event == name]

    def wait_for(self, name: str, timeout: float = STREAM_TIMEOUT_S) -> dict[str, Any]:
        with self._condition:
            self._condition.wait_for(
                lambda: any(event == name for event, _ in self.events)
                or self.done
                or self.failure is not None,
                timeout,
            )
            for event, payload in self.events:
                if event == name:
                    return payload
            if self.failure is not None:
                raise AssertionError(f"stream failed before {name}: {self.failure!r}")
            raise AssertionError(f"no {name} event; saw {[event for event, _ in self.events]}")

    def wait_done(self, timeout: float = STREAM_TIMEOUT_S) -> None:
        with self._condition:
            assert self._condition.wait_for(
                lambda: self.done or self.failure is not None, timeout
            ), f"stream did not finish; saw {[event for event, _ in self.events]}"
        if self.failure is not None:
            raise AssertionError(f"stream failed: {self.failure!r}")
        assert self.http_status == 200, (self.http_status, self.http_body)


def start_message_stream(
    env: DaemonEnv,
    thread_id: str,
    body: Mapping[str, Any],
    *,
    api_key: str | None = None,
) -> tuple[StreamCollector, threading.Thread]:
    collector = StreamCollector()
    thread = threading.Thread(
        target=_stream_worker,
        args=(env.daemon.port, env.token, thread_id, dict(body), api_key, collector),
        name="pip-chat-sse-test",
        daemon=True,
    )
    thread.start()
    return collector, thread


def _stream_worker(
    port: int,
    token: str,
    thread_id: str,
    body: dict[str, Any],
    api_key: str | None,
    collector: StreamCollector,
) -> None:
    try:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=STREAM_TIMEOUT_S)
        headers = {"Content-Type": "application/json", TOKEN_HEADER: token}
        if api_key:
            headers[API_KEY_HEADER] = api_key
        connection.request(
            "POST",
            f"/threads/{thread_id}/messages",
            body=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        response = connection.getresponse()
        collector.http_status = response.status
        collector.content_type = response.getheader("Content-Type")
        if response.status != 200:
            collector.http_body = response.read()
            return
        name: str | None = None
        data: list[str] = []
        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8").rstrip("\r\n")
            if not line:
                if name is not None and data:
                    collector.add(name, json.loads("\n".join(data)))
                name, data = None, []
                continue
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].strip())
        if name is not None and data:
            collector.add(name, json.loads("\n".join(data)))
        connection.close()
    except BaseException as exc:
        collector.fail(exc)
    finally:
        collector.finish()


def wait_for_thread_turn(
    env: DaemonEnv,
    thread_id: str,
    predicate: Any,
    *,
    timeout: float = 10.0,
) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = env.detail(thread_id)
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"turn never reached the expected state: {last}")


def assistant_turn(detail: dict) -> dict:
    answers = [turn for turn in detail["turns"] if turn["role"] == "assistant"]
    assert answers, detail
    return answers[-1]


@pytest.fixture()
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as server:
        server.openai_models = {
            "object": "list",
            "data": [{"id": "fake-model"}, {"id": "fake-model-2"}],
        }
        yield server


@pytest.fixture()
def env(tmp_path: Path, llm: FakeLLMServer) -> Iterator[DaemonEnv]:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "seeded.txt").write_text("seeded\n", encoding="utf-8")
    db_path = tmp_path / "state" / "chat.db"
    store = ChatStore(db_path)
    store.save_runtime_config(
        RuntimeConfig(
            provider_preset=ProviderPreset.LOCAL_CUSTOM,
            base_url=llm.base_url,
            default_model="fake-model",
        )
    )
    daemon = ChatDaemon(
        store=store,
        base_url=llm.base_url,
        model="fake-model",
    )
    daemon.start()
    try:
        yield DaemonEnv(daemon=daemon, llm=llm, workspace=workspace, db_path=db_path)
    finally:
        daemon.shutdown()


SIMPLE_SCRIPT: list[list[dict[str, Any]]] = [
    [
        frame(reasoning="Let me think about it."),
        frame(content="Hello"),
        frame(content=", world."),
        frame(
            finish_reason="stop",
            usage={
                "prompt_tokens": 12,
                "completion_tokens": 5,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        ),
    ]
]

APPROVAL_SCRIPT: list[list[dict[str, Any]]] = [
    [
        frame(reasoning_content="I will write the file."),
        frame(
            tool_calls=[
                tool_call_delta(
                    index=0,
                    call_id="call_write",
                    name="write_file",
                    arguments=json.dumps(
                        {"path": "notes.txt", "content": "hello from the model"}
                    ),
                )
            ],
            finish_reason="tool_calls",
        ),
    ],
    [
        frame(content="Wrote notes.txt."),
        frame(finish_reason="stop", usage={"prompt_tokens": 30, "completion_tokens": 8}),
    ],
]


# MARK: - Construction and binding


def test_refuses_non_loopback_bind(tmp_path: Path) -> None:
    for host in ("0.0.0.0", "192.168.1.10", "example.com", ""):
        with pytest.raises(DaemonError):
            ChatDaemon(host=host, db_path=tmp_path / f"{host or 'empty'}.db")
    assert list(tmp_path.iterdir()) == []


def test_cli_refuses_non_loopback_bind(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "refused.db"
    assert main(["--host", "10.0.0.5", "--db", str(db_path)]) == 2
    assert "refusing to bind a non-loopback address" in capsys.readouterr().err
    assert not db_path.exists()


def test_ipv6_loopback_binding(tmp_path: Path) -> None:
    store = ChatStore(tmp_path / "v6.db")
    try:
        daemon = ChatDaemon(host="::1", store=store)
    except OSError:
        store.close()
        pytest.skip("IPv6 loopback is unavailable on this host")
    try:
        daemon.start()
        assert daemon.base_url.startswith("http://[::1]:")
        connection = http.client.HTTPConnection("::1", daemon.port, timeout=10.0)
        try:
            connection.request("GET", "/healthz")
            response = connection.getresponse()
            assert response.status == 200
            assert json.loads(response.read()) == {"status": "ok"}
        finally:
            connection.close()
    finally:
        daemon.shutdown()


def test_token_is_256_bits_and_configurable(tmp_path: Path) -> None:
    random_daemon = ChatDaemon(store=ChatStore(tmp_path / "random.db"))
    fixed_daemon = ChatDaemon(store=ChatStore(tmp_path / "fixed.db"), token="known-token")
    try:
        assert len(random_daemon.token) == 64
        assert int(random_daemon.token, 16) >= 0
        assert fixed_daemon.token == "known-token"
        assert random_daemon.token != fixed_daemon.token
    finally:
        random_daemon.shutdown()
        fixed_daemon.shutdown()


def test_readiness_payload_shape(env: DaemonEnv) -> None:
    payload = env.daemon.readiness_payload()
    assert set(payload) == {"port", "token", "db_path", "base_url", "model", "models"}
    assert payload["port"] == env.daemon.port
    assert payload["token"] == env.token
    assert payload["db_path"] == str(env.db_path)
    assert payload["base_url"] == env.llm.base_url
    assert payload["model"] == "fake-model"
    assert payload["models"] == ["fake-model", "fake-model-2"]


def test_injected_chat_store_keeps_companion_data_beside_its_database(env: DaemonEnv) -> None:
    state = env.db_path.parent
    assert env.daemon.rag_store.path == state / "rag.db"
    assert env.daemon.datasets_dir == state / "datasets"
    assert env.daemon.adapters_dir == state / "adapters"
    assert env.daemon.models_dir == state / "models"


def test_cli_parser_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 0
    assert args.model is None
    assert args.base_url is None
    assert args.parent_pid is None


def test_parent_watch_only_fires_once_the_parent_changes() -> None:
    assert parent_is_gone(None, 1) is False
    assert parent_is_gone(4242, 4242) is False
    assert parent_is_gone(4242, 1) is True


def test_cli_rejects_a_bogus_parent_pid(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--db", str(tmp_path / "x.db"), "--parent-pid", "1"]) == 2
    assert "--parent-pid" in capsys.readouterr().err
    assert not (tmp_path / "x.db").exists()


# MARK: - Authentication


def test_healthz_is_open_but_everything_else_requires_the_token(env: DaemonEnv) -> None:
    status, payload = env.request("GET", "/healthz")
    assert status == 200
    assert payload == {"status": "ok"}

    for method, path, body in (
        ("GET", "/health", None),
        ("GET", "/models", None),
        ("GET", "/config", None),
        ("PUT", "/config", {"temperature": 0.5}),
        ("GET", "/tools", None),
        ("GET", "/threads", None),
        ("POST", "/threads", {"title": "x"}),
        ("GET", "/threads/missing", None),
        ("DELETE", "/threads/missing", None),
        ("POST", "/threads/missing/messages", {"content": "hi"}),
        ("POST", "/runs/missing/approve", {"tool_call_id": "x", "decision": "deny"}),
        ("POST", "/runs/missing/cancel", None),
    ):
        status, payload = env.request(method, path, body)
        assert status == 401, (method, path, payload)
        assert payload["error"]["code"] == "unauthorized"


def test_wrong_token_is_rejected(env: DaemonEnv) -> None:
    status, payload = env.request("GET", "/health", token="0" * 64)
    assert status == 401
    assert payload["error"]["code"] == "unauthorized"
    assert env.token not in json.dumps(payload)


def test_token_is_not_echoed_by_any_endpoint(env: DaemonEnv) -> None:
    for path in ("/health", "/config", "/tools", "/threads"):
        status, payload = env.authed("GET", path)
        assert status == 200
        assert env.token not in json.dumps(payload)


# MARK: - Health, models, config


def test_health_reports_engine_and_provider_state(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/health")
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["engine_version"] == "0.3.0"
    assert payload["provider_preset"] == ProviderPreset.LOCAL_CUSTOM.value
    assert payload["base_url"] == env.llm.base_url
    assert payload["model"] == "fake-model"
    assert payload["model_count"] == 2
    assert payload["active_runs"] == 0
    assert payload["uptime_s"] >= 0


def test_models_lists_the_provider_catalogue(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/models")
    assert status == 200
    assert payload["models"] == ["fake-model", "fake-model-2"]
    assert payload["preset"] == ProviderPreset.LOCAL_CUSTOM.value
    assert payload["base_url"] == env.llm.base_url
    assert payload["model"] == "fake-model"


def test_models_accepts_query_overrides(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/models?model=fake-model-2")
    assert status == 200
    assert payload["model"] == "fake-model-2"
    assert env.llm.last_request().path == "/v1/models"


def test_models_rejects_a_remote_endpoint_without_opt_in(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/models?base_url=https://api.example.invalid/v1")
    assert status == 422
    assert payload["error"]["code"] == "validation_error"


def test_models_reports_a_provider_outage(env: DaemonEnv) -> None:
    env.llm.openai_models = None
    env.llm.raw_get_routes["/v1/models"] = (503, {"error": "down"})
    status, payload = env.authed("GET", "/models")
    assert status == 400
    assert payload["error"]["code"] == "provider_unavailable"


def test_config_round_trip(env: DaemonEnv) -> None:
    status, original = env.authed("GET", "/config")
    assert status == 200
    assert original["provider_preset"] == ProviderPreset.LOCAL_CUSTOM.value
    assert original["base_url"] == env.llm.base_url
    assert original["default_model"] == "fake-model"
    assert original["reasoning_effort"] == ReasoningEffort.OFF.value
    assert original["temperature"] == pytest.approx(0.7)
    assert "api_key" not in original

    status, updated = env.authed(
        "PUT",
        "/config",
        {"temperature": 0.35, "max_steps": 4, "system_prompt": "be terse"},
    )
    assert status == 200
    assert updated["temperature"] == pytest.approx(0.35)
    assert updated["max_steps"] == 4
    assert updated["system_prompt"] == "be terse"
    assert updated["base_url"] == env.llm.base_url

    status, reread = env.authed("GET", "/config")
    assert status == 200
    assert reread == updated
    with ChatStore(env.db_path) as reopened:
        persisted = reopened.load_runtime_config()
    assert persisted.temperature == pytest.approx(0.35)
    assert persisted.max_steps == 4
    assert persisted.system_prompt == "be terse"


def test_config_rejects_a_non_loopback_endpoint_without_opt_in(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT", "/config", {"base_url": "http://192.168.1.20:11434/v1"}
    )
    assert status == 422
    assert payload["error"]["code"] == "validation_error"
    assert env.authed("GET", "/config")[1]["base_url"] == env.llm.base_url


def test_config_allows_an_explicit_remote_opt_in(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT",
        "/config",
        {
            "provider_preset": ProviderPreset.REMOTE_OPENAI_COMPATIBLE.value,
            "base_url": "https://api.example.invalid/v1",
            "allow_remote": True,
        },
    )
    assert status == 200
    assert payload["allow_remote"] is True
    assert payload["base_url"] == "https://api.example.invalid/v1"
    assert env.daemon.config.resolved_base_url == "https://api.example.invalid/v1"


def test_config_rejects_unknown_fields(env: DaemonEnv) -> None:
    status, _ = env.authed("PUT", "/config", {"api_key": "sk-nope"})
    assert status == 422
    assert "api_key" not in json.dumps(env.authed("GET", "/config")[1])


def test_config_survives_a_daemon_restart(tmp_path: Path, llm: FakeLLMServer) -> None:
    db_path = tmp_path / "restart" / "chat.db"
    first = ChatDaemon(store=ChatStore(db_path), base_url=llm.base_url, model="fake-model")
    first.start()
    try:
        status, _ = http_request(
            first.port,
            "PUT",
            "/config",
            {"default_model": "fake-model-2", "reasoning_effort": "high"},
            token=first.token,
        )
        assert status == 200
    finally:
        first.shutdown()

    second = ChatDaemon(store=ChatStore(db_path), base_url=llm.base_url)
    second.start()
    try:
        status, payload = http_request(second.port, "GET", "/config", token=second.token)
        assert status == 200
        assert payload["default_model"] == "fake-model-2"
        assert payload["reasoning_effort"] == "high"
    finally:
        second.shutdown()


# MARK: - Tools


def test_tools_listing_exposes_schema_and_policy(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/tools")
    assert status == 200
    tools = {tool["name"]: tool for tool in payload["tools"]}
    assert {
        "read_file",
        "list_directory",
        "search_files",
        "calculate",
        "get_current_time",
        "write_file",
        "edit_file",
        "run_shell",
        "http_fetch",
    } <= set(tools)
    assert tools["read_file"]["policy"] == ToolPolicy.AUTO.value
    assert tools["read_file"]["risk_level"] == "read"
    assert tools["write_file"]["policy"] == ToolPolicy.ASK.value
    assert tools["write_file"]["risk_level"] == "write"
    assert tools["run_shell"]["risk_level"] == "shell"
    assert tools["http_fetch"]["policy"] == ToolPolicy.DISABLED.value
    assert tools["write_file"]["parameters"]["required"] == ["path", "content"]
    assert all(tool["description"] for tool in tools.values())


def test_tools_policy_single_update(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT", "/tools/policy", {"tool_name": "run_shell", "policy": "disabled"}
    )
    assert status == 200
    policies = {tool["name"]: tool["policy"] for tool in payload["tools"]}
    assert policies["run_shell"] == ToolPolicy.DISABLED.value
    with ChatStore(env.db_path) as reopened:
        assert reopened.load_runtime_config().tool_policies == {
            "run_shell": ToolPolicy.DISABLED
        }


def test_tools_policy_bulk_update(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT",
        "/tools/policy",
        {"policies": {"write_file": "auto", "read_file": "ask"}},
    )
    assert status == 200
    policies = {tool["name"]: tool["policy"] for tool in payload["tools"]}
    assert policies["write_file"] == ToolPolicy.AUTO.value
    assert policies["read_file"] == ToolPolicy.ASK.value


def test_tools_policy_rejects_unknown_tool(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT", "/tools/policy", {"tool_name": "format_disk", "policy": "auto"}
    )
    assert status == 400
    assert payload["error"]["code"] == "store_error"
    assert "unknown tool" in payload["error"]["message"]


def test_tools_policy_rejects_both_shapes(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "PUT",
        "/tools/policy",
        {"tool_name": "run_shell", "policy": "auto", "policies": {"run_shell": "auto"}},
    )
    assert status == 422
    assert payload["error"]["code"] == "validation_error"


def test_disabled_tool_is_refused_without_executing(env: DaemonEnv) -> None:
    env.authed("PUT", "/tools/policy", {"tool_name": "write_file", "policy": "disabled"})
    env.llm.queue_sse(APPROVAL_SCRIPT[0])
    env.llm.queue_sse(APPROVAL_SCRIPT[1])
    thread = env.create_thread()
    collector = env.run_stream(thread["id"])
    results = collector.of("tool_result")
    assert results and results[0]["is_error"] is True
    assert results[0]["approval_status"] == "denied"
    assert "disabled by policy" in results[0]["output_text"]
    assert not (env.workspace / "notes.txt").exists()
    assert collector.of("tool_approval_required") == []


# MARK: - Thread CRUD


def test_thread_crud_over_http(env: DaemonEnv) -> None:
    created = env.create_thread("First")
    thread_id = created["id"]
    assert created["title"] == "First"
    assert created["workspace_path"] == str(env.workspace)
    assert created["model_id"] == "fake-model"
    assert created["provider_preset"] == ProviderPreset.LOCAL_CUSTOM.value
    assert created["turn_count"] == 0

    status, listing = env.authed("GET", "/threads")
    assert status == 200
    assert [thread["id"] for thread in listing["threads"]] == [thread_id]

    second = env.create_thread("Second", workspace=env.workspace / "sub")
    status, listing = env.authed("GET", "/threads")
    assert [thread["id"] for thread in listing["threads"]] == [second["id"], thread_id]

    status, patched = env.authed(
        "PATCH",
        f"/threads/{thread_id}",
        {"title": "Renamed", "reasoning_effort": "high", "system_prompt": "be good"},
    )
    assert status == 200
    assert patched["title"] == "Renamed"
    assert patched["reasoning_effort"] == "high"
    assert patched["system_prompt"] == "be good"

    status, payload = env.authed("DELETE", f"/threads/{thread_id}")
    assert status == 200
    assert payload == {"deleted": thread_id}
    status, payload = env.authed("GET", f"/threads/{thread_id}")
    assert status == 404
    assert payload["error"]["code"] == "store_error"

    status, payload = env.authed("DELETE", f"/threads/{thread_id}")
    assert status == 404


def test_thread_search_over_http(env: DaemonEnv) -> None:
    budget = env.create_thread("Quarterly budget")
    notes = env.create_thread("Random notes")
    status, payload = env.authed("GET", "/threads?q=budget")
    assert status == 200
    assert [thread["id"] for thread in payload["threads"]] == [budget["id"]]
    status, payload = env.authed("GET", "/threads?q=zzz")
    assert payload["threads"] == []
    status, payload = env.authed("GET", "/threads?q=")
    assert {thread["id"] for thread in payload["threads"]} == {budget["id"], notes["id"]}


def test_thread_detail_is_empty_before_any_message(env: DaemonEnv) -> None:
    thread = env.create_thread()
    detail = env.detail(thread["id"])
    assert detail["thread"]["id"] == thread["id"]
    assert detail["turns"] == []


def test_thread_create_validates_the_body(env: DaemonEnv) -> None:
    status, payload = env.authed("POST", "/threads", {"title": 5})
    assert status == 422
    assert payload["error"]["code"] == "validation_error"
    status, payload = env.authed("POST", "/threads", {"title": "x", "unknown": True})
    assert status == 422


def test_thread_create_uses_the_active_defaults(env: DaemonEnv) -> None:
    env.authed("PUT", "/config", {"default_model": "fake-model-2", "reasoning_effort": "low"})
    status, payload = env.authed("POST", "/threads", {"title": "defaults"})
    assert status == 201
    assert payload["model_id"] == "fake-model-2"
    assert payload["reasoning_effort"] == "low"


def test_unknown_thread_and_route_errors(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/threads/nope")
    assert status == 404
    status, payload = env.authed("GET", "/nope")
    assert status == 404
    assert payload["error"]["code"] == "not_found"
    status, payload = env.authed("PUT", f"/threads/{env.create_thread()['id']}", {})
    assert status == 405
    assert payload["error"]["code"] == "method_not_allowed"


def test_fork_over_http(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("Fork source")
    env.run_stream(thread["id"], "first message")
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    env.run_stream(thread["id"], "second message")
    detail = env.detail(thread["id"])
    assert len(detail["turns"]) == 4
    target = detail["turns"][1]["id"]

    status, fork = env.authed(
        "POST", f"/threads/{thread['id']}/fork", {"from_turn_id": target}
    )
    assert status == 201
    assert fork["id"] != thread["id"]
    assert fork["title"] == "Fork source (fork)"
    forked = env.detail(fork["id"])
    assert [turn["content"] for turn in forked["turns"]] == [
        "first message",
        "Hello, world.",
    ]
    assert forked["thread"]["turn_count"] == 2
    assert len(env.detail(thread["id"])["turns"]) == 4

    status, _ = env.authed(
        "POST", f"/threads/{thread['id']}/fork", {"from_turn_id": "missing"}
    )
    assert status == 404
    status, _ = env.authed("POST", f"/threads/{thread['id']}/fork", {})
    assert status == 422


def test_export_over_http(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("Export me")
    env.run_stream(thread["id"], "export this thread")

    status, payload = env.authed("GET", f"/threads/{thread['id']}/export?format=json")
    assert status == 200
    assert payload["thread"]["title"] == "Export me"
    assert [turn["role"] for turn in payload["turns"]] == ["user", "assistant"]

    status, body = env.authed("GET", f"/threads/{thread['id']}/export?format=markdown")
    assert status == 200
    text = body.decode("utf-8")
    assert text.startswith("# Export me")
    assert "export this thread" in text
    assert "Hello, world." in text

    status, payload = env.authed("GET", f"/threads/{thread['id']}/export?format=pdf")
    assert status == 400
    assert payload["error"]["code"] == "store_error"


# MARK: - Streaming a turn


def test_stream_emits_ordered_events_and_persists_the_turn(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread()
    collector = env.run_stream(thread["id"], "say hello")

    assert collector.content_type == "text/event-stream"
    assert collector.names() == [
        "run_started",
        "turn_started",
        "reasoning_delta",
        "content_delta",
        "content_delta",
        "metrics",
        "turn_completed",
    ]
    run_started = collector.of("run_started")[0]
    assert run_started["thread_id"] == thread["id"]
    assert run_started["model_id"] == "fake-model"
    run_id = run_started["run_id"]
    assert run_id
    assert all(payload["run_id"] == run_id for _, payload in collector.events)
    assert collector.of("turn_started")[0]["turn_id"] == run_started["turn_id"]

    reasoning = collector.of("reasoning_delta")[0]
    assert reasoning["text"] == "Let me think about it."
    assert reasoning["provenance"] == "native"
    assert [event["text"] for event in collector.of("content_delta")] == ["Hello", ", world."]

    completed = collector.of("turn_completed")[0]
    assert completed["content"] == "Hello, world."
    assert completed["reasoning"]["text"] == "Let me think about it."
    assert completed["reasoning"]["provenance"] == "native"
    assert completed["status"] == "completed"
    assert completed["stop_reason"] == "completed"
    assert completed["steps"] == 1
    assert completed["metrics"]["prompt_tokens"] == 12
    assert completed["metrics"]["completion_tokens"] == 5
    assert completed["metrics"]["thinking_tokens"] == 3
    assert completed["metrics"]["ttft_ms"] is not None

    detail = env.detail(thread["id"])
    assert [turn["role"] for turn in detail["turns"]] == ["user", "assistant"]
    assert detail["turns"][0]["content"] == "say hello"
    turn = assistant_turn(detail)
    assert turn["content"] == "Hello, world."
    assert turn["reasoning_text"] == "Let me think about it."
    assert turn["reasoning_provenance"] == "native"
    assert turn["prompt_tokens"] == 12
    assert turn["completion_tokens"] == 5
    assert turn["thinking_tokens"] == 3
    assert turn["ttft_ms"] > 0
    assert turn["total_ms"] >= turn["ttft_ms"]
    assert turn["status"] == "completed"
    assert turn["config_snapshot"]["model_id"] == "fake-model"
    assert turn["config_snapshot"]["provider_preset"] == ProviderPreset.LOCAL_CUSTOM.value
    assert env.daemon.active_run_count == 0


def test_stream_sends_the_whole_conversation_back_to_the_model(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread()
    env.run_stream(thread["id"], "first question")
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    env.run_stream(thread["id"], "second question")
    body = env.llm.last_request().body
    roles = [message["role"] for message in body["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert body["messages"][0]["content"] == "first question"
    assert body["messages"][1]["content"] == "Hello, world."
    assert body["messages"][2]["content"] == "second question"
    assert body["tools"], "tool definitions must accompany every request"
    assert body["model"] == "fake-model"
    assert body["stream"] is True


def test_stream_honours_per_message_overrides(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread()
    collector = env.run_stream(
        thread["id"],
        body={
            "content": "override",
            "model_id": "fake-model-2",
            "reasoning_effort": "high",
            "workspace_path": str(env.workspace),
        },
    )
    assert collector.of("turn_completed")[0]["content"] == "Hello, world."
    request = env.llm.last_request().body
    assert request["model"] == "fake-model-2"
    assert request["reasoning_effort"] == "high"
    turn = assistant_turn(env.detail(thread["id"]))
    assert turn["model_id"] == "fake-model-2"
    assert turn["config_snapshot"]["reasoning_effort"] == "high"


def test_stream_rejects_an_empty_message(env: DaemonEnv) -> None:
    thread = env.create_thread()
    status, _ = env.authed(
        "POST", f"/threads/{thread['id']}/messages", {"content": ""}
    )
    assert status == 422
    assert env.detail(thread["id"])["turns"] == []


def test_stream_against_an_unknown_thread_is_a_404(env: DaemonEnv) -> None:
    collector, thread = start_message_stream(
        env, "missing", {"content": "hello"}
    )
    thread.join(timeout=STREAM_TIMEOUT_S)
    assert collector.http_status == 404
    assert json.loads(collector.http_body)["error"]["code"] == "store_error"


def test_provider_failure_emits_error_and_persists_an_error_turn(env: DaemonEnv) -> None:
    env.llm.queue_status(500, '{"error": "boom"}')
    thread = env.create_thread()
    collector = env.run_stream(thread["id"], "this will fail")
    names = collector.names()
    assert "error" in names
    assert names[-1] == "turn_completed"
    error = collector.of("error")[0]
    assert error["code"] == "provider_unavailable"
    completed = collector.of("turn_completed")[0]
    assert completed["status"] == "error"
    assert completed["stop_reason"] == "provider_unavailable"
    turn = assistant_turn(env.detail(thread["id"]))
    assert turn["status"] == "error"
    assert turn["content"] == ""


def test_tag_parsed_reasoning_is_labelled_honestly(env: DaemonEnv) -> None:
    env.llm.queue_sse([frame(content="<think>plan first</think>visible answer")])
    thread = env.create_thread()
    collector = env.run_stream(thread["id"], "think")
    reasoning = collector.of("reasoning_delta")[0]
    assert reasoning["provenance"] == "tag_parsed"
    assert reasoning["text"] == "plan first"
    assert collector.of("turn_completed")[0]["content"] == "visible answer"


def test_no_reasoning_is_reported_as_unavailable(env: DaemonEnv) -> None:
    env.llm.queue_sse([frame(content="plain answer"), frame(finish_reason="stop")])
    thread = env.create_thread()
    collector = env.run_stream(thread["id"], "no thinking")
    completed = collector.of("turn_completed")[0]
    assert completed["reasoning"]["provenance"] == "unavailable"
    assert completed["reasoning"]["text"] == ""
    assert collector.of("reasoning_delta") == []


def test_api_key_is_forwarded_but_never_stored(env: DaemonEnv) -> None:
    secret = "sk-test-chat-9f8e7d6c5b4a"
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread()
    collector = env.run_stream(thread["id"], "use the key", api_key=secret)
    assert collector.of("turn_completed")[0]["content"] == "Hello, world."
    assert env.llm.last_request().headers["authorization"] == f"Bearer {secret}"
    assert secret not in json.dumps(env.detail(thread["id"]))
    assert secret not in json.dumps(env.authed("GET", "/config")[1])
    assert secret not in json.dumps(env.authed("GET", "/health")[1])
    env.daemon.store.close()
    for candidate in (
        env.db_path,
        env.db_path.with_name(env.db_path.name + "-wal"),
        env.db_path.with_name(env.db_path.name + "-shm"),
    ):
        if candidate.exists():
            assert secret.encode() not in candidate.read_bytes()


# MARK: - Approval gates


def test_approval_allow_once_executes_the_tool(env: DaemonEnv) -> None:
    env.llm.queue_sse(APPROVAL_SCRIPT[0])
    env.llm.queue_sse(APPROVAL_SCRIPT[1])
    thread = env.create_thread()
    collector, stream_thread = env.start_stream(thread["id"], "write notes.txt")

    requested = collector.wait_for("tool_approval_required")
    assert requested["tool_name"] == "write_file"
    assert requested["call_id"] == "call_write"
    assert requested["risk_level"] == "write"
    assert requested["arguments"] == {
        "path": "notes.txt",
        "content": "hello from the model",
    }
    assert requested["approval_metadata"]["path"] == "notes.txt"
    assert requested["approval_metadata"]["bytes"] == len("hello from the model")

    status, payload = env.authed(
        "POST",
        f"/runs/{requested['run_id']}/approve",
        {"tool_call_id": "call_write", "decision": ApprovalDecision.ALLOW_ONCE.value},
    )
    assert status == 200
    assert payload == {"status": "accepted", "tool_call_id": "call_write"}

    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    assert not stream_thread.is_alive()
    collector.wait_done()

    assert collector.names() == [
        "run_started",
        "turn_started",
        "reasoning_delta",
        "metrics",
        "tool_call_started",
        "tool_approval_required",
        "tool_result",
        "content_delta",
        "metrics",
        "turn_completed",
    ]
    started = collector.of("tool_call_started")[0]
    assert started["tool_name"] == "write_file"
    assert started["risk_level"] == "write"
    result = collector.of("tool_result")[0]
    assert result["is_error"] is False
    assert result["approval_status"] == "allow_once"
    assert "Wrote" in result["output_text"]

    assert (env.workspace / "notes.txt").read_text(encoding="utf-8") == "hello from the model"

    detail = env.detail(thread["id"])
    turn = assistant_turn(detail)
    assert turn["content"] == "Wrote notes.txt."
    assert len(turn["tool_calls"]) == 1
    call = turn["tool_calls"][0]
    assert call["call_id"] == "call_write"
    assert call["tool_name"] == "write_file"
    assert call["approval_status"] == "allow_once"
    assert call["risk_level"] == "write"
    assert call["is_error"] is False
    assert call["output_text"]
    assert call["duration_ms"] >= 0
    assert detail["thread"]["tool_call_count"] == 1
    tool_messages = [
        message
        for message in env.llm.last_request().body["messages"]
        if message["role"] == "tool"
    ]
    assert tool_messages and tool_messages[0]["tool_call_id"] == "call_write"
    assert env.daemon.active_run_count == 0


def test_approval_deny_returns_a_denial_and_the_model_recovers(env: DaemonEnv) -> None:
    env.llm.queue_sse(APPROVAL_SCRIPT[0])
    env.llm.queue_sse(
        [frame(content="Understood, I will not write it."), frame(finish_reason="stop")]
    )
    thread = env.create_thread()
    collector, stream_thread = env.start_stream(thread["id"], "write notes.txt")
    requested = collector.wait_for("tool_approval_required")
    status, _ = env.authed(
        "POST",
        f"/runs/{requested['run_id']}/approve",
        {"tool_call_id": "call_write", "decision": ApprovalDecision.DENY.value},
    )
    assert status == 200
    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    collector.wait_done()

    result = collector.of("tool_result")[0]
    assert result["is_error"] is True
    assert result["approval_status"] == "denied"
    assert "denied" in result["output_text"].lower()
    completed = collector.of("turn_completed")[0]
    assert completed["content"] == "Understood, I will not write it."
    assert completed["status"] == "completed"
    assert completed["tool_calls"][0]["approval_status"] == "denied"
    assert not (env.workspace / "notes.txt").exists()
    turn = assistant_turn(env.detail(thread["id"]))
    assert turn["content"] == "Understood, I will not write it."
    assert turn["tool_calls"][0]["approval_status"] == "denied"


def test_approval_allow_session_covers_later_calls(env: DaemonEnv) -> None:
    env.llm.queue_sse(
        [
            frame(
                tool_calls=[
                    tool_call_delta(
                        index=0,
                        call_id="call_a",
                        name="write_file",
                        arguments=json.dumps({"path": "a.txt", "content": "a"}),
                    ),
                    tool_call_delta(
                        index=1,
                        call_id="call_b",
                        name="write_file",
                        arguments=json.dumps({"path": "b.txt", "content": "b"}),
                    ),
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    env.llm.queue_sse([frame(content="Both files are ready."), frame(finish_reason="stop")])
    thread = env.create_thread()
    collector, stream_thread = env.start_stream(thread["id"], "write two files")
    requested = collector.wait_for("tool_approval_required")
    assert requested["call_id"] == "call_a"
    status, _ = env.authed(
        "POST",
        f"/runs/{requested['run_id']}/approve",
        {"tool_call_id": "call_a", "decision": ApprovalDecision.ALLOW_SESSION.value},
    )
    assert status == 200
    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    collector.wait_done()

    assert len(collector.of("tool_approval_required")) == 1
    assert [result["approval_status"] for result in collector.of("tool_result")] == [
        "allow_session",
        "allow_session",
    ]
    assert (env.workspace / "a.txt").read_text(encoding="utf-8") == "a"
    assert (env.workspace / "b.txt").read_text(encoding="utf-8") == "b"
    assert collector.of("turn_completed")[0]["status"] == "completed"


def test_approval_for_an_unknown_run_is_a_404(env: DaemonEnv) -> None:
    status, payload = env.authed(
        "POST", "/runs/does-not-exist/approve", {"tool_call_id": "x", "decision": "deny"}
    )
    assert status == 404
    assert payload["error"]["code"] == "run_not_found"


def test_approval_body_is_validated(env: DaemonEnv) -> None:
    thread = env.create_thread()
    env.llm.queue_sse(APPROVAL_SCRIPT[0])
    env.llm.queue_sse(APPROVAL_SCRIPT[1])
    collector, stream_thread = env.start_stream(thread["id"], "write")
    requested = collector.wait_for("tool_approval_required")
    status, payload = env.authed(
        "POST",
        f"/runs/{requested['run_id']}/approve",
        {"tool_call_id": "call_write", "decision": "maybe"},
    )
    assert status == 422
    assert payload["error"]["code"] == "validation_error"
    status, _ = env.authed(
        "POST",
        f"/runs/{requested['run_id']}/approve",
        {"tool_call_id": "call_write", "decision": "deny"},
    )
    assert status == 200
    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    collector.wait_done()


def ask_write_file_approval(run: ActiveRun) -> ApprovalDecision:
    return run.request_approval(
        ToolCall(call_id="c", tool_name="write_file"), ToolRiskLevel.WRITE, {}
    )


def test_approval_timeout_denies_the_call() -> None:
    run = ActiveRun(run_id="run", thread_id="thread", turn_id="turn")
    run.approval_timeout_s = 0.05
    started = time.monotonic()
    assert ask_write_file_approval(run) is ApprovalDecision.DENY
    assert time.monotonic() - started >= 0.04


def test_approval_is_skipped_when_the_run_is_cancelled() -> None:
    run = ActiveRun(run_id="run", thread_id="thread", turn_id="turn")
    run.abort()
    started = time.monotonic()
    assert ask_write_file_approval(run) is ApprovalDecision.DENY
    assert time.monotonic() - started < 1.0


def test_queued_decision_is_consumed_before_the_wait() -> None:
    run = ActiveRun(run_id="run", thread_id="thread", turn_id="turn")
    run.resolve("c", ApprovalDecision.ALLOW_ONCE)
    assert run.pending_approvals == 1
    assert ask_write_file_approval(run) is ApprovalDecision.ALLOW_ONCE
    assert run.pending_approvals == 0
    assert run.cancel.is_set() is False


# MARK: - Cancellation


def test_cancel_terminates_an_active_stream(env: DaemonEnv) -> None:
    slow_frames = [frame(content=f"tick {index}. ") for index in range(40)]
    env.llm.queue_sse(slow_frames, delay_s=0.05)
    env.llm.queue_sse([frame(content="never reached"), frame(finish_reason="stop")])
    thread = env.create_thread()
    collector, stream_thread = env.start_stream(thread["id"], "keep talking")
    first_delta = collector.wait_for("content_delta")
    assert first_delta["text"].startswith("tick")

    status, payload = env.authed("POST", f"/runs/{first_delta['run_id']}/cancel")
    assert status == 200
    assert payload == {"status": "cancelled", "run_id": first_delta["run_id"]}

    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    assert not stream_thread.is_alive()
    collector.wait_done()
    names = collector.names()
    assert names[-1] == "cancelled"
    assert "turn_completed" not in names
    assert collector.of("cancelled")[0]["reason"]

    state = wait_for_thread_turn(
        env,
        thread["id"],
        lambda detail: len(detail["turns"]) == 2
        and detail["turns"][1]["status"] != "streaming",
    )
    turn = assistant_turn(state)
    assert turn["status"] == "cancelled"
    assert turn["content"].startswith("tick")
    assert env.daemon.active_run_count == 0


def test_cancel_for_an_unknown_run_is_a_404(env: DaemonEnv) -> None:
    status, payload = env.authed("POST", "/runs/nope/cancel")
    assert status == 404
    assert payload["error"]["code"] == "run_not_found"


def test_shutdown_aborts_an_active_run(tmp_path: Path, llm: FakeLLMServer) -> None:
    llm.queue_sse([frame(content=f"tick {index} ") for index in range(40)], delay_s=0.05)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    daemon = ChatDaemon(
        store=ChatStore(tmp_path / "shutdown.db"), base_url=llm.base_url, model="fake-model"
    )
    daemon.start()
    env = DaemonEnv(daemon=daemon, llm=llm, workspace=workspace, db_path=tmp_path / "shutdown.db")
    thread = env.create_thread()
    collector, stream_thread = env.start_stream(thread["id"], "talk")
    collector.wait_for("content_delta")
    daemon.shutdown()
    stream_thread.join(timeout=STREAM_TIMEOUT_S)
    assert not stream_thread.is_alive()
    assert daemon.active_run_count == 0
    with ChatStore(tmp_path / "shutdown.db") as reopened:
        detail = reopened.get_thread_detail(thread["id"])
    assert [turn.role for turn in detail.turns] == ["user", "assistant"]
    assert detail.turns[1].status == TurnStatus.CANCELLED.value
    assert detail.turns[1].content.startswith("tick")


# MARK: - Persistence


def test_turns_survive_a_fresh_daemon(tmp_path: Path, llm: FakeLLMServer) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "persist" / "chat.db"

    first = ChatDaemon(store=ChatStore(db_path), base_url=llm.base_url, model="fake-model")
    first.start()
    try:
        llm.queue_sse(SIMPLE_SCRIPT[0])
        status, thread = http_request(
            first.port,
            "POST",
            "/threads",
            {"title": "Persisted", "workspace_path": str(workspace)},
            token=first.token,
        )
        assert status == 201
        collector, stream_thread = start_message_stream(
            DaemonEnv(daemon=first, llm=llm, workspace=workspace, db_path=db_path),
            thread["id"],
            {"content": "remember me"},
        )
        stream_thread.join(timeout=STREAM_TIMEOUT_S)
        collector.wait_done()
    finally:
        first.shutdown()

    second = ChatDaemon(store=ChatStore(db_path), base_url=llm.base_url)
    second.start()
    try:
        status, detail = http_request(
            second.port, "GET", f"/threads/{thread['id']}", token=second.token
        )
        assert status == 200
        assert [turn["role"] for turn in detail["turns"]] == ["user", "assistant"]
        assert detail["turns"][0]["content"] == "remember me"
        turn = detail["turns"][1]
        assert turn["content"] == "Hello, world."
        assert turn["reasoning_text"] == "Let me think about it."
        assert turn["prompt_tokens"] == 12
        assert turn["status"] == "completed"
    finally:
        second.shutdown()


# MARK: - Subprocess smoke test


def test_daemon_subprocess_smoke(tmp_path: Path, llm: FakeLLMServer) -> None:
    db_path = tmp_path / "subprocess" / "chat.db"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "engine")
    environment.pop("PIP_CHAT_DB", None)
    environment.pop("PIP_RAG_DB", None)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pip_chat.daemon",
            "--db",
            str(db_path),
            "--base-url",
            llm.base_url,
            "--model",
            "fake-model",
        ],
        cwd=str(tmp_path),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        readable, _, _ = select.select([process.stdout], [], [], 30.0)
        assert readable, "the daemon never announced readiness"
        line = process.stdout.readline()
        assert line.startswith(READY_PREFIX), line
        payload = json.loads(line[len(READY_PREFIX) :])
        assert payload["port"] > 0
        assert len(payload["token"]) == 64
        assert payload["db_path"] == str(db_path)
        assert payload["base_url"] == llm.base_url
        assert payload["model"] == "fake-model"
        assert payload["models"] == ["fake-model", "fake-model-2"]

        port = int(payload["port"])
        token = str(payload["token"])

        status, health = http_request(port, "GET", "/health", token=token)
        assert status == 200
        assert health["status"] == "ok"

        status, tools = http_request(port, "GET", "/tools", token=token)
        assert status == 200
        assert any(tool["name"] == "write_file" for tool in tools["tools"])

        status, unauthorized = http_request(port, "GET", "/health")
        assert status == 401
        assert unauthorized["error"]["code"] == "unauthorized"

        status, open_health = http_request(port, "GET", "/healthz")
        assert status == 200
        assert open_health == {"status": "ok"}

        assert db_path.exists()
        assert db_path.with_name("rag.db").is_file()
        assert stat.S_IMODE(db_path.stat().st_mode) == 0o600

        process.terminate()
        returncode = process.wait(timeout=30.0)
        assert returncode == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10.0)
        if process.stderr is not None:
            process.stderr.close()
        if process.stdout is not None:
            process.stdout.close()


def test_daemon_subprocess_refuses_remote_bind(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "engine")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip_chat.daemon",
            "--host",
            "0.0.0.0",
            "--db",
            str(tmp_path / "refused.db"),
        ],
        cwd=str(tmp_path),
        env=environment,
        capture_output=True,
        text=True,
        timeout=60.0,
    )
    assert completed.returncode == 2
    assert "refusing to bind a non-loopback address" in completed.stderr
    assert not (tmp_path / "refused.db").exists()


def test_daemon_recovers_stale_streaming_turns_on_startup(tmp_path: Path) -> None:
    db_path = tmp_path / "stale.db"
    store = ChatStore(db_path)
    thread = store.create_thread("New chat")
    stale = store.append_turn(thread.id, "assistant", "in flight", status=TurnStatus.STREAMING)
    store.close()

    daemon = ChatDaemon(db_path=db_path, discovery=lambda _cfg: [])
    try:
        turns = daemon.store.get_thread_detail(thread.id).turns
        assert len(turns) == 1
        assert turns[0].id == stale.id
        assert turns[0].status == TurnStatus.CANCELLED.value
    finally:
        daemon.shutdown()


def test_daemon_auto_titles_default_thread_on_first_message(
    tmp_path: Path, llm: FakeLLMServer
) -> None:
    from pip_chat.contracts import SendMessageRequest

    llm.queue_sse([frame(content="Hi there!", finish_reason="stop")])
    daemon = ChatDaemon(
        db_path=tmp_path / "autotitle.db",
        base_url=llm.base_url,
        model="fake-model",
        discovery=lambda _cfg: ["fake-model"],
    )
    try:
        default_thread = daemon.store.create_thread("New chat")
        daemon.stream_turn(
            default_thread.id,
            SendMessageRequest(content="Summarize the quarterly revenue numbers"),
            api_key=None,
        )
        assert (
            daemon.store.get_thread(default_thread.id).title
            == "Summarize the quarterly revenue numbers"
        )

        # Custom-titled threads must keep their explicit title.
        llm.queue_sse([frame(content="Sure!", finish_reason="stop")])
        custom_thread = daemon.store.create_thread("My Custom Title")
        daemon.stream_turn(
            custom_thread.id,
            SendMessageRequest(content="Another prompt"),
            api_key=None,
        )
        assert daemon.store.get_thread(custom_thread.id).title == "My Custom Title"
    finally:
        daemon.shutdown()


def test_daemon_auto_selects_and_persists_default_model_on_startup(tmp_path: Path) -> None:
    db_path = tmp_path / "autodefault.db"
    daemon = ChatDaemon(
        db_path=db_path,
        discovery=lambda _cfg: ["gemma4:12b-mlx", "gemma4:26b"],
    )
    daemon.start()
    try:
        assert daemon.config.default_model == "gemma4:12b-mlx"
        assert daemon.store.load_runtime_config().default_model == "gemma4:12b-mlx"
    finally:
        daemon.shutdown()


def test_daemon_falls_back_to_local_mlx_when_ollama_is_unreachable(tmp_path: Path) -> None:
    import socket

    from pip_chat.contracts import ProviderPreset

    # Create a minimal cached MLX checkpoint on disk.
    mlx_dir = tmp_path / "models" / "demo-mlx-4bit"
    mlx_dir.mkdir(parents=True)
    (mlx_dir / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (mlx_dir / "tokenizer_config.json").write_text(
        '{"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}',
        encoding="utf-8",
    )
    (mlx_dir / "model.safetensors").write_bytes(b"weights")

    # Bind and close a port so connecting to it fails immediately with ECONNREFUSED.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    daemon = ChatDaemon(
        db_path=tmp_path / "fallback.db",
        base_url=f"http://127.0.0.1:{dead_port}/v1",
        mlx_search_dirs=[tmp_path / "models"],
        mlx_installed_check=lambda: True,
    )
    daemon.start()
    try:
        assert daemon.config.provider_preset is ProviderPreset.MLX_LOCAL
        assert daemon.config.default_model == "demo-mlx-4bit"
        persisted = daemon.store.load_runtime_config()
        assert persisted.provider_preset is ProviderPreset.MLX_LOCAL
        assert persisted.default_model == "demo-mlx-4bit"
    finally:
        daemon.shutdown()


# MARK: - Context preview ("what the model sees next")


def test_context_preview_mirrors_the_next_request(env: DaemonEnv) -> None:
    thread = env.create_thread("Context")
    status, empty = env.authed("GET", f"/threads/{thread['id']}/context")
    assert status == 200
    assert empty["thread_id"] == thread["id"]
    assert empty["model_id"] == "fake-model"
    assert empty["estimate_method"] == "chars_div_4"
    assert empty["instructions_source"] == "none"
    assert [segment["kind"] for segment in empty["segments"]] == ["tools"]
    assert empty["last_measured_prompt_tokens"] is None
    # The fake server is LOCAL_CUSTOM on loopback and reports no window.
    assert empty["window"]["source"] == "unknown"
    assert empty["window"]["model_max_tokens"] is None

    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    env.run_stream(thread["id"], "first message")
    env.authed("PATCH", f"/threads/{thread['id']}", {"system_prompt": "Answer briefly."})

    status, preview = env.authed("GET", f"/threads/{thread['id']}/context")
    assert status == 200
    kinds = [segment["kind"] for segment in preview["segments"]]
    assert kinds == ["instructions", "message", "message", "tools"]
    instructions, user, assistant, tools = preview["segments"]
    assert preview["instructions_source"] == "chat"
    assert instructions["chars"] == len("Answer briefly.")
    assert user["label"] == "You" and user["preview"] == "first message"
    assert assistant["label"] == "Pip" and assistant["preview"] == "Hello, world."
    assert assistant["estimated_tokens"] == (len("Hello, world.") + 3) // 4
    assert "read_file" in tools["detail"]
    assert preview["total_estimated_tokens"] == sum(
        segment["estimated_tokens"] for segment in preview["segments"]
    )
    # Measured by the (fake) model server on the last reply, never estimated.
    assert preview["last_measured_prompt_tokens"] == 12
    assert preview["last_measured_multi_step"] is False
    assert preview["not_included"] == ["Earlier thinking is not sent back to the model."]


def test_context_preview_reports_an_ollama_window(env: DaemonEnv) -> None:
    env.llm.raw_post_routes["/api/show"] = (
        200,
        {
            "model_info": {"llama.context_length": 131072},
            "parameters": "temperature 0.7\nnum_ctx 8192",
        },
    )
    thread = env.create_thread("Window")
    status, preview = env.authed("GET", f"/threads/{thread['id']}/context")
    assert status == 200
    assert preview["window"] == {
        "model_max_tokens": 131072,
        "runtime_tokens": 8192,
        "source": "ollama_show",
        "note": "",
    }
    show = [request for request in env.llm.requests if request.path == "/api/show"]
    assert show and show[-1].body == {"model": "fake-model"}


def test_context_preview_for_a_missing_thread_is_404(env: DaemonEnv) -> None:
    status, payload = env.authed("GET", "/threads/missing/context")
    assert status == 404
    assert payload["error"]["code"] == "store_error"


# The stand-in "app": launches the daemon with --parent-pid set to itself, reports
# the daemon's pid once it is ready, then waits to be killed like a crashed app.
_FAKE_APP = """
import os, subprocess, sys, time
daemon = subprocess.Popen(
    [sys.executable, "-u", "-m", "pip_chat.daemon", "--db", sys.argv[1],
     "--parent-pid", str(os.getpid())],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
)
line = daemon.stdout.readline()
print(("READY " if line.startswith("PIP_CHAT_READY ") else "FAILED ") + str(daemon.pid), flush=True)
time.sleep(120)
"""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_daemon_exits_when_the_app_that_launched_it_dies(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "engine")
    environment.pop("PIP_CHAT_DB", None)
    environment.pop("PIP_RAG_DB", None)
    app = subprocess.Popen(
        [sys.executable, "-c", _FAKE_APP, str(tmp_path / "orphan" / "chat.db")],
        cwd=str(tmp_path),
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    daemon_pid: int | None = None
    try:
        assert app.stdout is not None
        readable, _, _ = select.select([app.stdout], [], [], 30.0)
        assert readable, "the stand-in app never reported the daemon"
        status, pid_text = app.stdout.readline().split()
        daemon_pid = int(pid_text)
        assert status == "READY"
        assert _pid_alive(daemon_pid)

        # Simulate a crash / force quit: the app gets no chance to clean up.
        app.kill()
        app.wait(timeout=10.0)

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and _pid_alive(daemon_pid):
            time.sleep(0.1)
        assert not _pid_alive(daemon_pid), "the orphaned daemon kept running"
    finally:
        if app.poll() is None:
            app.kill()
            app.wait(timeout=10.0)
        if daemon_pid is not None and _pid_alive(daemon_pid):
            os.kill(daemon_pid, signal.SIGKILL)
        if app.stdout is not None:
            app.stdout.close()


# MARK: - Learn experiments (fork before a message, one-message overrides)


def test_fork_before_a_message_lets_it_be_resent(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("Source")
    env.authed("PATCH", f"/threads/{thread['id']}", {"system_prompt": "Be brief."})
    env.run_stream(thread["id"], "first message")
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    env.run_stream(thread["id"], "second message")
    turns = env.detail(thread["id"])["turns"]
    second_user = turns[2]["id"]

    status, fork = env.authed(
        "POST",
        f"/threads/{thread['id']}/fork",
        {"from_turn_id": second_user, "include_target": False, "title": "Experiment · creativity"},
    )
    assert status == 201
    assert fork["title"] == "Experiment · creativity"
    assert fork["system_prompt"] == "Be brief."
    forked = env.detail(fork["id"])
    assert [turn["content"] for turn in forked["turns"]] == ["first message", "Hello, world."]

    # Branching before the very first message gives an empty chat with the same setup.
    status, empty = env.authed(
        "POST",
        f"/threads/{thread['id']}/fork",
        {"from_turn_id": turns[0]["id"], "include_target": False},
    )
    assert status == 201
    assert env.detail(empty["id"])["turns"] == []
    assert empty["system_prompt"] == "Be brief."


def test_one_message_temperature_override_stays_local(env: DaemonEnv) -> None:
    _, before = env.authed("GET", "/config")
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("Override")
    env.run_stream(thread["id"], body={"content": "hi", "temperature": 1.4})
    assert env.llm.last_request().body["temperature"] == 1.4
    reply = assistant_turn(env.detail(thread["id"]))
    assert reply["config_snapshot"]["temperature"] == 1.4
    _, after = env.authed("GET", "/config")
    assert after["temperature"] == before["temperature"]

    status, _ = env.authed(
        "POST", f"/threads/{thread['id']}/messages", {"content": "x", "temperature": 9}
    )
    assert status == 422


def test_cache_and_memory_reach_the_context_preview(env: DaemonEnv) -> None:
    env.llm.raw_get_routes["/api/ps"] = (
        200,
        {"models": [{"name": "fake-model", "size": 4096, "context_length": 8192}]},
    )
    env.llm.queue_sse(
        [
            frame(content="Hi."),
            frame(
                finish_reason="stop",
                usage={
                    "prompt_tokens": 50,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 30},
                },
            ),
        ]
    )
    thread = env.create_thread("Cache")
    env.run_stream(thread["id"], "hello")
    assert assistant_turn(env.detail(thread["id"]))["cached_prompt_tokens"] == 30

    status, preview = env.authed("GET", f"/threads/{thread['id']}/context")
    assert status == 200
    assert preview["last_cached_prompt_tokens"] == 30
    assert preview["memory"]["loaded"] is True
    assert preview["memory"]["context_tokens"] == 8192
    # The loaded model's real window fills in what /api/show didn't say.
    assert preview["window"]["runtime_tokens"] == 8192


# MARK: - Editing what the model sees (Details → Context)


def test_edited_and_left_out_turns_change_the_next_request_not_the_transcript(
    env: DaemonEnv,
) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("Edit")
    env.run_stream(thread["id"], "my secret first message")
    user_turn, reply_turn = env.detail(thread["id"])["turns"]
    base = f"/threads/{thread['id']}/turns"

    status, edited = env.authed(
        "PATCH", f"{base}/{user_turn['id']}/context", {"override_text": "a short first message"}
    )
    assert status == 200
    assert edited["context_override"] == "a short first message"
    assert edited["content"] == "my secret first message"
    status, left_out = env.authed(
        "PATCH", f"{base}/{reply_turn['id']}/context", {"excluded": True}
    )
    assert status == 200 and left_out["context_excluded"] is True

    status, preview = env.authed("GET", f"/threads/{thread['id']}/context")
    messages = [s for s in preview["segments"] if s["kind"] == "message"]
    assert messages[0]["text"] == "a short first message"
    assert messages[0]["edited"] is True
    assert messages[0]["original_text"] == "my secret first message"
    assert messages[1]["excluded"] is True and messages[1]["estimated_tokens"] == 0
    assert preview["total_estimated_tokens"] == sum(
        s["estimated_tokens"] for s in preview["segments"]
    )
    raw = json.loads(preview["raw_request"])
    assert [m["content"] for m in raw["messages"]] == ["a short first message"]
    assert raw["tools"], "the raw request shows the tool definitions too"

    # The real request uses exactly what the preview showed.
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    env.run_stream(thread["id"], "next question")
    sent = [m["content"] for m in env.llm.last_request().body["messages"]]
    assert sent == ["a short first message", "next question"]
    turns = env.detail(thread["id"])["turns"]
    assert turns[0]["content"] == "my secret first message"

    status, restored = env.authed(
        "PATCH", f"{base}/{user_turn['id']}/context", {"reset": True}
    )
    assert restored["context_override"] is None and restored["context_excluded"] is False
    # Saving the original text again counts as no edit.
    status, same = env.authed(
        "PATCH",
        f"{base}/{reply_turn['id']}/context",
        {"override_text": reply_turn["content"]},
    )
    assert same["context_override"] is None


def test_context_edit_requests_are_validated(env: DaemonEnv) -> None:
    env.llm.queue_sse(SIMPLE_SCRIPT[0])
    thread = env.create_thread("A")
    other = env.create_thread("B")
    env.run_stream(thread["id"], "hello")
    turn_id = env.detail(thread["id"])["turns"][0]["id"]
    status, _ = env.authed("PATCH", f"/threads/{thread['id']}/turns/{turn_id}/context", {})
    assert status == 422
    status, _ = env.authed(
        "PATCH", f"/threads/{other['id']}/turns/{turn_id}/context", {"excluded": True}
    )
    assert status == 404
    status, _ = env.authed("GET", f"/threads/{thread['id']}/turns/{turn_id}/context")
    assert status == 405
