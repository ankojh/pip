"""Private SQLite conversation store: persistence, cascade, search, fork, export."""

from __future__ import annotations

import json
import sqlite3
import stat
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import ValidationError

from pip_chat.contracts import (
    ApprovalStatus,
    ProviderPreset,
    ReasoningEffort,
    ReasoningProvenance,
    RuntimeConfig,
    ThreadRecord,
    ToolCallRecord,
    ToolPolicy,
    ToolRiskLevel,
    TurnRecord,
    TurnStatus,
)
from pip_chat.errors import StoreError
from pip_chat.store import (
    PRIVATE_DIR_MODE,
    PRIVATE_FILE_MODE,
    SCHEMA_VERSION,
    ChatStore,
    default_db_path,
)


class SteppingClock:
    """A monotonic millisecond clock the test advances by hand."""

    def __init__(self, start: int = 1_700_000_000_000) -> None:
        self.now = start
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            self.now += 1
            return self.now


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "Pip" / "chat.db"


@pytest.fixture()
def store(db_path: Path) -> Iterator[ChatStore]:
    with ChatStore(db_path, clock=SteppingClock()) as chat_store:
        yield chat_store


def tool_call(
    call_id: str = "call_1",
    *,
    tool_name: str = "write_file",
    arguments: dict[str, object] | None = None,
    approval: ApprovalStatus = ApprovalStatus.ALLOW_ONCE,
    risk: ToolRiskLevel = ToolRiskLevel.WRITE,
    output: str = "wrote 12 bytes",
    is_error: bool = False,
) -> ToolCallRecord:
    return ToolCallRecord(
        call_id=call_id,
        tool_name=tool_name,
        arguments=arguments or {"path": "notes.txt", "content": "hello"},
        risk_level=risk,
        approval_status=approval,
        output_text=output,
        is_error=is_error,
        duration_ms=7,
    )


def seed_thread(store: ChatStore, title: str = "First chat") -> str:
    thread = store.create_thread(
        title=title,
        workspace_path="/tmp/pip-store-test",
        model_id="fake-model",
        provider_preset=ProviderPreset.LOCAL_LMSTUDIO.value,
        system_prompt="be brief",
        reasoning_effort=ReasoningEffort.HIGH.value,
    )
    return thread.id


# MARK: - Location and privacy


def test_default_db_path_lives_outside_any_checkout() -> None:
    path = default_db_path()
    assert path == Path.home() / "Library" / "Application Support" / "Pip" / "chat.db"
    assert "Pip" in path.parts
    assert not str(path).startswith(str(Path.cwd()))


def test_database_directory_is_private_and_file_is_owner_only(
    tmp_path: Path, db_path: Path
) -> None:
    assert not db_path.parent.exists()
    with ChatStore(db_path) as store:
        thread_id = store.create_thread(title="private").id
        store.append_turn(thread_id, "user", "hello")

        assert db_path.exists()
        assert stat.S_IMODE(db_path.parent.stat().st_mode) == PRIVATE_DIR_MODE
        assert PRIVATE_DIR_MODE == 0o700
        assert stat.S_IMODE(db_path.stat().st_mode) == PRIVATE_FILE_MODE
        assert PRIVATE_FILE_MODE == 0o600

        for suffix in ("-wal", "-shm"):
            sidecar = db_path.with_name(db_path.name + suffix)
            if sidecar.exists():
                assert stat.S_IMODE(sidecar.stat().st_mode) == PRIVATE_FILE_MODE


def test_existing_parent_directory_is_left_alone(tmp_path: Path) -> None:
    parent = tmp_path / "already"
    parent.mkdir(mode=0o755)
    with ChatStore(parent / "chat.db"):
        pass
    assert stat.S_IMODE(parent.stat().st_mode) == 0o755


def test_wal_foreign_keys_and_schema_version(store: ChatStore) -> None:
    connection = sqlite3.connect(str(store.path))
    try:
        journal = connection.execute("PRAGMA journal_mode").fetchone()[0]
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    finally:
        connection.close()
    assert str(journal).lower() == "wal"
    assert version == SCHEMA_VERSION == 2
    assert {"threads", "turns", "tool_calls", "settings"} <= tables


def test_store_path_property_and_expansion(tmp_path: Path) -> None:
    with ChatStore("~/pip-store-test/chat.db") as store:
        assert store.path == Path("~/pip-store-test/chat.db").expanduser()
        assert store.path.is_absolute()


# MARK: - Thread lifecycle


def test_create_thread_defaults(store: ChatStore) -> None:
    thread = store.create_thread()
    assert isinstance(thread, ThreadRecord)
    assert thread.title == "New chat"
    assert thread.workspace_path == str(Path.home())
    assert thread.model_id == ""
    assert thread.provider_preset == ProviderPreset.LOCAL_OLLAMA.value
    assert thread.system_prompt == ""
    assert thread.reasoning_effort == ReasoningEffort.OFF.value
    assert thread.created_at_ms == thread.updated_at_ms
    assert thread.turn_count == 0
    assert thread.tool_call_count == 0


def test_thread_round_trips_across_reopen(db_path: Path) -> None:
    clock = SteppingClock()
    with ChatStore(db_path, clock=clock) as store:
        thread_id = seed_thread(store)
        created = store.get_thread(thread_id)
        store.append_turn(thread_id, "user", "what is the answer?")
        assistant = store.append_turn(
            thread_id,
            "assistant",
            "the answer is 42",
            reasoning_text="the model thought first",
            reasoning_provenance=ReasoningProvenance.NATIVE,
            thinking_tokens=17,
            prompt_tokens=101,
            completion_tokens=23,
            ttft_ms=12.5,
            total_ms=98.25,
            model_id="fake-model",
            status=TurnStatus.COMPLETED,
            config_snapshot={"model_id": "fake-model", "temperature": 0.7},
            tool_calls=[tool_call()],
        )
        detail = store.get_thread_detail(thread_id)

    with ChatStore(db_path, clock=clock) as reopened:
        restored = reopened.get_thread(thread_id)
        assert restored.title == created.title
        assert restored.workspace_path == created.workspace_path
        assert restored.model_id == created.model_id
        assert restored.provider_preset == created.provider_preset
        assert restored.system_prompt == created.system_prompt
        assert restored.reasoning_effort == created.reasoning_effort
        assert restored.created_at_ms == created.created_at_ms
        assert restored.updated_at_ms >= created.updated_at_ms
        assert restored.turn_count == 2
        assert restored.tool_call_count == 1
        turn = reopened.get_turn(assistant.id)
        assert turn.content == "the answer is 42"
        assert turn.reasoning_text == "the model thought first"
        assert turn.reasoning_provenance == ReasoningProvenance.NATIVE.value
        assert turn.thinking_tokens == 17
        assert turn.prompt_tokens == 101
        assert turn.completion_tokens == 23
        assert turn.ttft_ms == pytest.approx(12.5)
        assert turn.total_ms == pytest.approx(98.25)
        assert turn.model_id == "fake-model"
        assert turn.status == TurnStatus.COMPLETED.value
        assert turn.config_snapshot == {"model_id": "fake-model", "temperature": 0.7}
        assert turn.sequence == 1
        assert turn.created_at_ms == assistant.created_at_ms
        [call] = turn.tool_calls
        assert call.call_id == "call_1"
        assert call.tool_name == "write_file"
        assert call.arguments == {"path": "notes.txt", "content": "hello"}
        assert call.risk_level is ToolRiskLevel.WRITE
        assert call.approval_status is ApprovalStatus.ALLOW_ONCE
        assert call.output_text == "wrote 12 bytes"
        assert call.is_error is False
        assert call.duration_ms == 7
        reloaded = reopened.get_thread_detail(thread_id)
        assert [turn.id for turn in reloaded.turns] == [turn.id for turn in detail.turns]


def test_list_threads_orders_by_most_recent_update(store: ChatStore) -> None:
    first = store.create_thread(title="first")
    second = store.create_thread(title="second")
    third = store.create_thread(title="third")
    store.append_turn(first.id, "user", "bump the first thread")
    assert [thread.id for thread in store.list_threads()] == [first.id, third.id, second.id]
    store.touch_thread(second.id)
    assert [thread.id for thread in store.list_threads()] == [second.id, first.id, third.id]


def test_touch_thread_does_not_change_content(store: ChatStore) -> None:
    thread_id = seed_thread(store, "keep me")
    before = store.get_thread(thread_id)
    store.touch_thread(thread_id)
    after = store.get_thread(thread_id)
    assert after.title == "keep me"
    assert after.updated_at_ms > before.updated_at_ms
    assert after.created_at_ms == before.created_at_ms


def test_touch_unknown_thread_is_a_no_op(store: ChatStore) -> None:
    store.touch_thread("does-not-exist")
    assert store.list_threads() == []


def test_update_thread_fields(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    updated = store.update_thread(
        thread_id,
        title="renamed",
        workspace_path="/tmp/other",
        model_id="other-model",
        reasoning_effort=ReasoningEffort.LOW.value,
        system_prompt="new prompt",
    )
    assert updated.title == "renamed"
    assert updated.workspace_path == "/tmp/other"
    assert updated.model_id == "other-model"
    assert updated.reasoning_effort == ReasoningEffort.LOW.value
    assert updated.system_prompt == "new prompt"


def test_update_thread_without_fields_is_a_read(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    assert store.update_thread(thread_id).model_dump() == store.get_thread(thread_id).model_dump()


def test_update_thread_rejects_unknown_fields(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    with pytest.raises(StoreError) as caught:
        store.update_thread(thread_id, provider_preset="local_ollama")
    assert "unsupported thread fields" in caught.value.message
    assert store.get_thread(thread_id).provider_preset == ProviderPreset.LOCAL_LMSTUDIO.value


def test_update_thread_rejects_unknown_thread(store: ChatStore) -> None:
    with pytest.raises(StoreError) as caught:
        store.update_thread("missing", title="nope")
    assert "thread not found" in caught.value.message


def test_delete_thread_reports_whether_it_existed(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    assert store.delete_thread(thread_id) is True
    assert store.delete_thread(thread_id) is False
    with pytest.raises(StoreError):
        store.get_thread(thread_id)


def test_delete_thread_cascades_turns_and_tool_calls(db_path: Path) -> None:
    with ChatStore(db_path, clock=SteppingClock()) as store:
        thread_id = seed_thread(store)
        store.append_turn(thread_id, "user", "please write")
        store.append_turn(
            thread_id, "assistant", "done", tool_calls=[tool_call(), tool_call("call_2")]
        )
        assert store.get_thread(thread_id).tool_call_count == 2
        store.delete_thread(thread_id)
        remaining = raw_counts(db_path)
    assert remaining == {"threads": 0, "turns": 0, "tool_calls": 0}


def raw_counts(path: Path) -> dict[str, int]:
    connection = sqlite3.connect(str(path))
    try:
        return {
            table: int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("threads", "turns", "tool_calls")
        }
    finally:
        connection.close()


# MARK: - Search


def test_search_matches_title_and_turn_content(store: ChatStore) -> None:
    titled = store.create_thread(title="Quarterly budget review")
    discuss = store.create_thread(title="Random notes")
    store.append_turn(discuss.id, "user", "the budget needs another look")
    store.create_thread(title="Unrelated")
    found = store.list_threads("budget")
    assert {thread.id for thread in found} == {titled.id, discuss.id}


def test_search_is_case_insensitive_and_deduplicates(store: ChatStore) -> None:
    thread = store.create_thread(title="Repeat")
    store.append_turn(thread.id, "user", "repeat repeat repeat")
    store.append_turn(thread.id, "assistant", "repeat")
    found = store.list_threads("REPEAT")
    assert [entry.id for entry in found] == [thread.id]


def test_search_escapes_like_metacharacters(store: ChatStore) -> None:
    percent = store.create_thread(title="100% complete")
    plain = store.create_thread(title="1000 complete")
    underscore = store.create_thread(title="snake_case report")
    minus = store.create_thread(title="snakeXcase report")
    assert [thread.id for thread in store.list_threads("100%")] == [percent.id]
    assert [thread.id for thread in store.list_threads("snake_case")] == [underscore.id]
    assert [thread.id for thread in store.list_threads("%")] == [percent.id]
    assert [thread.id for thread in store.list_threads("_")] == [underscore.id]
    assert plain.id not in {thread.id for thread in store.list_threads("100%")}
    assert minus.id not in {thread.id for thread in store.list_threads("snake_case")}


def test_search_escapes_backslash(store: ChatStore) -> None:
    windows = store.create_thread(title=r"C:\Users\pip")
    store.create_thread(title="C:/Users/pip")
    assert [thread.id for thread in store.list_threads("\\")] == [windows.id]


def test_search_with_no_match_returns_empty(store: ChatStore) -> None:
    store.create_thread(title="alpha")
    assert store.list_threads("zzz") == []
    assert len(store.list_threads("")) == 1


# MARK: - Turns and tool calls


def test_sequence_is_dense_and_cache_snapshot_isolated(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    first = store.append_turn(thread_id, "user", "one")
    second = store.append_turn(thread_id, "assistant", "two")
    third = store.append_turn(thread_id, "user", "three")
    assert [first.sequence, second.sequence, third.sequence] == [0, 1, 2]
    first.config_snapshot["mutated"] = True  # type: ignore[index]
    assert store.get_turn(first.id).config_snapshot == {}


def test_append_turn_defaults(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(thread_id, "user", "hello")
    assert turn.thread_id == thread_id
    assert turn.content == "hello"
    assert turn.reasoning_text == ""
    assert turn.reasoning_provenance == ReasoningProvenance.UNAVAILABLE.value
    assert turn.thinking_tokens is None
    assert turn.ttft_ms is None
    assert turn.status == TurnStatus.COMPLETED.value
    assert turn.tool_calls == []


def test_append_turn_counts_on_thread_record(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    store.append_turn(thread_id, "user", "hi")
    store.append_turn(
        thread_id,
        "assistant",
        "done",
        tool_calls=[tool_call("a"), tool_call("b"), tool_call("c")],
    )
    thread = store.get_thread(thread_id)
    assert thread.turn_count == 2
    assert thread.tool_call_count == 3


def test_append_turn_rejects_unknown_thread(store: ChatStore) -> None:
    with pytest.raises(StoreError) as caught:
        store.append_turn("missing", "user", "hello")
    assert "thread not found" in caught.value.message


def test_get_turn_rejects_unknown_turn(store: ChatStore) -> None:
    with pytest.raises(StoreError) as caught:
        store.get_turn("missing")
    assert "turn not found" in caught.value.message


def test_thread_detail_nests_tool_calls_under_their_turn(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    user = store.append_turn(thread_id, "user", "write two files")
    assistant = store.append_turn(
        thread_id,
        "assistant",
        "on it",
        tool_calls=[tool_call("call_a", output="a"), tool_call("call_b", output="b")],
    )
    detail = store.get_thread_detail(thread_id)
    assert [turn.id for turn in detail.turns] == [user.id, assistant.id]
    assert detail.turns[0].tool_calls == []
    assert [call.output_text for call in detail.turns[1].tool_calls] == ["a", "b"]
    assert detail.turns[1].tool_calls[0].risk_level is ToolRiskLevel.WRITE


def test_tool_call_record_round_trips_every_field(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    record = ToolCallRecord(
        call_id="call-full",
        tool_name="run_shell",
        arguments={"command": "ls -la", "nested": {"timeout": 5}},
        risk_level=ToolRiskLevel.SHELL,
        approval_status=ApprovalStatus.DENIED,
        output_text="permission denied",
        is_error=True,
        duration_ms=0,
    )
    turn = store.append_turn(thread_id, "assistant", "tried", tool_calls=[record])
    [restored] = store.get_turn(turn.id).tool_calls
    assert restored.model_dump() == record.model_dump()


def test_update_turn_replaces_tool_calls(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(
        thread_id, "assistant", "partial", tool_calls=[tool_call("old")]
    )
    updated = store.update_turn(
        turn.id,
        content="final",
        tool_calls=[tool_call("new_a", output="a"), tool_call("new_b", output="b")],
    )
    assert updated.content == "final"
    assert [call.call_id for call in updated.tool_calls] == ["new_a", "new_b"]
    assert store.get_thread(thread_id).tool_call_count == 2
    assert [call.call_id for call in store.get_turn(turn.id).tool_calls] == ["new_a", "new_b"]


def test_update_turn_can_clear_tool_calls(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(thread_id, "assistant", "x", tool_calls=[tool_call()])
    updated = store.update_turn(turn.id, tool_calls=[])
    assert updated.tool_calls == []
    assert store.get_thread(thread_id).tool_call_count == 0


def test_update_turn_leaves_omitted_fields_alone(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(
        thread_id,
        "assistant",
        "kept",
        reasoning_text="thought",
        prompt_tokens=11,
        status=TurnStatus.STREAMING,
    )
    updated = store.update_turn(turn.id, status=TurnStatus.COMPLETED, completion_tokens=4)
    assert updated.content == "kept"
    assert updated.reasoning_text == "thought"
    assert updated.prompt_tokens == 11
    assert updated.completion_tokens == 4
    assert updated.status == TurnStatus.COMPLETED.value


def test_update_turn_rejects_unknown_turn(store: ChatStore) -> None:
    with pytest.raises(StoreError) as caught:
        store.update_turn("missing", content="x")
    assert "turn not found" in caught.value.message


def test_append_tool_call_after_the_turn(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(thread_id, "assistant", "streaming", status=TurnStatus.STREAMING)
    store.append_tool_call(turn.id, thread_id, tool_call("late", output="late output"))
    restored = store.get_turn(turn.id)
    assert [call.call_id for call in restored.tool_calls] == ["late"]
    assert store.get_thread(thread_id).tool_call_count == 1


def test_concurrent_appends_produce_unique_sequences(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            for step in range(3):
                store.append_turn(thread_id, "user", f"worker {index} step {step}")
        except BaseException as exc:  # pragma: no cover - failure detail only
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    turns = store.get_thread_detail(thread_id).turns
    assert len(turns) == 24
    assert [turn.sequence for turn in turns] == list(range(24))


# MARK: - Fork


def test_fork_copies_turns_up_to_the_selected_turn(store: ChatStore) -> None:
    thread_id = seed_thread(store, "Original")
    user = store.append_turn(thread_id, "user", "step one")
    assistant = store.append_turn(
        thread_id,
        "assistant",
        "step two",
        reasoning_text="why",
        reasoning_provenance=ReasoningProvenance.TAG_PARSED,
        tool_calls=[tool_call("fork_call", output="forked output")],
    )
    store.append_turn(thread_id, "user", "step three")
    fork = store.fork_thread(thread_id, assistant.id)

    detail = store.get_thread_detail(fork.id)
    assert detail.thread.title == "Original (fork)"
    assert detail.thread.workspace_path == "/tmp/pip-store-test"
    assert detail.thread.model_id == "fake-model"
    assert detail.thread.provider_preset == ProviderPreset.LOCAL_LMSTUDIO.value
    assert detail.thread.system_prompt == "be brief"
    assert detail.thread.reasoning_effort == ReasoningEffort.HIGH.value
    assert [turn.content for turn in detail.turns] == ["step one", "step two"]
    assert [turn.sequence for turn in detail.turns] == [0, 1]
    assert all(turn.thread_id == fork.id for turn in detail.turns)
    assert user.id not in {turn.id for turn in detail.turns}
    copied = detail.turns[1]
    assert copied.reasoning_text == "why"
    assert copied.reasoning_provenance == ReasoningProvenance.TAG_PARSED.value
    assert [call.call_id for call in copied.tool_calls] == ["fork_call"]
    assert copied.tool_calls[0].output_text == "forked output"
    assert detail.thread.turn_count == 2
    assert detail.thread.tool_call_count == 1


def test_fork_leaves_the_source_thread_untouched(store: ChatStore) -> None:
    thread_id = seed_thread(store, "Source")
    store.append_turn(thread_id, "user", "keep me")
    assistant = store.append_turn(thread_id, "assistant", "and me")
    before = store.get_thread_detail(thread_id)
    store.fork_thread(thread_id, assistant.id)
    store.append_turn(thread_id, "user", "added after the fork")
    after = store.get_thread_detail(thread_id)
    assert after.thread.id == thread_id
    assert after.thread.title == "Source"
    assert [turn.id for turn in after.turns[:2]] == [turn.id for turn in before.turns]
    assert after.thread.workspace_path == before.thread.workspace_path


def test_fork_accepts_an_explicit_title(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    turn = store.append_turn(thread_id, "user", "hello")
    fork = store.fork_thread(thread_id, turn.id, title="Branch A")
    assert fork.title == "Branch A"


def test_fork_can_start_from_the_first_turn(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    first = store.append_turn(thread_id, "user", "only this")
    store.append_turn(thread_id, "assistant", "not this")
    fork = store.fork_thread(thread_id, first.id)
    turns = store.get_thread_detail(fork.id).turns
    assert [turn.content for turn in turns] == ["only this"]


def test_fork_rejects_a_turn_from_another_thread(store: ChatStore) -> None:
    first = seed_thread(store, "one")
    second = store.create_thread(title="two")
    foreign = store.append_turn(second.id, "user", "elsewhere")
    with pytest.raises(StoreError) as caught:
        store.fork_thread(first, foreign.id)
    assert "turn not found" in caught.value.message
    assert len(store.list_threads()) == 2


# MARK: - Settings and runtime config


def test_settings_are_key_value_upserts(store: ChatStore) -> None:
    assert store.load_settings() == {}
    store.save_settings({"theme": "dark", "zoom": "1.0"})
    store.save_settings({"theme": "light"})
    assert store.load_settings() == {"theme": "light", "zoom": "1.0"}


def test_runtime_config_defaults(store: ChatStore) -> None:
    config = store.load_runtime_config()
    assert config.provider_preset is ProviderPreset.LOCAL_OLLAMA
    assert config.base_url == ""
    assert config.resolved_base_url == "http://127.0.0.1:11434/v1"
    assert config.allow_remote is False
    assert config.default_model == ""
    assert config.reasoning_effort is ReasoningEffort.OFF
    assert config.temperature == pytest.approx(0.7)
    assert config.top_p == pytest.approx(1.0)
    assert config.max_tokens == 1_024
    assert config.max_steps == 8
    assert config.system_prompt == ""
    assert config.tool_policies == {}


def test_runtime_config_round_trips_across_reopen(db_path: Path) -> None:
    config = RuntimeConfig(
        provider_preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
        base_url="https://api.example.invalid/v1",
        allow_remote=True,
        default_model="gpt-test",
        reasoning_effort=ReasoningEffort.MEDIUM,
        temperature=0.25,
        top_p=0.9,
        max_tokens=4_096,
        max_steps=12,
        system_prompt="Answer in haiku.",
        tool_policies={"run_shell": ToolPolicy.DISABLED, "read_file": ToolPolicy.AUTO},
    )
    with ChatStore(db_path) as store:
        store.save_runtime_config(config)
    with ChatStore(db_path) as store:
        restored = store.load_runtime_config()
    assert restored.model_dump() == config.model_dump()


def test_runtime_config_survives_tool_policy_changes(store: ChatStore) -> None:
    store.save_runtime_config(
        RuntimeConfig(
            tool_policies={"write_file": ToolPolicy.ASK, "run_shell": ToolPolicy.DISABLED}
        )
    )
    restored = store.load_runtime_config()
    assert restored.tool_policies == {
        "write_file": ToolPolicy.ASK,
        "run_shell": ToolPolicy.DISABLED,
    }


def test_runtime_config_settings_keys_never_hold_a_secret(store: ChatStore) -> None:
    store.save_runtime_config(
        RuntimeConfig(
            provider_preset=ProviderPreset.REMOTE_OPENAI_COMPATIBLE,
            base_url="https://api.example.invalid/v1",
            allow_remote=True,
        )
    )
    keys = set(store.load_settings())
    assert "api_key" not in keys
    assert not any("key" in key for key in keys)


def test_corrupt_settings_fall_back_to_defaults(store: ChatStore) -> None:
    store.save_settings(
        {
            "provider_preset": "not-a-preset",
            "reasoning_effort": "extreme",
            "temperature": "hot",
            "top_p": "wide",
            "max_tokens": "lots",
            "max_steps": "many",
            "tool_policies_json": "{not json",
            "allow_remote": "maybe",
        }
    )
    config = store.load_runtime_config()
    assert config.provider_preset is ProviderPreset.LOCAL_OLLAMA
    assert config.reasoning_effort is ReasoningEffort.OFF
    assert config.temperature == pytest.approx(0.7)
    assert config.top_p == pytest.approx(1.0)
    assert config.max_tokens == 1_024
    assert config.max_steps == 8
    assert config.allow_remote is False
    assert config.tool_policies == {}


def test_unknown_stored_tool_policy_is_skipped(store: ChatStore) -> None:
    store.save_settings(
        {
            "tool_policies_json": json.dumps(
                {"run_shell": "disabled", "write_file": "sometimes"}
            )
        }
    )
    assert store.load_runtime_config().tool_policies == {"run_shell": ToolPolicy.DISABLED}


def test_non_mapping_tool_policies_are_ignored(store: ChatStore) -> None:
    store.save_settings({"tool_policies_json": json.dumps(["run_shell"])})
    assert store.load_runtime_config().tool_policies == {}


# MARK: - Export


def test_export_json_is_a_complete_thread_detail(store: ChatStore) -> None:
    thread_id = seed_thread(store, "Exportable")
    store.append_turn(thread_id, "user", "hello")
    store.append_turn(
        thread_id,
        "assistant",
        "hi there",
        reasoning_text="greet back",
        tool_calls=[tool_call(output="ok")],
    )
    payload = json.loads(store.export_thread(thread_id))
    assert payload["thread"]["id"] == thread_id
    assert payload["thread"]["title"] == "Exportable"
    assert [turn["role"] for turn in payload["turns"]] == ["user", "assistant"]
    assert payload["turns"][1]["reasoning_text"] == "greet back"
    assert payload["turns"][1]["tool_calls"][0]["tool_name"] == "write_file"


def test_export_markdown_renders_reasoning_and_tool_output(store: ChatStore) -> None:
    thread_id = seed_thread(store, "Markdown thread")
    store.append_turn(thread_id, "user", "please write the file")
    store.append_turn(
        thread_id,
        "assistant",
        "Wrote it.",
        reasoning_text="the user wants a file",
        reasoning_provenance=ReasoningProvenance.NATIVE,
        tool_calls=[tool_call(output="line one\nline two")],
    )
    markdown = store.export_thread(thread_id, "markdown")
    assert markdown.startswith("# Markdown thread\n")
    assert f"- thread: `{thread_id}`" in markdown
    assert f"- workspace: `{store.get_thread(thread_id).workspace_path}`" in markdown
    assert "## 1. user" in markdown
    assert "please write the file" in markdown
    assert "<details><summary>Reasoning (native)</summary>" in markdown
    assert "the user wants a file" in markdown
    assert "- `write_file` (write, allow_once)" in markdown
    assert "  line one" in markdown
    assert "  line two" in markdown
    assert markdown.endswith("\n")
    assert not markdown.endswith("\n\n")


def test_export_markdown_with_no_turns(store: ChatStore) -> None:
    thread_id = store.create_thread(title="Empty").id
    markdown = store.export_thread(thread_id, "markdown")
    assert "# Empty" in markdown
    assert "## " not in markdown


def test_export_rejects_unknown_format(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    with pytest.raises(StoreError) as caught:
        store.export_thread(thread_id, "pdf")
    assert "unsupported export format" in caught.value.message


def test_export_rejects_unknown_thread(store: ChatStore) -> None:
    with pytest.raises(StoreError):
        store.export_thread("missing")


# MARK: - Lifecycle errors


def test_closed_store_rejects_every_operation(db_path: Path) -> None:
    store = ChatStore(db_path)
    thread_id = store.create_thread(title="closing").id
    store.close()
    assert store.closed is True
    for operation in (
        lambda: store.get_thread(thread_id),
        lambda: store.list_threads(),
        lambda: store.create_thread(),
        lambda: store.append_turn(thread_id, "user", "x"),
        lambda: store.get_turn("x"),
        lambda: store.update_turn("x", content="y"),
        lambda: store.delete_thread(thread_id),
        lambda: store.load_settings(),
        lambda: store.save_settings({"a": "b"}),
        lambda: store.load_runtime_config(),
        lambda: store.export_thread(thread_id),
    ):
        with pytest.raises(StoreError) as caught:
            operation()
        assert "closed" in caught.value.message


def test_close_is_idempotent(store: ChatStore) -> None:
    store.close()
    store.close()
    assert store.closed is True


def test_context_manager_closes(store: ChatStore) -> None:
    assert store.closed is False
    with store as same:
        assert same is store
    assert store.closed is True


# MARK: - Type shape


def test_records_are_frozen_pydantic_models(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    thread = store.get_thread(thread_id)
    turn = store.append_turn(thread_id, "user", "immutable")
    with pytest.raises(ValidationError):
        thread.title = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        turn.content = "changed"  # type: ignore[misc]
    assert isinstance(thread, ThreadRecord)
    assert isinstance(turn, TurnRecord)


def test_derive_thread_title_collapses_and_truncates() -> None:
    from pip_chat.store import DEFAULT_THREAD_TITLE, derive_thread_title

    assert derive_thread_title("   \n\t  ") == DEFAULT_THREAD_TITLE
    assert derive_thread_title("Hello   world\nagain") == "Hello world again"
    long_prompt = (
        "Explain the difference between synchronous and asynchronous tool execution in Pip"
    )
    title = derive_thread_title(long_prompt, max_length=40)
    assert len(title) <= 40
    assert title.endswith("…")


def test_recover_stale_streaming_turns_marks_only_streaming_as_cancelled(store: ChatStore) -> None:
    thread_id = seed_thread(store)
    done = store.append_turn(thread_id, "user", "hi", status=TurnStatus.COMPLETED)
    stale = store.append_turn(thread_id, "assistant", "partial", status=TurnStatus.STREAMING)
    errored = store.append_turn(thread_id, "assistant", "err", status=TurnStatus.ERROR)

    recovered = store.recover_stale_streaming_turns()
    assert recovered == 1
    turns = {turn.id: turn for turn in store.get_thread_detail(thread_id).turns}
    assert turns[done.id].status == TurnStatus.COMPLETED.value
    assert turns[stale.id].status == TurnStatus.CANCELLED.value
    assert turns[stale.id].content == "partial"
    assert turns[errored.id].status == TurnStatus.ERROR.value


def test_old_databases_gain_the_cached_prompt_tokens_column(tmp_path: Path) -> None:
    db_path = tmp_path / "old.db"
    with ChatStore(db_path) as store:
        thread = store.create_thread(title="Old", workspace_path=str(tmp_path))
        store.append_turn(thread.id, "user", "hi")
    connection = sqlite3.connect(db_path)
    connection.execute("ALTER TABLE turns DROP COLUMN cached_prompt_tokens")
    connection.commit()
    connection.close()

    with ChatStore(db_path) as reopened:
        detail = reopened.get_thread_detail(thread.id)
        assert detail.turns[0].cached_prompt_tokens is None
        turn = reopened.append_turn(thread.id, "assistant", "hello")
        updated = reopened.update_turn(turn.id, cached_prompt_tokens=12)
        assert updated.cached_prompt_tokens == 12
