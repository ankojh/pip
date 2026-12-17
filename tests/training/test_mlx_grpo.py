"""Contract checks for deterministic local GRPO rewards (synthetic fixtures)."""

import pytest

from pip_workbenches.training.contracts import RewardVerification
from pip_workbenches.training.methods.grpo.objective import compute_group_advantages


@pytest.mark.parametrize(("completion", "expected", "passed"), [
    ("42", "42", True),
    ("41", "42", False),
    ("", "42", False),
])
def test_math_reward_uses_the_expected_answer(completion, expected, passed):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_math

    result = verify_math(completion, expected)
    assert isinstance(result, RewardVerification)
    assert result.passed is passed
    assert result.reward == float(passed)
    assert result.detail


@pytest.mark.parametrize(("completion", "passed"), [
    ('{"answer": 42}', True),
    ('{"answer": "42"}', False),
    ('{}', False),
    ('{"answer":', False),
])
def test_json_reward_checks_syntax_and_schema(completion, passed):
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}},
              "required": ["answer"]}
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_json

    result = verify_json(completion, schema)
    assert isinstance(result, RewardVerification)
    assert result.passed is passed
    assert result.reward == float(passed)
    assert result.detail


def test_group_advantages_include_failed_attempts_in_statistics():
    result = compute_group_advantages(
        rewards=[1.0, 0.0, 0.0, 1.0],
        statuses=["completed", "failed", "timeout", "completed"],
    )
    assert result.group_mean == pytest.approx(0.5)
    assert result.group_std == pytest.approx(0.5)
    assert result.advantages == pytest.approx([1, -1, -1, 1])
    assert result.statistics_rollout_count == 4
    assert result.trainable_rollout_count == 2
    assert not result.update_skipped


def test_zero_variance_group_skips_update():
    result = compute_group_advantages(
        rewards=[1.0] * 4, statuses=["completed"] * 4
    )
    assert result.degenerate_reason == "zero_variance_group"
    assert result.update_skipped
    assert result.advantages == (0.0,) * 4


@pytest.mark.parametrize(("completion", "passed"), [
    ('{"value": 2}', True),
    ('{"value": 4}', False),
    ('{"value": -1}', False),
    ('{"value": 2, "value": 2}', False),
    ('{"value": NaN}', False),
    ('{"value": Infinity}', False),
])
def test_json_rejects_ambiguous_or_out_of_bounds_values(completion, passed):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_json

    schema = {"type": "object", "properties": {
        "value": {"type": "integer", "enum": [0, 1, 2], "minimum": 0, "maximum": 2}
    }, "required": ["value"]}
    result = verify_json(completion, schema)
    assert result.passed is passed
    assert result.reward == float(passed)


@pytest.mark.parametrize("schema", [
    {"type": "not-a-json-type"},
    {"type": "object", "required": "value"},
    {"type": "integer", "minimum": "zero"},
])
def test_invalid_json_schema_fails_closed(schema):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_json

    with pytest.raises(ValueError):
        verify_json('{"value": 1}', schema)


def test_json_oversized_completion_fails_closed():
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_json

    result = verify_json('"' + 'x' * 2_000_000 + '"', {"type": "string"})
    assert not result.passed
    assert result.reward == 0.0


@pytest.mark.parametrize(("completion", "expected", "passed"), [
    ("1/2", "0.5", True),
    ("2+3*4", "14", True),
    ("2+3*4", "20", False),
])
def test_math_arithmetic(completion, expected, passed):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_math

    result = verify_math(completion, expected)
    assert result.passed is passed
    assert result.reward == float(passed)


def test_python_verifier_unavailable_without_executing_either_input(tmp_path, monkeypatch):
    from pip_workbenches.training.methods.grpo import docker_verifiers
    from pip_workbenches.training.methods.grpo.local_verifiers import VerifierUnavailableError

    candidate_marker = tmp_path / "candidate"
    tests_marker = tmp_path / "tests"
    candidate = f"open({str(candidate_marker)!r}, 'w').write('executed')"
    trusted_value = f"open({str(tests_marker)!r}, 'w').write('executed')"

    def unavailable(*_args):
        raise VerifierUnavailableError("isolation unavailable")

    monkeypatch.setattr(docker_verifiers, "_run_case", unavailable)
    with pytest.raises(VerifierUnavailableError, match="isolation"):
        docker_verifiers.verify_python_cases(candidate, {
            "cases": [{"input": trusted_value, "expected": 1}],
        })
    assert not candidate_marker.exists()
    assert not tests_marker.exists()


def test_scored_group_preserves_failures_and_relative_rewards():
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        RolloutAttempt,
        TrustedTask,
        score_group,
    )

    group = score_group(TrustedTask.math("73"), (
        RolloutAttempt("73"), RolloutAttempt("5"),
        RolloutAttempt("partial", status="failed", failure_reason="private-diagnostic-marker"),
        RolloutAttempt(""),
    ))
    assert [v.reward for v in group.verifications] == [1, 0, 0, 0]
    assert group.advantages.group_mean == pytest.approx(0.25)
    assert group.advantages.trainable_rollout_count == 2
    assert group.advantages.advantages[0] > 0
    assert all(a < 0 for a in group.advantages.advantages[1:])
    rows = group.event_rollouts()
    assert [row["status"] for row in rows] == ["completed", "completed", "failed", "empty"]
    assert rows[2]["verifier_reason"] == "rollout failed"
    assert "private-diagnostic-marker" not in str(rows)
    assert not rows[3]["verifier_passed"]


def test_scored_group_equal_rewards_skips_update():
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        RolloutAttempt,
        TrustedTask,
        score_group,
    )

    group = score_group(TrustedTask.math("73"), tuple(RolloutAttempt("0") for _ in range(4)))
    assert group.advantages.update_skipped
    assert group.advantages.advantages == (0.0,) * 4


def test_scored_events_do_not_expose_trusted_definitions():
    import json

    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        RolloutAttempt,
        TrustedTask,
        score_group,
    )

    attempts = tuple(RolloutAttempt("0") for _ in range(4))
    math_events = json.dumps(score_group(TrustedTask.math("987654321"), attempts).event_rollouts())
    schema = {"type": "object", "properties": {"private_fixture_key": {"type": "integer"}}}
    json_events = json.dumps(score_group(TrustedTask.json(schema), attempts).event_rollouts())
    assert "987654321" not in math_events
    assert "private_fixture_key" not in json_events


@pytest.mark.parametrize(("completion", "expected", "passed"), [
    ("(x+1)*(x-1)", "x**2-1", True),
    ("(2*x+2)/2", "x+1", True),
    ("x**2+1", "x**2-1", False),
    ("x**8", "x*x*x*x*x*x*x*x", True),
    ("x/(x+1)", "1", False),
    ("x**9", "x", False),
    ("x**8*x", "x", False),
    ("x**-1", "x", False),
    ("x**(1/2)", "x", False),
])
def test_symbolic_math_equivalence_and_bounds(completion, expected, passed):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_math

    result = verify_math(completion, expected)
    assert result.passed is passed
    assert result.reward == float(passed)


def test_invalid_trusted_symbolic_answer_is_rejected():
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_math

    with pytest.raises(ValueError, match="trusted"):
        verify_math("1", "x/(x+1)")


def test_mlx_loss_matches_reference_with_clipping_and_masks():
    mx = pytest.importorskip("mlx.core", reason="MLX is required for numerical parity")
    from pip_workbenches.training.methods.grpo.mlx_grpo import mlx_grpo_loss
    from pip_workbenches.training.methods.grpo.objective import compute_grpo_loss_from_logprobs

    old = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    current = [[-0.5, -1.1, 3.0], [-1.5, -0.9, -1.2]]
    reference = [[-0.8, -1.2, -2.0], [-0.9, -1.1, -1.0]]
    mask = [[True, True, False], [True, False, True]]
    advantages = [1.0, -0.75]
    expected = compute_grpo_loss_from_logprobs(
        advantages=advantages, old_logprobs=old, current_logprobs=current,
        reference_logprobs=reference, token_masks=mask, clip_epsilon=0.2, kl_coef=0.1,
    )
    loss, kl = mlx_grpo_loss(
        mx, current_logprobs=mx.array(current), old_logprobs=mx.array(old),
        reference_logprobs=mx.array(reference), token_mask=mx.array(mask),
        advantages=mx.array(advantages), clip_epsilon=0.2, beta=0.1,
    )
    assert expected.clipped_tokens > 0
    assert loss.item() == pytest.approx(expected.total_loss, abs=1e-6)
    assert kl.item() == pytest.approx(expected.kl_divergence_nats, abs=1e-6)
    def loss_for_current(values):
        return mlx_grpo_loss(
            mx, current_logprobs=values, old_logprobs=mx.array(old),
            reference_logprobs=mx.array(reference), token_mask=mx.array(mask),
            advantages=mx.array(advantages), clip_epsilon=0.2, beta=0.1,
        )[0]

    gradient = mx.grad(loss_for_current)(mx.array(current)).tolist()
    for actual_row, expected_row in zip(gradient, expected.dloss_dlogprob, strict=True):
        assert actual_row == pytest.approx(expected_row, abs=1e-6)
    assert gradient[0][2] == 0
    assert gradient[1][1] == 0


@pytest.fixture
def grpo_dataset():
    return {
        "schema": "pip.grpo.tasks.v1",
        "train": [{"task_id": "invented-train", "prompt": "Compute an invented number",
                   "verifier": "math", "expected": "73"}],
        "held_out": [{"task_id": "invented-held", "prompt": "Return an invented object",
                      "verifier": "json", "expected": {"type": "object"}}],
    }


def test_dataset_rejects_duplicate_ids_and_normalized_split_overlap(grpo_dataset):
    from pip_workbenches.training import SplitFirewall
    from pip_workbenches.training.methods.grpo.mlx_grpo import validate_task_dataset

    held = grpo_dataset["held_out"][0]
    held["task_id"] = "invented-train"
    with pytest.raises(ValueError, match="duplicate"):
        validate_task_dataset(grpo_dataset, SplitFirewall())
    held["task_id"] = "invented-held"
    held["prompt"] = "  COMPUTE   AN invented number  "
    with pytest.raises(ValueError, match="normalized"):
        validate_task_dataset(grpo_dataset, SplitFirewall())


@pytest.mark.parametrize(("verifier", "expected"), [
    ("python", "pass"), ("math", {}), ("math", "x/0"),
    ("json", "{}"), ("json", {"type": "bogus"}),
])
def test_dataset_rejects_invalid_verifier_definitions(grpo_dataset, verifier, expected):
    from pip_workbenches.training import SplitFirewall
    from pip_workbenches.training.methods.grpo.mlx_grpo import validate_task_dataset

    grpo_dataset["train"][0].update(verifier=verifier, expected=expected)
    with pytest.raises(ValueError):
        validate_task_dataset(grpo_dataset, SplitFirewall())


def test_dataset_rejects_frozen_task(grpo_dataset):
    from pip_eval.splits import SplitManager, SplitName
    from pip_workbenches.training import HeldOutLeakageError, SplitFirewall
    from pip_workbenches.training.methods.grpo.mlx_grpo import validate_task_dataset

    manager = SplitManager()
    template = manager.template_ids(SplitName.FROZEN_RELEASE)[0]
    frozen = manager.generate(SplitName.FROZEN_RELEASE, template, 0, allow_frozen=True)
    grpo_dataset["train"][0]["task_id"] = frozen.task_id
    with pytest.raises(HeldOutLeakageError):
        validate_task_dataset(grpo_dataset, SplitFirewall())


def test_snapshot_private_roundtrip_and_tamper_rejection(grpo_dataset, tmp_path):
    import stat

    from pip_workbenches.training import SplitFirewall
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        load_task_snapshot,
        snapshot_task_dataset,
    )

    firewall = SplitFirewall()
    path, digest = snapshot_task_dataset(grpo_dataset, tmp_path, firewall)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    loaded = load_task_snapshot(path, digest, firewall)
    assert loaded["train"][0]["expected"] == "73"
    assert loaded["held_out"][0]["expected"] == {"type": "object"}
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="revision"):
        load_task_snapshot(path, digest, firewall)


@pytest.mark.parametrize("overrides", [
    {"group_size": 3}, {"group_size": 9},
    {"beta": float("nan")}, {"beta": float("inf")}, {"beta": -0.1},
    {"temperature": float("nan")}, {"temperature": float("inf")},
    {"temperature": 0}, {"temperature": 2.1},
    {"max_seq_length": 15}, {"max_seq_length": 4097},
    {"max_new_tokens": 0}, {"max_new_tokens": 513},
    {"max_seq_length": 128, "max_new_tokens": 128},
])
def test_grpo_config_rejects_out_of_bounds_values(overrides):
    from pydantic import ValidationError

    from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig

    with pytest.raises(ValidationError):
        MlxGrpoConfig(base_model="invented/model", **overrides)


@pytest.mark.parametrize("group_size", [4, 8])
def test_grpo_config_accepts_group_endpoints(group_size):
    from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig

    config = MlxGrpoConfig(base_model="invented/model", group_size=group_size)
    assert config.group_size == group_size


def test_grpo_memory_estimate_has_non_overridable_floor():
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        MlxGrpoConfig,
        estimate_grpo_training_memory_bytes,
    )

    config = MlxGrpoConfig(base_model="invented/model")
    estimate = estimate_grpo_training_memory_bytes
    floor = estimate(config, weight_bytes=1024)
    assert floor > 0
    assert estimate(config, weight_bytes=1024, requested_bytes=0) == floor
    assert estimate(config, weight_bytes=1024, requested_bytes=floor - 1) == floor
    assert estimate(config, weight_bytes=1024, requested_bytes=floor + 100) == floor + 100
    for value in (-1, 1.5, True):
        with pytest.raises(ValueError):
            estimate(config, weight_bytes=1024, requested_bytes=value)
    for value in (0, -1):
        with pytest.raises(ValueError):
            estimate(config, weight_bytes=value)


def test_collate_masks_prompt_padding_and_failed_attempts():
    from pip_workbenches.training.methods.grpo.mlx_grpo import collate_rollout_tokens

    inputs, targets, masks = collate_rollout_tokens(
        (10, 11), ((20, 21), (22,), (23, 24), ()),
        ("completed", "completed", "failed", "empty"), pad_token_id=0,
    )
    assert inputs == [[10, 11, 20], [10, 11, 0], [10, 11, 23], [10, 0, 0]]
    assert targets == [[11, 20, 21], [11, 22, 0], [11, 23, 24], [11, 0, 0]]
    assert masks == [[False, True, True], [False, True, False],
                     [False, False, False], [False, False, False]]


@pytest.mark.parametrize(("prompt", "completions", "statuses", "pad"), [
    ((), ((1,),) * 4, ("completed",) * 4, 0),
    ((1,), ((1,),) * 3, ("completed",) * 3, 0),
    ((1,), ((1,),) * 4, ("completed",) * 3, 0),
    ((-1,), ((1,),) * 4, ("completed",) * 4, 0),
    ((1,), ((True,),) * 4, ("completed",) * 4, 0),
    ((1,), ((1,),) * 4, ("completed",) * 4, -1),
    ((1,), ((1,),) * 4, ("unknown",) * 4, 0),
])
def test_collate_rejects_malformed_inputs(prompt, completions, statuses, pad):
    from pip_workbenches.training.methods.grpo.mlx_grpo import collate_rollout_tokens

    with pytest.raises(ValueError):
        collate_rollout_tokens(prompt, completions, statuses, pad_token_id=pad)


def test_verifier_discovery_requires_auth_and_reports_availability(tmp_path, monkeypatch):
    import http.client
    import json

    from pip_chat.daemon import ChatDaemon
    from pip_workbenches.training.methods.grpo import docker_verifiers

    monkeypatch.setattr(
            docker_verifiers, "python_verifier_available", lambda: (False, "unavailable")
        )
    daemon = ChatDaemon(db_path=tmp_path / "chat.db", token="fixture-token",
                        discovery=lambda _cfg, api_key=None: [])
    daemon.start()
    try:
        def request(headers):
            connection = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=5)
            try:
                connection.request("GET", "/v1/labs/verifiers", headers=headers)
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()

        assert request({})[0] == 401
        assert request({"Authorization": "Bearer wrong"})[0] == 401
        status, body = request({"Authorization": "Bearer fixture-token"})
        assert status == 200
        verifiers = {entry["id"]: entry for entry in body["verifiers"]}
        assert verifiers["math"]["available"] is True
        assert verifiers["json"]["available"] is True
        assert verifiers["math"]["dialect"] and verifiers["math"]["limits"]
        assert verifiers["json"]["dialect"] and verifiers["json"]["limits"]
        assert verifiers["python"]["available"] is False
        assert verifiers["python"]["reason"]
        assert body["grpo_training_available"] is False
    finally:
        daemon.shutdown()


def test_read_task_dataset_file_accepts_valid_json(grpo_dataset, tmp_path):
    import json

    from pip_workbenches.training.methods.grpo.mlx_grpo import read_task_dataset_file

    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(grpo_dataset), encoding="utf-8")
    assert read_task_dataset_file(path) == grpo_dataset


@pytest.mark.parametrize("raw", [
    '{"schema":"one","schema":"two"}',
    '{"value":NaN}',
    '{"value":Infinity}',
])
def test_read_task_dataset_file_rejects_ambiguous_json(tmp_path, raw):
    from pip_workbenches.training.methods.grpo.mlx_grpo import read_task_dataset_file

    path = tmp_path / "tasks.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        read_task_dataset_file(path)


def test_read_task_dataset_file_rejects_directory(tmp_path):
    from pip_workbenches.training.errors import DatasetCurationError
    from pip_workbenches.training.methods.grpo.mlx_grpo import read_task_dataset_file

    with pytest.raises(DatasetCurationError):
        read_task_dataset_file(tmp_path)


def test_sample_group_preserves_empty_failures_and_token_overrun():
    from types import SimpleNamespace

    from pip_workbenches.training.methods.grpo.mlx_grpo import sample_group

    def broken():
        raise RuntimeError("private sampler detail")

    streams = iter([
        lambda: iter([SimpleNamespace(token=1, text="ok")]),
        lambda: iter([]),
        broken,
        lambda: iter([SimpleNamespace(token=2, text="a"), SimpleNamespace(token=3, text="b")]),
    ])
    attempts, tokens = sample_group(
        lambda: next(streams)(), group_size=4, abort_check=lambda: None, max_new_tokens=1,
    )
    assert [a.status for a in attempts] == ["completed", "empty", "failed", "failed"]
    assert tokens == ((1,), (), (), (2,))
    assert "private sampler detail" not in repr(attempts)


def test_sample_group_propagates_abort_check():
    from pip_workbenches.training.methods.grpo.mlx_grpo import sample_group

    def abort():
        raise RuntimeError("abort marker")

    with pytest.raises(RuntimeError, match="abort marker"):
        sample_group(lambda: iter(()), group_size=4, abort_check=abort, max_new_tokens=1)


@pytest.mark.parametrize("error_type", [MemoryError, "cancel"])
def test_sample_group_propagates_sampler_resource_and_cancel(error_type):
    from pip_workbenches.training.errors import TrainingCancelledError
    from pip_workbenches.training.methods.grpo.mlx_grpo import sample_group

    error = TrainingCancelledError if error_type == "cancel" else error_type

    def generate():
        raise error("stop")

    with pytest.raises(error):
        sample_group(generate, group_size=4, abort_check=lambda: None, max_new_tokens=1)


def test_grpo_memory_floor_scales_with_vocabulary_group_and_sequence():
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        MlxGrpoConfig,
        estimate_grpo_training_memory_bytes,
    )

    base = MlxGrpoConfig(base_model="invented/model", group_size=4, max_seq_length=256)
    estimate = estimate_grpo_training_memory_bytes
    floor = estimate(base, weight_bytes=1024)
    assert estimate(base, weight_bytes=1024, vocab_size=10) == floor
    assert estimate(base, weight_bytes=1024, vocab_size=300_000) > floor
    assert estimate(base.model_copy(update={"group_size": 8}), weight_bytes=1024) > floor
    assert estimate(base.model_copy(update={"max_seq_length": 512}), weight_bytes=1024) > floor
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            estimate(base, weight_bytes=1024, vocab_size=invalid)


def test_sample_group_closes_generator_on_eos_and_propagated_budget():
    from types import SimpleNamespace

    from pip_workbenches.training.errors import TrainingBudgetExceededError
    from pip_workbenches.training.methods.grpo.mlx_grpo import sample_group

    closed = []

    def eos_stream():
        try:
            yield SimpleNamespace(token=9, text="end")
            yield SimpleNamespace(token=10, text="unused")
        finally:
            closed.append("eos")

    sample_group(eos_stream, group_size=4, abort_check=lambda: None,
                 max_new_tokens=2, eos_token_ids=frozenset({9}))
    assert closed == ["eos"] * 4

    def budget_stream():
        try:
            yield SimpleNamespace(token=1, text="partial")
            raise TrainingBudgetExceededError("limit", stage="fixture")
        finally:
            closed.append("budget")

    with pytest.raises(TrainingBudgetExceededError):
        sample_group(budget_stream, group_size=4, abort_check=lambda: None, max_new_tokens=2)
    assert closed[-1] == "budget"


@pytest.mark.parametrize(("number", "passed"), [
    ("0.1", True),
    ("0.3", False),
    ("0.1000000000000000000000001", False),
    ("1e-400", False),
])
def test_json_decimal_precision_and_numeric_bounds(number, passed):
    from pip_workbenches.training.methods.grpo.local_verifiers import verify_json

    result = verify_json(number, {"type": "number", "minimum": 0, "maximum": 0.2})
    assert result.passed is passed


@pytest.mark.parametrize(("number", "accepted"), [
    ("0.1", True), ("0.1000000000000000000000001", False), ("1e-400", False),
])
def test_dataset_reader_enforces_decimal_round_trip(tmp_path, number, accepted):
    from pip_workbenches.training.methods.grpo.mlx_grpo import read_task_dataset_file

    path = tmp_path / "tasks.json"
    path.write_text('{"value":' + number + '}', encoding="utf-8")
    if accepted:
        assert read_task_dataset_file(path) == {"value": 0.1}
    else:
        with pytest.raises(ValueError):
            read_task_dataset_file(path)


@pytest.mark.parametrize("case", ["missing_model", "zero_budget", "resume"])
def test_runtime_preflight_rejects_before_backend_import(tmp_path, monkeypatch, case):
    import threading

    from pip_workbenches.training.methods.grpo import mlx_runtime
    from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig

    model_path = tmp_path / "model"
    model_path.mkdir()
    config = MlxGrpoConfig(
        base_model="invented/model", resume_from="checkpoint" if case == "resume" else None,
    )
    if case == "missing_model":
        model_path = tmp_path / "missing"

    def forbidden(*args, **kwargs):
        pytest.fail("preflight reached snapshot loading or backend import")

    monkeypatch.setattr(mlx_runtime, "load_task_snapshot", forbidden)
    monkeypatch.setattr(mlx_runtime.importlib, "import_module", forbidden)
    with pytest.raises(ValueError):
        mlx_runtime.run_mlx_grpo_training(
            config=config, snapshot_path=tmp_path / "snapshot", snapshot_sha256="0" * 64,
            model_path=model_path, max_peak_bytes=0 if case == "zero_budget" else 1024,
            cancel_event=threading.Event(), emit=lambda _name, _data: None,
        )


def test_grpo_client_routes_to_private_rpc(monkeypatch):
    from pip_chat.mlx_worker import MlxWorkerClient

    client = MlxWorkerClient(backend="fake")
    captured = []

    def stream(method, params, **kwargs):
        captured.append((method, params, kwargs))
        return iter(())

    monkeypatch.setattr(client, "stream_rpc", stream)
    assert list(client.train_grpo({"dataset_sha256": "fixture"})) == []
    assert captured[0][0] == "train_grpo"
    assert captured[0][1] == {"dataset_sha256": "fixture"}


def test_fake_grpo_worker_rejects_without_leaking_private_task(tmp_path):
    from pip_chat.errors import ProviderError
    from pip_chat.mlx_worker import MlxWorkerClient

    with (
        MlxWorkerClient(backend="fake", search_dirs=[tmp_path]) as worker,
        pytest.raises(ProviderError) as error,
    ):
        list(worker.train_grpo({"private_definition": "private-task-marker"}))
    assert error.value.code == "unsupported"
    assert "private-task-marker" not in str(error.value)


def test_real_grpo_worker_invalid_config_does_not_expose_private_task():
    import threading

    from pip_chat.mlx_worker import RealMlxBackend, _WorkerBackendError

    backend = RealMlxBackend()
    with pytest.raises(_WorkerBackendError) as error:
        backend.train_grpo(
            {"config": {"base_model": "private-task-marker", "group_size": 999}},
            threading.Event(), threading.Event(), lambda _name, _data: None,
        )
    assert "private-task-marker" not in str(error.value)


def test_private_daemon_grpo_job_cleans_inputs_and_lease(grpo_dataset, tmp_path, monkeypatch):
    import http.client
    import json
    import time
    from pathlib import Path

    from pip_chat.daemon import ChatDaemon
    from pip_chat.memory_lease import MemoryLeaseManager, estimate_model_bytes
    from pip_chat.mlx_worker import MlxWorkerClient
    from pip_workbenches.training.errors import DatasetCurationError
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        MlxGrpoConfig,
        estimate_grpo_training_memory_bytes,
    )

    class StubOllama:
        def list_loaded_models(self):
            return []

        def unload_model(self, model_name):
            return False

    models = tmp_path / "models"
    checkpoint = models / "invented-model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    (checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"synthetic")
    task_file = tmp_path / "tasks.json"
    grpo_dataset["train"][0]["expected"] = "987654321"
    task_file.write_text(json.dumps(grpo_dataset), encoding="utf-8")
    worker = MlxWorkerClient(backend="fake", search_dirs=[models])
    leases = MemoryLeaseManager(ollama_control=StubOllama(), mlx_stats_provider=worker.memory_stats)
    daemon = ChatDaemon(db_path=tmp_path / "chat.db", token="fixture", mlx_worker=worker,
                        memory_lease=leases, mlx_search_dirs=[models])
    original = worker.train_grpo
    snapshots = []

    def capture(params, **kwargs):
        snapshots.append(Path(params["snapshot_path"]))
        yield from original(params, **kwargs)

    monkeypatch.setattr(worker, "train_grpo", capture)
    daemon.start()
    try:
        body = json.dumps({
            "task_file": str(task_file), "base_model": "invented-model", "verifier": "math",
            "estimated_memory_bytes": 0,
        })

        def http_request(method, path, *, auth=False, data=None):
            connection = http.client.HTTPConnection("127.0.0.1", daemon.port, timeout=5)
            headers = {"Content-Type": "application/json"}
            if auth:
                headers["Authorization"] = "Bearer fixture"
            try:
                connection.request(method, path, body=data, headers=headers)
                response = connection.getresponse()
                return response.status, response.read().decode("utf-8")
            finally:
                connection.close()

        status, _ = http_request("POST", "/v1/labs/training/grpo", data=body)
        assert status == 401
        status, response = http_request("POST", "/v1/labs/training/grpo", auth=True, data=body)
        assert status == 202
        assert "987654321" not in response
        result = json.loads(response)
        floor = estimate_grpo_training_memory_bytes(
            MlxGrpoConfig(base_model="invented-model"),
            weight_bytes=estimate_model_bytes("invented-model", checkpoint_path=checkpoint),
        )
        assert result["estimated_memory_bytes"] == floor
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = daemon.jobs.get_job(result["job_id"])
            if job is not None and job.status.value == "failed" and not leases.active_leases():
                break
            time.sleep(0.01)
        assert job is not None and job.status.value == "failed"
        assert "Fake GRPO training is not implemented" in str(job.error)
        assert not leases.active_leases()
        assert len(snapshots) == 1 and not snapshots[0].exists()
        status, events = http_request(
            "GET", f"/v1/labs/jobs/{result['job_id']}/events", auth=True,
        )
        assert status == 200
        assert "failed" in events
        assert "987654321" not in events
        assert "987654321" not in json.dumps(job.to_dict())

        grpo_dataset["train"][0]["expected"] = "private-invalid-marker"
        task_file.write_text(json.dumps(grpo_dataset), encoding="utf-8")
        with pytest.raises(DatasetCurationError) as error:
            daemon.start_grpo_training({
                "task_file": str(task_file), "base_model": "invented-model",
            })
        assert "private-invalid-marker" not in str(error.value)
        assert not leases.active_leases()

        from pip_workbenches.training.methods.grpo import docker_verifiers

        grpo_dataset["train"][0].update(
            verifier="python",
            expected={"cases": [{"input": 2, "expected": "secret-python-fixture"}]},
        )
        task_file.write_text(json.dumps(grpo_dataset), encoding="utf-8")
        python_body = {"task_file": str(task_file), "base_model": "invented-model",
                       "verifier": "python"}
        monkeypatch.setattr(
            docker_verifiers, "python_verifier_available", lambda: (False, "unavailable")
        )
        with pytest.raises(DatasetCurationError, match="unavailable"):
            daemon.start_grpo_training(python_body)
        assert not leases.active_leases()
        monkeypatch.setattr(
            docker_verifiers, "python_verifier_available", lambda: (True, "available")
        )
        python_job = daemon.start_grpo_training(python_body)
        wait_deadline = time.monotonic() + 10
        while time.monotonic() < wait_deadline:
            job = daemon.jobs.get_job(python_job["job_id"])
            if job is not None and job.status.value == "failed" and not leases.active_leases():
                break
            time.sleep(0.01)
        assert job is not None and job.status.value == "failed"
        assert "secret-python-fixture" not in json.dumps(job.to_dict())
        assert not leases.active_leases()
    finally:
        daemon.shutdown()


def test_grpo_watchdog_timeout_and_request_scoped_cancel(grpo_dataset, tmp_path, monkeypatch):
    import json
    import threading
    import time
    from pathlib import Path

    from pip_chat.daemon import ChatDaemon
    from pip_chat.errors import RunCancelled
    from pip_chat.memory_lease import MemoryLeaseManager
    from pip_chat.mlx_worker import MlxStreamEvent, MlxWorkerClient

    class StubOllama:
        def list_loaded_models(self):
            return []

        def unload_model(self, model_name):
            return False

    models = tmp_path / "models"
    checkpoint = models / "invented-model"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
    (checkpoint / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").write_bytes(b"synthetic")
    task_file = tmp_path / "tasks.json"
    task_file.write_text(json.dumps(grpo_dataset), encoding="utf-8")
    worker = MlxWorkerClient(backend="fake", search_dirs=[models])
    leases = MemoryLeaseManager(ollama_control=StubOllama(), mlx_stats_provider=worker.memory_stats)
    daemon = ChatDaemon(db_path=tmp_path / "chat.db", token="fixture", mlx_worker=worker,
                        memory_lease=leases, mlx_search_dirs=[models])
    calls = []
    lock = threading.Lock()

    def blocking(params, *, cancel, pause):
        adapter = Path(params["adapters_dir"]) / params["adapter_id"]
        adapter.mkdir(parents=True)
        (adapter / ".grpo-owner").write_text(params["job_owner"], encoding="utf-8")
        with lock:
            calls.append((params["adapter_id"], cancel, Path(params["snapshot_path"])))
        yield MlxStreamEvent(kind="grpo_started", data={})
        if not cancel.wait(8):
            raise AssertionError("fixture watchdog timed out")
        raise RunCancelled("synthetic cancellation")

    def wait_for(predicate):
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        pytest.fail("timed out waiting for synthetic job")

    monkeypatch.setattr(worker, "train_grpo", blocking)
    try:
        common = {"task_file": str(task_file), "base_model": "invented-model"}
        timed = daemon.start_grpo_training({**common, "adapter_id": "timed", "max_wall_seconds": 1})
        wait_for(lambda: daemon.jobs.get_job(timed["job_id"]).status.value == "failed")
        timed_job = daemon.jobs.get_job(timed["job_id"])
        assert "wall-time budget exceeded" in timed_job.error
        wait_for(lambda: not leases.active_leases() and not calls[0][2].exists())
        assert not (daemon.adapters_dir / "timed").exists()

        first = daemon.start_grpo_training({**common, "adapter_id": "first"})
        second = daemon.start_grpo_training({**common, "adapter_id": "second"})
        wait_for(lambda: len(calls) == 3)
        by_id = {name: (cancel, path) for name, cancel, path in calls}
        daemon.jobs.cancel_job(first["job_id"])
        wait_for(lambda: by_id["first"][0].is_set())
        assert not by_id["second"][0].is_set()
        assert daemon.jobs.get_job(second["job_id"]).status.value == "running"
        daemon.jobs.cancel_job(second["job_id"])
        wait_for(lambda: not leases.active_leases() and all(not p.exists() for _, _, p in calls))
        assert not (daemon.adapters_dir / "first").exists()
        assert not (daemon.adapters_dir / "second").exists()

        unowned = daemon.adapters_dir / "unowned"
        unowned.mkdir()
        (unowned / "keep").write_text("fixture", encoding="utf-8")
        (unowned / ".grpo-owner").write_text("another-job", encoding="utf-8")

        def fail_unowned(params, *, cancel, pause):
            raise RuntimeError("synthetic failure")
            yield  # pragma: no cover

        monkeypatch.setattr(worker, "train_grpo", fail_unowned)
        unowned_job = daemon.start_grpo_training({**common, "adapter_id": "unowned"})
        wait_for(lambda: daemon.jobs.get_job(unowned_job["job_id"]).status.value == "failed")
        wait_for(lambda: not leases.active_leases())
        assert (unowned / "keep").read_text(encoding="utf-8") == "fixture"

        resumed_paths = []

        def pausable(params, *, cancel, pause):
            path = Path(params["snapshot_path"])
            resumed_paths.append(path)
            yield MlxStreamEvent(kind="grpo_started", data={})
            if len(resumed_paths) == 1:
                assert pause.wait(5)
                yield MlxStreamEvent(kind="paused", data={"checkpoint_path": "/tmp/fixture-ckpt"})
                yield MlxStreamEvent(kind="done", data={"status": "paused"})
            else:
                assert path.exists()
                adapter = Path(params["adapters_dir"]) / params["adapter_id"]
                adapter.mkdir(parents=True, exist_ok=True)
                (adapter / ".manifest.pending").write_text('{"fixture": true}', encoding="utf-8")
                yield MlxStreamEvent(kind="done", data={"status": "completed"})

        monkeypatch.setattr(worker, "train_grpo", pausable)
        paused = daemon.start_grpo_training({**common, "adapter_id": "paused"})
        wait_for(lambda: len(resumed_paths) == 1)
        daemon.jobs.pause_job(paused["job_id"], wait_timeout_s=5)
        assert daemon.jobs.get_job(paused["job_id"]).status.value == "paused"
        assert resumed_paths[0].exists()
        daemon.jobs.resume_job(paused["job_id"])
        wait_for(lambda: daemon.jobs.get_job(paused["job_id"]).status.value == "completed")
        wait_for(lambda: not resumed_paths[0].exists() and not leases.active_leases())
        assert resumed_paths == [resumed_paths[0], resumed_paths[0]]
        assert (daemon.adapters_dir / "paused" / "manifest.json").exists()
        assert not (daemon.adapters_dir / "paused" / ".manifest.pending").exists()
    finally:
        daemon.shutdown()


@pytest.mark.parametrize("cases", [
    {}, {"cases": []}, {"cases": [{}]}, {"cases": [{"input": 1, "expected": float("nan")}]},
    {"cases": [{"input": "x" * 9000, "expected": 1}]},
    {"cases": [{"input": 1, "expected": 2, "code": "bad"}]},
])
def test_python_cases_validation_rejects_invalid_definitions(cases):
    from pip_workbenches.training.methods.grpo.docker_verifiers import validate_python_cases

    with pytest.raises(ValueError):
        validate_python_cases(cases)


def test_python_verifier_availability_fails_closed(monkeypatch):
    from types import SimpleNamespace

    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier
    from pip_workbenches.training.methods.grpo.local_verifiers import VerifierUnavailableError

    def missing():
        raise VerifierUnavailableError("unavailable")

    monkeypatch.setattr(verifier, "_docker_prefix", missing)
    assert verifier.python_verifier_available()[0] is False
    monkeypatch.setattr(verifier, "_docker_prefix", lambda: ["docker-fixture"])
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout=b"",
    ))
    assert verifier.python_verifier_available()[0] is False
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=verifier.IMAGE_ID.encode(),
    ))
    monkeypatch.setattr(verifier, "_probe_sandbox", lambda _prefix: False)
    available, reason = verifier.python_verifier_available()
    assert available is False
    assert "isolation" in reason
    monkeypatch.setattr(verifier, "_probe_sandbox", lambda _prefix: True)
    assert verifier.python_verifier_available()[0] is True


@pytest.mark.parametrize(("status", "actual", "passed"), [
    ("ok", {"answer": 2}, True), ("ok", {"answer": 3}, False),
    ("failed", None, False), ("timeout", None, False), ("invalid_output", None, False),
])
def test_python_case_reward_uses_host_comparison(monkeypatch, status, actual, passed):
    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier

    calls = []
    def run(source, case_input, abort_check):
        calls.append((source, case_input))
        return status, actual

    monkeypatch.setattr(verifier, "_run_case", run)
    result = verifier.verify_python_cases("candidate fixture", {
        "cases": [{"input": {"n": 1}, "expected": {"answer": 2}}],
    })
    assert result.passed is passed
    assert result.reward == float(passed)
    assert calls == [("candidate fixture", {"n": 1})]


@pytest.mark.parametrize(("output", "read_failure", "expected_status"), [
    (b"not json", False, "invalid_output"),
    (b"", True, "invalid_output"),
    (b"", False, "timeout"),
])
def test_python_sandbox_output_and_cleanup_are_fail_closed(
    monkeypatch, output, read_failure, expected_status,
):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier

    process = MagicMock()
    process.poll.return_value = None
    process.wait.return_value = 0
    monkeypatch.setattr(verifier, "python_verifier_available", lambda: (True, "fixture"))
    monkeypatch.setattr(verifier, "_docker_prefix", lambda: ["docker-fixture"])
    monkeypatch.setattr(verifier.subprocess, "Popen", lambda *a, **k: process)
    cleanup_calls = []
    def cleanup(command, **kwargs):
        cleanup_calls.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(verifier.subprocess, "run", cleanup)
    def read(_process, _payload, _abort_check):
        if read_failure:
            raise ValueError("oversized output")
        return output, expected_status == "timeout"
    monkeypatch.setattr(verifier, "_read_output", read)
    assert verifier._run_case("never executed", 1) == (expected_status, None)
    assert process.kill.called
    assert len(cleanup_calls) == 2 and "create" in cleanup_calls[0] and "rm" in cleanup_calls[1]


def test_python_sandbox_unconfirmed_teardown_raises(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier
    from pip_workbenches.training.methods.grpo.local_verifiers import VerifierUnavailableError

    process = MagicMock()
    process.poll.return_value = 0
    process.wait.return_value = 0
    monkeypatch.setattr(verifier, "python_verifier_available", lambda: (True, "fixture"))
    monkeypatch.setattr(verifier, "_docker_prefix", lambda: ["docker-fixture"])
    monkeypatch.setattr(verifier.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(verifier, "_read_output", lambda *a: (b"2", False))
    monkeypatch.setattr(verifier.subprocess, "run", lambda cmd, **k: SimpleNamespace(
        returncode=1 if "rm" in cmd else 0,
    ))
    with pytest.raises(VerifierUnavailableError, match="teardown"):
        verifier._run_case("never executed", 1)


def test_python_sandbox_abort_still_removes_container(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pip_workbenches.training.errors import TrainingCancelledError
    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier

    process = MagicMock()
    process.poll.return_value = None
    process.wait.return_value = 0
    monkeypatch.setattr(verifier, "python_verifier_available", lambda: (True, "fixture"))
    monkeypatch.setattr(verifier, "_docker_prefix", lambda: ["docker-fixture"])
    monkeypatch.setattr(verifier.subprocess, "Popen", lambda *a, **k: process)
    removed = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda cmd, **kw: (
        removed.append(cmd) or SimpleNamespace(returncode=0)
    ))
    def read(_process, _payload, abort_check):
        abort_check()
    monkeypatch.setattr(verifier, "_read_output", read)
    checks = []
    def abort():
        checks.append(1)
        if len(checks) == 3:
            raise TrainingCancelledError("cancelled")
    with pytest.raises(TrainingCancelledError):
        verifier._run_case("never executed", 1, abort)
    assert process.kill.called
    assert len(removed) == 2 and "create" in removed[0] and "rm" in removed[1]


@pytest.mark.parametrize("timed_out", [False, True])
def test_python_container_create_failure_cleans_up_without_start(monkeypatch, timed_out):
    import subprocess
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from pip_workbenches.training.methods.grpo import docker_verifiers as verifier
    from pip_workbenches.training.methods.grpo.local_verifiers import VerifierUnavailableError

    monkeypatch.setattr(verifier, "python_verifier_available", lambda: (True, "fixture"))
    monkeypatch.setattr(verifier, "_docker_prefix", lambda: ["docker-fixture"])
    start = MagicMock()
    monkeypatch.setattr(verifier.subprocess, "Popen", start)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if "create" in command:
            if timed_out:
                raise subprocess.TimeoutExpired(command, 1)
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(verifier.subprocess, "run", run)
    with pytest.raises(VerifierUnavailableError, match="create"):
        verifier._run_case("never executed", 1)
    start.assert_not_called()
    assert len(calls) == 2 and "create" in calls[0] and "rm" in calls[1]
    assert calls[0][calls[0].index("--name") + 1] == calls[1][-1]


def test_cancelled_job_cannot_publish_manifest(tmp_path):
    from pip_chat.jobs import LabJobRegistry, LabJobStatus

    registry = LabJobRegistry()
    job = registry.create_job("grpo_training", title="fixture")
    registry.transition(job.id, LabJobStatus.RUNNING)
    pending = tmp_path / ".manifest.pending"
    published = tmp_path / "manifest.json"
    pending.write_text("fixture", encoding="utf-8")
    registry.cancel_job(job.id)
    with pytest.raises(ValueError, match="eligible"):
        registry.complete_with_action(job.id, lambda: pending.replace(published), {})
    assert pending.exists()
    assert not published.exists()
    assert registry.get_job(job.id).status is LabJobStatus.CANCELLED


@pytest.mark.parametrize(("completion", "expected_source", "passed"), [
    ("```python\ndef solve(x): return x\n```", "def solve(x): return x", True),
    ("  ```python\ndef solve(x): return x\n```\n", "def solve(x): return x", True),
    ("def solve(x): return x", "def solve(x): return x", True),
    ("Explanation\n```python\ndef solve(x): return x\n```",
     "Explanation\n```python\ndef solve(x): return x\n```", False),
    ("```python\ndef solve(x): return x\n```\nExtra",
     "```python\ndef solve(x): return x\n```\nExtra", False),
])
def test_python_source_fence_requires_complete_block(
    monkeypatch, completion, expected_source, passed,
):
    from pip_workbenches.training.methods.grpo import docker_verifiers

    observed = []
    def run(source, case_input, abort_check):
        observed.append(source)
        return ("ok", case_input) if source == "def solve(x): return x" else ("failed", None)

    monkeypatch.setattr(docker_verifiers, "_run_case", run)
    result = docker_verifiers.verify_python_cases(completion, {
        "cases": [{"input": 5, "expected": 5}],
    })
    assert observed == [expected_source]
    assert result.passed is passed


def test_model_revision_tracks_file_contents_and_additions(tmp_path):
    from pip_workbenches.training.methods.grpo.mlx_runtime import _model_revision

    with pytest.raises(ValueError, match="empty"):
        _model_revision(tmp_path)
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"first")
    initial = _model_revision(tmp_path)
    assert _model_revision(tmp_path) == initial
    weights.write_bytes(b"other")
    modified = _model_revision(tmp_path)
    assert modified != initial
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert _model_revision(tmp_path) != modified


@pytest.mark.parametrize("mutation", [
    "none", "weights", "optimizer", "dataset", "base", "config", "foreign", "symlink",
    "step", "tokens",
])
def test_resume_checkpoint_checks_ownership_and_revision(tmp_path, mutation):
    import hashlib
    import json

    from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig
    from pip_workbenches.training.methods.grpo.mlx_runtime import validate_resume_checkpoint

    adapter = tmp_path / "adapter"
    checkpoint = adapter / "checkpoint"
    checkpoint.mkdir(parents=True)
    weights = checkpoint / "adapters.safetensors"
    optimizer = checkpoint / "optimizer_state.safetensors"
    weights.write_bytes(b"weights")
    optimizer.write_bytes(b"optimizer")
    config = MlxGrpoConfig(base_model="invented/model")
    state = {
        "dataset_sha256": "dataset-revision", "base_revision_sha256": "base-revision",
        "adapter_id": adapter.name, "hyperparameters": config.model_dump(mode="json"),
        "adapter_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "optimizer_state_sha256": hashlib.sha256(optimizer.read_bytes()).hexdigest(),
        "step": 1, "trained_tokens": 5,
    }
    if mutation == "weights":
        weights.write_bytes(b"changed")
    elif mutation == "optimizer":
        optimizer.write_bytes(b"changed")
    elif mutation == "dataset":
        state["dataset_sha256"] = "changed"
    elif mutation == "base":
        state["base_revision_sha256"] = "changed"
    elif mutation == "config":
        state["hyperparameters"]["beta"] = 0.9
    elif mutation == "step":
        state["step"] = config.iters + 1
    elif mutation == "tokens":
        state["trained_tokens"] = config.max_rollout_tokens + 1
    (checkpoint / "checkpoint_state.json").write_text(json.dumps(state), encoding="utf-8")
    resume = checkpoint
    if mutation == "foreign":
        resume = tmp_path / "foreign"
        resume.mkdir()
    elif mutation == "symlink":
        target = adapter / "actual"
        checkpoint.rename(target)
        checkpoint.symlink_to(target, target_is_directory=True)
    if mutation == "none":
        assert validate_resume_checkpoint(
            resume, adapter, config=config, snapshot_sha256="dataset-revision",
            base_revision="base-revision",
        ) == (1, 5)
    else:
        with pytest.raises(ValueError):
            validate_resume_checkpoint(
                resume, adapter, config=config, snapshot_sha256="dataset-revision",
                base_revision="base-revision",
            )


@pytest.mark.parametrize("overrides", [{"val_every": 11}, {"val_batches": 5}])
def test_grpo_rejects_unimplemented_validation_controls(overrides):
    from pydantic import ValidationError

    from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig

    with pytest.raises(ValidationError, match="validation"):
        MlxGrpoConfig(base_model="invented/model", **overrides)


def test_grpo_memory_floor_includes_two_container_reservations():
    from pip_chat.memory_lease import GIB, MIB
    from pip_workbenches.training.methods.grpo.mlx_grpo import (
        MlxGrpoConfig,
        estimate_grpo_training_memory_bytes,
    )

    config = MlxGrpoConfig(base_model="invented/model")
    weight_bytes = 1024
    expected = (
        1280 + int(1.5 * GIB) + 2 * 4 * 512 * 262_144 * 4
        + 96 * MIB + 256 * MIB
    )
    assert estimate_grpo_training_memory_bytes(config, weight_bytes=weight_bytes) == expected
