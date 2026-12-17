"""P3·1 live MLX decoder trace: processors, grammar masks, trace shape and the daemon route.

Everything here is ``synthetic_fixture`` evidence. The daemon runs against the fake MLX
worker backend (deterministic numpy logits over an invented byte vocabulary); no real
weights, no MLX runtime and no network are touched. Nothing here says anything about
real-model answer quality.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.errors import ProviderUnavailableError
from pip_chat.memory_lease import MemoryLeaseManager, OllamaLoadedModel
from pip_chat.mlx_worker import MlxWorkerClient
from pip_core.models.grammar import validate_json_instance
from pip_workbenches.decoder.mlx_decoder import (
    GRAMMAR_DIALECT,
    MLX_DECODER_API_VERSION,
    SAMPLER_ID,
    DecoderTraceRequest,
    GrammarMasker,
    GrammarTokenIndex,
    JsonGrammarMatcher,
    ProcessorSpec,
    TokenVocabulary,
    build_fake_decoder_model,
    compile_json_schema,
    decoder_probe,
    run_fake_decoder_trace,
    stage_frequency_penalty,
    stage_logit_bias,
    stage_min_p,
    stage_repetition_penalty,
    stage_temperature,
    stage_top_k,
    stage_top_p,
    stage_typical_p,
)
from pip_workbenches.decoder.processors import (
    DecoderConfigurationError,
    UnsupportedGrammarConstructError,
)

NEG_INF = -math.inf

# MARK: - HTTP + daemon helpers (copied small from tests/chat/test_labs_daemon.py)


class _StubOllamaControl:
    def __init__(self, models: list[OllamaLoadedModel] | None = None) -> None:
        self.models = list(models or [])

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        return list(self.models)

    def unload_model(self, model_name: str) -> bool:
        return False


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    req_headers = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw else None)
    finally:
        conn.close()


TOKEN = "tok-decoder"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TRACE_PATH = "/v1/labs/decoder/trace"


@contextlib.contextmanager
def _daemon(tmp_path: Path, *, mlx_installed: bool = True) -> Iterator[ChatDaemon]:
    worker = MlxWorkerClient(backend="fake")
    lease = MemoryLeaseManager(
        ollama_control=_StubOllamaControl([]), mlx_stats_provider=worker.memory_stats
    )
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        token=TOKEN,
        mlx_worker=worker,
        memory_lease=lease,
        mlx_installed_check=lambda: mlx_installed,
        discovery=lambda _c, api_key=None: [],
    )
    daemon.start()
    try:
        yield daemon
    finally:
        daemon.shutdown()


@pytest.fixture(scope="module")
def daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ChatDaemon]:
    with _daemon(tmp_path_factory.mktemp("decoder-daemon")) as instance:
        yield instance


def _post(daemon: ChatDaemon, body: dict[str, Any]) -> tuple[int, Any]:
    return _http_request(daemon.port, "POST", TRACE_PATH, body, headers=AUTH)


def _body(prompt: str = "hello", **extra: Any) -> dict[str, Any]:
    return {"model_id": "local/fake-decoder", "prompt": prompt, **extra}


# MARK: - Request helpers

TEMP = {"name": "temperature", "value": 1.0}
BYTE_EOS = 276  # fake vocabulary: 256 bytes + 19 merges + <|im_start|>(275) + <|im_end|>(276)
QUOTE = 0x22


def _request(
    processors: Sequence[dict[str, Any]] | None = None,
    *,
    prompt: str = "hello",
    seed: int = 0,
    max_new_tokens: int = 24,
    top_k_trace: int = 5,
) -> DecoderTraceRequest:
    payload: dict[str, Any] = {
        "model_id": "local/fake-decoder",
        "prompt": prompt,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "top_k_trace": top_k_trace,
    }
    if processors is not None:
        payload["processors"] = list(processors)
    return DecoderTraceRequest.model_validate(payload)


def _trace(
    processors: Sequence[dict[str, Any]] | None = None, **kwargs: Any
) -> dict[str, Any]:
    return run_fake_decoder_trace(_request(processors, **kwargs), model_id="local/fake-decoder")


def _token_steps(trace: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in trace["steps"] if s.get("token_id") is not None]


def _assert_trace_invariants(trace: dict[str, Any]) -> None:
    vocab = trace["vocab_size"]
    enabled = [p["name"] for p in trace["processors"] if p["enabled"]]
    assert trace["api_version"] == MLX_DECODER_API_VERSION
    assert trace["provenance"] == "numpy_reference"
    assert trace["evidence"] == "synthetic_fixture"
    assert trace["backend"] == "fake"
    assert trace["sampler"] == SAMPLER_ID
    assert trace["stage_order"] == ["raw_logits", *enabled]
    assert trace["failure_reason"] is None
    assert vocab == 283
    assert trace["eos_token_ids"] == [BYTE_EOS]
    assert trace["margin_disclaimer"]
    json.dumps(trace, allow_nan=False)  # no NaN/inf anywhere in the wire payload

    steps = _token_steps(trace)
    assert steps and len(steps) == trace["step_count"]
    for step in steps:
        assert 0.0 <= step["probability"] <= 1.0
        assert 0.0 <= step["raw_probability"] <= 1.0
        assert step["logprob"] <= 0.0 and step["raw_logprob"] <= 0.0
        assert math.exp(step["logprob"]) == pytest.approx(step["probability"], rel=1e-9)
        assert math.exp(step["raw_logprob"]) == pytest.approx(step["raw_probability"], rel=1e-9)
        assert step["raw_entropy_nats"] >= 0.0
        assert step["raw_entropy_bits"] == pytest.approx(
            step["raw_entropy_nats"] / math.log(2.0), rel=1e-9
        )
        assert 1 <= len(step["raw_top"]) <= 5
        raw_logits = [c["logit"] for c in step["raw_top"]]
        assert raw_logits == sorted(raw_logits, reverse=True)
        for cand in step["raw_top"]:
            assert "eliminated_by" in cand
            assert cand["eliminated_by"] is None or cand["eliminated_by"] in enabled
            assert 0.0 <= cand["final_probability"] <= 1.0
            assert 0.0 <= cand["probability"] <= 1.0

        stages = step["stages"]
        assert [s["name"] for s in stages] == trace["stage_order"]
        previous_masked = 0
        for stage in stages:
            assert stage["masked_count"] + stage["allowed_count"] == vocab
            assert stage["newly_masked"] == stage["masked_count"] - previous_masked
            previous_masked = stage["masked_count"]
            assert stage["entropy_nats"] >= 0.0
            assert stage["entropy_bits"] == pytest.approx(
                stage["entropy_nats"] / math.log(2.0), rel=1e-9
            )
            assert 1 <= len(stage["top"]) <= 5
            logits = [c["logit"] for c in stage["top"]]
            assert logits == sorted(logits, reverse=True)
            assert all(0.0 <= c["probability"] <= 1.0 for c in stage["top"])
            assert 0.0 <= stage["chosen_probability"] <= 1.0
            assert stage["chosen_rank"] is None or stage["chosen_rank"] >= 1
        # The last stage's chosen probability is the final sampling distribution's.
        assert stages[-1]["chosen_probability"] == pytest.approx(step["probability"], rel=1e-9)
        assert stages[0]["chosen_probability"] == pytest.approx(
            step["raw_probability"], rel=1e-9
        )


# MARK: - Daemon: auth


class TestDaemonAuth:
    def test_missing_token_is_401(self, daemon: ChatDaemon) -> None:
        status, body = _http_request(daemon.port, "POST", TRACE_PATH, _body())
        assert status == 401
        assert body["error"]["code"] == "unauthorized"

    def test_wrong_bearer_token_is_401(self, daemon: ChatDaemon) -> None:
        status, body = _http_request(
            daemon.port,
            "POST",
            TRACE_PATH,
            _body(),
            headers={"Authorization": "Bearer not-the-token"},
        )
        assert status == 401
        assert body["error"]["code"] == "unauthorized"

    def test_wrong_pip_token_is_401(self, daemon: ChatDaemon) -> None:
        status, body = _http_request(
            daemon.port, "POST", TRACE_PATH, _body(), headers={TOKEN_HEADER: "nope"}
        )
        assert status == 401
        assert body["error"]["code"] == "unauthorized"

    def test_bearer_and_pip_token_both_succeed(self, daemon: ChatDaemon) -> None:
        small = _body(max_new_tokens=3)
        status, body = _http_request(daemon.port, "POST", TRACE_PATH, small, headers=AUTH)
        assert status == 200
        assert body["api_version"] == MLX_DECODER_API_VERSION
        status, body = _http_request(
            daemon.port, "POST", TRACE_PATH, small, headers={TOKEN_HEADER: TOKEN}
        )
        assert status == 200
        assert body["backend"] == "fake"


# MARK: - Daemon: error mapping


class TestDaemonErrors:
    def test_unsupported_grammar_keyword_is_400(self, daemon: ChatDaemon) -> None:
        schema = {"type": "string", "pattern": "^a+$"}
        status, body = _post(
            daemon,
            _body(processors=[{"name": "grammar", "enabled": True, "json_schema": schema}]),
        )
        assert status == 400
        assert body["error"]["code"] == "unsupported_grammar"
        assert "pattern" in body["error"]["message"]

    def test_logit_bias_outside_vocab_is_400(self, daemon: ChatDaemon) -> None:
        status, body = _post(
            daemon,
            _body(processors=[{"name": "logit_bias", "biases": {"99999": 1.0}}]),
        )
        assert status == 400
        assert body["error"]["code"] == "decoder_config_error"
        assert "99999" in body["error"]["message"]

    @pytest.mark.parametrize(
        "body",
        [
            {"model_id": "m", "prompt": ""},
            {"model_id": "m", "prompt": "   "},
            {"model_id": "m"},
            {
                "model_id": "m",
                "prompt": "a",
                "messages": [{"role": "user", "content": "b"}],
            },
            {"model_id": "m", "prompt": "a", "processors": [{"name": "top_k", "p": 0.5}]},
            {"model_id": "m", "prompt": "a", "processors": [{"name": "nope"}]},
            {"model_id": "m", "prompt": "a", "processors": [{"name": "top_k", "k": 0}]},
            {
                "model_id": "m",
                "prompt": "a",
                "processors": [{"name": "top_k"}, {"name": "top_k", "k": 3}],
            },
            {"model_id": "m", "prompt": "a", "unknown_field": 1},
            {"model_id": "m", "prompt": "a", "max_new_tokens": 100000},
        ],
    )
    def test_invalid_requests_are_422(self, daemon: ChatDaemon, body: dict[str, Any]) -> None:
        status, resp = _post(daemon, body)
        assert status == 422, resp
        assert resp["error"]["code"] == "validation_error"

    def test_mlx_not_installed_is_503(self, tmp_path: Path) -> None:
        with _daemon(tmp_path, mlx_installed=False) as unavailable:
            status, body = _post(unavailable, _body())
        assert status == 503
        assert body["error"]["code"] == "mlx_unavailable"

    def test_missing_model_id_without_default_is_400(self, daemon: ChatDaemon) -> None:
        status, body = _post(daemon, {"prompt": "hi"})
        assert status == 400
        assert body["error"]["code"] == "decoder_config_error"

    def test_worker_missing_weights_maps_to_provider_unavailable(self) -> None:
        worker = MlxWorkerClient(backend="fake")
        try:
            with pytest.raises(ProviderUnavailableError) as excinfo:
                worker.decoder_trace(
                    {"prompt": "hello", "max_new_tokens": 2},
                    model_id="local/absent",
                    extra_options={"simulate_missing_weights": True},
                )
            assert excinfo.value.code == "missing_weights"
        finally:
            worker.close()


# MARK: - Daemon: trace shape


class TestDaemonTraceShape:
    def test_full_payload_shape(self, daemon: ChatDaemon) -> None:
        processors = [
            {"name": "logit_bias", "biases": {"33": 1.5}},
            {"name": "top_k", "k": 20},
            {"name": "temperature", "value": 0.8},
            {"name": "top_p", "enabled": False},
            {"name": "min_p", "p": 0.02},
        ]
        status, trace = _post(daemon, _body(seed=3, max_new_tokens=10, processors=processors))
        assert status == 200
        _assert_trace_invariants(trace)
        assert trace["stage_order"] == [
            "raw_logits",
            "logit_bias",
            "top_k",
            "temperature",
            "min_p",
        ]
        # The echo keeps request order and includes the disabled processor.
        assert [(p["name"], p["enabled"]) for p in trace["processors"]] == [
            ("logit_bias", True),
            ("top_k", True),
            ("temperature", True),
            ("top_p", False),
            ("min_p", True),
        ]
        assert trace["processors"][0]["params"]["biases"] == {"33": 1.5}
        assert trace["lease"]["lease_id"]
        assert isinstance(trace["lease"]["estimated_bytes"], int)
        assert trace["seed"] == 3
        assert trace["model_id"] == "local/fake-decoder"

    def test_default_pipeline_through_daemon(self, daemon: ChatDaemon) -> None:
        status, trace = _post(daemon, _body(max_new_tokens=6))
        assert status == 200
        _assert_trace_invariants(trace)
        # documented defaults: bias (empty), temperature, top_p, min_p enabled
        assert trace["stage_order"] == [
            "raw_logits",
            "logit_bias",
            "temperature",
            "top_p",
            "min_p",
        ]
        assert [p["name"] for p in trace["processors"]] == [
            "repetition_penalty",
            "frequency_penalty",
            "logit_bias",
            "grammar",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "typical_p",
        ]

    def test_daemon_matches_direct_fake_trace(self, daemon: ChatDaemon) -> None:
        procs = [{"name": "temperature", "value": 0.9}, {"name": "top_p", "p": 0.9}]
        status, via_http = _post(daemon, _body(seed=11, max_new_tokens=8, processors=procs))
        assert status == 200
        direct = _trace(procs, seed=11, max_new_tokens=8)
        assert via_http["generated_token_ids"] == direct["generated_token_ids"]
        assert [s["logprob"] for s in _token_steps(via_http)] == [
            s["logprob"] for s in _token_steps(direct)
        ]

    def test_messages_and_system_prompt_accepted(self, daemon: ChatDaemon) -> None:
        status, trace = _post(
            daemon,
            {
                "model_id": "local/fake-decoder",
                "system_prompt": "be brief",
                "messages": [{"role": "user", "content": "hi"}],
                "max_new_tokens": 3,
            },
        )
        assert status == 200
        assert trace["step_count"] >= 1


# MARK: - Direct fake trace shape + invariants


class TestFakeTraceShape:
    def test_shape_with_all_processors(self) -> None:
        procs = [
            {"name": "repetition_penalty", "penalty": 1.2, "context_size": 8},
            {"name": "frequency_penalty", "penalty": 0.4, "context_size": 8},
            {"name": "logit_bias", "biases": {"65": 0.5}},
            {"name": "temperature", "value": 1.1},
            {"name": "top_k", "k": 50},
            {"name": "top_p", "p": 0.95},
            {"name": "min_p", "p": 0.01},
            {"name": "typical_p", "p": 0.95},
        ]
        trace = _trace(procs, seed=5, max_new_tokens=12)
        _assert_trace_invariants(trace)
        assert "lease" not in trace  # lease metadata is added by the daemon only
        assert trace["stage_order"][0] == "raw_logits"
        assert trace["stage_order"][1:] == [p["name"] for p in procs]
        assert trace["probe"]["raw_logits"]["demonstrated"] is True
        assert trace["finish_reason"] in {"eos", "length"}
        assert len(trace["generated_token_ids"]) <= 12

    def test_all_processors_disabled_leaves_only_raw_stage(self) -> None:
        trace = _trace(
            [{"name": "top_k", "enabled": False}, {"name": "temperature", "enabled": False}],
            max_new_tokens=4,
        )
        _assert_trace_invariants(trace)
        assert trace["stage_order"] == ["raw_logits"]
        assert [p["enabled"] for p in trace["processors"]] == [False, False]
        for step in _token_steps(trace):
            assert step["probability"] == pytest.approx(step["raw_probability"], rel=1e-12)

    def test_top_k_trace_limits_candidate_lists(self) -> None:
        trace = _trace([TEMP], top_k_trace=2, max_new_tokens=3)
        for step in _token_steps(trace):
            assert len(step["raw_top"]) == 2
            assert all(len(s["top"]) == 2 for s in step["stages"])

    def test_padding_axis_counts_as_logits_but_not_decodable(self) -> None:
        trace = _trace([TEMP], max_new_tokens=2)
        assert trace["vocab_size"] == build_fake_decoder_model().vocabulary.size

    def test_default_request_matches_documented_defaults(self) -> None:
        request = DecoderTraceRequest.model_validate({"prompt": "x"})
        enabled = [spec.name for spec in request.enabled_processors()]
        assert enabled == ["logit_bias", "temperature", "top_p", "min_p"]
        assert request.top_k_trace == 5

    def test_failed_run_still_serializes(self) -> None:
        # An enabled grammar that removes every high-prior token still yields legal JSON;
        # a temperature-0 + bias-driven conflict is covered elsewhere. Here: bad-biased trace
        # stays strictly JSON-serialisable even with -inf-adjacent values (bias -1000).
        trace = _trace(
            [
                {"name": "logit_bias", "biases": {"80": -1000.0}},
                {"name": "temperature", "value": 0},
            ],
            max_new_tokens=3,
        )
        json.dumps(trace, allow_nan=False)


# MARK: - Seed determinism + toggles


def _first_gumbel_argmax(trace_seed: int, raw_logits: np.ndarray) -> int:
    rng = np.random.Generator(np.random.PCG64(trace_seed))
    uniform = rng.random(raw_logits.shape[0])
    gumbel = -np.log(-np.log(np.clip(uniform, 1e-300, None)))
    shifted = raw_logits - raw_logits.max()
    log_probs = shifted - np.log(np.exp(shifted).sum())
    return int(np.argmax(log_probs + gumbel))


class TestSeedDeterminism:
    def test_same_request_is_identical(self) -> None:
        procs = [{"name": "temperature", "value": 1.3}, {"name": "top_p", "p": 0.97}]
        a = _trace(procs, seed=42)
        b = _trace(procs, seed=42)
        assert a["generated_token_ids"] == b["generated_token_ids"]
        assert [s["logprob"] for s in _token_steps(a)] == [s["logprob"] for s in _token_steps(b)]
        assert [s["raw_logprob"] for s in _token_steps(a)] == [
            s["raw_logprob"] for s in _token_steps(b)
        ]

    def test_different_seed_changes_tokens(self) -> None:
        procs = [{"name": "temperature", "value": 1.5}]
        a = _trace(procs, seed=1, max_new_tokens=32)
        b = _trace(procs, seed=2, max_new_tokens=32)
        assert a["generated_token_ids"] != b["generated_token_ids"]

    def test_first_step_matches_independent_gumbel_max(self) -> None:
        # No enabled processors: the final distribution is the raw softmax, so the first
        # token must equal argmax(log_softmax(raw) + Gumbel(PCG64(seed))) computed here.
        fake = build_fake_decoder_model()
        prompt_ids = fake.encode("hello")
        raw = np.asarray(fake.logits_fn(len(prompt_ids))(prompt_ids), dtype=np.float64)
        for seed in (0, 1, 7, 99):
            trace = _trace([], seed=seed, max_new_tokens=1)
            assert _token_steps(trace)[0]["token_id"] == _first_gumbel_argmax(seed, raw)

    @pytest.mark.parametrize(
        "noop",
        [
            {"name": "top_p", "p": 1.0},
            {"name": "min_p", "p": 0.0},
            {"name": "typical_p", "p": 1.0},
            {"name": "logit_bias", "biases": {}},
            {"name": "repetition_penalty", "penalty": 1.0},
            {"name": "frequency_penalty", "penalty": 0.0},
        ],
    )
    def test_noop_toggle_keeps_identical_tokens(self, noop: dict[str, Any]) -> None:
        base = [{"name": "temperature", "value": 1.2}]
        a = _trace(base, seed=9, max_new_tokens=20)
        b = _trace([*base, noop], seed=9, max_new_tokens=20)
        assert a["generated_token_ids"] == b["generated_token_ids"]
        assert [s["logprob"] for s in _token_steps(a)] == pytest.approx(
            [s["logprob"] for s in _token_steps(b)], abs=1e-12
        )
        assert len(b["stage_order"]) == len(a["stage_order"]) + 1

    def test_disabled_processor_equals_absent_processor(self) -> None:
        base = [{"name": "temperature", "value": 1.2}]
        a = _trace(base, seed=4)
        b = _trace([{"name": "top_k", "k": 1, "enabled": False}, *base], seed=4)
        assert a["generated_token_ids"] == b["generated_token_ids"]
        assert a["stage_order"] == b["stage_order"]

    def test_top_k_one_changes_choice_only_when_choice_is_removed(self) -> None:
        # Common random numbers: one noise vector per step independent of configuration,
        # so while the histories stay equal, top_k=1 picks the argmax of the same scores
        # restricted to the raw argmax. The first divergence can only happen where the
        # unfiltered choice was not the raw top-1 token.
        base = [{"name": "temperature", "value": 1.5}]
        for seed in range(6):
            free = _token_steps(_trace(base, seed=seed, max_new_tokens=16))
            pinned = _token_steps(
                _trace([*base, {"name": "top_k", "k": 1}], seed=seed, max_new_tokens=16)
            )
            diverged = False
            for a, b in zip(free, pinned, strict=False):
                # k=1 always selects the raw argmax (rank 1) under a monotone temperature.
                assert b["raw_rank"] == 1
                if a["token_id"] == b["token_id"]:
                    continue
                assert a["raw_rank"] != 1  # the unfiltered pick was removed by top_k
                diverged = True
                break
            if diverged:
                continue
            assert [s["token_id"] for s in free] == [s["token_id"] for s in pinned][: len(free)]

    def test_step_zero_choice_survives_when_still_allowed(self) -> None:
        # Step 0 has an identical history in every configuration, so with the same seed
        # the pick under a restriction equals the unrestricted pick whenever that pick
        # is still inside the restricted support.
        for seed in range(8):
            free = _token_steps(_trace([TEMP], seed=seed, max_new_tokens=1))[0]
            topk = _token_steps(
                _trace([TEMP, {"name": "top_k", "k": 3}], seed=seed, max_new_tokens=1)
            )[0]
            top3 = {c["token_id"] for c in free["raw_top"][:3]}
            if free["token_id"] in top3:
                assert topk["token_id"] == free["token_id"]
            else:
                assert topk["token_id"] in top3


# MARK: - logit_bias effect


class TestLogitBiasEffect:
    def test_negative_bias_removes_greedy_token(self) -> None:
        greedy = [{"name": "temperature", "value": 0}]
        base = _token_steps(_trace(greedy, max_new_tokens=3))[0]
        token = base["token_id"]
        assert base["raw_top"][0]["token_id"] == token  # greedy == raw top-1

        biased = _trace(
            [{"name": "logit_bias", "biases": {str(token): -100.0}}, *greedy], max_new_tokens=3
        )
        first = _token_steps(biased)[0]
        assert first["token_id"] != token
        entry = next(c for c in first["raw_top"] if c["token_id"] == token)
        assert entry["probability"] > 0.01
        assert entry["final_probability"] < 1e-20
        # Greedy collapses the distribution; the bias stage itself is where T drops out.
        bias_stage = next(s for s in first["stages"] if s["name"] == "logit_bias")
        assert token not in [c["token_id"] for c in bias_stage["top"]]
        raw_stage = first["stages"][0]
        assert token in [c["token_id"] for c in raw_stage["top"]]

    def test_positive_bias_promotes_token(self) -> None:
        trace = _trace(
            [{"name": "logit_bias", "biases": {"120": 50.0}}, {"name": "temperature", "value": 0}],
            max_new_tokens=3,
        )
        assert _token_steps(trace)[0]["token_id"] == 120


# MARK: - Grammar traces on the fake backend

BOOL_ENUM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["color", "ok"],
    "properties": {
        "color": {"type": "string", "enum": ["red", "green", "blue"]},
        "ok": {"type": "boolean"},
    },
}
FREE_STRING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answer", "n"],
    "properties": {
        "answer": {"type": "string"},
        "n": {"type": "integer", "minimum": 0, "maximum": 10},
    },
}


def _grammar_procs(schema: dict[str, Any]) -> list[dict[str, Any]]:
    # Bias the closing quote and EOS so free strings terminate within the step budget.
    return [
        {"name": "logit_bias", "biases": {str(QUOTE): 7.0, str(BYTE_EOS): 12.0}},
        {"name": "grammar", "json_schema": schema},
        {"name": "temperature", "value": 1.0},
    ]


class TestGrammarTraces:
    @pytest.mark.parametrize("schema", [BOOL_ENUM_SCHEMA, FREE_STRING_SCHEMA])
    def test_eos_runs_are_valid_json(self, schema: dict[str, Any]) -> None:
        completed = 0
        for seed in range(8):
            trace = _trace(_grammar_procs(schema), seed=seed, max_new_tokens=120)
            _assert_trace_invariants(trace)
            grammar = trace["grammar"]
            assert grammar["dialect"] == GRAMMAR_DIALECT
            assert len(grammar["schema_sha256"]) == 64
            steps = _token_steps(trace)
            counts = grammar["masked_counts"]
            assert len(counts) == len(steps)
            for count, step in zip(counts, steps, strict=True):
                assert isinstance(count, int)
                assert 0 < count < trace["vocab_size"]
                assert count == step["grammar_masked_count"]
                assert step["grammar_allowed_count"] == trace["vocab_size"] - count
                grammar_stage = next(s for s in step["stages"] if s["name"] == "grammar")
                assert grammar_stage["grammar_masked_count"] == count
            assert trace["probe"]["constrained_logits"]["demonstrated"] is True
            if trace["finish_reason"] != "eos":
                assert grammar["valid"] is False  # an unfinished document is never "valid"
                assert grammar["grammar_complete"] is False
                continue
            completed += 1
            assert grammar["valid"] is True
            assert grammar["errors"] == []
            document = json.loads(trace["generated_text"])
            assert validate_json_instance(document, schema) == ()
        assert completed >= 3, "expected several seeds to finish within the step budget"

    def test_bounded_integer_stays_in_range(self) -> None:
        values = set()
        for seed in range(12):
            trace = _trace(_grammar_procs(FREE_STRING_SCHEMA), seed=seed, max_new_tokens=120)
            if trace["finish_reason"] == "eos":
                values.add(json.loads(trace["generated_text"])["n"])
        assert values and all(isinstance(v, int) and 0 <= v <= 10 for v in values)

    def test_grammar_disabled_has_no_grammar_block_and_not_demonstrated(self) -> None:
        trace = _trace([TEMP], max_new_tokens=4)
        assert trace["grammar"] is None
        assert trace["probe"]["constrained_logits"]["demonstrated"] is False
        assert trace["probe"]["raw_logits"]["demonstrated"] is True

        disabled = _trace(
            [{"name": "grammar", "enabled": False, "json_schema": BOOL_ENUM_SCHEMA}, TEMP],
            max_new_tokens=4,
        )
        assert disabled["grammar"] is None
        assert disabled["probe"]["constrained_logits"]["demonstrated"] is False

    def test_first_token_is_forced_open_brace(self) -> None:
        trace = _trace(_grammar_procs(BOOL_ENUM_SCHEMA), seed=0, max_new_tokens=3)
        first = _token_steps(trace)[0]
        assert first["token_text"].startswith("{")
        # Nearly the whole vocabulary is masked before the first byte.
        assert first["grammar_masked_count"] > trace["vocab_size"] - 5

    def test_truncated_grammar_run_is_not_valid(self) -> None:
        trace = _trace(_grammar_procs(BOOL_ENUM_SCHEMA), seed=0, max_new_tokens=2)
        assert trace["finish_reason"] == "length"
        assert trace["grammar"]["valid"] is False
        assert trace["grammar"]["grammar_complete"] is False


# MARK: - Grammar unit tests on a tiny hand-built vocabulary


_MERGES = [b"10", b"true", b'{"', b"ab", b"\xe2\x82", b"\xac"]


def _tiny_vocabulary() -> TokenVocabulary:
    table: list[bytes | None] = [bytes([value]) for value in range(256)]
    table.extend(_MERGES)
    eos = len(table)
    table.append(None)
    return TokenVocabulary(
        token_bytes=tuple(table),
        eos_token_ids=(eos,),
        special_text={eos: "<eos>"},
        source="synthetic:tiny",
    )


TINY = _tiny_vocabulary()
TINY_EOS = TINY.eos_token_ids[0]
MERGE_ID = {raw: 256 + i for i, raw in enumerate(_MERGES)}
WS_IDS = {0x20, 0x09, 0x0A, 0x0D}


def _masker(schema: dict[str, Any]) -> GrammarMasker:
    return GrammarMasker(compile_json_schema(schema), GrammarTokenIndex(TINY))


def _allowed(masker: GrammarMasker, state: Any) -> set[int]:
    return {int(i) for i in np.flatnonzero(masker.allowed_mask(state))}


def _run(masker: GrammarMasker, text: bytes | str) -> Any:
    raw = text.encode("utf-8") if isinstance(text, str) else text
    state = masker.initial_state()
    for byte in raw:
        state = masker.advance(state, byte)
        assert state is not None, f"byte {byte!r} rejected in {raw!r}"
    return state


def _bytes_ids(chars: str) -> set[int]:
    return {ord(c) for c in chars}


INT_OBJECT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["n"],
    "properties": {"n": {"type": "integer", "minimum": 0, "maximum": 10}},
}


class TestGrammarMatcher:
    def test_object_start_allows_only_open_brace_tokens(self) -> None:
        masker = _masker(INT_OBJECT)
        assert _allowed(masker, masker.initial_state()) == {ord("{"), MERGE_ID[b'{"']}

    def test_eos_only_when_document_complete(self) -> None:
        masker = _masker(INT_OBJECT)
        for prefix in ("", "{", '{"n":', '{"n":5'):
            assert TINY_EOS not in _allowed(masker, _run(masker, prefix)), prefix
        done = _run(masker, '{"n":5}')
        assert _allowed(masker, done) == {TINY_EOS}
        assert masker.advance(done, TINY_EOS) is not None
        assert masker.advance(_run(masker, '{"n":'), TINY_EOS) is None

    def test_root_integer_eos_after_number_and_bounds_pruning(self) -> None:
        masker = _masker({"type": "integer", "minimum": 0, "maximum": 10})
        start = _allowed(masker, masker.initial_state())
        assert _bytes_ids("0123456789") <= start
        assert MERGE_ID[b"10"] in start
        assert TINY_EOS not in start
        # After "1" only "0" extends the number (11 > 10); EOS ends the document.
        after_one = _allowed(masker, _run(masker, "1"))
        assert after_one == {ord("0"), TINY_EOS}
        # After "10" nothing may be appended and EOS is legal.
        assert _allowed(masker, _run(masker, "10")) == {TINY_EOS}
        # A leading "0" cannot be extended (no leading zeros).
        assert _allowed(masker, _run(masker, "0")) == {TINY_EOS}
        # 2..9 cannot take a second digit either (>10).
        assert _allowed(masker, _run(masker, "7")) == {TINY_EOS}
        # The merge token "10" is legal as one token and lands in the complete state.
        merged = masker.advance(masker.initial_state(), MERGE_ID[b"10"])
        assert merged is not None
        assert _allowed(masker, merged) == {TINY_EOS}

    def test_integer_after_digit_inside_object_allows_terminators(self) -> None:
        masker = _masker(INT_OBJECT)
        allowed = _allowed(masker, _run(masker, '{"n":1'))
        # "0" extends the number; "}" or whitespace end it; "," is illegal (no more keys).
        assert allowed == {ord("0"), ord("}")} | WS_IDS

    def test_integer_bound_rejects_oversize_prefix(self) -> None:
        masker = _masker(INT_OBJECT)
        state = _run(masker, '{"n":1')
        assert masker.advance(state, ord("1")) is None  # 11
        assert masker.advance(state, ord("0")) is not None  # 10

    def test_string_escapes(self) -> None:
        masker = _masker({"type": "string"})
        inside = _run(masker, '"')
        allowed = _allowed(masker, inside)
        assert QUOTE in allowed and ord("\\") in allowed
        assert ord("a") in allowed and MERGE_ID[b"ab"] in allowed
        assert not allowed & set(range(0x20))  # raw control bytes are illegal
        assert TINY_EOS not in allowed
        after_backslash = _allowed(masker, _run(masker, '"\\'))
        # "t" also admits the merged "true" token (its first byte is a legal escape).
        assert after_backslash == _bytes_ids('"\\/bfnrt') | {ord("u"), MERGE_ID[b"true"]}
        # \u needs exactly four hex digits.
        after_u = _run(masker, '"\\u')
        # merged tokens "10" and "ab" are all-hex too, so they are legal here.
        assert _allowed(masker, after_u) == _bytes_ids("0123456789abcdefABCDEF") | {
            MERGE_ID[b"10"],
            MERGE_ID[b"ab"],
        }
        assert masker.advance(_run(masker, '"\\u00'), ord("g")) is None
        closed = _run(masker, '"\\u0041"')
        assert _allowed(masker, closed) == {TINY_EOS}
        # An escaped quote does not close the string.
        still_open = _run(masker, '"a\\""')
        assert _allowed(masker, still_open) == {TINY_EOS}
        unterminated = _run(masker, '"a\\"')
        assert TINY_EOS not in _allowed(masker, unterminated)

    def test_utf8_continuation_handling(self) -> None:
        masker = _masker({"type": "string"})
        lead = masker.advance(_run(masker, '"'), 0xE2)  # 3-byte lead
        assert lead is not None
        # Only continuation bytes (and the merged continuation tokens) may follow a lead.
        allowed = _allowed(masker, lead)
        assert {i for i in allowed if i < 256} == set(range(0x80, 0xC0))
        assert QUOTE not in allowed and ord("a") not in allowed
        assert MERGE_ID[b"\xac"] in allowed  # 0xAC continuation as a merged token
        # A lone continuation byte or an invalid lead is rejected at string level.
        assert masker.advance(_run(masker, '"'), 0x80) is None
        assert masker.advance(_run(masker, '"'), 0xFF) is None
        assert masker.advance(_run(masker, '"'), 0xC0) is None
        # Full 3-byte sequence via lead+cont merge then final continuation.
        two = masker.advance(_run(masker, '"'), MERGE_ID[b"\xe2\x82"])
        assert two is not None
        assert {i for i in _allowed(masker, two) if i < 256} == set(range(0x80, 0xC0))
        full = masker.advance(two, MERGE_ID[b"\xac"])
        assert full is not None
        assert QUOTE in _allowed(masker, full)
        # Quote before the sequence finishes is illegal.
        assert masker.advance(lead, QUOTE) is None

    def test_closed_object_restricts_keys(self) -> None:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["a"],
            "properties": {"a": {"type": "boolean"}, "bee": {"type": "boolean"}},
        }
        masker = _masker(schema)
        # "}" is illegal while the required key is missing; only a quote opens a key.
        assert _allowed(masker, _run(masker, "{")) == {QUOTE} | WS_IDS
        assert _allowed(masker, _run(masker, '{"')) == {ord("a"), ord("b")}
        assert masker.advance(_run(masker, '{"'), ord("c")) is None
        # Seen keys cannot repeat; the other declared key stays available.
        after_first = _run(masker, '{"a":true,')
        assert _allowed(masker, after_first) == {QUOTE} | WS_IDS
        assert _allowed(masker, _run(masker, '{"a":true,"')) == {ord("b")}
        # Key literals are exact: "be" continues to "bee" and nothing else.
        assert _allowed(masker, _run(masker, '{"a":true,"be')) == {ord("e")}

    def test_closing_brace_needs_required_keys(self) -> None:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["a"],
            "properties": {"a": {"type": "boolean"}},
        }
        masker = _masker(schema)
        assert ord("}") not in _allowed(masker, _run(masker, "{"))
        assert ord("}") in _allowed(masker, _run(masker, '{"a":true'))
        optional = {**schema, "required": []}
        assert ord("}") in _allowed(_masker(optional), _run(_masker(optional), "{"))

    def test_additional_properties_default_true_allows_free_keys(self) -> None:
        schema = {"type": "object", "properties": {"a": {"type": "boolean"}}}
        masker = _masker(schema)
        after_quote = _allowed(masker, _run(masker, '{"'))
        assert ord("z") in after_quote and ord("a") in after_quote
        assert QUOTE in after_quote  # empty key is a syntactically valid free key
        # An unknown key accepts any JSON value.
        state = _run(masker, '{"zed":')
        assert ord("{") in _allowed(masker, state) and ord("[") in _allowed(masker, state)
        # Explicit false closes it.
        closed = _masker({**schema, "additionalProperties": False})
        assert ord("z") not in _allowed(closed, _run(closed, '{"'))

    def test_enum_and_boolean_literals(self) -> None:
        masker = _masker({"type": "boolean"})
        assert _allowed(masker, masker.initial_state()) == {
            ord("t"),
            ord("f"),
            MERGE_ID[b"true"],
        }
        assert _allowed(masker, _run(masker, "tr")) == {ord("u")}
        assert MERGE_ID[b"true"] in _allowed(masker, masker.initial_state())
        enum = _masker({"type": "string", "enum": ["red", "rose", "blue"]})
        assert _allowed(enum, enum.initial_state()) == {QUOTE}
        assert _allowed(enum, _run(enum, '"r')) == {ord("e"), ord("o")}
        assert _allowed(enum, _run(enum, '"re')) == {ord("d")}
        assert _allowed(enum, _run(enum, '"red"')) == {TINY_EOS}

    def test_structural_whitespace_is_bounded(self) -> None:
        masker = _masker(INT_OBJECT)
        state: Any = _run(masker, "{")
        count = 0
        while True:
            nxt = masker.advance(state, 0x20)
            if nxt is None:
                break
            state, count = nxt, count + 1
            assert count < 1000
        assert 0 < count <= 24

    def test_matcher_feed_bytes_rejects_and_accepts_document(self) -> None:
        matcher = JsonGrammarMatcher(compile_json_schema(INT_OBJECT))
        state = matcher.initial_state()
        assert matcher.feed_bytes(state, b'{"n":3}') is not None
        assert matcher.feed_bytes(state, b'{"n":30}') is None
        assert matcher.feed_bytes(state, b'{"m":3}') is None
        assert matcher.feed_bytes(state, b"[]") is None
        assert matcher.accepts_eof(matcher.feed_bytes(state, b'{"n":3}'))  # type: ignore[arg-type]
        assert not matcher.accepts_eof(matcher.feed_bytes(state, b'{"n":3')) # type: ignore[arg-type]

    def test_array_of_integers(self) -> None:
        items = {"type": "integer", "minimum": 0, "maximum": 9}
        masker = _masker({"type": "array", "items": items})
        assert _allowed(masker, masker.initial_state()) == {ord("[")}
        after_open = _allowed(masker, _run(masker, "["))
        assert ord("]") in after_open and _bytes_ids("0123456789") <= after_open
        assert _allowed(masker, _run(masker, "[3")) == {ord(","), ord("]")} | WS_IDS
        assert _allowed(masker, _run(masker, "[3]")) == {TINY_EOS}


class TestUnsupportedGrammar:
    @pytest.mark.parametrize(
        "schema",
        [
            {"type": "string", "pattern": "^a+$"},
            {"type": "object", "properties": {"a": {"type": "string", "format": "email"}}},
            {"anyOf": [{"type": "string"}, {"type": "integer"}]},
            {"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}}},
            {"type": "string", "minLength": 2},
            {"type": "null"},
            {"type": "integer", "minimum": 5, "maximum": 1},
            {"type": "string", "enum": [1, 2]},
        ],
    )
    def test_fails_closed(self, schema: dict[str, Any]) -> None:
        with pytest.raises(UnsupportedGrammarConstructError):
            compile_json_schema(schema)

    def test_non_object_schema_fails_closed(self) -> None:
        with pytest.raises(UnsupportedGrammarConstructError):
            compile_json_schema(["type", "string"])

    def test_session_rejects_grammar_without_eos(self) -> None:
        # A vocabulary with no EOS id cannot terminate a grammar run: fail closed.
        from pip_workbenches.decoder.mlx_decoder import run_reference_decoder_trace

        no_eos = TokenVocabulary(token_bytes=TINY.token_bytes, eos_token_ids=())
        request = _request(_grammar_procs(INT_OBJECT)[1:2], max_new_tokens=2)
        with pytest.raises(DecoderConfigurationError):
            run_reference_decoder_trace(
                lambda history: np.zeros(no_eos.size), no_eos, [1], request, model_id="x"
            )

    def test_grammar_schema_hash_is_stable_and_order_independent(self) -> None:
        a = compile_json_schema({"type": "string", "enum": ["x"]})
        b = compile_json_schema({"enum": ["x"], "type": "string"})
        assert a.schema_sha256 == b.schema_sha256


# MARK: - Stage unit tests

LOGP = np.log(np.array([0.5, 0.3, 0.15, 0.05]))


def _finite_ids(x: np.ndarray) -> list[int]:
    return [int(i) for i in np.flatnonzero(np.isfinite(x))]


class TestStages:
    def test_temperature_zero_is_single_argmax(self) -> None:
        out = stage_temperature(np.array([1.0, 3.0, 2.0, -1.0]), 0.0)
        assert _finite_ids(out) == [1]
        assert out[1] == 3.0

    def test_temperature_zero_ties_pick_lowest_id(self) -> None:
        out = stage_temperature(np.array([1.0, 3.0, 3.0, 3.0]), 0.0)
        assert _finite_ids(out) == [1]

    def test_temperature_scales(self) -> None:
        out = stage_temperature(np.array([2.0, -4.0, 0.0]), 2.0)
        assert out.tolist() == [1.0, -2.0, 0.0]

    def test_temperature_ignores_already_masked(self) -> None:
        out = stage_temperature(np.array([NEG_INF, 1.0, 2.0]), 0.0)
        assert _finite_ids(out) == [2]

    def test_top_k_keeps_k_highest(self) -> None:
        out = stage_top_k(np.array([1.0, 5.0, 3.0, 4.0]), 2)
        assert _finite_ids(out) == [1, 3]
        assert out[1] == 5.0 and out[3] == 4.0

    def test_top_k_ties_and_oversize(self) -> None:
        assert _finite_ids(stage_top_k(np.array([2.0, 2.0, 2.0]), 1)) == [0]
        assert _finite_ids(stage_top_k(np.array([2.0, 2.0, 2.0]), 2)) == [0, 1]
        x = np.array([1.0, NEG_INF, 3.0])
        assert stage_top_k(x, 5).tolist() == x.tolist()

    def test_top_k_counts_only_finite(self) -> None:
        out = stage_top_k(np.array([NEG_INF, 4.0, 3.0, 2.0]), 2)
        assert _finite_ids(out) == [1, 2]

    def test_top_p_nucleus(self) -> None:
        assert _finite_ids(stage_top_p(LOGP, 0.7)) == [0, 1]  # 0.5 + 0.3 >= 0.7
        assert _finite_ids(stage_top_p(LOGP, 0.5)) == [0]  # first token already covers 0.5
        assert _finite_ids(stage_top_p(LOGP, 0.8)) == [0, 1]
        assert _finite_ids(stage_top_p(LOGP, 0.81)) == [0, 1, 2]
        assert _finite_ids(stage_top_p(LOGP, 1.0)) == [0, 1, 2, 3]

    def test_top_p_always_keeps_at_least_one(self) -> None:
        assert _finite_ids(stage_top_p(LOGP, 1e-9)) == [0]

    def test_min_p_threshold_relative_to_max(self) -> None:
        assert _finite_ids(stage_min_p(LOGP, 0.5)) == [0, 1]  # threshold 0.25
        assert _finite_ids(stage_min_p(LOGP, 0.15)) == [0, 1, 2]  # threshold 0.075
        assert _finite_ids(stage_min_p(LOGP, 0.0)) == [0, 1, 2, 3]
        assert _finite_ids(stage_min_p(LOGP, 1.0)) == [0]

    def test_typical_p_keeps_most_typical_tokens(self) -> None:
        # probs 0.4/0.3/0.3: the top token is the *least* typical (entropy ~1.09 nats,
        # surprisal 0.92 vs 1.20), so a 0.5 mass keeps the two 0.3 tokens, not the top-1.
        logp = np.log(np.array([0.4, 0.3, 0.3]))
        assert _finite_ids(stage_typical_p(logp, 0.5)) == [1, 2]
        assert _finite_ids(stage_typical_p(logp, 1.0)) == [0, 1, 2]

    def test_typical_p_peaked_distribution(self) -> None:
        logp = np.log(np.array([0.7, 0.2, 0.1]))
        # order by |surprisal - H|: 0 (0.445) < 1 (0.808) < 2 (1.501); cumulative 0.7/0.9/1.0.
        assert _finite_ids(stage_typical_p(logp, 0.8)) == [0, 1]
        assert _finite_ids(stage_typical_p(logp, 0.7)) == [0]

    def test_repetition_penalty_divides_positive_multiplies_negative(self) -> None:
        out = stage_repetition_penalty(np.array([2.0, -1.0, 3.0, 4.0]), [0, 1], 2.0, 8)
        assert out.tolist() == [1.0, -2.0, 3.0, 4.0]

    def test_repetition_penalty_context_window(self) -> None:
        x = np.array([2.0, -1.0, 3.0])
        out = stage_repetition_penalty(x, [0, 1, 2], 2.0, 1)
        assert out.tolist() == [2.0, -1.0, 1.5]
        assert stage_repetition_penalty(x, [0, 1], 1.0, 8).tolist() == x.tolist()
        assert stage_repetition_penalty(x, [], 2.0, 8).tolist() == x.tolist()

    def test_repetition_penalty_counts_each_token_once(self) -> None:
        out = stage_repetition_penalty(np.array([4.0, 1.0]), [0, 0, 0], 2.0, 8)
        assert out.tolist() == [2.0, 1.0]

    def test_frequency_penalty_is_additive_per_occurrence(self) -> None:
        out = stage_frequency_penalty(np.zeros(4), [1, 1, 2], 0.5, 8)
        assert out.tolist() == [0.0, -1.0, -0.5, 0.0]

    def test_frequency_penalty_window_and_noops(self) -> None:
        assert stage_frequency_penalty(np.zeros(4), [1, 1, 2], 0.5, 2).tolist() == [
            0.0,
            -0.5,
            -0.5,
            0.0,
        ]
        x = np.array([1.0, 2.0])
        assert stage_frequency_penalty(x, [0], 0.0, 4).tolist() == x.tolist()
        assert stage_frequency_penalty(x, [], 0.5, 4).tolist() == x.tolist()
        # negative penalty rewards repetition
        assert stage_frequency_penalty(np.zeros(2), [1], -0.5, 4).tolist() == [0.0, 0.5]

    def test_logit_bias_adds_without_mutating(self) -> None:
        x = np.array([0.0, 1.0, 2.0, 3.0])
        out = stage_logit_bias(x, {1: -100.0, 3: 2.5})
        assert out.tolist() == [0.0, -99.0, 2.0, 5.5]
        assert x.tolist() == [0.0, 1.0, 2.0, 3.0]
        assert stage_logit_bias(x, {}).tolist() == x.tolist()

    def test_logit_bias_out_of_range_raises(self) -> None:
        with pytest.raises(DecoderConfigurationError):
            stage_logit_bias(np.zeros(3), {3: 1.0})

    def test_stages_do_not_mutate_input(self) -> None:
        x = np.array([0.3, 1.2, -0.4, 2.2])
        before = x.copy()
        stage_temperature(x, 0.5)
        stage_top_k(x, 2)
        stage_top_p(x, 0.5)
        stage_min_p(x, 0.5)
        stage_typical_p(x, 0.5)
        stage_repetition_penalty(x, [0, 1], 2.0, 4)
        stage_frequency_penalty(x, [0, 1], 0.5, 4)
        assert x.tolist() == before.tolist()


# MARK: - ProcessorSpec / request validation


class TestProcessorSpecValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"name": "temperature", "value": -0.1},
            {"name": "temperature", "value": 10.5},
            {"name": "temperature", "value": float("nan")},
            {"name": "top_k", "k": 0},
            {"name": "top_k", "k": 1_000_001},
            {"name": "top_p", "p": 0.0},
            {"name": "top_p", "p": 1.5},
            {"name": "typical_p", "p": 0.0},
            {"name": "min_p", "p": -0.01},
            {"name": "min_p", "p": 1.01},
            {"name": "repetition_penalty", "penalty": 0.5},
            {"name": "repetition_penalty", "penalty": 11.0},
            {"name": "repetition_penalty", "context_size": 0},
            {"name": "frequency_penalty", "penalty": 2.5},
            {"name": "frequency_penalty", "penalty": -2.5},
            {"name": "frequency_penalty", "context_size": 9000},
            {"name": "logit_bias", "biases": {-1: 1.0}},
            {"name": "logit_bias", "biases": {1: 5000.0}},
            {"name": "logit_bias", "biases": {1: float("inf")}},
        ],
    )
    def test_out_of_range_parameters(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            ProcessorSpec(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"name": "temperature", "k": 3},
            {"name": "top_k", "p": 0.5},
            {"name": "top_p", "k": 2},
            {"name": "top_p", "value": 0.5},
            {"name": "logit_bias", "k": 1},
            {"name": "repetition_penalty", "biases": {1: 1.0}},
            {"name": "temperature", "json_schema": {"type": "string"}},
            {"name": "min_p", "penalty": 1.0},
        ],
    )
    def test_wrong_parameter_for_name(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValidationError, match="does not accept parameter"):
            ProcessorSpec(**kwargs)

    def test_unknown_name_and_extra_field(self) -> None:
        with pytest.raises(ValidationError):
            ProcessorSpec(name="nucleus")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ProcessorSpec(name="top_k", mystery=1)  # type: ignore[call-arg]

    def test_enabled_grammar_requires_schema(self) -> None:
        with pytest.raises(ValidationError, match="requires json_schema"):
            ProcessorSpec(name="grammar")
        with pytest.raises(ValidationError, match="requires json_schema"):
            ProcessorSpec(name="grammar", enabled=True)
        disabled = ProcessorSpec(name="grammar", enabled=False)
        assert disabled.json_schema is None
        assert ProcessorSpec(name="grammar", json_schema={"type": "string"}).enabled

    def test_effective_params_and_echo_defaults(self) -> None:
        assert ProcessorSpec(name="temperature").effective_params() == {"value": 0.7}
        assert ProcessorSpec(name="top_k", k=7).effective_params() == {"k": 7}
        echo = ProcessorSpec(name="logit_bias", biases={3: 1.0, 1: -2.0}).echo()
        assert echo == {
            "name": "logit_bias",
            "enabled": True,
            "params": {"biases": {"1": -2.0, "3": 1.0}},
        }
        assert ProcessorSpec(name="repetition_penalty", enabled=False).echo()["params"] == {
            "penalty": 1.1,
            "context_size": 64,
        }

    def test_request_validation(self) -> None:
        with pytest.raises(ValidationError, match="exactly one"):
            DecoderTraceRequest.model_validate({})
        with pytest.raises(ValidationError, match="exactly one"):
            DecoderTraceRequest.model_validate({"prompt": " "})
        with pytest.raises(ValidationError, match="exactly one"):
            DecoderTraceRequest.model_validate(
                {"prompt": "a", "messages": [{"role": "user", "content": "b"}]}
            )
        with pytest.raises(ValidationError, match="duplicated"):
            DecoderTraceRequest.model_validate(
                {"prompt": "a", "processors": [{"name": "top_p"}, {"name": "top_p"}]}
            )
        with pytest.raises(ValidationError):
            DecoderTraceRequest.model_validate({"prompt": "a", "max_new_tokens": 0})
        with pytest.raises(ValidationError):
            DecoderTraceRequest.model_validate({"prompt": "a", "seed": -1})
        with pytest.raises(ValidationError):
            DecoderTraceRequest.model_validate({"prompt": "a", "top_k_trace": 11})

    def test_chat_messages_rendering(self) -> None:
        request = DecoderTraceRequest.model_validate({"prompt": "hi", "system_prompt": "sys"})
        assert request.chat_messages() == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]


# MARK: - Probe


class TestProbe:
    def test_unsupported_capabilities_are_honest(self) -> None:
        trace = _trace([TEMP], max_new_tokens=3)
        probe = trace["probe"]
        assert probe["backend"] == "fake"
        for key in ("kv_cache_edit", "speculative_draft_verify"):
            assert probe[key]["supported"] is False
            assert probe[key]["demonstrated"] is False
            assert probe[key]["reason"].strip()
        assert probe["raw_logits"]["supported"] is True
        assert probe["token_logprobs"]["demonstrated"] is True
        assert probe["raw_logits"]["demonstrated"] is True

    def test_constrained_logits_demonstrated_only_with_grammar(self) -> None:
        plain = _trace([TEMP], max_new_tokens=2)["probe"]
        assert plain["constrained_logits"]["supported"] is True
        assert plain["constrained_logits"]["demonstrated"] is False
        grammar = _trace(_grammar_procs(BOOL_ENUM_SCHEMA), max_new_tokens=2)["probe"]
        assert grammar["constrained_logits"]["demonstrated"] is True

    def test_decoder_probe_unit(self) -> None:
        idle = decoder_probe(
            backend="mlx", raw_logits_demonstrated=False, grammar_demonstrated=False
        )
        assert idle["raw_logits"]["demonstrated"] is False
        assert idle["token_logprobs"]["demonstrated"] is False
        assert idle["constrained_logits"]["demonstrated"] is False
        assert idle["kv_cache_trimmable"] is None
        withcache = decoder_probe(
            backend="mlx",
            raw_logits_demonstrated=True,
            grammar_demonstrated=True,
            cache_classes=["KVCache"],
            cache_trimmable=True,
            draft_model_loaded=True,
        )
        assert "KVCache" in withcache["kv_cache_edit"]["reason"]
        assert "trimmable" in withcache["kv_cache_edit"]["reason"]
        assert withcache["speculative_draft_verify"]["supported"] is False
        assert withcache["speculative_draft_verify"]["reason"].strip()
        assert withcache["cache_classes"] == ["KVCache"]
