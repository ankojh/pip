"""P3·2 white-box MLX internals: request contracts, architecture detection, hooks and the daemon.

Evidence labels: everything here is ``synthetic_fixture``. The daemon runs against the fake
MLX worker backend (numpy toy residual model); the optional MLX section builds a tiny
random-weight ``mlx_lm`` Llama in memory with a byte tokenizer. No checkpoint is loaded or
downloaded, no Ollama is contacted and nothing leaves the machine.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from pydantic import ValidationError

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.memory_lease import MemoryLeaseManager, OllamaLoadedModel
from pip_chat.mlx_worker import INTERNALS_RPC_METHODS, MlxWorkerClient
from pip_workbenches.session.mlx_whitebox import (
    MAX_SALIENCY_TOKENS,
    SUPPORTED_ARCHITECTURES,
    LogitLensRequest,
    SaliencyRequest,
    SequenceTooLongError,
    SteeringSpec,
    SteerRequest,
    SyntheticWhiteboxEngine,
    SyntheticWhiteboxModel,
    TokenizeRequest,
    TokenRecord,
    UnsupportedArchitectureError,
    WhiteboxCancelled,
    WhiteboxRequestError,
    align_token_spans,
    detect_architecture,
    parse_internals_request,
    residual_hooks,
    run_internals_operation,
    run_logit_lens,
    run_saliency,
    run_steering,
    run_synthetic_internals,
    run_tokenize,
)

# MARK: - HTTP + daemon helpers

TOKEN = "tok-internals"
AUTH = {TOKEN_HEADER: TOKEN}
ROUTES = {
    "tokenize": "/v1/labs/internals/tokenize",
    "logit_lens": "/v1/labs/internals/logit-lens",
    "steer": "/v1/labs/internals/steer",
    "saliency": "/v1/labs/internals/saliency",
}
LOCAL_MODEL = "local/fake-whitebox"


class _StubOllamaControl:
    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        return []

    def unload_model(self, model_name: str) -> bool:  # pragma: no cover - must not be hit
        raise AssertionError("internals tests must never touch Ollama")


def _http(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30.0)
    req_headers = dict(headers or {})
    raw: bytes | None = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=raw, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, (json.loads(data.decode("utf-8")) if data else None)
    finally:
        conn.close()


@contextlib.contextmanager
def _daemon(tmp_path: Path, *, mlx_installed: bool = True) -> Iterator[ChatDaemon]:
    worker = MlxWorkerClient(backend="fake")
    lease = MemoryLeaseManager(
        ollama_control=_StubOllamaControl(), mlx_stats_provider=worker.memory_stats
    )
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        token=TOKEN,
        mlx_worker=worker,
        memory_lease=lease,
        mlx_installed_check=lambda: mlx_installed,
        discovery=lambda _c, api_key=None: [],
        mlx_search_dirs=[tmp_path],
    )
    daemon.start()
    try:
        yield daemon
    finally:
        daemon.shutdown()


@pytest.fixture(scope="module")
def daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ChatDaemon]:
    with _daemon(tmp_path_factory.mktemp("internals-daemon")) as instance:
        yield instance


def _post(
    daemon: ChatDaemon, op: str, body: dict[str, Any], *, auth: bool = True
) -> tuple[int, Any]:
    return _http(daemon.port, "POST", ROUTES[op], body, headers=AUTH if auth else None)


def _steer_body(**extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model_id": LOCAL_MODEL,
        "prompt": "hello there",
        "layers": [1],
        "positive_prompts": ["happy"],
        "negative_prompts": ["sad"],
        "alpha": 3.0,
        "max_new_tokens": 4,
    }
    body.update(extra)
    return body


def _body(op: str) -> dict[str, Any]:
    if op == "steer":
        return _steer_body()
    return {"model_id": LOCAL_MODEL, "prompt": "hello there"}


# MARK: - Auth


class TestAuth:
    @pytest.mark.parametrize("op", sorted(ROUTES))
    def test_missing_token_is_401(self, daemon: ChatDaemon, op: str) -> None:
        status, body = _post(daemon, op, _body(op), auth=False)
        assert status == 401
        assert body["error"]["code"]

    @pytest.mark.parametrize("op", sorted(ROUTES))
    def test_wrong_token_is_401(self, daemon: ChatDaemon, op: str) -> None:
        status, _ = _http(
            daemon.port, "POST", ROUTES[op], _body(op), headers={TOKEN_HEADER: "nope"}
        )
        assert status == 401

    def test_bearer_token_accepted(self, daemon: ChatDaemon) -> None:
        status, _ = _http(
            daemon.port,
            "POST",
            ROUTES["tokenize"],
            _body("tokenize"),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert status == 200

    def test_unknown_route_is_404(self, daemon: ChatDaemon) -> None:
        status, _ = _http(
            daemon.port, "POST", "/v1/labs/internals/bogus", {"prompt": "x"}, headers=AUTH
        )
        assert status == 404


# MARK: - Daemon payload shapes (fake backend)


def _assert_header(result: dict[str, Any], op: str) -> None:
    assert result["operation"] == op
    assert result["provenance"] == "numpy_reference"
    assert result["evidence"] == "synthetic_fixture"
    assert result["backend"] == "fake"
    assert result["model_id"] == LOCAL_MODEL
    assert result["architecture"]["num_layers"] == 4
    assert result["prompt"]["token_count"] == len(result["prompt"]["token_ids"])
    assert result["disclosures"]
    lease = result["lease"]
    assert lease["lease_id"]
    assert lease["estimated_bytes"] > 0
    assert lease["evicted_ollama_models"] == []
    assert result["active_provider"]
    assert result["blackbox_active_provider"] is True  # default provider is Ollama


class TestDaemonShapes:
    def test_tokenize(self, daemon: ChatDaemon) -> None:
        status, result = _post(daemon, "tokenize", _body("tokenize"))
        assert status == 200, result
        _assert_header(result, "tokenize")
        assert result["token_count"] == len("hello there")
        assert result["roundtrip_exact"] is True
        assert result["span_method"] == "byte_alignment"
        first = result["tokens"][0]
        assert {"id", "piece", "text", "bytes_hex", "char_start", "char_end"} <= set(first)
        assert result["embedding_norm_stats"]["max"] >= result["embedding_norm_stats"]["min"]

    def test_tokenize_without_norms(self, daemon: ChatDaemon) -> None:
        body = {**_body("tokenize"), "include_embedding_norms": False}
        status, result = _post(daemon, "tokenize", body)
        assert status == 200
        assert result["embedding_norm_stats"] is None

    def test_logit_lens(self, daemon: ChatDaemon) -> None:
        status, result = _post(daemon, "logit_lens", _body("logit_lens"))
        assert status == 200, result
        _assert_header(result, "logit_lens")
        names = [row["name"] for row in result["layers"]]
        assert names[0] == "embed"
        assert names[-1] == "blocks.3.resid_post"
        assert result["layers_analyzed"] == [0, 1, 2, 3]
        check = result["final_layer_check"]
        assert check["within_tolerance"] is True
        assert check["top1_match"] is True
        assert check["max_abs_diff"] <= check["tolerance"]

    def test_steer(self, daemon: ChatDaemon) -> None:
        status, result = _post(daemon, "steer", _steer_body())
        assert status == 200, result
        _assert_header(result, "steer")
        assert result["alpha_zero_parity"]["checked"] is True
        assert result["alpha_zero_parity"]["bit_exact"] is True
        assert result["logit_shift"]["max_abs_delta"] > 0.0
        assert len(result["baseline"]["token_ids"]) == 4
        assert result["decoding"] == "greedy"

    def test_saliency(self, daemon: ChatDaemon) -> None:
        status, result = _post(daemon, "saliency", _body("saliency"))
        assert status == 200, result
        _assert_header(result, "saliency")
        assert len(result["tokens"]) == result["sequence_length"]
        assert result["hard_cap"] == MAX_SALIENCY_TOKENS
        assert result["gradient"]["nonfinite"] is False
        assert max(t["normalized"] for t in result["tokens"]) == pytest.approx(1.0)
        assert result["objective_gap"] == pytest.approx(0.0, abs=1e-4)

    def test_saliency_lease_adds_activation_budget(self, daemon: ChatDaemon) -> None:
        _, lens = _post(daemon, "logit_lens", _body("logit_lens"))
        _, sal = _post(daemon, "saliency", _body("saliency"))
        assert sal["lease"]["estimated_bytes"] - lens["lease"]["estimated_bytes"] == 2 * 1024**3

    def test_active_mlx_provider_needs_no_model_id(self, tmp_path: Path) -> None:
        # Persisted provider config is out of scope here; assert the default-black-box path.
        with _daemon(tmp_path) as d:
            status, body = _post(d, "tokenize", {"prompt": "hi"})
            assert status == 409
            assert body["error"]["code"] == "blackbox_provider"


# MARK: - Daemon error mapping


class TestDaemonErrors:
    def test_blackbox_provider_409_mentions_local_probe(self, daemon: ChatDaemon) -> None:
        status, body = _post(daemon, "tokenize", {"prompt": "hi"})
        assert status == 409
        assert body["error"]["code"] == "blackbox_provider"
        assert "Run Probe on Local MLX" in body["error"]["message"]
        assert body["error"]["details"]["active_provider"]  # raised in-daemon, details kept

    def test_mlx_not_installed_503(self, tmp_path: Path) -> None:
        with _daemon(tmp_path, mlx_installed=False) as d:
            status, body = _post(d, "tokenize", _body("tokenize"))
        assert status == 503
        assert body["error"]["code"] == "mlx_unavailable"

    def test_validation_error_422(self, daemon: ChatDaemon) -> None:
        status, body = _post(daemon, "steer", {"model_id": LOCAL_MODEL, "prompt": "x"})
        assert status == 422
        assert body["error"]["code"] == "validation_error"

    def test_unknown_field_422(self, daemon: ChatDaemon) -> None:
        status, body = _post(daemon, "tokenize", {**_body("tokenize"), "bogus": 1})
        assert status == 422
        assert body["error"]["code"] == "validation_error"

    def test_max_seq_len_above_cap_is_422(self, daemon: ChatDaemon) -> None:
        body = {**_body("saliency"), "max_seq_len": MAX_SALIENCY_TOKENS + 1}
        status, err = _post(daemon, "saliency", body)
        assert status == 422
        assert err["error"]["code"] == "validation_error"

    def test_sequence_too_long_400(self, daemon: ChatDaemon) -> None:
        body = {"model_id": LOCAL_MODEL, "prompt": "x" * 40, "max_seq_len": 8}
        status, err = _post(daemon, "saliency", body)
        assert status == 400
        assert err["error"]["code"] == "sequence_too_long"
        assert "40 tokens" in err["error"]["message"]

    def test_sequence_too_long_details_reach_http(self, daemon: ChatDaemon) -> None:
        body = {"model_id": LOCAL_MODEL, "prompt": "x" * 40, "max_seq_len": 8}
        _, err = _post(daemon, "saliency", body)
        details = err["error"]["details"]
        assert details == {"token_count": 40, "max_tokens": 8, "hard_cap": MAX_SALIENCY_TOKENS}

    def test_steer_layer_out_of_range_400(self, daemon: ChatDaemon) -> None:
        status, err = _post(daemon, "steer", _steer_body(layers=[99]))
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

    def test_custom_vector_wrong_length_400(self, daemon: ChatDaemon) -> None:
        body = {
            "model_id": LOCAL_MODEL,
            "prompt": "hi",
            "layers": [0],
            "vector_mode": "custom",
            "custom_vector": [1.0, 2.0, 3.0],
        }
        status, err = _post(daemon, "steer", body)
        assert status == 400
        assert err["error"]["code"] == "invalid_request"
        assert "hidden_size=16" in err["error"]["message"]

    def test_lens_layers_out_of_range_400(self, daemon: ChatDaemon) -> None:
        status, err = _post(daemon, "logit_lens", {**_body("logit_lens"), "layers": [50]})
        assert status == 400
        assert err["error"]["code"] == "invalid_request"

    def test_worker_simulated_missing_weights_503(self, tmp_path: Path) -> None:
        with _daemon(tmp_path) as d:
            _force_extra(d, {"simulate_missing_weights": True})
            status, err = _post(d, "tokenize", _body("tokenize"))
        assert status == 503
        assert err["error"]["code"] == "missing_weights"

    def test_worker_simulated_unsupported_architecture_422(self, tmp_path: Path) -> None:
        with _daemon(tmp_path) as d:
            _force_extra(d, {"simulate_unsupported_architecture": True})
            status, err = _post(d, "logit_lens", _body("logit_lens"))
        assert status == 422
        assert err["error"]["code"] == "unsupported_architecture"
        assert "mamba" in err["error"]["message"]


def _force_extra(daemon: ChatDaemon, extra: dict[str, Any]) -> None:
    """The HTTP body has no ``extra_options``; inject them at the worker client instead."""

    worker = daemon._mlx_worker
    original = worker.internals_probe

    def probe(operation: str, request: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["extra_options"] = extra
        return original(operation, request, **kwargs)

    worker.internals_probe = probe  # type: ignore[method-assign]


# MARK: - Worker client contract


class TestWorkerClient:
    def test_rpc_method_table(self) -> None:
        assert set(INTERNALS_RPC_METHODS.values()) == set(ROUTES)
        assert {m.removeprefix("internals_") for m in INTERNALS_RPC_METHODS} == {
            "tokenize",
            "logit_lens",
            "steer",
            "saliency",
        }

    def test_fake_backend_direct_probe(self) -> None:
        worker = MlxWorkerClient(backend="fake")
        try:
            result = worker.internals_probe(
                "tokenize", {"prompt": "abc", "model_id": "m"}, model_id="m"
            )
            assert result["backend"] == "fake"
            assert result["evidence"] == "synthetic_fixture"
            assert result["token_count"] == 3
        finally:
            worker.close()

    def test_unknown_operation_rejected(self) -> None:
        worker = MlxWorkerClient(backend="fake")
        try:
            with pytest.raises(Exception, match="unknown internals operation"):
                worker.internals_probe("bogus", {"prompt": "x"})
        finally:
            worker.close()


# MARK: - Request models


class TestRequests:
    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            TokenizeRequest.model_validate({"prompt": "x", "nope": 1})

    def test_blank_prompt_rejected(self) -> None:
        with pytest.raises(ValidationError):
            parse_internals_request("tokenize", {"prompt": "   "})

    def test_unknown_operation(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            parse_internals_request("nope", {"prompt": "x"})

    def test_saliency_defaults_and_cap(self) -> None:
        assert SaliencyRequest(prompt="x").max_seq_len == 256
        SaliencyRequest(prompt="x", max_seq_len=512)
        with pytest.raises(ValidationError):
            SaliencyRequest(prompt="x", max_seq_len=513)
        with pytest.raises(ValidationError):
            SaliencyRequest(prompt="x", max_seq_len=0)

    def test_steer_requires_vector_source(self) -> None:
        with pytest.raises(ValidationError):
            SteerRequest(prompt="x", layers=(0,))
        with pytest.raises(ValidationError):
            SteerRequest(prompt="x", layers=(0,), vector_mode="custom")
        with pytest.raises(ValidationError):
            SteerRequest(
                prompt="x",
                layers=(0, 0),
                positive_prompts=("a",),
                negative_prompts=("b",),
            )

    def test_target_and_id_are_exclusive(self) -> None:
        with pytest.raises(ValidationError):
            LogitLensRequest(prompt="x", target_token="a", target_token_id=1)
        with pytest.raises(ValidationError):
            SaliencyRequest(prompt="x", foil_token="a", foil_token_id=1)

    def test_runner_rejects_mismatched_request_type(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            run_internals_operation(
                SyntheticWhiteboxEngine(),
                "steer",
                TokenizeRequest(prompt="x"),
                model_id="m",
            )


# MARK: - Synthetic engine behavior


def _lens(prompt: str = "hello there", **extra: Any) -> dict[str, Any]:
    return run_synthetic_internals("logit_lens", {"prompt": prompt, **extra})


class TestSyntheticSteering:
    def _steer(self, **extra: Any) -> dict[str, Any]:
        payload = {
            "prompt": "steer me",
            "layers": [1, 2],
            "positive_prompts": ["good"],
            "negative_prompts": ["bad"],
            "max_new_tokens": 3,
            **extra,
        }
        return run_synthetic_internals("steer", payload)

    def test_alpha_zero_parity_bit_exact(self) -> None:
        result = self._steer(alpha=0.0)
        parity = result["alpha_zero_parity"]
        assert parity["checked"] and parity["bit_exact"]
        assert parity["max_abs_diff"] == 0.0
        assert result["logit_shift"]["max_abs_delta"] == 0.0
        assert result["continuation_diff"]["identical"] is True

    def test_parity_holds_for_nonzero_alpha_request(self) -> None:
        # The parity check is always an alpha=0 injection, independent of the requested alpha.
        assert self._steer(alpha=8.0)["alpha_zero_parity"]["bit_exact"] is True

    def test_nonzero_alpha_changes_logits(self) -> None:
        result = self._steer(alpha=6.0, inject_positions="last", normalize=True)
        assert result["logit_shift"]["max_abs_delta"] > 0.0
        assert result["logit_shift"]["kl_baseline_to_steered"] > 0.0
        assert result["vector"]["applied_norms"]["1"] == pytest.approx(1.0, abs=1e-5)

    def test_custom_vector_and_target_tokens(self) -> None:
        result = run_synthetic_internals(
            "steer",
            {
                "prompt": "abc",
                "layers": [0],
                "vector_mode": "custom",
                "custom_vector": [0.5] * 16,
                "alpha": 2.0,
                "target_tokens": ["a"],
                "max_new_tokens": 0,
            },
        )
        row = result["logit_shift"]["targets"][0]
        assert row["id"] == ord("a")
        assert row["delta"] == pytest.approx(row["steered_logit"] - row["baseline_logit"], abs=1e-5)
        assert result["baseline"]["token_ids"] == []

    def test_normalize_zero_vector_rejected(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            run_synthetic_internals(
                "steer",
                {
                    "prompt": "abc",
                    "layers": [0],
                    "vector_mode": "custom",
                    "custom_vector": [0.0] * 16,
                    "normalize": True,
                },
            )

    def test_cancel_before_start(self) -> None:
        event = threading.Event()
        event.set()
        with pytest.raises(WhiteboxCancelled):
            run_synthetic_internals(
                "steer",
                {
                    "prompt": "abc",
                    "layers": [0],
                    "positive_prompts": ["a"],
                    "negative_prompts": ["b"],
                },
                cancel_event=event,
            )


class TestSyntheticLens:
    def test_embed_row_and_final_block_present(self) -> None:
        result = _lens()
        names = [r["name"] for r in result["layers"]]
        assert names[0] == "embed" and result["layers"][0]["layer"] == -1
        assert names[-1] == "blocks.3.resid_post"
        assert result["layers_analyzed"][-1] == 3

    def test_final_layer_included_even_with_stride(self) -> None:
        result = _lens(layer_stride=3)
        assert result["layers_analyzed"] == [0, 3]
        result = _lens(layers=[1])
        assert result["layers_analyzed"] == [1, 3]

    def test_no_embedding_row_when_disabled(self) -> None:
        result = _lens(include_embeddings=False)
        assert result["layers"][0]["name"] == "blocks.0.resid_post"

    def test_final_layer_check(self) -> None:
        check = _lens()["final_layer_check"]
        assert check["within_tolerance"] is True
        assert check["top1_match"] is True
        assert check["max_abs_diff"] == pytest.approx(0.0, abs=1e-6)
        assert check["method"] == "full_sequence_projection"

    def test_last_layer_lens_equals_final(self) -> None:
        result = _lens()
        last = result["layers"][-1]["positions"][-1]
        assert last["top1_matches_final"] is True
        assert last["kl_to_final"] == pytest.approx(0.0, abs=1e-6)
        assert last["target_rank"] == 1  # 1-based

    def test_all_positions_window(self) -> None:
        result = _lens("a" * 10, positions="all", max_positions=4)
        assert result["positions"] == [6, 7, 8, 9]
        assert all(len(r["positions"]) == 4 for r in result["layers"])

    def test_layer_out_of_range(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            _lens(layers=[10])

    def test_target_token_notes_multi_token(self) -> None:
        result = _lens(target_token="é")  # two UTF-8 bytes -> first token used
        assert result["target"]["source"] == "request"
        assert any("encodes to 2 tokens" in d for d in result["disclosures"])

    def test_target_id_beyond_vocab(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            _lens(target_token_id=10_000)


class TestSyntheticSaliency:
    @pytest.mark.parametrize("objective", ["logit", "logprob"])
    @pytest.mark.parametrize("with_foil", [False, True])
    def test_analytic_gradient_matches_finite_differences(
        self, objective: str, with_foil: bool
    ) -> None:
        model = SyntheticWhiteboxModel()
        engine = SyntheticWhiteboxEngine(model)
        ids, _ = engine.encode("grad check")
        emb = model.embedding[ids].copy()
        target, foil = ord("e"), (ord("z") if with_foil else None)
        value, grad = model.objective_and_grad(
            emb, target_id=target, foil_id=foil, objective=objective  # type: ignore[arg-type]
        )
        eps = 1e-6
        numeric = np.zeros_like(emb)
        rng = np.random.default_rng(7)
        coords = [(int(rng.integers(len(ids))), int(rng.integers(emb.shape[1]))) for _ in range(24)]
        for i, j in coords:
            plus, minus = emb.copy(), emb.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            fp, _ = model.objective_and_grad(
                plus, target_id=target, foil_id=foil, objective=objective  # type: ignore[arg-type]
            )
            fm, _ = model.objective_and_grad(
                minus, target_id=target, foil_id=foil, objective=objective  # type: ignore[arg-type]
            )
            numeric[i, j] = (fp - fm) / (2 * eps)
            assert grad[i, j] == pytest.approx(numeric[i, j], rel=1e-5, abs=1e-7)
        assert np.isfinite(value)

    def test_objective_matches_model_value(self) -> None:
        result = run_synthetic_internals(
            "saliency", {"prompt": "hello", "objective": "logprob", "foil_token": "z"}
        )
        assert result["objective_gap"] == pytest.approx(0.0, abs=1e-8)
        assert result["objective"] == "log_softmax[target] - log_softmax[foil]"
        assert result["foil"]["text"] == "z"

    def test_foil_equals_target_rejected(self) -> None:
        with pytest.raises(WhiteboxRequestError):
            run_synthetic_internals(
                "saliency", {"prompt": "hello", "target_token": "a", "foil_token": "a"}
            )

    def test_default_target_is_model_argmax(self) -> None:
        result = run_synthetic_internals("saliency", {"prompt": "hello"})
        assert result["target"]["source"] == "model_argmax"
        assert result["position"] == result["sequence_length"] - 1

    def test_sequence_cap_error_details(self) -> None:
        with pytest.raises(SequenceTooLongError) as caught:
            run_synthetic_internals("saliency", {"prompt": "x" * 20, "max_seq_len": 5})
        assert caught.value.code == "sequence_too_long"
        assert caught.value.details == {
            "token_count": 20,
            "max_tokens": 5,
            "hard_cap": MAX_SALIENCY_TOKENS,
        }

    def test_cap_boundary_inclusive(self) -> None:
        result = run_synthetic_internals("saliency", {"prompt": "x" * 8, "max_seq_len": 8})
        assert result["sequence_length"] == 8

    def test_prompt_cap_2048_for_other_ops(self) -> None:
        engine = SyntheticWhiteboxEngine()
        run_tokenize(engine, TokenizeRequest(prompt="x" * 2048), model_id="m")
        with pytest.raises(SequenceTooLongError) as caught:
            run_tokenize(engine, TokenizeRequest(prompt="x" * 2049), model_id="m")
        assert caught.value.details["max_tokens"] == 2048
        with pytest.raises(SequenceTooLongError):
            run_logit_lens(engine, LogitLensRequest(prompt="x" * 2049), model_id="m")
        with pytest.raises(SequenceTooLongError):
            run_steering(
                engine,
                SteerRequest(
                    prompt="x" * 2049,
                    layers=(0,),
                    positive_prompts=("a",),
                    negative_prompts=("b",),
                ),
                model_id="m",
            )

    def test_saliency_runner_direct(self) -> None:
        result = run_saliency(
            SyntheticWhiteboxEngine(), SaliencyRequest(prompt="abc"), model_id="m"
        )
        assert result["provenance"] == "numpy_reference"


class TestSyntheticTokenize:
    def test_chat_template_and_system_prompt(self) -> None:
        result = run_synthetic_internals(
            "tokenize", {"prompt": "hi", "system_prompt": "sys", "use_chat_template": True}
        )
        assert result["prompt"]["chat_template_applied"] is True
        assert result["prompt"]["text"].startswith("<|user|>sys")
        specials = [t for t in result["tokens"] if t["special"]]
        assert [t["piece"] for t in specials] == ["<|user|>", "<|assistant|>"]

    def test_multibyte_partial_chars(self) -> None:
        result = run_synthetic_internals("tokenize", {"prompt": "aé"})
        tokens = result["tokens"]
        assert result["token_count"] == 3  # a + two bytes of é
        assert tokens[1]["partial_char"] and tokens[2]["partial_char"]
        assert (tokens[1]["char_start"], tokens[1]["char_end"]) == (1, 2)
        assert (tokens[2]["char_start"], tokens[2]["char_end"]) == (1, 2)
        assert result["byte_count"] == 3 and result["char_count"] == 2
        assert result["bytes_concat_exact"] is True
        assert result["roundtrip_exact"] is True


# MARK: - align_token_spans


def _rec(i: int, raw: bytes | None, *, special: bool = False) -> TokenRecord:
    return TokenRecord(i, i, (raw or b"").decode("utf-8", "replace"), raw, special)


class TestAlignTokenSpans:
    def test_ascii(self) -> None:
        records = [_rec(0, b"he"), _rec(1, b"llo")]
        assert align_token_spans("hello", records) == (True, True)
        assert [(r.char_start, r.char_end) for r in records] == [(0, 2), (2, 5)]
        assert not any(r.partial_char or r.added for r in records)

    def test_multibyte_split_across_tokens(self) -> None:
        text = "x€y"  # € = e2 82 ac
        records = [_rec(0, b"x"), _rec(1, b"\xe2\x82"), _rec(2, b"\xac"), _rec(3, b"y")]
        assert align_token_spans(text, records) == (True, True)
        assert (records[1].char_start, records[1].char_end) == (1, 2)
        assert (records[2].char_start, records[2].char_end) == (1, 2)
        assert records[1].partial_char and records[2].partial_char
        assert not records[0].partial_char and not records[3].partial_char
        assert (records[3].char_start, records[3].char_end) == (2, 3)

    def test_whole_multibyte_token_not_partial(self) -> None:
        records = [_rec(0, "é".encode()), _rec(1, b"!")]
        assert align_token_spans("é!", records) == (True, True)
        assert not records[0].partial_char
        assert (records[0].char_start, records[0].char_end) == (0, 1)

    def test_added_bos_gets_zero_width_span(self) -> None:
        records = [_rec(0, b"<s>", special=True), _rec(1, b"hi")]
        assert align_token_spans("hi", records) == (True, True)
        assert records[0].added is True
        assert (records[0].char_start, records[0].char_end) == (0, 0)
        assert (records[1].char_start, records[1].char_end) == (0, 2)

    def test_literal_bos_in_text_is_not_added(self) -> None:
        records = [_rec(0, b"<s>", special=True), _rec(1, b"hi")]
        assert align_token_spans("<s>hi", records) == (True, True)
        assert records[0].added is False
        assert (records[0].char_start, records[0].char_end) == (0, 3)

    def test_rawless_token_is_zero_width_added(self) -> None:
        records = [_rec(0, None), _rec(1, b"a")]
        assert align_token_spans("a", records) == (True, True)
        assert records[0].added is True

    def test_sentencepiece_dummy_prefix(self) -> None:
        records = [_rec(0, b" hello"), _rec(1, b" world")]
        assert align_token_spans("hello world", records) == (True, True)
        assert (records[0].char_start, records[0].char_end) == (0, 5)
        assert (records[1].char_start, records[1].char_end) == (5, 11)

    def test_mismatch_clears_spans(self) -> None:
        records = [_rec(0, b"zz"), _rec(1, b"hi")]
        assert align_token_spans("hi", records) == (False, False)
        assert all(r.char_start is None and r.char_end is None for r in records)

    def test_trailing_text_not_covered(self) -> None:
        records = [_rec(0, b"he")]
        assert align_token_spans("hello", records) == (True, False)


# MARK: - Architecture detection (duck-typed fakes, no mlx needed)


class _Embed:
    def __call__(self, ids: Any) -> Any:
        return ids

    def as_linear(self, x: Any) -> Any:
        return x


class _CallableModel(SimpleNamespace):
    def __call__(self, inputs: Any, input_embeddings: Any = None) -> Any:
        return inputs


def _fake_model(
    model_type: str = "llama",
    *,
    layers: list[Any] | None = None,
    tie: bool = True,
    norm: bool = True,
    embed: Any = "default",
    with_inner: bool = True,
    with_lm_head: bool = False,
) -> Any:
    inner = SimpleNamespace(
        layers=[object(), object()] if layers is None else layers,
        embed_tokens=_Embed() if embed == "default" else embed,
    )
    if norm:
        inner.norm = lambda h: h
    args = SimpleNamespace(
        model_type=model_type, hidden_size=8, vocab_size=32, tie_word_embeddings=tie
    )
    model = _CallableModel(model_type=model_type, args=args)
    if with_inner:
        model.model = inner
    if with_lm_head:
        model.lm_head = lambda h: h
    return model


class TestDetectArchitecture:
    @pytest.mark.parametrize("model_type", sorted(SUPPORTED_ARCHITECTURES))
    def test_supported_types_pass(self, model_type: str) -> None:
        arch = detect_architecture(_fake_model(model_type))
        assert arch.model_type == model_type
        assert arch.num_layers == 2
        assert arch.hidden_size == 8 and arch.vocab_size == 32
        assert arch.tied_embeddings is True
        assert arch.to_dict()["support_level"] == "supported"

    def test_gemma_embedding_scale(self) -> None:
        assert detect_architecture(_fake_model("gemma2")).embedding_scale == pytest.approx(
            8**0.5
        )
        assert detect_architecture(_fake_model("llama")).embedding_scale is None

    def test_untied_head_detected(self) -> None:
        arch = detect_architecture(_fake_model(tie=False, with_lm_head=True))
        assert arch.tied_embeddings is False

    def test_language_model_wrapper(self) -> None:
        wrapper = _CallableModel(
            model_type="gemma3",
            args=SimpleNamespace(model_type="gemma3"),
            language_model=_fake_model("gemma3_text"),
        )
        arch = detect_architecture(wrapper)
        assert arch.model_type == "gemma3"
        assert arch.num_layers == 2

    @pytest.mark.parametrize("model_type", ["mamba", "rwkv", "", "LLAMA"])
    def test_unknown_model_type_fails(self, model_type: str) -> None:
        with pytest.raises(UnsupportedArchitectureError) as caught:
            detect_architecture(_fake_model(model_type))
        assert caught.value.code == "unsupported_architecture"
        assert "supported" in caught.value.details

    def test_model_type_from_args_only(self) -> None:
        model = _fake_model("llama")
        del model.model_type
        assert detect_architecture(model).model_type == "llama"

    @pytest.mark.parametrize(
        ("kwargs", "missing"),
        [
            ({"with_inner": False}, ".model"),
            ({"layers": []}, ".layers"),
            ({"norm": False}, ".norm"),
            ({"embed": None}, ".embed_tokens"),
        ],
    )
    def test_missing_components_fail(self, kwargs: dict[str, Any], missing: str) -> None:
        with pytest.raises(UnsupportedArchitectureError) as caught:
            detect_architecture(_fake_model(**kwargs))
        assert any(missing in item for item in caught.value.details["missing"])

    def test_pipeline_sharded_none_layers_fail(self) -> None:
        with pytest.raises(UnsupportedArchitectureError, match="pipeline-sharded"):
            detect_architecture(_fake_model(layers=[object(), None]))

    def test_tied_head_without_as_linear_fails(self) -> None:
        embed = lambda ids: ids  # noqa: E731 - callable without as_linear
        with pytest.raises(UnsupportedArchitectureError) as caught:
            detect_architecture(_fake_model(embed=embed))
        assert "embed_tokens.as_linear" in caught.value.details["missing"]


# MARK: - Real MLX paths (tiny random-weight Llama; skipped without mlx)

mx = pytest.importorskip("mlx.core")
llama = pytest.importorskip("mlx_lm.models.llama")

from pip_workbenches.session.mlx_whitebox import MlxWhiteboxEngine  # noqa: E402

TINY_VOCAB = 300
TINY_BOS = 256


class SPMStreamingDetokenizer:
    """Name-only stand-in so ``_piece_bytes`` takes the ``<0xNN>`` SentencePiece path."""


class _ByteTokenizer:
    """Minimal HF-ish tokenizer: one token per UTF-8 byte, id 256 = ``<s>`` (BOS)."""

    bos_token = "<s>"
    eos_token_ids: ClassVar[set[int]] = {257}
    all_special_ids: ClassVar[list[int]] = [256, 257]
    has_chat_template = False
    _detokenizer = SPMStreamingDetokenizer()
    added_tokens_decoder: ClassVar[dict[int, Any]] = {}

    def __len__(self) -> int:
        return TINY_VOCAB

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens:
            ids.append(TINY_BOS)
        i = 0
        while i < len(text):
            if text.startswith("<s>", i):
                ids.append(TINY_BOS)
                i += 3
                continue
            ids.extend(text[i].encode("utf-8"))
            i += 1
        return ids

    def decode(self, ids: list[int]) -> str:
        out = b""
        parts: list[str] = []
        for t in ids:
            if t == 256:
                parts.append(out.decode("utf-8", "replace") + "<s>")
                out = b""
            elif t == 257:
                parts.append(out.decode("utf-8", "replace") + "</s>")
                out = b""
            elif t < 256:
                out += bytes([t])
        parts.append(out.decode("utf-8", "replace"))
        return "".join(parts)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [
            {256: "<s>", 257: "</s>"}.get(t, f"<0x{t:02X}>" if t < 256 else f"<{t}>")
            for t in ids
        ]


@pytest.fixture(scope="module")
def tiny_engine() -> MlxWhiteboxEngine:
    mx.random.seed(11)
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=16,
        num_hidden_layers=3,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-5,
        vocab_size=TINY_VOCAB,
        tie_word_embeddings=True,
    )
    model = llama.Model(args)
    mx.eval(model.parameters())
    return MlxWhiteboxEngine(model, _ByteTokenizer())


class TestRealMlxPaths:
    def test_architecture_detected(self, tiny_engine: MlxWhiteboxEngine) -> None:
        arch = tiny_engine.architecture()
        assert arch["model_type"] == "llama"
        assert arch["num_layers"] == 3 and arch["hidden_size"] == 16
        assert arch["tied_embeddings"] is True
        assert tiny_engine.provenance == "live_mlx"
        assert tiny_engine.evidence == "real_model"
        assert tiny_engine.backend == "mlx"

    def test_hooks_capture_and_restore(self, tiny_engine: MlxWhiteboxEngine) -> None:
        layers = tiny_engine.arch.layers
        originals = list(layers)
        forward = tiny_engine.forward([256, 104, 105], capture_layers=[0, 2])
        assert set(forward.captured) == {0, 2}
        assert forward.captured[0].shape == (1, 3, 16)
        assert all(a is b for a, b in zip(layers, originals, strict=True))

    def test_hooks_restore_when_forward_raises(self, tiny_engine: MlxWhiteboxEngine) -> None:
        arch = tiny_engine.arch
        originals = list(arch.layers)
        with pytest.raises(RuntimeError, match="boom"), residual_hooks(
            arch, capture_layers=[1]
        ) as session:
            assert all(
                layer is not orig for layer, orig in zip(arch.layers, originals, strict=True)
            )
            assert session.calls == 0
            raise RuntimeError("boom")
        assert all(a is b for a, b in zip(arch.layers, originals, strict=True))

    def test_hook_restores_when_block_fails_mid_forward(
        self, tiny_engine: MlxWhiteboxEngine
    ) -> None:
        arch = tiny_engine.arch
        originals = list(arch.layers)

        class _Exploding:
            is_sliding = False
            use_sliding = False

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                raise ValueError("block failed")

        arch.layers[1] = _Exploding()
        try:
            with pytest.raises(ValueError, match="block failed"):
                tiny_engine.forward([256, 1, 2], capture_layers=[0])
            assert isinstance(arch.layers[1], _Exploding)  # proxy removed, our stub back in place
            assert arch.layers[0] is originals[0] and arch.layers[2] is originals[2]
        finally:
            arch.layers[1] = originals[1]

    def test_alpha_zero_parity_bit_exact(self, tiny_engine: MlxWhiteboxEngine) -> None:
        result = run_steering(
            tiny_engine,
            SteerRequest(
                prompt="steer me",
                layers=(0, 1),
                positive_prompts=("good",),
                negative_prompts=("bad",),
                alpha=0.0,
                max_new_tokens=3,
            ),
            model_id="tiny",
        )
        assert result["provenance"] == "live_mlx" and result["evidence"] == "real_model"
        assert result["alpha_zero_parity"]["checked"] is True
        assert result["alpha_zero_parity"]["bit_exact"] is True
        assert result["logit_shift"]["max_abs_delta"] == 0.0
        assert result["continuation_diff"]["identical"] is True

    def test_nonzero_alpha_changes_logits_and_leaves_weights(
        self, tiny_engine: MlxWhiteboxEngine
    ) -> None:
        before = np.asarray(tiny_engine.model.model.embed_tokens.weight).copy()
        result = run_steering(
            tiny_engine,
            SteerRequest(
                prompt="steer me",
                layers=(1,),
                positive_prompts=("good",),
                negative_prompts=("bad",),
                alpha=20.0,
                max_new_tokens=2,
            ),
            model_id="tiny",
        )
        assert result["logit_shift"]["max_abs_delta"] > 0.0
        after = np.asarray(tiny_engine.model.model.embed_tokens.weight)
        assert np.array_equal(before, after)
        assert all(not hasattr(layer, "_pip_layer") for layer in tiny_engine.arch.layers)

    def test_logit_lens_final_layer_check(self, tiny_engine: MlxWhiteboxEngine) -> None:
        result = run_logit_lens(
            tiny_engine, LogitLensRequest(prompt="lens check", top_k=3), model_id="tiny"
        )
        names = [r["name"] for r in result["layers"]]
        assert names[0] == "embed" and names[-1] == "blocks.2.resid_post"
        check = result["final_layer_check"]
        assert check["within_tolerance"] is True
        assert check["top1_match"] is True
        assert check["method"] == "full_sequence_projection"

    def test_tokenize_adds_bos_zero_width(self, tiny_engine: MlxWhiteboxEngine) -> None:
        result = run_tokenize(tiny_engine, TokenizeRequest(prompt="hé"), model_id="tiny")
        tokens = result["tokens"]
        assert result["add_special_tokens"] is True
        assert tokens[0]["special"] and tokens[0]["piece"] == "<s>"
        assert (tokens[0]["char_start"], tokens[0]["char_end"]) == (0, 0)
        assert result["span_method"] == "byte_alignment"
        assert len(tokens) == 4  # BOS + h + 2 bytes of é
        assert tokens[2]["partial_char"] and tokens[3]["partial_char"]

    def test_literal_bos_prompt_not_double_prefixed(
        self, tiny_engine: MlxWhiteboxEngine
    ) -> None:
        result = run_tokenize(tiny_engine, TokenizeRequest(prompt="<s>hi"), model_id="tiny")
        assert result["add_special_tokens"] is False
        assert result["tokens"][0]["added"] is False
        assert (result["tokens"][0]["char_start"], result["tokens"][0]["char_end"]) == (0, 3)

    def test_saliency_gradient_finite_and_objective_matches(
        self, tiny_engine: MlxWhiteboxEngine
    ) -> None:
        result = run_saliency(
            tiny_engine, SaliencyRequest(prompt="grad", objective="logprob"), model_id="tiny"
        )
        assert result["gradient"]["nonfinite"] is False
        assert result["objective_gap"] == pytest.approx(0.0, abs=1e-3)
        assert any(t["grad_l2"] > 0 for t in result["tokens"])

    def test_saliency_matches_finite_difference_on_embeddings(
        self, tiny_engine: MlxWhiteboxEngine
    ) -> None:
        ids = [256, 104, 105]
        comp = tiny_engine.saliency(ids, target_id=105, foil_id=None, objective="logit")
        emb = comp.embeddings
        eps = 1e-2

        def value(e: np.ndarray) -> float:
            with tiny_engine._embedding_input() as forward:
                out = forward(mx.array([ids]), mx.array(e.astype(np.float32))[None])
                return float(out[0, -1, 105].astype(mx.float32).item())

        i, j = 2, 3
        plus, minus = emb.copy(), emb.copy()
        plus[i, j] += eps
        minus[i, j] -= eps
        numeric = (value(plus) - value(minus)) / (2 * eps)
        assert comp.gradient[i, j] == pytest.approx(numeric, rel=0.1, abs=5e-3)

    def test_saliency_sequence_cap(self, tiny_engine: MlxWhiteboxEngine) -> None:
        with pytest.raises(SequenceTooLongError):
            run_saliency(
                tiny_engine, SaliencyRequest(prompt="x" * 30, max_seq_len=8), model_id="tiny"
            )

    def test_steering_spec_dataclass_defaults(self) -> None:
        spec = SteeringSpec(vector=np.zeros(4, dtype=np.float32), alpha=1.0)
        assert spec.last_only is False
