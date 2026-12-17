"""Automated tests for P4·3: Live Paired Compare, MLX Lessons & Human-Gated Promotion."""

from __future__ import annotations

import http.client
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.mlx_worker import MlxWorkerClient
from pip_chat.rag import ChunkStrategy, DeterministicHashEmbedder, RagStore
from pip_workbenches.comparison import (
    LESSON_IDS,
    CompareArmConfig,
    CompareArmOutcome,
    CompareItemResult,
    ComparePromptItem,
    CompareRunRequest,
    CompareVerifierSpec,
    EvaluationIntegrityError,
    EvaluationStore,
    compute_statistical_summary,
    exact_two_sided_sign_p_value,
    verify_completion,
)
from pip_workbenches.comparison import live_runner as live_runner_mod
from pip_workbenches.training.methods.grpo.local_verifiers import VerifierUnavailableError

# MARK: - Test helpers (strictly isolated to tmp_path; never touches Ollama or ~/Library)


def _create_fake_mlx_checkpoint(root: Path, model_name: str) -> Path:
    ckpt = root / model_name
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 1024,
                "num_hidden_layers": 16,
                "quantization": {"bits": 4},
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"\x00" * 4096)
    return ckpt


def _create_fake_adapter(adapters_dir: Path, adapter_id: str) -> Path:
    adapter_dir = adapters_dir / adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapters.safetensors").write_bytes(b"\x01" * 256)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": {"rank": 8, "scale": 16.0}}),
        encoding="utf-8",
    )
    (adapter_dir / "manifest.json").write_text(
        json.dumps(
            {
                "adapter_id": adapter_id,
                "adapter_path": str(adapter_dir.resolve()),
                "base_model": "fake-qwen-1.5b",
                "rank": 8,
            }
        ),
        encoding="utf-8",
    )
    return adapter_dir


def _create_indexed_rag_collection(rag_store: RagStore, corpus_dir: Path) -> str:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "gateway.md").write_text(
        "# Gateway Quotas\n\n"
        "The Pip local gateway emits error code ERR_QUOTA_429 when burst traffic "
        "exceeds 120 requests per minute.\n",
        encoding="utf-8",
    )
    (corpus_dir / "memory.md").write_text(
        "# Memory Lease\n\n"
        "Unified memory budget is capped at 48GB and uses atomic pointer swaps "
        "coded as LEASE_OK_48G.\n",
        encoding="utf-8",
    )
    col = rag_store.create_collection(
        name="P4.3 Compare Docs",
        root_paths=[str(corpus_dir)],
        chunk_strategy=ChunkStrategy.MARKDOWN_HEADING.value,
        chunk_size=500,
        chunk_overlap=40,
    )
    embedder = DeterministicHashEmbedder(dim=64)
    summary = rag_store.index_collection(col.id, embedder=embedder)
    assert summary.chunks_created >= 2
    return col.id


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], Any]:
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
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        parsed: Any
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = raw.decode("utf-8", errors="replace")
        else:
            parsed = None
        return resp.status, resp_headers, parsed
    finally:
        conn.close()


def _read_sse_frames(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers=dict(headers or {}))
        resp = conn.getresponse()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        if resp.status != 200:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp_headers, [{"raw": raw}]

        frames: list[dict[str, Any]] = []
        event_id: str | None = None
        event_name = "message"
        data_lines: list[str] = []
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    frames.append({"id": event_id, "event": event_name, "data": payload})
                event_id = None
                event_name = "message"
                data_lines = []
            elif line.startswith("id:"):
                event_id = line[3:].strip()
            elif line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        return resp.status, resp_headers, frames
    finally:
        conn.close()


@contextmanager
def _running_daemon(
    tmp_path: Path,
    *,
    token: str = "test-p43-token",
    use_fake_worker: bool = True,
    mlx_installed: bool = False,
    model_name: str = "fake-qwen-1.5b",
    create_checkpoint: bool = True,
) -> Iterator[tuple[ChatDaemon, dict[str, str], Path]]:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    if create_checkpoint:
        _create_fake_mlx_checkpoint(models_dir, model_name)

    adapters_dir = tmp_path / "adapters"
    adapters_dir.mkdir(parents=True, exist_ok=True)
    worker: MlxWorkerClient | None = None
    if use_fake_worker:
        worker = MlxWorkerClient(backend="fake", search_dirs=[models_dir])

    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        rag_db_path=tmp_path / "rag.db",
        evaluations_dir=tmp_path / "evaluations",
        profiles_dir=tmp_path / "profiles",
        adapters_dir=adapters_dir,
        models_dir=models_dir,
        mlx_search_dirs=[models_dir],
        mlx_worker=worker,
        mlx_installed_check=lambda: mlx_installed,
        rag_embedder=DeterministicHashEmbedder(dim=64),
        discovery=lambda _cfg, api_key=None: [model_name],
        model=model_name,
        token=token,
    )
    daemon.start()
    try:
        yield daemon, {"Authorization": f"Bearer {token}"}, adapters_dir
    finally:
        daemon.shutdown()
        if worker is not None:
            worker.close()


def _make_item_result(
    idx: int,
    *,
    a_passed: bool,
    b_passed: bool,
    a_ttft: float = 10.0,
    b_ttft: float = 12.0,
    a_total: float = 40.0,
    b_total: float = 50.0,
    a_tokens: int = 10,
    b_tokens: int = 14,
) -> CompareItemResult:
    a_score = 1.0 if a_passed else 0.0
    b_score = 1.0 if b_passed else 0.0
    delta = round(b_score - a_score, 4)
    winner = "arm_b" if delta > 0 else ("arm_a" if delta < 0 else "tie")
    return CompareItemResult(
        item_id=f"item_{idx}",
        prompt=f"Prompt {idx}",
        seed=42 + idx,
        verifier_kind="exact_match",
        arm_a=CompareArmOutcome(
            output="ok" if a_passed else "wrong",
            passed=a_passed,
            score=a_score,
            verifier_detail="ok" if a_passed else "miss",
            ttft_ms=a_ttft,
            total_ms=a_total,
            prompt_tokens=6,
            completion_tokens=a_tokens,
            provenance="synthetic",
        ),
        arm_b=CompareArmOutcome(
            output="ok" if b_passed else "wrong",
            passed=b_passed,
            score=b_score,
            verifier_detail="ok" if b_passed else "miss",
            ttft_ms=b_ttft,
            total_ms=b_total,
            prompt_tokens=6,
            completion_tokens=b_tokens,
            provenance="synthetic",
        ),
        score_delta=delta,
        latency_delta_ms=round(b_total - a_total, 3),
        token_delta=b_tokens - a_tokens,
        winner=winner,
    )


def _sample_held_out_items() -> list[dict[str, Any]]:
    return [
        {
            "item_id": "item_1",
            "prompt": "What is 17 * 23?",
            "verifier": {"kind": "math", "expected": "391"},
            "reference_answer": "391",
            "seed_offset": 0,
        },
        {
            "item_id": "item_2",
            "prompt": "Emit status JSON.",
            "verifier": {
                "kind": "json_schema",
                "schema": {"type": "object", "required": ["status", "count"]},
            },
            "reference_answer": '{"status": "ok", "count": 2}',
            "seed_offset": 1,
        },
        {
            "item_id": "item_3",
            "prompt": "Name the capital of France.",
            "verifier": {"kind": "contains", "expected": "Paris"},
            "reference_answer": "Paris",
            "seed_offset": 2,
        },
    ]


# MARK: - 1. Verifiers & Statistical Summary Tests


class TestCompareVerifiersAndStats:
    def test_deterministic_verifiers_exact_contains_regex_json_and_math(self) -> None:
        # exact_match
        exact_ci = CompareVerifierSpec(kind="exact_match", expected="Paris")
        assert verify_completion("  paris \n", exact_ci)[:2] == (True, 1.0)
        assert verify_completion("Lyon", exact_ci)[:2] == (False, 0.0)

        exact_cs = CompareVerifierSpec(kind="exact_match", expected="Paris", case_sensitive=True)
        assert verify_completion("paris", exact_cs)[:2] == (False, 0.0)
        assert verify_completion("Paris", exact_cs)[:2] == (True, 1.0)

        # contains
        contains_spec = CompareVerifierSpec(kind="contains", expected="ERR_QUOTA_429")
        assert verify_completion("Gateway returned err_quota_429.", contains_spec)[:2] == (
            True,
            1.0,
        )
        assert verify_completion("Gateway returned 200 OK.", contains_spec)[:2] == (False, 0.0)

        # regex
        regex_spec = CompareVerifierSpec(kind="regex", pattern=r"\bERR_[A-Z]+_\d{3}\b")
        assert verify_completion("code=ERR_QUOTA_429", regex_spec)[:2] == (True, 1.0)
        assert verify_completion("code=OK", regex_spec)[:2] == (False, 0.0)

        # json_schema (raw JSON and fenced JSON block)
        json_spec = CompareVerifierSpec(
            kind="json_schema",
            json_schema={
                "type": "object",
                "required": ["status", "count"],
                "properties": {"status": {"type": "string"}, "count": {"type": "integer"}},
            },
        )
        assert verify_completion('{"status": "ok", "count": 3}', json_spec)[:2] == (True, 1.0)
        fenced = '```json\n{"status": "ok", "count": 3}\n```'
        assert verify_completion(fenced, json_spec)[:2] == (True, 1.0)
        assert verify_completion('{"status": "ok"}', json_spec)[0] is False

        # math (direct rational & LaTeX boxed)
        math_spec = CompareVerifierSpec(kind="math", expected="3/4")
        assert verify_completion("0.75", math_spec)[:2] == (True, 1.0)
        assert verify_completion(r"Therefore the answer is \boxed{6/8}", math_spec)[:2] == (
            True,
            1.0,
        )
        assert verify_completion("0.5", math_spec)[0] is False

    def test_python_verifier_fails_closed_when_docker_unavailable(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            live_runner_mod,
            "python_verifier_available",
            lambda: (False, "docker unavailable"),
        )
        py_spec = CompareVerifierSpec(
            kind="python",
            cases=[{"input": [1, 2], "expected": 3}],
        )
        with pytest.raises(VerifierUnavailableError, match=r"fail-closed.*docker unavailable"):
            verify_completion("def solve(a, b): return a + b", py_spec)

        # Daemon endpoint also fails closed with HTTP 503 during preflight.
        with _running_daemon(tmp_path) as (daemon, auth, _adapters):
            status, _, payload = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/compare/run",
                body={
                    "model_id": "fake-qwen-1.5b",
                    "split": "held_out",
                    "provenance_mode": "numpy_reference",
                    "arm_b": {"arm_id": "arm_b", "kind": "decoder", "label": "T=0"},
                    "items": [
                        {
                            "item_id": "py1",
                            "prompt": "Write solve(a, b).",
                            "verifier": {
                                "kind": "python",
                                "cases": [{"input": [1, 2], "expected": 3}],
                            },
                        }
                    ],
                    "synchronous": True,
                },
                headers=auth,
            )
            assert status == 503
            assert payload["error"]["code"] == "mlx_unavailable"
            assert "docker unavailable" in payload["error"]["message"].lower()

    def test_honest_statistical_summaries_and_verdicts(self) -> None:
        # 1. Clear improvement (6W / 0T / 0L -> exact two-sided sign p = 2 / 64 = 0.03125)
        improved_items = [
            _make_item_result(
                i,
                a_passed=False,
                b_passed=True,
                a_ttft=10.0,
                b_ttft=14.0,
                a_total=40.0,
                b_total=52.0,
                a_tokens=8,
                b_tokens=11,
            )
            for i in range(6)
        ]
        improved = compute_statistical_summary(improved_items)
        assert improved.verdict == "improved"
        assert improved.wins == 6
        assert improved.ties == 0
        assert improved.losses == 0
        assert improved.arm_a_pass_rate == 0.0
        assert improved.arm_b_pass_rate == 1.0
        assert improved.mean_score_delta == 1.0
        assert improved.sign_test_p_value == pytest.approx(0.03125, abs=1e-6)
        assert improved.arm_a_mean_ttft_ms == pytest.approx(10.0)
        assert improved.arm_b_mean_ttft_ms == pytest.approx(14.0)
        assert improved.arm_a_mean_total_ms == pytest.approx(40.0)
        assert improved.arm_b_mean_total_ms == pytest.approx(52.0)
        assert improved.mean_latency_delta_ms == pytest.approx(12.0)
        assert improved.mean_token_delta == pytest.approx(3.0)

        # 2. Noise / insufficient evidence -> never inflated into "improved"
        noisy_items = [
            _make_item_result(0, a_passed=False, b_passed=True),  # W
            _make_item_result(1, a_passed=True, b_passed=True),  # T
            _make_item_result(2, a_passed=True, b_passed=False),  # L
            _make_item_result(3, a_passed=False, b_passed=True),  # W
            _make_item_result(4, a_passed=True, b_passed=False),  # L
        ]
        no_gain = compute_statistical_summary(noisy_items)
        assert no_gain.verdict == "no_measurable_gain"
        assert (no_gain.wins, no_gain.ties, no_gain.losses) == (2, 1, 2)
        assert no_gain.sign_test_p_value == pytest.approx(exact_two_sided_sign_p_value(2, 2))
        assert no_gain.sign_test_p_value == 1.0

        single_win = compute_statistical_summary(
            [
                _make_item_result(0, a_passed=False, b_passed=True),
                _make_item_result(1, a_passed=True, b_passed=True),
            ]
        )
        assert single_win.verdict == "no_measurable_gain"
        assert single_win.sign_test_p_value == 1.0

        # 3. Regression -> never hidden
        regressed_items = [
            _make_item_result(0, a_passed=True, b_passed=False),  # L
            _make_item_result(1, a_passed=True, b_passed=False),  # L
            _make_item_result(2, a_passed=True, b_passed=True),  # T
        ]
        regressed = compute_statistical_summary(regressed_items)
        assert regressed.verdict == "regression"
        assert (regressed.wins, regressed.ties, regressed.losses) == (0, 1, 2)
        assert regressed.mean_score_delta < 0.0
        assert "regression" in regressed.verdict_reason.lower()


# MARK: - 2. Paired Compare Runner, RAG, Adapter, Tamper Detection, SSE & Cancel


class TestPairedCompareRunnerAndStreaming:
    def test_paired_base_vs_rag_and_base_vs_adapter_with_deterministic_seeds(
        self, tmp_path: Path
    ) -> None:
        with _running_daemon(tmp_path) as (daemon, auth, adapters_dir):
            collection_id = _create_indexed_rag_collection(
                daemon._rag_store, tmp_path / "rag_corpus"
            )
            adapter_dir = _create_fake_adapter(adapters_dir, "lora_compare_v1")

            # A. Base vs Base+RAG in explicit numpy_reference mode
            rag_body = {
                "title": "Base vs RAG Held-Out",
                "model_id": "fake-qwen-1.5b",
                "split": "held_out",
                "provenance_mode": "numpy_reference",
                "seed": 100,
                "arm_a": {"arm_id": "arm_a", "label": "Base", "kind": "base"},
                "arm_b": {
                    "arm_id": "arm_b",
                    "label": "Base + RAG",
                    "kind": "rag",
                    "rag_collection_id": collection_id,
                    "rag_top_k": 3,
                },
                "items": [
                    {
                        "item_id": "q_gateway",
                        "prompt": (
                            "What error code does the Pip local gateway emit on burst traffic?"
                        ),
                        "verifier": {"kind": "contains", "expected": "ERR_QUOTA_429"},
                        "reference_answer": "ERR_QUOTA_429",
                        "seed_offset": 5,
                    },
                    {
                        "item_id": "q_memory",
                        "prompt": "What is the unified memory lease code for atomic swaps?",
                        "verifier": {"kind": "contains", "expected": "LEASE_OK_48G"},
                        "reference_answer": "LEASE_OK_48G",
                        "seed_offset": 10,
                    },
                ],
                "synchronous": True,
            }
            st1, _, resp1 = _http_request(
                daemon.port, "POST", "/v1/labs/compare/run", body=rag_body, headers=auth
            )
            assert st1 == 200
            eval1 = resp1["evaluation"]
            assert eval1["status"] == "completed"
            assert eval1["split"] == "held_out"
            assert eval1["provenance"] == "numpy_reference"
            assert eval1["provenance_label"] == "NumPy Reference"
            assert len(eval1["dataset_sha256"]) == 64
            assert len(eval1["artifact_sha256"]) == 64
            assert len(eval1["items"]) == 2
            assert eval1["items"][0]["seed"] == 100 + 5 + 0
            assert eval1["items"][1]["seed"] == 100 + 10 + 1
            for item in eval1["items"]:
                assert item["arm_a"]["rag_citations_count"] == 0
                assert item["arm_b"]["rag_citations_count"] > 0
                assert item["arm_b"]["passed"] is True
                assert item["arm_a"]["passed"] is False
                assert item["winner"] == "arm_b"
            assert eval1["summary"]["verdict"] == "improved"

            # Repeat with identical seed -> identical dataset_sha256 & outputs
            st1_rep, _, resp1_rep = _http_request(
                daemon.port, "POST", "/v1/labs/compare/run", body=rag_body, headers=auth
            )
            assert st1_rep == 200
            eval1_rep = resp1_rep["evaluation"]
            assert eval1_rep["dataset_sha256"] == eval1["dataset_sha256"]
            assert [it["arm_a"]["output"] for it in eval1_rep["items"]] == [
                it["arm_a"]["output"] for it in eval1["items"]
            ]
            assert [it["arm_b"]["output"] for it in eval1_rep["items"]] == [
                it["arm_b"]["output"] for it in eval1["items"]
            ]

            # B. Base vs Adapter using FakeMlxBackend (tagged honestly as "synthetic")
            adapter_body = {
                "title": "Base vs LoRA Adapter",
                "model_id": "fake-qwen-1.5b",
                "split": "dev",
                "provenance_mode": "live_mlx",
                "seed": 7,
                "arm_a": {"arm_id": "arm_a", "label": "Base", "kind": "base"},
                "arm_b": {
                    "arm_id": "arm_b",
                    "label": "Base + LoRA",
                    "kind": "adapter",
                    "adapter_id": "lora_compare_v1",
                    "adapter_scale": 1.25,
                },
                "items": [
                    {
                        "item_id": "a1",
                        "prompt": "hello adapter test",
                        "verifier": {"kind": "contains", "expected": "scale=1.25"},
                    },
                    {
                        "item_id": "a2",
                        "prompt": "second adapter test",
                        "verifier": {"kind": "contains", "expected": str(adapter_dir.resolve())},
                    },
                ],
                "synchronous": True,
            }
            st2, _, resp2 = _http_request(
                daemon.port, "POST", "/v1/labs/compare/run", body=adapter_body, headers=auth
            )
            assert st2 == 200
            eval2 = resp2["evaluation"]
            assert eval2["status"] == "completed"
            assert eval2["split"] == "dev"
            assert eval2["provenance"] == "synthetic"
            assert eval2["provenance_label"] == "Synthetic Worker Fixture"
            assert eval2["summary"]["wins"] == 2
            assert eval2["summary"]["verdict"] == "improved"
            assert all(it["arm_b"]["passed"] and not it["arm_a"]["passed"] for it in eval2["items"])

            # Listing supports split filter
            st_list, _, held_list = _http_request(
                daemon.port,
                "GET",
                "/v1/labs/compare/evaluations?split=held_out",
                headers=auth,
            )
            assert st_list == 200
            assert all(e["split"] == "held_out" for e in held_list["evaluations"])
            assert len(held_list["evaluations"]) == 2

    def test_tamper_detection_on_modified_evaluation_file(self, tmp_path: Path) -> None:
        with _running_daemon(tmp_path) as (daemon, auth, _adapters):
            status, _, started = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/compare/run",
                body={
                    "model_id": "fake-qwen-1.5b",
                    "split": "held_out",
                    "provenance_mode": "numpy_reference",
                    "arm_b": {"arm_id": "arm_b", "kind": "adapter", "label": "Adapter"},
                    "items": _sample_held_out_items(),
                    "synchronous": True,
                },
                headers=auth,
            )
            assert status == 200
            eval_id = started["evaluation_id"]

            # Clean load succeeds
            st_get, _, loaded = _http_request(
                daemon.port, "GET", f"/v1/labs/compare/evaluations/{eval_id}", headers=auth
            )
            assert st_get == 200
            assert loaded["evaluation_id"] == eval_id

            # Tamper with on-disk JSON (mutate summary verdict / title without re-signing)
            store = EvaluationStore(tmp_path / "evaluations")
            path = store.path_for(eval_id)
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["title"] = "FORGED TITLE"
            path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            with pytest.raises(EvaluationIntegrityError, match="SHA-256"):
                store.load(eval_id, verify_integrity=True)

            st_tampered, _, err_body = _http_request(
                daemon.port, "GET", f"/v1/labs/compare/evaluations/{eval_id}", headers=auth
            )
            assert st_tampered == 403
            assert err_body["error"]["code"] == "evaluation_tampered"

    def test_background_sse_event_streaming_and_cooperative_cancellation(
        self, tmp_path: Path
    ) -> None:
        with _running_daemon(tmp_path) as (daemon, auth, _adapters):
            # 1. Background job emits item_completed events and terminal completed frame
            st_async, _, started = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/compare/run",
                body={
                    "model_id": "fake-qwen-1.5b",
                    "split": "held_out",
                    "provenance_mode": "live_mlx",
                    "arm_a": {
                        "arm_id": "arm_a",
                        "kind": "base",
                        "extra_options": {"tokens": ["wrong"], "token_delay_s": 0.02},
                    },
                    "arm_b": {
                        "arm_id": "arm_b",
                        "kind": "decoder",
                        "extra_options": {"tokens": ["Paris"], "token_delay_s": 0.02},
                    },
                    "items": [
                        {
                            "item_id": "s1",
                            "prompt": "Capital of France?",
                            "verifier": {"kind": "contains", "expected": "Paris"},
                        },
                        {
                            "item_id": "s2",
                            "prompt": "City of Light?",
                            "verifier": {"kind": "contains", "expected": "Paris"},
                        },
                    ],
                    "synchronous": False,
                },
                headers=auth,
            )
            assert st_async == 202
            job_id = started["job_id"]
            eval_id = started["evaluation_id"]

            sse_status, sse_headers, frames = _read_sse_frames(
                daemon.port, f"/v1/labs/jobs/{job_id}/events", headers=auth
            )
            assert sse_status == 200
            assert "text/event-stream" in sse_headers.get("content-type", "")
            event_names = [f["event"] for f in frames]
            item_events = [f for f in frames if f["event"] == "item_completed"]
            assert len(item_events) == 2
            first_payload = item_events[0]["data"]["data"]
            second_payload = item_events[1]["data"]["data"]
            assert first_payload["index"] == 1
            assert first_payload["total"] == 2
            assert second_payload["index"] == 2
            assert "running_summary" in second_payload
            assert "completed" in event_names

            st_final, _, final_eval = _http_request(
                daemon.port, "GET", f"/v1/labs/compare/evaluations/{eval_id}", headers=auth
            )
            assert st_final == 200
            assert final_eval["status"] == "completed"
            assert final_eval["summary"]["wins"] == 2

            # 2. Cooperative cancellation stops slow background job and marks eval cancelled
            st_slow, _, slow_started = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/compare/run",
                body={
                    "model_id": "fake-qwen-1.5b",
                    "split": "dev",
                    "provenance_mode": "live_mlx",
                    "arm_a": {
                        "arm_id": "arm_a",
                        "kind": "base",
                        "extra_options": {
                            "tokens": ["t1", "t2", "t3", "t4", "t5", "t6"],
                            "token_delay_s": 0.2,
                        },
                    },
                    "arm_b": {
                        "arm_id": "arm_b",
                        "kind": "decoder",
                        "extra_options": {
                            "tokens": ["t1", "t2", "t3", "t4", "t5", "t6"],
                            "token_delay_s": 0.2,
                        },
                    },
                    "items": [
                        {
                            "item_id": f"c{i}",
                            "prompt": f"Slow prompt {i}",
                            "verifier": {"kind": "contains", "expected": "t1"},
                        }
                        for i in range(4)
                    ],
                    "synchronous": False,
                },
                headers=auth,
            )
            assert st_slow == 202
            slow_job_id = slow_started["job_id"]
            slow_eval_id = slow_started["evaluation_id"]

            time.sleep(0.1)
            st_cancel, _, cancel_resp = _http_request(
                daemon.port,
                "POST",
                f"/v1/labs/jobs/{slow_job_id}/cancel",
                body={"reason": "test cooperative cancel"},
                headers=auth,
            )
            assert st_cancel == 200
            assert cancel_resp["job"]["status"] == "cancelled"

            # Wait briefly for worker thread to persist cancelled evaluation record
            deadline = time.monotonic() + 5.0
            final_status = "running"
            while time.monotonic() < deadline:
                _, _, rec = _http_request(
                    daemon.port,
                    "GET",
                    f"/v1/labs/compare/evaluations/{slow_eval_id}",
                    headers=auth,
                )
                final_status = rec.get("status", "running")
                if final_status == "cancelled":
                    break
                time.sleep(0.05)
            assert final_status == "cancelled"


# MARK: - 3. Interactive MLX Lessons Tests


class TestInteractiveMlxLessons:
    def test_all_four_lessons_listed_and_run_in_numpy_reference_mode(self, tmp_path: Path) -> None:
        with _running_daemon(tmp_path, use_fake_worker=False, mlx_installed=False) as (
            daemon,
            auth,
            _adapters,
        ):
            st_cat, _, catalog = _http_request(daemon.port, "GET", "/v1/labs/lessons", headers=auth)
            assert st_cat == 200
            ids = [entry["lesson_id"] for entry in catalog["lessons"]]
            assert ids == list(LESSON_IDS)
            assert len(ids) == 4
            assert all(entry["supports_numpy_reference"] is True for entry in catalog["lessons"])

            for lesson_id in LESSON_IDS:
                st_run, _, result = _http_request(
                    daemon.port,
                    "POST",
                    "/v1/labs/lessons/run",
                    body={"lesson_id": lesson_id, "mode": "numpy_reference", "seed": 42},
                    headers=auth,
                )
                assert st_run == 200, (lesson_id, result)
                assert result["lesson_id"] == lesson_id
                assert result["provenance"] == "numpy_reference"
                assert result["provenance_label"] == "NumPy Reference Lesson"
                assert result["requested_mode"] == "numpy_reference"
                assert result["summary"]
                assert len(result["columns"]) >= 3
                assert len(result["rows"]) >= 3
                assert len(result["takeaways"]) >= 1
                assert isinstance(result["metrics"], dict)

    def test_live_mode_fails_closed_when_mlx_or_checkpoint_unavailable(
        self, tmp_path: Path
    ) -> None:
        # Case A: MLX runtime not installed -> fails closed with HTTP 503
        with _running_daemon(tmp_path / "no_mlx", use_fake_worker=False, mlx_installed=False) as (
            daemon,
            auth,
            _adapters,
        ):
            st_cat, _, catalog = _http_request(daemon.port, "GET", "/v1/labs/lessons", headers=auth)
            assert st_cat == 200
            for entry in catalog["lessons"]:
                assert entry["live_available"] is False
                assert entry["live_unavailable_reason"]

            st_run, _, err = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/lessons/run",
                body={
                    "lesson_id": "logit_lens_layer_emergence",
                    "mode": "live_mlx",
                    "model_id": "fake-qwen-1.5b",
                },
                headers=auth,
            )
            assert st_run == 503
            assert err["error"]["code"] == "mlx_unavailable"
            assert "numpy_reference" in err["error"]["message"]

        # Case B: MLX installed, but requested checkpoint is missing locally -> fails closed 503
        with _running_daemon(
            tmp_path / "no_ckpt",
            use_fake_worker=False,
            mlx_installed=True,
            create_checkpoint=False,
        ) as (daemon, auth, _adapters):
            st_run, _, err = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/lessons/run",
                body={
                    "lesson_id": "rag_lexical_vs_semantic_fusion",
                    "mode": "live_mlx",
                    "model_id": "nonexistent/checkpoint-4bit",
                },
                headers=auth,
            )
            assert st_run == 503
            assert err["error"]["code"] == "mlx_unavailable"
            assert "not found" in err["error"]["message"].lower()

    def test_synthetic_worker_exercises_all_four_lessons_honestly(self, tmp_path: Path) -> None:
        with _running_daemon(
            tmp_path, use_fake_worker=True, mlx_installed=False, create_checkpoint=True
        ) as (daemon, auth, adapters_dir):
            # First run lora lesson WITHOUT an adapter (geometry + live base latency branch)
            st_no_adp, _, res_no_adp = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/lessons/run",
                body={
                    "lesson_id": "lora_rank_scaling_ablation",
                    "mode": "live_mlx",
                    "model_id": "fake-qwen-1.5b",
                },
                headers=auth,
            )
            assert st_no_adp == 200
            assert res_no_adp["provenance"] == "synthetic"
            assert res_no_adp["provenance_label"] == "Synthetic Worker Fixture"
            assert res_no_adp["metrics"]["hidden_size"] == 1024
            assert res_no_adp["metrics"]["num_layers"] == 16
            assert res_no_adp["warnings"]

            # Now add a fake adapter and run all 4 lessons end-to-end
            _create_fake_adapter(adapters_dir, "lora_lesson_v1")
            for lesson_id in LESSON_IDS:
                st_run, _, result = _http_request(
                    daemon.port,
                    "POST",
                    "/v1/labs/lessons/run",
                    body={
                        "lesson_id": lesson_id,
                        "mode": "live_mlx",
                        "model_id": "fake-qwen-1.5b",
                        "adapter_id": "lora_lesson_v1",
                    },
                    headers=auth,
                )
                assert st_run == 200, (lesson_id, result)
                assert result["provenance"] == "synthetic"
                assert result["provenance_label"] == "Synthetic Worker Fixture"
                assert result["provenance"] != "live_mlx"
                assert result["model_id"] == "fake-qwen-1.5b"
                assert len(result["rows"]) >= 3
                assert result["summary"]


# MARK: - 4. Human-Gated Atomic Promotion & 1-Click Rollback Tests


class TestHumanGatedPromotionAndRollback:
    def _run_compare(
        self,
        port: int,
        auth: dict[str, str],
        *,
        split: str,
        arm_a_tokens: list[str],
        arm_b_tokens: list[str],
        arm_b_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arm_b: dict[str, Any] = {
            "arm_id": "arm_b",
            "label": "Candidate Arm",
            "kind": "decoder",
            "temperature": 0.2,
            "top_p": 0.9,
            "max_tokens": 256,
            "extra_options": {"tokens": arm_b_tokens},
        }
        if arm_b_extra:
            arm_b.update(arm_b_extra)
            arm_b["extra_options"] = {"tokens": arm_b_tokens}

        status, _, resp = _http_request(
            port,
            "POST",
            "/v1/labs/compare/run",
            body={
                "model_id": "fake-qwen-1.5b",
                "split": split,
                "provenance_mode": "live_mlx",
                "arm_a": {
                    "arm_id": "arm_a",
                    "label": "Base",
                    "kind": "base",
                    "extra_options": {"tokens": arm_a_tokens},
                },
                "arm_b": arm_b,
                "items": [
                    {
                        "item_id": f"p{i}",
                        "prompt": f"Held-out item {i}",
                        "verifier": {"kind": "contains", "expected": "GOOD_ANSWER"},
                    }
                    for i in range(4)
                ],
                "synchronous": True,
            },
            headers=auth,
        )
        assert status == 200, resp
        return resp["evaluation"]

    def test_promotion_hard_safety_locks(self, tmp_path: Path) -> None:
        with _running_daemon(tmp_path) as (daemon, auth, _adapters):
            improved_held_out = self._run_compare(
                daemon.port,
                auth,
                split="held_out",
                arm_a_tokens=["BAD"],
                arm_b_tokens=["GOOD_ANSWER"],
            )
            assert improved_held_out["summary"]["verdict"] == "improved"

            dev_eval = self._run_compare(
                daemon.port,
                auth,
                split="dev",
                arm_a_tokens=["BAD"],
                arm_b_tokens=["GOOD_ANSWER"],
            )
            synthetic_split_eval = self._run_compare(
                daemon.port,
                auth,
                split="synthetic",
                arm_a_tokens=["BAD"],
                arm_b_tokens=["GOOD_ANSWER"],
            )
            regressed_eval = self._run_compare(
                daemon.port,
                auth,
                split="held_out",
                arm_a_tokens=["GOOD_ANSWER"],
                arm_b_tokens=["BAD"],
            )
            assert regressed_eval["summary"]["verdict"] == "regression"

            no_gain_eval = self._run_compare(
                daemon.port,
                auth,
                split="held_out",
                arm_a_tokens=["GOOD_ANSWER"],
                arm_b_tokens=["GOOD_ANSWER"],
            )
            assert no_gain_eval["summary"]["verdict"] == "no_measurable_gain"

            # 1. Missing evaluation_id -> 400
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={"human_confirmed": True, "reviewer": "alice"},
                headers=auth,
            )
            assert st == 400
            assert body["error"]["code"] == "invalid_promotion_request"

            # 2. Unknown evaluation_id -> 400
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": "eval_does_not_exist",
                    "human_confirmed": True,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 400

            # 3. Non-held-out evaluations ("dev" and "synthetic") -> 403
            for bad_eval in (dev_eval, synthetic_split_eval):
                st, _, body = _http_request(
                    daemon.port,
                    "POST",
                    "/v1/labs/promote",
                    body={
                        "evaluation_id": bad_eval["evaluation_id"],
                        "human_confirmed": True,
                        "reviewer": "alice",
                    },
                    headers=auth,
                )
                assert st == 403
                assert body["error"]["code"] == "held_out_evaluation_required"

            # 4. Regressed evaluation -> 403
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": regressed_eval["evaluation_id"],
                    "human_confirmed": True,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 403
            assert body["error"]["code"] == "evaluation_regressed"

            # 5. No measurable gain without allow_no_gain -> 403
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": no_gain_eval["evaluation_id"],
                    "human_confirmed": True,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 403
            assert body["error"]["code"] == "evaluation_no_gain"

            # 6. Missing human confirmation (human_confirmed: false) -> 403
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": improved_held_out["evaluation_id"],
                    "human_confirmed": False,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 403
            assert body["error"]["code"] == "human_signoff_required"

            # 7. Empty or autonomous reviewer identifiers -> 403
            for forbidden in ("", "   ", "auto", "agent", "system", "autonomous", "bot"):
                st, _, body = _http_request(
                    daemon.port,
                    "POST",
                    "/v1/labs/promote",
                    body={
                        "evaluation_id": improved_held_out["evaluation_id"],
                        "human_confirmed": True,
                        "reviewer": forbidden,
                    },
                    headers=auth,
                )
                assert st == 403, (forbidden, body)
                assert body["error"]["code"] == "human_signoff_required"

            # 8. Mismatched evaluation_sha256 supplied by caller -> 403
            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": improved_held_out["evaluation_id"],
                    "evaluation_sha256": "0" * 64,
                    "human_confirmed": True,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 403
            assert body["error"]["code"] == "evaluation_tampered"

            # 9. Tampered on-disk evaluation artifact -> 403
            eval_path = EvaluationStore(tmp_path / "evaluations").path_for(
                improved_held_out["evaluation_id"]
            )
            tampered_data = json.loads(eval_path.read_text(encoding="utf-8"))
            tampered_data["seed"] = 999999
            eval_path.write_text(json.dumps(tampered_data, indent=2), encoding="utf-8")

            st, _, body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": improved_held_out["evaluation_id"],
                    "human_confirmed": True,
                    "reviewer": "alice",
                },
                headers=auth,
            )
            assert st == 403
            assert body["error"]["code"] == "evaluation_tampered"

    def test_valid_promotion_atomic_lineage_runtime_update_and_rollback(
        self, tmp_path: Path
    ) -> None:
        with _running_daemon(tmp_path) as (daemon, auth, adapters_dir):
            adapter_v2 = _create_fake_adapter(adapters_dir, "lora_promo_v2")
            adapter_v3 = _create_fake_adapter(adapters_dir, "lora_promo_v3")
            collection_id = _create_indexed_rag_collection(
                daemon._rag_store, tmp_path / "promo_rag"
            )

            # Baseline check: no active profile yet, rollback rejects cleanly with 409
            st_init, _, init_profiles = _http_request(
                daemon.port, "GET", "/v1/labs/profiles", headers=auth
            )
            assert st_init == 200
            assert init_profiles["version"] == 0
            assert init_profiles["active_profile"] is None
            assert init_profiles["can_rollback"] is False
            baseline_temp = init_profiles["baseline_runtime"]["temperature"]
            baseline_max_tokens = init_profiles["baseline_runtime"]["max_tokens"]

            st_no_rb, _, no_rb_body = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/rollback",
                body={"reviewer": "alice", "reason": "nothing to rollback"},
                headers=auth,
            )
            assert st_no_rb == 409
            assert no_rb_body["error"]["code"] == "no_ancestor_available"

            # Run first improved held-out evaluation (adapter_v2 + RAG + temp=0.25)
            eval_v2 = self._run_compare(
                daemon.port,
                auth,
                split="held_out",
                arm_a_tokens=["MISS"],
                arm_b_tokens=["GOOD_ANSWER"],
                arm_b_extra={
                    "kind": "adapter",
                    "adapter_id": "lora_promo_v2",
                    "adapter_scale": 0.75,
                    "rag_collection_id": collection_id,
                    "temperature": 0.25,
                    "top_p": 0.92,
                    "max_tokens": 512,
                },
            )
            assert eval_v2["summary"]["verdict"] == "improved"

            # Promote v2 (bootstraps prior runtime as v1, advances pointer atomically to v2)
            st_p1, _, promo1 = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": eval_v2["evaluation_id"],
                    "evaluation_sha256": eval_v2["artifact_sha256"],
                    "human_confirmed": True,
                    "reviewer": "alice",
                    "approval_note": "Held-out verified +100%",
                    "provider_preset": "mlx_local",
                },
                headers=auth,
            )
            assert st_p1 == 200, promo1
            assert promo1["promoted"] is True
            assert promo1["version"] == 2
            assert promo1["can_rollback"] is True
            assert promo1["previous_profile"]["version"] == 1
            assert promo1["previous_profile"]["action"] == "bootstrap"
            assert promo1["active_profile"]["adapter_id"] == "lora_promo_v2"
            assert promo1["active_profile"]["adapter_path"] == str(adapter_v2.resolve())
            assert promo1["active_profile"]["adapter_scale"] == pytest.approx(0.75)
            assert promo1["active_profile"]["rag_collection_id"] == collection_id
            assert promo1["active_profile"]["rag_enabled"] is True

            # Daemon runtime config updated immediately (live config + response + SQLite)
            assert promo1["config"]["adapter_path"] == str(adapter_v2.resolve())
            assert promo1["config"]["adapter_scale"] == pytest.approx(0.75)
            st_cfg, _, live_cfg = _http_request(daemon.port, "GET", "/config", headers=auth)
            assert st_cfg == 200
            assert live_cfg["default_model"] == "fake-qwen-1.5b"
            assert live_cfg["provider_preset"] == "mlx_local"
            assert live_cfg["adapter_path"] == str(adapter_v2.resolve())
            assert live_cfg["adapter_scale"] == pytest.approx(0.75)
            assert live_cfg["temperature"] == pytest.approx(0.25)
            assert live_cfg["top_p"] == pytest.approx(0.92)
            assert live_cfg["max_tokens"] == 512

            persisted_cfg = daemon.store.load_runtime_config()
            assert persisted_cfg.default_model == "fake-qwen-1.5b"
            assert persisted_cfg.temperature == pytest.approx(0.25)
            assert persisted_cfg.top_p == pytest.approx(0.92)
            assert persisted_cfg.max_tokens == 512

            # Promote a second improved evaluation -> pointer v3
            eval_v3 = self._run_compare(
                daemon.port,
                auth,
                split="held_out",
                arm_a_tokens=["MISS"],
                arm_b_tokens=["GOOD_ANSWER"],
                arm_b_extra={
                    "kind": "adapter",
                    "adapter_id": "lora_promo_v3",
                    "adapter_scale": 1.25,
                    "temperature": 0.4,
                    "top_p": 0.95,
                    "max_tokens": 768,
                },
            )
            st_p2, _, promo2 = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/promote",
                body={
                    "evaluation_id": eval_v3["evaluation_id"],
                    "human_confirmed": True,
                    "reviewer": "bob",
                    "approval_note": "Second promotion",
                },
                headers=auth,
            )
            assert st_p2 == 200
            assert promo2["version"] == 3
            assert daemon.config.adapter_path == str(adapter_v3.resolve())
            assert daemon.config.adapter_scale == pytest.approx(1.25)

            # Inspect immutable lineage (v1 bootstrap, v2 promote, v3 promote)
            st_prof, _, prof_state = _http_request(
                daemon.port, "GET", "/v1/labs/profiles", headers=auth
            )
            assert st_prof == 200
            assert prof_state["version"] == 3
            assert [s["version"] for s in prof_state["lineage"]] == [1, 2, 3]
            assert [s["action"] for s in prof_state["lineage"]] == [
                "bootstrap",
                "promote",
                "promote",
            ]

            # 1-Click Rollback (immediate ancestor -> restores v2 as new pointer v4)
            st_rb1, _, rb1 = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/rollback",
                body={"reviewer": "bob", "reason": "revert v3 to v2"},
                headers=auth,
            )
            assert st_rb1 == 200
            assert rb1["rolled_back"] is True
            assert rb1["restored_from_version"] == 2
            assert rb1["previous_version"] == 3
            assert rb1["version"] == 4
            assert rb1["can_rollback"] is True
            assert rb1["active_profile"]["action"] == "rollback"
            assert rb1["active_profile"]["adapter_id"] == "lora_promo_v2"
            # Daemon runtime immediately reverted to v2
            assert daemon.config.adapter_path == str(adapter_v2.resolve())
            assert daemon.config.adapter_scale == pytest.approx(0.75)
            assert daemon.config.max_tokens == 512
            assert rb1["config"]["adapter_path"] == str(adapter_v2.resolve())

            # Explicit target_version rollback to v1 baseline -> creates pointer v5
            st_rb2, _, rb2 = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/rollback",
                body={"target_version": 1, "reviewer": "alice", "reason": "back to baseline"},
                headers=auth,
            )
            assert st_rb2 == 200
            assert rb2["restored_from_version"] == 1
            assert rb2["version"] == 5
            assert rb2["can_rollback"] is False
            assert daemon.config.adapter_path is None
            assert daemon.config.temperature == pytest.approx(baseline_temp)
            assert daemon.config.max_tokens == baseline_max_tokens

            # No earlier ancestor before v1 -> rejects cleanly with HTTP 409
            st_rb3, _, rb3 = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/rollback",
                body={"reviewer": "alice"},
                headers=auth,
            )
            assert st_rb3 == 409
            assert rb3["error"]["code"] == "no_ancestor_available"


# MARK: - 5. HTTP Auth Enforcement across all P4·3 endpoints


class TestP43HttpAuthEnforcement:
    def test_all_p4_3_endpoints_require_bearer_or_x_pip_token(self, tmp_path: Path) -> None:
        token = "p43-auth-secret"
        with _running_daemon(tmp_path, token=token) as (daemon, bearer_auth, _adapters):
            # Seed one evaluation so GET /v1/labs/compare/evaluations/{id} exists
            st_seed, _, seeded = _http_request(
                daemon.port,
                "POST",
                "/v1/labs/compare/run",
                body={
                    "model_id": "fake-qwen-1.5b",
                    "split": "held_out",
                    "provenance_mode": "numpy_reference",
                    "arm_b": {"arm_id": "arm_b", "kind": "adapter", "label": "Adapter"},
                    "items": _sample_held_out_items(),
                    "synchronous": True,
                },
                headers=bearer_auth,
            )
            assert st_seed == 200
            eval_id = seeded["evaluation_id"]

            endpoints: list[tuple[str, str, Any]] = [
                ("POST", "/v1/labs/compare/run", {}),
                ("GET", "/v1/labs/compare/evaluations", None),
                ("GET", f"/v1/labs/compare/evaluations/{eval_id}", None),
                ("GET", "/v1/labs/lessons", None),
                ("POST", "/v1/labs/lessons/run", {"lesson_id": LESSON_IDS[0]}),
                ("GET", "/v1/labs/profiles", None),
                ("POST", "/v1/labs/promote", {}),
                ("POST", "/v1/labs/rollback", {}),
            ]

            for method, path, body in endpoints:
                # Missing auth -> 401
                st_none, _, payload_none = _http_request(daemon.port, method, path, body=body)
                assert st_none == 401, (method, path, payload_none)
                assert payload_none["error"]["code"] == "unauthorized"

                # Invalid Bearer token -> 401
                st_bad_bearer, _, _ = _http_request(
                    daemon.port,
                    method,
                    path,
                    body=body,
                    headers={"Authorization": "Bearer wrong-token"},
                )
                assert st_bad_bearer == 401, (method, path)

                # Invalid X-Pip-Token -> 401
                st_bad_hdr, _, _ = _http_request(
                    daemon.port,
                    method,
                    path,
                    body=body,
                    headers={TOKEN_HEADER: "wrong-token"},
                )
                assert st_bad_hdr == 401, (method, path)

            # Verify valid X-Pip-Token & valid Bearer token succeed on read endpoints
            for auth_hdr in (bearer_auth, {TOKEN_HEADER: token}):
                for path in (
                    "/v1/labs/compare/evaluations",
                    f"/v1/labs/compare/evaluations/{eval_id}",
                    "/v1/labs/lessons",
                    "/v1/labs/profiles",
                ):
                    st_ok, _, _ = _http_request(daemon.port, "GET", path, headers=auth_hdr)
                    assert st_ok == 200, (path, auth_hdr)

    def test_compare_request_defaults_populate_models_and_ids(self) -> None:
        req = CompareRunRequest(
            model_id="qwen-local",
            arm_b=CompareArmConfig(arm_id="arm_b", kind="rag", rag_collection_id="docs"),
            items=[
                ComparePromptItem(
                    prompt="Hello?",
                    verifier=CompareVerifierSpec(kind="contains", expected="hi"),
                )
            ],
        )
        assert req.arm_a.model_id == "qwen-local"
        assert req.arm_b.model_id == "qwen-local"
        assert req.items[0].item_id == "item_001"
        assert "Base + RAG" in req.title
