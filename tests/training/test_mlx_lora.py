"""Tests for P2·1: Thread-to-SFT curation, leakage firewall & MLX LoRA runner."""

from __future__ import annotations

import http.client
import json
import struct
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pip_chat.daemon import TOKEN_HEADER, ChatDaemon
from pip_chat.memory_lease import (
    GIB,
    MemoryLeaseManager,
    MlxMemorySnapshot,
    OllamaLoadedModel,
)
from pip_chat.mlx_worker import MlxWorkerClient
from pip_core.memory.redaction import (
    REDACTED_CREDENTIAL,
    REDACTED_PRIVATE_KEY,
    REDACTED_TOKEN,
)
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.training.mlx_lora import (
    MlxLoraConfig,
    compute_learning_rate,
    estimate_lora_training_memory_bytes,
)

# MARK: - Test helpers


class _StubOllamaControl:
    def __init__(self, models: list[OllamaLoadedModel] | None = None) -> None:
        self.models = list(models or [])
        self.unloaded: list[str] = []

    def list_loaded_models(self) -> list[OllamaLoadedModel]:
        return list(self.models)

    def unload_model(self, model_name: str) -> bool:
        self.unloaded.append(model_name)
        before = len(self.models)
        self.models = [m for m in self.models if m.name != model_name]
        return len(self.models) < before


def _create_fake_mlx_checkpoint(root: Path, model_name: str, weight_bytes: int = 8192) -> Path:
    ckpt = root / model_name
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "quantization": {"bits": 4}}),
        encoding="utf-8",
    )
    (ckpt / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors").write_bytes(b"\x00" * weight_bytes)
    return ckpt


def _http_request(
    port: int,
    method: str,
    path: str,
    body: Any = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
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


def _read_sse_events(
    port: int,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, list[dict[str, Any]]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", path, headers=dict(headers or {}))
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            resp.read()
            return status, []
        frames: list[dict[str, Any]] = []
        current_event = "message"
        data_lines: list[str] = []
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    frames.append({"event": current_event, "payload": payload})
                current_event = "message"
                data_lines = []
                continue
            if line.startswith("event:"):
                current_event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        return status, frames
    finally:
        conn.close()


def _wait_for_job_status(
    daemon: ChatDaemon,
    job_id: str,
    targets: set[str],
    *,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        snap = daemon.jobs.get_job(job_id)
        if snap is not None:
            last = snap.to_dict()
            if snap.status.value in targets:
                return last
        time.sleep(0.02)
    raise AssertionError(
        f"job {job_id} did not reach {sorted(targets)} within {timeout_s}s; last={last}"
    )


def _seed_clean_threads(daemon: ChatDaemon, count: int = 5) -> list[str]:
    tids: list[str] = []
    for idx in range(count):
        thread = daemon.store.create_thread(
            title=f"Clean Topic {idx}",
            system_prompt="You are a concise Apple-Silicon engineering assistant.",
        )
        daemon.store.append_turn(
            thread.id,
            "user",
            f"Explain unified memory technique number {idx} on Apple Silicon.",
        )
        daemon.store.append_turn(
            thread.id,
            "assistant",
            f"Unified memory technique {idx} lets CPU and GPU share pages without copies.",
        )
        tids.append(thread.id)
    return tids


@pytest.fixture()
def lab_daemon(
    tmp_path: Path,
) -> Iterator[tuple[ChatDaemon, _StubOllamaControl, Path]]:
    models_root = tmp_path / "models"
    _create_fake_mlx_checkpoint(models_root, "mlx-community/Qwen3.5-4B-4bit")
    ollama = _StubOllamaControl()
    worker = MlxWorkerClient(backend="fake", search_dirs=[models_root])
    lease_mgr = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=worker.memory_stats,
    )
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        token="test-p2-token",
        mlx_worker=worker,
        memory_lease=lease_mgr,
        mlx_search_dirs=[models_root],
        mlx_installed_check=lambda: True,
        discovery=lambda *args, **kwargs: ["mlx-community/Qwen3.5-4B-4bit"],
    )
    daemon.start()
    try:
        yield daemon, ollama, models_root
    finally:
        daemon.shutdown()


# MARK: - 1. Unit tests for config, schedules & memory estimation


def test_lora_config_aliases_and_lr_schedules() -> None:
    cfg = MlxLoraConfig.model_validate(
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "v_proj"],
            "iters": 20,
        }
    )
    assert cfg.lora_rank == 16
    assert cfg.lora_alpha == 32.0
    assert cfg.lora_scale == 2.0
    assert cfg.target_modules == ("q_proj", "v_proj")

    assert compute_learning_rate(1, total_steps=20, base_lr=1e-4, schedule="constant") == 1e-4
    assert compute_learning_rate(20, total_steps=20, base_lr=1e-4, schedule="constant") == 1e-4

    cos_start = compute_learning_rate(1, total_steps=20, base_lr=1e-4, schedule="cosine")
    cos_mid = compute_learning_rate(11, total_steps=20, base_lr=1e-4, schedule="cosine")
    cos_end = compute_learning_rate(20, total_steps=20, base_lr=1e-4, schedule="cosine")
    assert cos_start > cos_mid > cos_end > 0

    lin_warm = compute_learning_rate(
        1, total_steps=20, base_lr=1e-4, schedule="linear", warmup_steps=4
    )
    lin_peak = compute_learning_rate(
        4, total_steps=20, base_lr=1e-4, schedule="linear", warmup_steps=4
    )
    lin_end = compute_learning_rate(
        20, total_steps=20, base_lr=1e-4, schedule="linear", warmup_steps=4
    )
    assert lin_warm < lin_peak
    assert lin_peak > lin_end > 0

    est = estimate_lora_training_memory_bytes(cfg.base_model, config=cfg)
    assert est > GIB


# MARK: - 2. Thread-to-SFT export: redaction, turn ranges & deterministic split


def test_thread_export_redacts_secrets_and_splits_deterministically(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _ollama, _models = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}

    # Thread with secrets in user + assistant turns and an extra turn outside range.
    secret_thread = daemon.store.create_thread(
        title="Secrets thread",
        system_prompt="Use Authorization: Bearer secret_token_99999999 carefully.",
    )
    daemon.store.append_turn(
        secret_thread.id,
        "user",
        "My key is sk-test1234567890abcdef and password=supersecretpass; help configure.",
    )
    daemon.store.append_turn(
        secret_thread.id,
        "assistant",
        "Store -----BEGIN RSA PRIVATE KEY-----\nabc123\n-----END RSA PRIVATE KEY----- in Keychain.",
    )
    daemon.store.append_turn(secret_thread.id, "user", "Out-of-range user turn")
    daemon.store.append_turn(secret_thread.id, "assistant", "Out-of-range assistant turn")

    clean_ids = _seed_clean_threads(daemon, count=4)
    all_ids = [secret_thread.id, *clean_ids]

    status1, _h1, ds1 = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {
            "name": "Curated Apple Silicon SFT",
            "thread_ids": all_ids,
            "turn_ranges": {secret_thread.id: {"start_sequence": 0, "end_sequence": 1}},
            "val_ratio": 0.2,
            "seed": 123,
        },
        headers=headers,
    )
    assert status1 == 201, ds1
    assert ds1["total_count"] == 5
    assert ds1["train_count"] == 4
    assert ds1["valid_count"] == 1
    assert ds1["firewall_passed"] is True
    assert ds1["redaction_count"] >= 4
    assert len(ds1["dataset_sha256"]) == 64
    assert ds1["token_stats"]["count"] == 5
    assert sum(ds1["token_histogram"].values()) == 5
    assert len(ds1["sample_preview"]) == 5

    train_text = Path(ds1["train_path"]).read_text(encoding="utf-8")
    valid_text = Path(ds1["valid_path"]).read_text(encoding="utf-8")
    combined_disk = train_text + "\n" + valid_text

    # Zero raw secrets on disk; typed redaction markers present; out-of-range turn excluded.
    assert "sk-test1234567890abcdef" not in combined_disk
    assert "supersecretpass" not in combined_disk
    assert "secret_token_99999999" not in combined_disk
    assert "BEGIN RSA PRIVATE KEY" not in combined_disk
    assert "Out-of-range" not in combined_disk
    assert REDACTED_TOKEN in combined_disk
    assert REDACTED_CREDENTIAL in combined_disk
    assert REDACTED_PRIVATE_KEY in combined_disk

    # Every line is valid chat JSONL with user + assistant messages.
    for line in [ln for ln in combined_disk.splitlines() if ln.strip()]:
        obj = json.loads(line)
        assert isinstance(obj["messages"], list)
        assert obj["messages"][-1]["role"] == "assistant"
        assert any(m["role"] == "user" for m in obj["messages"])

    # Deterministic split: re-export with identical seed yields identical SHA-256.
    status2, _h2, ds2 = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {
            "name": "Curated Apple Silicon SFT Copy",
            "thread_ids": all_ids,
            "turn_ranges": {secret_thread.id: {"start_sequence": 0, "end_sequence": 1}},
            "val_ratio": 0.2,
            "seed": 123,
        },
        headers=headers,
    )
    assert status2 == 201, ds2
    assert ds2["dataset_sha256"] == ds1["dataset_sha256"]
    assert Path(ds2["train_path"]).read_text(encoding="utf-8") == train_text
    assert Path(ds2["valid_path"]).read_text(encoding="utf-8") == valid_text


# MARK: - 3. Leakage firewall enforcement (exact, template-family, M0·2 frozen)


def test_leakage_firewall_rejects_exact_template_family_and_m02_frozen(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    tmp_path: Path,
) -> None:
    daemon, _ollama, _models = lab_daemon
    headers = {TOKEN_HEADER: daemon.token}

    # Register a held-out eval suite via HTTP.
    s_status, _sh, suite = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/eval-suites",
        {
            "name": "Held-out Benchmark v1",
            "records": [
                {
                    "prompt": "Compute exact checksum for ledger batch 42 under strict mode.",
                    "response": "Checksum verified for batch 42.",
                    "task_id": "eval-ledger-42",
                    "template_family": "ledger_checksum_family",
                }
            ],
        },
        headers=headers,
    )
    assert s_status == 201, suite
    assert suite["record_count"] == 1

    # Verify GET /v1/labs/datasets/eval-suites lists it.
    ls_status, _lh, ls_body = _http_request(
        daemon.port, "GET", "/v1/labs/datasets/eval-suites", headers=headers
    )
    assert ls_status == 200
    assert any(s["suite_id"] == suite["suite_id"] for s in ls_body["eval_suites"])

    # 1) Exact sample overlap in a chat thread -> 409 held_out_leakage
    exact_thread = daemon.store.create_thread(title="Exact leak")
    daemon.store.append_turn(
        exact_thread.id,
        "user",
        "Compute exact checksum for ledger batch 42 under strict mode.",
    )
    daemon.store.append_turn(
        exact_thread.id,
        "assistant",
        "Checksum verified for batch 42.",
    )
    st_exact, _h, err_exact = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": [exact_thread.id]},
        headers=headers,
    )
    assert st_exact == 409, err_exact
    assert err_exact["error"]["code"] == "held_out_leakage"
    assert err_exact["error"]["details"]["match_type"] == "exact_sample"
    assert len(err_exact["error"]["details"]["violations"]) == 1

    # 2) Same-template / different-seed prompt overlap -> 409 template_family
    skeleton_thread = daemon.store.create_thread(title="Different seed leak")
    daemon.store.append_turn(
        skeleton_thread.id,
        "user",
        "Compute exact checksum for ledger batch 999 under strict mode.",
    )
    daemon.store.append_turn(
        skeleton_thread.id,
        "assistant",
        "Checksum verified for batch 999.",
    )
    st_skel, _h, err_skel = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": [skeleton_thread.id]},
        headers=headers,
    )
    assert st_skel == 409, err_skel
    assert err_skel["error"]["code"] == "held_out_leakage"
    assert err_skel["error"]["details"]["match_type"] == "template_family"

    # 3) Explicit template_family metadata overlap on JSONL import -> 409 template_family
    fam_jsonl = tmp_path / "family_leak.jsonl"
    fam_jsonl.write_text(
        json.dumps(
            {
                "prompt": "Completely novel phrasing for another question.",
                "completion": "Novel answer.",
                "template_family": "ledger_checksum_family",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    st_fam, _h, err_fam = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(fam_jsonl)},
        headers=headers,
    )
    assert st_fam == 409, err_fam
    assert err_fam["error"]["code"] == "held_out_leakage"
    assert err_fam["error"]["details"]["match_type"] == "template_family"

    # 4) M0·2 frozen release split overlap via pip_workbenches/training/firewall.py -> 409
    manager = SplitManager()
    frozen_tpl = manager.template_ids(SplitName.FROZEN_RELEASE)[0]
    frozen_task = manager.generate(
        SplitName.FROZEN_RELEASE, frozen_tpl, 0, allow_frozen=True
    )
    m02_jsonl = tmp_path / "m02_frozen_leak.jsonl"
    m02_jsonl.write_text(
        json.dumps(
            {
                "prompt": frozen_task.ground_truth.goal_text,
                "completion": frozen_task.ground_truth.success_description,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    st_m02, _h, err_m02 = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(m02_jsonl)},
        headers=headers,
    )
    assert st_m02 == 409, err_m02
    assert err_m02["error"]["code"] == "held_out_leakage"


# MARK: - 4. Dataset import, path validation, listing & histograms


def test_dataset_import_validation_and_listing(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    tmp_path: Path,
) -> None:
    daemon, _ollama, _models = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}

    # Path safety checks: sensitive path & directory rejected.
    st_etc, _h, _b = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": "/etc/hosts"},
        headers=headers,
    )
    assert st_etc == 400

    st_dir, _h, _b = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(tmp_path)},
        headers=headers,
    )
    assert st_dir == 400

    # Invalid schema (missing assistant role) rejected.
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Only user"}]}) + "\n",
        encoding="utf-8",
    )
    st_bad, _h, _b = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(bad_file)},
        headers=headers,
    )
    assert st_bad == 400

    # Secret rejection mode returns 422.
    secret_file = tmp_path / "secret.jsonl"
    secret_file.write_text(
        json.dumps({"prompt": "Use token sk-abcdef1234567890", "completion": "Ok"}) + "\n",
        encoding="utf-8",
    )
    st_sec, _h, _b = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(secret_file), "reject_secrets": True},
        headers=headers,
    )
    assert st_sec == 422

    # Valid prompt/completion JSONL import.
    good_file = tmp_path / "sft_prompts.jsonl"
    rows = [
        {
            "prompt": f"Summarize Metal shader optimization tip {i} in one sentence.",
            "completion": f"Tip {i}: coalesce threadgroup memory reads and avoid bank conflicts.",
        }
        for i in range(6)
    ]
    good_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    st_imp, _h, imp = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/import",
        {"path": str(good_file), "name": "Metal Tips", "val_ratio": 0.2, "seed": 7},
        headers=headers,
    )
    assert st_imp == 201, imp
    assert imp["name"] == "Metal Tips"
    assert imp["train_count"] == 5
    assert imp["valid_count"] == 1
    assert sum(imp["token_histogram"].values()) == 6
    assert len(imp["sample_preview"]) == 5
    assert imp["sample_preview"][0]["messages"][0]["role"] == "user"

    # GET /v1/labs/datasets lists it with histogram, SHA-256 & preview.
    st_list, _h, listing = _http_request(
        daemon.port, "GET", "/v1/labs/datasets", headers=headers
    )
    assert st_list == 200
    assert len(listing["datasets"]) == 1
    entry = listing["datasets"][0]
    assert entry["dataset_id"] == imp["dataset_id"]
    assert entry["dataset_sha256"] == imp["dataset_sha256"]
    assert entry["token_histogram"] == imp["token_histogram"]

    # GET /v1/labs/datasets/{id}
    st_one, _h, one = _http_request(
        daemon.port, "GET", f"/v1/labs/datasets/{imp['dataset_id']}", headers=headers
    )
    assert st_one == 200
    assert one["dataset_sha256"] == imp["dataset_sha256"]


# MARK: - 5. Memory lease preflight (fail closed & Ollama eviction)


def test_lora_memory_lease_preflight_overbudget_and_ollama_eviction(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, ollama, _models = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}
    tids = _seed_clean_threads(daemon, count=4)
    st_ds, _h, ds = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": tids},
        headers=headers,
    )
    assert st_ds == 201

    # Seed Ollama with a resident 32 GiB model.
    ollama.models.append(
        OllamaLoadedModel(name="llama3.3:70b-q4", size_bytes=32 * GIB, size_vram_bytes=32 * GIB)
    )

    # 1) Workload exceeding 37.35 GiB budget on its own fails closed WITHOUT evicting Ollama.
    st_over, _h, err_over = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/lora",
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "dataset_id": ds["dataset_id"],
            "iters": 4,
            "estimated_memory_bytes": 40 * GIB,
        },
        headers=headers,
    )
    assert st_over == 409, err_over
    assert err_over["error"]["code"] == "memory_pressure"
    assert "budget_breakdown" in err_over["error"]["details"]
    assert ollama.unloaded == []
    assert daemon.memory_lease.active_leases() == []

    # 2) Workload fitting after evicting Ollama (8 + 32 > 37.35 GiB) triggers keep_alive:0.
    st_ok, _h, started = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/lora",
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "dataset_id": ds["dataset_id"],
            "iters": 4,
            "estimated_memory_bytes": 8 * GIB,
            "extra_options": {"step_delay_s": 0.002},
        },
        headers=headers,
    )
    assert st_ok == 202, started
    assert "llama3.3:70b-q4" in ollama.unloaded
    assert "llama3.3:70b-q4" in started["lease"]["evicted_ollama_models"]

    final = _wait_for_job_status(daemon, started["job_id"], {"completed", "failed"})
    assert final["status"] == "completed", final
    assert daemon.memory_lease.active_leases() == []


# MARK: - 6. Full LoRA runner lifecycle: SSE telemetry, saved adapter & GET /v1/labs/adapters


def test_lora_training_sse_telemetry_and_saved_adapter_artifacts(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _ollama, models_root = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}
    tids = _seed_clean_threads(daemon, count=5)
    st_ds, _h, ds = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": tids, "val_ratio": 0.2, "seed": 42},
        headers=headers,
    )
    assert st_ds == 201

    base_weights = models_root / "mlx-community/Qwen3.5-4B-4bit" / "model.safetensors"
    mtime_before = base_weights.stat().st_mtime_ns

    st_start, _h, started = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/lora",
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "dataset_id": ds["dataset_id"],
            "adapter_name": "Qwen3.5 Pip Adapter",
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "num_layers": 8,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "learning_rate": 2e-4,
            "lr_schedule": "cosine",
            "batch_size": 1,
            "grad_accumulation_steps": 2,
            "max_seq_length": 256,
            "iters": 6,
            "val_every": 3,
            "checkpoint_every": 3,
            "grad_checkpoint": True,
            "seed": 42,
            "extra_options": {"step_delay_s": 0.005},
        },
        headers=headers,
    )
    assert st_start == 202, started
    job_id = started["job_id"]
    adapter_id = started["adapter_id"]

    sse_status, frames = _read_sse_events(
        daemon.port, f"/v1/labs/jobs/{job_id}/events", headers=headers
    )
    assert sse_status == 200
    step_events = [f["payload"]["data"] for f in frames if f["event"] == "step"]
    assert [e["step"] for e in step_events] == [1, 2, 3, 4, 5, 6]
    for ev in step_events:
        for required_key in (
            "step",
            "total_steps",
            "train_loss",
            "val_loss",
            "learning_rate",
            "grad_norm",
            "tokens_per_sec",
            "peak_memory_gb",
            "active_memory_gb",
            "eta_seconds",
        ):
            assert required_key in ev
    assert step_events[0]["val_loss"] is not None
    assert step_events[2]["val_loss"] is not None
    assert step_events[-1]["val_loss"] is not None
    assert any(f["event"] == "completed" for f in frames)

    # Verify saved adapter files & manifest.
    adapter_dir = daemon.adapters_dir / adapter_id
    weights_file = adapter_dir / "adapters.safetensors"
    cfg_file = adapter_dir / "adapter_config.json"
    manifest_file = adapter_dir / "manifest.json"
    assert weights_file.is_file()
    assert cfg_file.is_file()
    assert manifest_file.is_file()

    # Verify adapters.safetensors has a valid safetensors binary header.
    raw_st = weights_file.read_bytes()
    header_len = struct.unpack("<Q", raw_st[:8])[0]
    st_header = json.loads(raw_st[8 : 8 + header_len].decode("utf-8"))
    assert len(st_header) >= 2

    adapter_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert adapter_cfg["fine_tune_type"] == "lora"
    assert adapter_cfg["num_layers"] == 8
    assert adapter_cfg["lora_parameters"]["rank"] == 8
    assert adapter_cfg["lora_parameters"]["scale"] == 2.0

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["adapter_id"] == adapter_id
    assert manifest["dataset_sha256"] == ds["dataset_sha256"]
    assert manifest["base_model"] == "mlx-community/Qwen3.5-4B-4bit"
    assert manifest["provenance"] == "live_mlx"
    assert manifest["final_val_loss"] is not None
    assert manifest["base_weights_verified_untouched"] is True
    assert base_weights.stat().st_mtime_ns == mtime_before

    # GET /v1/labs/adapters lists the adapter.
    st_ad, _h, adapters_body = _http_request(
        daemon.port, "GET", "/v1/labs/adapters", headers=headers
    )
    assert st_ad == 200
    assert len(adapters_body["adapters"]) == 1
    assert adapters_body["adapters"][0]["adapter_id"] == adapter_id


# MARK: - 7. Graceful pause & resume from checkpoint


def test_lora_training_pause_and_resume_from_checkpoint(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _ollama, _models = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}
    tids = _seed_clean_threads(daemon, count=4)
    st_ds, _h, ds = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": tids, "val_ratio": 0.25},
        headers=headers,
    )
    assert st_ds == 201

    st_start, _h, started = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/lora",
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "dataset_id": ds["dataset_id"],
            "iters": 12,
            "val_every": 4,
            "checkpoint_every": 6,
            "extra_options": {"step_delay_s": 0.04},
        },
        headers=headers,
    )
    assert st_start == 202
    job_id = started["job_id"]
    adapter_id = started["adapter_id"]

    # Wait until at least step 2 has been emitted.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        steps = [
            ev for ev in daemon.jobs.buffered_events(job_id) if ev.event == "step"
        ]
        if len(steps) >= 2:
            break
        time.sleep(0.01)
    assert len(steps) >= 2

    # Pause gracefully.
    st_pause, _h, paused_body = _http_request(
        daemon.port,
        "POST",
        f"/v1/labs/jobs/{job_id}/pause",
        {"reason": "taking a break"},
        headers=headers,
    )
    assert st_pause == 200, paused_body
    assert paused_body["status"] == "paused"
    paused_step = paused_body["job"]["metadata"]["paused_step"]
    ckpt_path = Path(paused_body["job"]["metadata"]["checkpoint_path"])
    assert 2 <= paused_step < 12
    assert (ckpt_path / "adapters.safetensors").is_file()
    assert (ckpt_path / "adapter_config.json").is_file()
    assert (ckpt_path / "optimizer_state.safetensors").is_file()
    assert (ckpt_path / "checkpoint_state.json").is_file()
    assert daemon.memory_lease.active_leases() == []

    # Resume from saved checkpoint.
    st_res, _h, resumed_body = _http_request(
        daemon.port,
        "POST",
        f"/v1/labs/jobs/{job_id}/resume",
        {},
        headers=headers,
    )
    assert st_res == 200, resumed_body
    assert resumed_body["status"] in {"running", "completed"}

    final = _wait_for_job_status(daemon, job_id, {"completed", "failed"})
    assert final["status"] == "completed", final

    all_steps = [
        ev.data["step"]
        for ev in daemon.jobs.buffered_events(job_id)
        if ev.event == "step"
    ]
    assert all_steps == list(range(1, 13))
    assert (daemon.adapters_dir / adapter_id / "adapters.safetensors").is_file()
    assert (daemon.adapters_dir / adapter_id / "manifest.json").is_file()


# MARK: - 8. Mid-training cancel (< 2s) + Metal memory cleanup


def test_lora_training_mid_run_cancel_fast_and_clears_memory(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _ollama, _models = lab_daemon
    headers = {"Authorization": f"Bearer {daemon.token}"}
    tids = _seed_clean_threads(daemon, count=4)
    st_ds, _h, ds = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/datasets/from-threads",
        {"thread_ids": tids},
        headers=headers,
    )
    assert st_ds == 201

    st_start, _h, started = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/lora",
        {
            "base_model": "mlx-community/Qwen3.5-4B-4bit",
            "dataset_id": ds["dataset_id"],
            "iters": 40,
            "extra_options": {"step_delay_s": 0.15},
        },
        headers=headers,
    )
    assert st_start == 202
    job_id = started["job_id"]

    # Wait for running + at least 1 step.
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        steps = [ev for ev in daemon.jobs.buffered_events(job_id) if ev.event == "step"]
        if steps:
            break
        time.sleep(0.01)
    assert steps

    t0 = time.perf_counter()
    st_cancel, _h, cancel_body = _http_request(
        daemon.port,
        "POST",
        f"/v1/labs/jobs/{job_id}/cancel",
        {"reason": "stop now"},
        headers=headers,
    )
    elapsed_s = time.perf_counter() - t0
    assert st_cancel == 200, cancel_body
    assert cancel_body["status"] == "cancelled"
    assert elapsed_s < 2.0

    # Wait briefly for worker finally block to finish releasing lease & Metal buffers.
    lease_deadline = time.monotonic() + 2.0
    while time.monotonic() < lease_deadline and daemon.memory_lease.active_leases():
        time.sleep(0.02)
    assert daemon.memory_lease.active_leases() == []
    mem: MlxMemorySnapshot = daemon.mlx_worker.memory_stats()
    assert mem.active_bytes == 0


# MARK: - 9. Bearer auth 401 checks on all new P2·1 routes


def test_p2_1_endpoints_require_bearer_auth(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _ollama, _models = lab_daemon

    endpoints: list[tuple[str, str, Any]] = [
        ("POST", "/v1/labs/datasets/from-threads", {"thread_ids": []}),
        ("POST", "/v1/labs/datasets/import", {"path": "/tmp/x.jsonl"}),
        ("GET", "/v1/labs/datasets", None),
        ("GET", "/v1/labs/datasets/ds_missing", None),
        ("POST", "/v1/labs/datasets/eval-suites", {"name": "s", "records": []}),
        ("GET", "/v1/labs/datasets/eval-suites", None),
        ("POST", "/v1/labs/training/lora", {"base_model": "m", "dataset_id": "d"}),
        ("POST", "/v1/labs/jobs/job_missing/pause", {}),
        ("POST", "/v1/labs/jobs/job_missing/resume", {}),
        ("GET", "/v1/labs/adapters", None),
        ("GET", "/v1/labs/adapters/lora_missing", None),
    ]
    for method, route, payload in endpoints:
        st_no_auth, _h, body_no_auth = _http_request(
            daemon.port, method, route, payload
        )
        assert st_no_auth == 401, f"{method} {route} allowed unauthenticated: {body_no_auth}"
        assert body_no_auth["error"]["code"] == "unauthorized"

        st_bad_auth, _h2, _body_bad = _http_request(
            daemon.port,
            method,
            route,
            payload,
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert st_bad_auth == 401, f"{method} {route} accepted wrong bearer token"
