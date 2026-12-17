"""Tests for P4·1: preference-pair capture, shared-base reference & MLX DPO runner.

Evidence label: ``synthetic_automated``. Everything here runs with MLX absent. The
daemon tests drive the real loopback HTTP daemon and a real ``--backend fake``
worker subprocess, whose DPO runner (``run_reference_dpo_training``) does real DPO
math (audited objective, analytic gradients, Schulman KL) on a tiny synthetic
NumPy policy and labels every artifact ``numpy_reference``. These tests therefore
establish protocol, store, firewall, masking, lifecycle and objective behavior —
**not** real-model answer quality, real MLX numerics or any native GUI behavior.

The real-checkpoint path (adapter-off vs standalone-base parity within 1e-4 on a
real model) needs local weights and an MLX runtime; it is skipped by default and
the skip message prints the command to run it.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Event
from typing import Any

import pytest
from test_mlx_lora import (
    _create_fake_mlx_checkpoint,
    _http_request,
    _read_sse_events,
    _StubOllamaControl,
    _wait_for_job_status,
)

from pip_chat.daemon import ChatDaemon
from pip_chat.memory_lease import MemoryLeaseManager, estimate_model_bytes
from pip_chat.mlx_worker import MlxWorkerClient
from pip_core.models.memory_budget import default_48gb_envelope
from pip_workbenches.training.errors import DatasetCurationError, HeldOutLeakageError
from pip_workbenches.training.methods.dpo import mlx_dpo
from pip_workbenches.training.methods.dpo.constants import DPOValidationError
from pip_workbenches.training.methods.dpo.mlx_dpo import (
    CAPTURE_MASK_TOKENIZER_ID,
    PREFERENCE_HELD_OUT_FILENAME,
    PREFERENCE_PAIRS_FILENAME,
    REFERENCE_LOGPROB_TOLERANCE,
    DpoTrainingContext,
    MlxDpoConfig,
    PreferenceCapture,
    PreferenceCaptureError,
    ReferenceParityResult,
    adapter_off,
    append_preference_pairs,
    collect_lora_modules,
    default_preferences_dir,
    delete_preference_dataset,
    dpo_loss_terms,
    estimate_dpo_training_memory_bytes,
    get_preference_dataset,
    list_preference_datasets,
    load_preference_captures_from_path,
    normalize_preference_capture,
    read_preference_pair_records,
    run_reference_dpo_training,
    tokenize_preference_records_for_mlx,
)

BASE_MODEL = "mlx-community/Qwen3.5-4B-4bit"

# MlxDpoConfig() defaults currently fail their own validator (512 >= 512), so
# every config in this file sets max_prompt_length explicitly.
CFG: dict[str, Any] = {"base_model": BASE_MODEL, "max_prompt_length": 256}

# MARK: - Helpers


@pytest.fixture()
def lab_daemon(
    tmp_path: Path,
) -> Iterator[tuple[ChatDaemon, _StubOllamaControl, Path]]:
    models_root = tmp_path / "models"
    _create_fake_mlx_checkpoint(models_root, BASE_MODEL)
    ollama = _StubOllamaControl()
    worker = MlxWorkerClient(backend="fake", search_dirs=[models_root])
    lease_mgr = MemoryLeaseManager(
        ollama_control=ollama,
        mlx_stats_provider=worker.memory_stats,
    )
    daemon = ChatDaemon(
        db_path=tmp_path / "chat.db",
        token="test-p4-dpo-token",
        mlx_worker=worker,
        memory_lease=lease_mgr,
        mlx_search_dirs=[models_root],
        mlx_installed_check=lambda: True,
        discovery=lambda *args, **kwargs: [BASE_MODEL],
    )
    daemon.start()
    try:
        yield daemon, ollama, models_root
    finally:
        daemon.shutdown()


def _auth(daemon: ChatDaemon) -> dict[str, str]:
    return {"Authorization": f"Bearer {daemon.token}"}


def _synthetic_pairs(count: int, *, prefix: str = "") -> list[dict[str, Any]]:
    """Invented preference pairs: a detailed answer beats a terse refusal."""

    return [
        {
            "prompt": f"{prefix}Explain synthetic widget topic number {i} briefly.",
            "chosen": (
                f"Synthetic widget topic {i} works by composing small parts "
                f"into a larger whole; example #{i * 7 + 3} shows this clearly."
            ),
            "rejected": f"zz {i % 3} no idea",
            "source_kind": "manual",
            "template_family": "train_family",
        }
        for i in range(count)
    ]


def _capture_dataset(
    daemon: ChatDaemon, pairs: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    status, _h, body = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/preferences",
        {"pairs": pairs, **extra},
        headers=_auth(daemon),
    )
    assert status == 201, body
    return body


def _start_dpo(daemon: ChatDaemon, dataset_id: str, **overrides: Any) -> dict[str, Any]:
    body = {
        "base_model": BASE_MODEL,
        "dataset_id": dataset_id,
        "max_prompt_length": 256,
        "iters": 30,
        "batch_size": 4,
        "learning_rate": 0.05,
        "lr_schedule": "constant",
        "beta": 0.1,
        "checkpoint_every": 10,
        "seed": 7,
        "extra_options": {"step_delay_s": 0.002},
    }
    body.update(overrides)
    status, _h, started = _http_request(
        daemon.port, "POST", "/v1/labs/training/dpo", body, headers=_auth(daemon)
    )
    assert status == 202, started
    return started


def _wait_for_steps(daemon: ChatDaemon, job_id: str, count: int) -> None:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        steps = [e for e in daemon.jobs.buffered_events(job_id) if e.event == "step"]
        if len(steps) >= count:
            return
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} never reached {count} step events")


def _wait_leases_released(daemon: ChatDaemon) -> None:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and daemon.memory_lease.active_leases():
        time.sleep(0.02)
    assert daemon.memory_lease.active_leases() == []


def _wait_job_inputs_removed(path: Path) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and path.exists():
        time.sleep(0.01)
    assert not path.exists()


class _FakeLoraModule:
    def __init__(self, scale: float) -> None:
        self.lora_a = object()
        self.scale = scale


class _FakeModel:
    def __init__(self, scales: list[float]) -> None:
        self.loras = [_FakeLoraModule(s) for s in scales]

    def named_modules(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = [("", self)]
        out.extend((f"layers.{i}.lora", m) for i, m in enumerate(self.loras))
        # A module with a scale but no lora_a must be ignored.
        out.append(("norm", type("Norm", (), {"scale": 3.0})()))
        return out


class _StubTokenizer:
    """Deterministic stub: one token per character, chat template is identity."""

    eos_token_id = 1
    chat_template = None

    def encode(self, text: str, *args: Any, **kwargs: Any) -> list[int]:
        return [ord(ch) % 200 + 10 for ch in text]

    def apply_chat_template(
        self, messages: list[dict[str, str]], *args: Any, **kwargs: Any
    ) -> str:
        return "".join(m["content"] for m in messages) + "|"


# MARK: - 1. Config, aliases and memory estimate (criterion 2: budget)


def test_dpo_config_validation_aliases_and_defaults() -> None:
    cfg = MlxDpoConfig.model_validate(
        {**CFG, "beta": 1, "label_smoothing": 0, "r": 8, "iters": 5}
    )
    assert isinstance(cfg.beta, float) and cfg.beta == 1.0  # int -> float coercion
    assert cfg.lora_rank == 8  # inherited LoRA alias
    assert cfg.reference_mode == "adapter_off"
    assert cfg.kl_estimator == "schulman_k3_nats"
    assert cfg.verify_reference is False
    assert cfg.max_prompt_length < cfg.max_seq_length

    with pytest.raises(ValueError, match="max_prompt_length"):
        MlxDpoConfig.model_validate(
            {"base_model": BASE_MODEL, "max_prompt_length": 256, "max_seq_length": 256}
        )
    with pytest.raises(ValueError):
        MlxDpoConfig.model_validate({**CFG, "beta": 0.0})
    with pytest.raises(ValueError):
        MlxDpoConfig.model_validate({**CFG, "reference_mode": "second_copy"})
    with pytest.raises(ValueError):
        MlxDpoConfig.model_validate({**CFG, "kl_estimator": "beta_as_kl"})


def test_dpo_config_defaults_are_self_consistent() -> None:
    cfg = MlxDpoConfig.model_validate({"base_model": BASE_MODEL})
    assert cfg.max_prompt_length < cfg.max_seq_length


def test_dpo_memory_estimate_fits_48gb_budget_and_shared_base() -> None:
    envelope = default_48gb_envelope()
    weight_bytes = int(3.0 * 1024**3)  # ~4B 4-bit checkpoint
    for mode in ("adapter_off", "precache"):
        cfg = MlxDpoConfig.model_validate(
            {**CFG, "reference_mode": mode, "batch_size": 2}
        )
        est = estimate_dpo_training_memory_bytes(config=cfg, weight_bytes=weight_bytes)
        assert est <= envelope.available_for_model_bytes
        # Shared base: nowhere near two full copies of the weights on top.
        assert est < 2 * weight_bytes + 8 * 1024**3
    off = estimate_dpo_training_memory_bytes(
        config=MlxDpoConfig.model_validate(CFG),
        weight_bytes=weight_bytes,
    )
    pre = estimate_dpo_training_memory_bytes(
        config=MlxDpoConfig.model_validate(
            {**CFG, "reference_mode": "precache"}
        ),
        weight_bytes=weight_bytes,
    )
    assert off >= pre
    with pytest.raises(ValueError):
        estimate_dpo_training_memory_bytes(
            config=MlxDpoConfig.model_validate(CFG), weight_bytes=0
        )


# MARK: - 2. Shared-base reference: adapter_off + parity tolerance (criterion 1)


def test_reference_tolerance_constant_and_parity_boundary() -> None:
    assert REFERENCE_LOGPROB_TOLERANCE == 1e-4

    def _result(err: float) -> ReferenceParityResult:
        return ReferenceParityResult(
            mode="adapter_off",
            pair_count=2,
            row_count=4,
            max_abs_error=err,
            mean_abs_error=err / 2,
            tolerance=REFERENCE_LOGPROB_TOLERANCE,
            lora_modules_toggled=3,
        )

    assert _result(0.0).within_tolerance is True
    assert _result(REFERENCE_LOGPROB_TOLERANCE).within_tolerance is True  # inclusive
    assert _result(REFERENCE_LOGPROB_TOLERANCE * 1.0001).within_tolerance is False
    # The smoke script's negative control (adapter left ON, 1.345 nats) must fail.
    assert _result(1.345).within_tolerance is False
    payload = _result(5e-5).to_dict()
    assert payload["within_tolerance"] is True
    assert payload["tolerance"] == 1e-4
    assert payload["lora_modules_toggled"] == 3
    assert payload["units"] and payload["axes"]


def test_adapter_off_zeroes_and_restores_every_lora_scale() -> None:
    model = _FakeModel([2.0, 0.5, 20.0])
    assert len(collect_lora_modules(model)) == 3  # norm without lora_a is ignored
    with adapter_off(model) as toggled:
        assert toggled == 3
        assert [m.scale for m in model.loras] == [0.0, 0.0, 0.0]
    assert [m.scale for m in model.loras] == [2.0, 0.5, 20.0]


def test_adapter_off_restores_scales_when_body_raises() -> None:
    model = _FakeModel([2.0, 4.0])
    with pytest.raises(RuntimeError, match="boom"), adapter_off(model):
        assert all(m.scale == 0.0 for m in model.loras)
        raise RuntimeError("boom")
    assert [m.scale for m in model.loras] == [2.0, 4.0]


def test_adapter_off_with_no_lora_modules_is_a_noop() -> None:
    with adapter_off(_FakeModel([])) as toggled:
        assert toggled == 0


# MARK: - 3. Exact objective delegation


def test_dpo_loss_terms_matches_closed_form_objective() -> None:
    import math

    terms = dpo_loss_terms(
        policy_chosen=[-1.0, -2.0],
        policy_rejected=[-3.0, -2.5],
        reference_chosen=[-2.0, -2.0],
        reference_rejected=[-2.0, -2.0],
        beta=0.5,
    )
    margins = [0.5 * ((-1.0 + 2.0) - (-3.0 + 2.0)), 0.5 * ((-2.0 + 2.0) - (-2.5 + 2.0))]
    losses = [math.log1p(math.exp(-m)) for m in margins]
    assert terms["reward_margin"] == pytest.approx(sum(margins) / 2)
    assert terms["dpo_loss"] == pytest.approx(sum(losses) / 2)
    assert terms["win_accuracy"] == 1.0
    assert terms["beta"] == 0.5
    assert terms["beta_is_measured_kl"] is False  # beta is never reported as KL


# MARK: - 4. Prompt masking (stub tokenizer)


def test_tokenization_masks_prompt_and_supervises_response_plus_eos() -> None:
    tok = _StubTokenizer()
    records = [{"pair_id": "p1", "prompt": "hello", "chosen": "good answer", "rejected": "bad"}]
    pairs = tokenize_preference_records_for_mlx(
        records, tok, max_seq_length=128, max_prompt_length=64
    )
    assert len(pairs) == 1
    pair = pairs[0]
    prompt_len = pair.prompt_token_count
    assert prompt_len >= len("hello")  # rendered chat prompt, not just the raw text
    for ids, targets, mask, response in (
        (pair.chosen_input_ids, pair.chosen_target_ids, pair.chosen_mask, "good answer"),
        (pair.rejected_input_ids, pair.rejected_target_ids, pair.rejected_mask, "bad"),
    ):
        assert len(ids) == len(targets) == len(mask)
        # Targets that are still prompt tokens are masked 0 ...
        assert not any(mask[: prompt_len - 1])
        # ... response tokens and the EOS target are supervised (masked 1).
        assert all(mask[prompt_len:])
        assert sum(mask) >= len(response)
        assert mask[-1] is True and targets[-1] == tok.eos_token_id
    assert pair.to_stats()["prompt_masked"] is True


def test_tokenization_supervises_first_response_token() -> None:
    tok = _StubTokenizer()
    pair = tokenize_preference_records_for_mlx(
        [{"pair_id": "p1", "prompt": "hello", "chosen": "good answer", "rejected": "bad"}],
        tok,
        max_seq_length=128,
        max_prompt_length=64,
    )[0]
    first = tok.encode("good answer")[0]
    assert pair.chosen_target_ids[pair.prompt_token_count - 1] == first
    assert pair.chosen_mask[pair.prompt_token_count - 1] is True
    assert sum(pair.chosen_mask) == len("good answer") + 1


def test_tokenization_rejects_identical_chosen_and_rejected() -> None:
    with pytest.raises(DPOValidationError):
        tokenize_preference_records_for_mlx(
            [{"pair_id": "same", "prompt": "q", "chosen": "same text", "rejected": "same text"}],
            _StubTokenizer(),
            max_seq_length=128,
            max_prompt_length=64,
        )


def test_tokenization_rejects_pair_with_no_room_for_response() -> None:
    with pytest.raises(DPOValidationError):
        tokenize_preference_records_for_mlx(
            [{"pair_id": "t", "prompt": "x" * 30, "chosen": "aaa", "rejected": "bbb"}],
            _StubTokenizer(),
            max_seq_length=10,
            max_prompt_length=10,
        )
    with pytest.raises(DPOValidationError):
        tokenize_preference_records_for_mlx(
            [], _StubTokenizer(), max_seq_length=64, max_prompt_length=32
        )


# MARK: - 5. Capture normalization, JSONL import, redaction (no daemon)


def test_normalize_capture_rejects_bad_inputs() -> None:
    ok = normalize_preference_capture({"prompt": " q ", "chosen": "a", "rejected": "b"})
    assert (ok.prompt, ok.source_kind, ok.held_out) == ("q", "manual", False)
    for bad in (
        {"prompt": "", "chosen": "a", "rejected": "b"},
        {"prompt": "q", "chosen": "   ", "rejected": "b"},
        {"prompt": "q", "chosen": "a", "rejected": 5},
        {"prompt": "q", "chosen": "same", "rejected": "same"},
        {"prompt": "q", "chosen": "a", "rejected": "b", "source_kind": "telepathy"},
        {"prompt": "q", "chosen": "a" * 9000, "rejected": "b"},
        {"prompt": "q", "chosen": "a", "rejected": "b", "pair_id": "../escape"},
    ):
        with pytest.raises(DatasetCurationError):
            normalize_preference_capture(bad)
    with pytest.raises(PreferenceCaptureError):
        normalize_preference_capture("not an object")  # type: ignore[arg-type]


def test_append_redacts_secret_before_disk_and_records_mask_stats(tmp_path: Path) -> None:
    secret = "sk-test1234567890abcdef"
    manifest = append_preference_pairs(
        preferences_dir=default_preferences_dir(tmp_path / "datasets"),
        datasets_dir=tmp_path / "datasets",
        captures=[
            PreferenceCapture(
                prompt=f"My key is {secret}; help me configure the service.",
                chosen="Store the credential in a secrets manager and rotate it.",
                rejected="Paste it into the README.",
            ),
            *[normalize_preference_capture(p) for p in _synthetic_pairs(2)],
        ],
        dataset_id="pref_redact",
    )
    assert manifest["redaction_count"] > 0
    dataset_dir = tmp_path / "datasets" / "_preferences" / "pref_redact"
    pairs_path = Path(manifest["pairs_path"])
    for path in (pairs_path, dataset_dir / "manifest.json"):
        assert secret not in path.read_text(encoding="utf-8")
    records = read_preference_pair_records(dataset_dir)
    assert len(records) == 3
    assert oct(pairs_path.stat().st_mode & 0o777) == "0o600"
    # Stored mask stats follow the capture tokenizer and mask the prompt.
    for rec in records:
        assert rec["prompt_masked"] is True
        assert rec["mask_tokenizer"] == CAPTURE_MASK_TOKENIZER_ID
        assert rec["chosen_supervised_tokens"] > 0
        assert rec["rejected_supervised_tokens"] > 0


def test_append_rejects_duplicate_swapped_and_empty(tmp_path: Path) -> None:
    pref = default_preferences_dir(tmp_path / "datasets")
    kwargs: dict[str, Any] = {
        "preferences_dir": pref,
        "datasets_dir": tmp_path / "datasets",
        "dataset_id": "pref_dups",
    }
    base = PreferenceCapture(prompt="q one", chosen="alpha answer", rejected="beta answer")
    with pytest.raises(PreferenceCaptureError):
        append_preference_pairs(captures=[], **kwargs)
    append_preference_pairs(captures=[base], **kwargs)

    swapped = PreferenceCapture(prompt="q one", chosen="beta answer", rejected="alpha answer")
    with pytest.raises((DPOValidationError, DatasetCurationError)):
        append_preference_pairs(captures=[swapped], **kwargs)
    with pytest.raises((DPOValidationError, DatasetCurationError)):
        append_preference_pairs(
            captures=[
                PreferenceCapture(prompt="q one", chosen="alpha answer", rejected="beta answer")
            ],
            **kwargs,
        )
    # Failed appends leave the stored dataset unchanged.
    assert len(read_preference_pair_records(pref / "pref_dups")) == 1


def test_jsonl_import_roundtrip_and_malformed_lines(tmp_path: Path) -> None:
    good = tmp_path / "pairs.jsonl"
    good.write_text(
        "\n".join(
            json.dumps({**p, "source_kind": "import_jsonl"}) for p in _synthetic_pairs(3)
        )
        + "\n",
        encoding="utf-8",
    )
    captures = load_preference_captures_from_path(good)
    assert len(captures) == 3
    assert all(c.source_kind == "import_jsonl" for c in captures)

    held = load_preference_captures_from_path(good, held_out=True)
    assert all(c.held_out for c in held)

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"prompt": "q", "chosen": "a"}\n', encoding="utf-8")
    with pytest.raises(DatasetCurationError):
        load_preference_captures_from_path(bad)
    with pytest.raises(DatasetCurationError):
        load_preference_captures_from_path(tmp_path / "missing.jsonl")


# MARK: - 6. Zero held-out leakage (library level)


def test_training_pair_duplicating_held_out_pair_raises_leakage(tmp_path: Path) -> None:
    pref = default_preferences_dir(tmp_path / "datasets")
    kwargs: dict[str, Any] = {
        "preferences_dir": pref,
        "datasets_dir": tmp_path / "datasets",
        "dataset_id": "pref_leak",
    }
    held = PreferenceCapture(
        prompt="held out question",
        chosen="held chosen text",
        rejected="held rejected",
        held_out=True,
        template_family="held_family",
    )
    train = PreferenceCapture(
        prompt="ordinary question",
        chosen="fine answer",
        rejected="meh",
        template_family="train_family",
    )
    append_preference_pairs(captures=[held, train], **kwargs)

    leaked = PreferenceCapture(
        prompt="held out question",
        chosen="held chosen text",
        rejected="different rejected",
        template_family="train_family",
    )
    with pytest.raises(HeldOutLeakageError):
        append_preference_pairs(captures=[leaked], **kwargs)
    # Nothing from the failed append reached disk.
    dataset_dir = pref / "pref_leak"
    assert len(read_preference_pair_records(dataset_dir)) == 1
    assert len(read_preference_pair_records(dataset_dir, held_out=True)) == 1


def _write_pairs(path: Path, count: int) -> None:
    """Store ``count`` validated pairs via the real append path, then copy pairs.jsonl."""

    root = path.parent / "_capture"
    manifest = append_preference_pairs(
        preferences_dir=root / "_preferences",
        datasets_dir=root,
        captures=[normalize_preference_capture(p) for p in _synthetic_pairs(count)],
        dataset_id="det",
    )
    path.write_bytes(Path(manifest["pairs_path"]).read_bytes())


def _run_reference(
    tmp_path: Path,
    name: str,
    pairs: Path,
    *,
    pause_after: int | None = None,
    resume_from: str | None = None,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    import threading

    cfg = MlxDpoConfig.model_validate(
        {
            "base_model": BASE_MODEL,
            "iters": 12,
            "batch_size": 2,
            "learning_rate": 0.05,
            "lr_schedule": "constant",
            "seed": 11,
            "checkpoint_every": 100,
            "resume_from": resume_from,
        }
    )
    ctx = DpoTrainingContext(
        config=cfg,
        pairs_path=pairs,
        adapters_dir=tmp_path / name,
        adapter_id="dpo_det",
        extra_options={"step_delay_s": 0.0},
    )
    pause = threading.Event()
    events: list[tuple[str, dict[str, Any]]] = []

    def _emit(kind: str, data: dict[str, Any]) -> None:
        events.append((kind, data))
        if pause_after is not None and kind == "step" and data["step"] == pause_after:
            pause.set()

    result = run_reference_dpo_training(
        ctx, cancel_event=threading.Event(), pause_event=pause, emit=_emit
    )
    return result, events


def test_reference_runner_pause_resume_is_bit_exact_with_uninterrupted_run(
    tmp_path: Path,
) -> None:
    pairs = tmp_path / "pairs.jsonl"
    _write_pairs(pairs, 8)

    full, _ = _run_reference(tmp_path, "full", pairs)
    assert full["status"] == "completed" and full["steps_completed"] == 12

    paused, _ = _run_reference(tmp_path, "split", pairs, pause_after=4)
    assert paused["status"] == "paused" and paused["step"] == 4
    ckpt = paused["checkpoint_path"]
    assert (Path(ckpt) / "checkpoint_state.json").is_file()

    resumed, events = _run_reference(tmp_path, "split", pairs, resume_from=ckpt)
    assert resumed["status"] == "completed"
    assert resumed["steps_completed"] == 12
    assert "resumed" in [kind for kind, _ in events]
    steps = [d["step"] for k, d in events if k == "step"]
    assert steps == list(range(5, 13))  # earlier steps are not replayed
    assert resumed["reward_margin"] == full["reward_margin"]
    assert resumed["dpo_loss"] == full["dpo_loss"]
    assert resumed["kl_divergence"] == full["kl_divergence"]


def test_reference_runner_resume_without_checkpoint_state_raises(tmp_path: Path) -> None:
    from pip_workbenches.training.errors import TrainingResumeError

    pairs = tmp_path / "pairs.jsonl"
    _write_pairs(pairs, 4)
    empty = tmp_path / "empty_ckpt"
    empty.mkdir()
    with pytest.raises(TrainingResumeError):
        _run_reference(tmp_path, "bad", pairs, resume_from=str(empty))


def test_reference_runner_refuses_held_out_pair_in_training_split(tmp_path: Path) -> None:
    import threading

    pairs = tmp_path / "pairs.jsonl"
    held = tmp_path / "held_out.jsonl"

    def _rec(pid: str, text: str) -> dict[str, Any]:
        return {
            "pair_id": pid,
            "prompt": f"prompt {text}",
            "chosen": f"chosen {text}",
            "rejected": f"rejected {text}",
        }

    pairs.write_text(
        json.dumps(_rec("a", "one")) + "\n" + json.dumps(_rec("b", "two")) + "\n",
        encoding="utf-8",
    )
    held.write_text(json.dumps(_rec("b", "two")) + "\n", encoding="utf-8")
    ctx = DpoTrainingContext(
        config=MlxDpoConfig.model_validate({**CFG, "iters": 2}),
        pairs_path=pairs,
        held_out_path=held,
        adapters_dir=tmp_path / "adapters",
        adapter_id="dpo_refuse",
    )
    with pytest.raises(PreferenceCaptureError, match="held-out"):
        run_reference_dpo_training(
            ctx,
            cancel_event=threading.Event(),
            pause_event=threading.Event(),
            emit=lambda _k, _d: None,
        )
    assert not (tmp_path / "adapters" / "dpo_refuse" / "adapters.safetensors").exists()


# MARK: - 6b. Default template family (no explicit template_family)


def test_default_template_family_is_prompt_keyed_and_within_length_limit() -> None:
    from pip_workbenches.training.methods.dpo.mlx_dpo import _default_template_family

    def _fam(prompt: str) -> str:
        return _default_template_family(
            PreferenceCapture(prompt=prompt, chosen="a", rejected="b", source_kind="forked_thread")
        )

    assert _fam("Describe the stall margin.") == _fam("  describe   THE stall margin. ")
    assert _fam("Describe the stall margin.") != _fam("A different question entirely.")
    # DatasetProvenance.template_family is limited to 160 characters.
    assert 1 <= len(_fam("x" * 8000)) <= 160
    explicit = PreferenceCapture(prompt="p", chosen="a", rejected="b", template_family="mine")
    assert _default_template_family(explicit) == "mine"


def test_unrelated_prompts_without_family_append_beside_held_out_pair(tmp_path: Path) -> None:
    pref = default_preferences_dir(tmp_path / "datasets")
    kwargs: dict[str, Any] = {
        "preferences_dir": pref,
        "datasets_dir": tmp_path / "datasets",
        "dataset_id": "pref_nofam",
    }
    held = PreferenceCapture(
        prompt="Totally unrelated held-out question about turbines.",
        chosen="held chosen",
        rejected="held rejected",
        held_out=True,
        source_kind="forked_thread",
    )
    train = PreferenceCapture(
        prompt="A completely different question about compilers.",
        chosen="train chosen answer",
        rejected="train rejected",
        source_kind="forked_thread",
    )
    append_preference_pairs(captures=[held], **kwargs)
    manifest = append_preference_pairs(captures=[train], **kwargs)
    assert manifest["pair_count"] == 1 and manifest["held_out_count"] == 1


def test_same_prompt_modulo_whitespace_case_on_both_sides_is_leakage(tmp_path: Path) -> None:
    pref = default_preferences_dir(tmp_path / "datasets")
    kwargs: dict[str, Any] = {
        "preferences_dir": pref,
        "datasets_dir": tmp_path / "datasets",
        "dataset_id": "pref_samefam",
    }
    held = PreferenceCapture(
        prompt="Describe the turbine stall margin in detail.",
        chosen="held chosen",
        rejected="held rejected",
        held_out=True,
    )
    append_preference_pairs(captures=[held], **kwargs)
    paraphrase = PreferenceCapture(
        prompt="describe   the Turbine stall margin  in detail.",
        chosen="different chosen",
        rejected="different rejected",
    )
    with pytest.raises(HeldOutLeakageError):
        append_preference_pairs(captures=[paraphrase], **kwargs)


def test_http_quick_capture_beside_held_out_is_accepted_and_paraphrase_is_409(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    held = {
        "prompt": "Describe the turbine stall margin in detail.",
        "chosen": "held chosen",
        "rejected": "held rejected",
        "held_out": True,
    }
    seeded = _capture_dataset_raw(daemon, {"pairs": [held]})
    dataset_id = seeded["dataset_id"]

    # Chat quick-capture never sets a family: unrelated prompt must not 409.
    manifest = _capture_dataset_raw(
        daemon,
        {
            "dataset_id": dataset_id,
            "pairs": [
                {
                    "prompt": "A completely different question about compilers.",
                    "chosen": "good",
                    "rejected": "bad",
                    "source_kind": "forked_thread",
                }
            ],
        },
    )
    assert manifest["pair_count"] == 1 and manifest["held_out_count"] == 1

    status, _h, body = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/preferences",
        {
            "dataset_id": dataset_id,
            "pairs": [
                {
                    "prompt": "describe   the Turbine stall margin  in detail.",
                    "chosen": "other chosen",
                    "rejected": "other rejected",
                }
            ],
        },
        headers=_auth(daemon),
    )
    assert status == 409, body
    assert body["error"]["code"] == "held_out_leakage"


# MARK: - 7. Dataset listing / delete (library level)


def test_list_get_and_delete_preference_dataset(tmp_path: Path) -> None:
    pref = default_preferences_dir(tmp_path / "datasets")
    assert list_preference_datasets(pref) == []
    manifest = append_preference_pairs(
        preferences_dir=pref,
        datasets_dir=tmp_path / "datasets",
        captures=[normalize_preference_capture(p) for p in _synthetic_pairs(3)],
        dataset_id="pref_lib",
        name="Library dataset",
    )
    assert manifest["name"] == "Library dataset"
    assert manifest["pair_count"] == 3
    assert [d["dataset_id"] for d in list_preference_datasets(pref)] == ["pref_lib"]
    assert get_preference_dataset(pref, "pref_lib")["pair_count"] == 3
    with pytest.raises(PreferenceCaptureError):
        get_preference_dataset(pref, "pref_missing")
    delete_preference_dataset(pref, "pref_lib")
    assert list_preference_datasets(pref) == []
    with pytest.raises(PreferenceCaptureError):
        delete_preference_dataset(pref, "pref_lib")
    with pytest.raises(DatasetCurationError):
        get_preference_dataset(pref, "../etc")


# MARK: - 8. Daemon capture routes


def test_preference_routes_require_bearer_auth(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    endpoints: list[tuple[str, str, Any]] = [
        ("GET", "/v1/labs/preferences", None),
        ("POST", "/v1/labs/preferences", {"pairs": []}),
        ("GET", "/v1/labs/preferences/pref_x", None),
        ("DELETE", "/v1/labs/preferences/pref_x", None),
        ("POST", "/v1/labs/training/dpo", {"base_model": "m", "dataset_id": "d"}),
    ]
    for method, route, payload in endpoints:
        status, _h, body = _http_request(daemon.port, method, route, payload)
        assert status == 401, f"{method} {route}: {body}"
        status, _h, _b = _http_request(
            daemon.port, method, route, payload, headers={"Authorization": "Bearer wrong"}
        )
        assert status == 401


def test_capture_pairs_via_http_then_list_get_delete(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(4), name="HTTP capture")
    dataset_id = manifest["dataset_id"]
    assert manifest["pair_count"] == 4
    assert manifest["name"] == "HTTP capture"

    status, _h, listing = _http_request(
        daemon.port, "GET", "/v1/labs/preferences", headers=_auth(daemon)
    )
    assert status == 200
    assert [d["dataset_id"] for d in listing["preference_datasets"]] == [dataset_id]

    status, _h, detail = _http_request(
        daemon.port, "GET", f"/v1/labs/preferences/{dataset_id}", headers=_auth(daemon)
    )
    assert status == 200
    assert len(detail["pairs"]) == 4
    assert detail["held_out_pairs"] == []

    status, _h, missing = _http_request(
        daemon.port, "GET", "/v1/labs/preferences/pref_nope", headers=_auth(daemon)
    )
    assert status == 404
    assert missing["error"]["code"] == "preference_capture_error"

    status, _h, deleted = _http_request(
        daemon.port, "DELETE", f"/v1/labs/preferences/{dataset_id}", headers=_auth(daemon)
    )
    assert status == 200
    assert deleted["deleted"] == dataset_id
    status, _h, _b = _http_request(
        daemon.port, "GET", f"/v1/labs/preferences/{dataset_id}", headers=_auth(daemon)
    )
    assert status == 404


@pytest.mark.parametrize("competitor", ["append", "delete"])
def test_preference_publication_coordinates_append_detail_and_delete(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    monkeypatch: pytest.MonkeyPatch,
    competitor: str,
) -> None:
    daemon, _o, _m = lab_daemon
    initial = _capture_dataset(daemon, [{**_synthetic_pairs(1)[0], "pair_id": "original"}])
    dataset_id = initial["dataset_id"]
    route = f"/v1/labs/preferences/{dataset_id}"
    staged, publish = Event(), Event()
    lock_attempts: Queue[None] = Queue()
    original_write = mlx_dpo._write_preference_split
    original_lock = mlx_dpo._preference_dataset_lock

    def _write(path: Path, records: list[dict[str, Any]]) -> None:
        original_write(path, records)
        if path.name == PREFERENCE_PAIRS_FILENAME and not staged.is_set():
            staged.set()
            assert publish.wait(5)

    @contextmanager
    def _lock(dataset_dir: Path) -> Iterator[None]:
        lock_attempts.put(None)
        with original_lock(dataset_dir):
            yield

    monkeypatch.setattr(mlx_dpo, "_write_preference_split", _write)
    monkeypatch.setattr(mlx_dpo, "_preference_dataset_lock", _lock)
    first_pair = {**_synthetic_pairs(1, prefix="First ")[0], "pair_id": "append-a"}
    second_pair = {**_synthetic_pairs(1, prefix="Second ")[0], "pair_id": "append-b"}
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(_capture_dataset, daemon, [first_pair], dataset_id=dataset_id)
        try:
            assert staged.wait(5)
            lock_attempts.get(timeout=5)
            if competitor == "append":
                other = pool.submit(_capture_dataset, daemon, [second_pair], dataset_id=dataset_id)
            else:
                other = pool.submit(
                    _http_request, daemon.port, "DELETE", route, headers=_auth(daemon)
                )
            detail = pool.submit(_http_request, daemon.port, "GET", route, headers=_auth(daemon))
            lock_attempts.get(timeout=5)
            lock_attempts.get(timeout=5)
            assert not other.done() and not detail.done()
        finally:
            publish.set()

        first_manifest = first.result(timeout=10)
        concurrent_result = other.result(timeout=10)
        detail_status, _h, detail_body = detail.result(timeout=10)

    assert first_manifest["appended_pair_ids"] == ["append-a"]
    status, _h, final = _http_request(daemon.port, "GET", route, headers=_auth(daemon))
    if competitor == "append":
        assert concurrent_result["appended_pair_ids"] == ["append-b"]
        assert status == detail_status == 200
        assert [row["pair_id"] for row in final["pairs"]] == ["original", "append-a", "append-b"]
        assert final["dataset_sha256"] == concurrent_result["dataset_sha256"]
        assert detail_body["pair_count"] == len(detail_body["pairs"]) in {2, 3}
    else:
        assert concurrent_result[0] == 200
        assert status == 404
        if detail_status == 200:
            assert detail_body["pair_count"] == len(detail_body["pairs"]) == 2
            assert detail_body["dataset_sha256"] == first_manifest["dataset_sha256"]
        else:
            assert detail_status == 404


def test_preference_failed_publication_preserves_previous_revision(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(1))
    dataset_id = manifest["dataset_id"]
    original_write = mlx_dpo._write_preference_split

    def _fail_held_out_write(path: Path, records: list[dict[str, Any]]) -> None:
        if path.name == PREFERENCE_HELD_OUT_FILENAME:
            path.write_text("{\"partial\":", encoding="utf-8")
            raise OSError("injected split write failure")
        original_write(path, records)

    new_pair = _synthetic_pairs(1, prefix="Next ")
    with monkeypatch.context() as patch:
        patch.setattr(mlx_dpo, "_write_preference_split", _fail_held_out_write)
        status, _h, body = _http_request(
            daemon.port, "POST", "/v1/labs/preferences",
            {"dataset_id": dataset_id, "pairs": new_pair}, headers=_auth(daemon),
        )
    assert status == 500, body
    detail = daemon.preference_dataset_detail(dataset_id)
    assert detail["dataset_sha256"] == manifest["dataset_sha256"]
    assert detail["pair_count"] == len(detail["pairs"]) == 1
    revisions = Path(manifest["pairs_path"]).parent.parent
    assert len(list(revisions.iterdir())) == 1

    added = _capture_dataset(daemon, new_pair, dataset_id=dataset_id)
    assert added["pair_count"] == 2
    assert added["dataset_sha256"] != manifest["dataset_sha256"]
    assert not Path(manifest["pairs_path"]).exists()


def test_flat_preference_dataset_remains_readable_and_migrates_on_append(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    published = _capture_dataset(daemon, _synthetic_pairs(2))
    dataset_id = published["dataset_id"]
    dataset_dir = Path(published["dataset_dir"])
    legacy_manifest = dict(published)
    del legacy_manifest["storage_revision"]
    for key, name in (
        ("pairs_path", PREFERENCE_PAIRS_FILENAME),
        ("held_out_path", PREFERENCE_HELD_OUT_FILENAME),
    ):
        legacy_path = dataset_dir / name
        legacy_path.write_bytes(Path(published[key]).read_bytes())
        legacy_manifest[key] = str(legacy_path)
    (dataset_dir / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")

    status, _h, detail = _http_request(
        daemon.port, "GET", f"/v1/labs/preferences/{dataset_id}", headers=_auth(daemon)
    )
    assert status == 200, detail
    assert detail["dataset_sha256"] == legacy_manifest["dataset_sha256"]
    assert len(detail["pairs"]) == 2
    started = _start_dpo(daemon, dataset_id, iters=2)
    final = _wait_for_job_status(daemon, started["job_id"], {"completed", "failed"})
    assert final["status"] == "completed", final

    updated = _capture_dataset(daemon, _synthetic_pairs(1, prefix="New "), dataset_id=dataset_id)
    assert updated["pair_count"] == 3
    assert updated["storage_revision"]
    assert not (dataset_dir / PREFERENCE_PAIRS_FILENAME).exists()
    assert Path(updated["pairs_path"]).is_file()


def test_capture_from_stored_turns_resolves_prompt_and_validates_roles(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    thread = daemon.store.create_thread(title="Fork", system_prompt="Be helpful.")
    user = daemon.store.append_turn(thread.id, "user", "Describe the synthetic gizmo precisely.")
    good = daemon.store.append_turn(
        thread.id, "assistant", "The gizmo is a small synthetic device with three parts."
    )
    bad = daemon.store.append_turn(thread.id, "assistant", "dunno")
    blank = daemon.store.append_turn(thread.id, "assistant", "   ")

    manifest = _capture_dataset_raw(
        daemon, {"captures": [{"chosen_turn_id": good.id, "rejected_turn_id": bad.id}]}
    )
    detail = daemon.preference_dataset_detail(manifest["dataset_id"])
    pair = detail["pairs"][0]
    assert pair["prompt"] == "Describe the synthetic gizmo precisely."
    assert pair["chosen"].startswith("The gizmo")
    assert pair["rejected"] == "dunno"
    assert "forked_thread" in json.dumps(pair)

    def _post(captures: list[dict[str, Any]]) -> tuple[int, Any]:
        status, _h, body = _http_request(
            daemon.port,
            "POST",
            "/v1/labs/preferences",
            {"captures": captures},
            headers=_auth(daemon),
        )
        return status, body

    status, body = _post([{"chosen_turn_id": user.id, "rejected_turn_id": bad.id}])
    assert status == 400 and body["error"]["code"] == "preference_capture_error"
    status, body = _post([{"chosen_turn_id": good.id, "rejected_turn_id": blank.id}])
    assert status == 400 and body["error"]["code"] == "preference_capture_error"
    status, body = _post([{"chosen_turn_id": good.id, "rejected_turn_id": good.id}])
    assert status == 400 and body["error"]["code"] == "preference_capture_error"
    status, body = _post([{"chosen_turn_id": good.id}])
    assert status == 400
    status, body = _post([])
    assert status == 400


@pytest.mark.parametrize(
    ("rejected_prompt", "same_thread"),
    [
        ("Which cache tier evicts first?", True),
        ("Which cache tier evicts first?", False),
        ("Explain the flag -q.", False),
        (None, False),
    ],
)
def test_inferred_capture_rejects_answers_without_the_same_prompt(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    rejected_prompt: str | None,
    same_thread: bool,
) -> None:
    daemon, _o, _m = lab_daemon
    first = daemon.store.create_thread(title="First")
    daemon.store.append_turn(first.id, "user", "Explain the flag -Q.")
    chosen = daemon.store.append_turn(first.id, "assistant", "It selects the queue.")
    second = first if same_thread else daemon.store.create_thread(title="Second")
    if rejected_prompt is not None:
        daemon.store.append_turn(second.id, "user", rejected_prompt)
    rejected = daemon.store.append_turn(second.id, "assistant", "It enables quiet output.")

    status, _h, body = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/preferences",
        {"captures": [{"chosen_turn_id": chosen.id, "rejected_turn_id": rejected.id}]},
        headers=_auth(daemon),
    )
    assert status == 400, body
    assert body["error"]["code"] == "preference_capture_error"
    expected = "different preceding user prompts" if rejected_prompt else "no user prompt"
    assert expected in body["error"]["message"]
    assert list_preference_datasets(daemon.preferences_dir) == []


def test_inferred_capture_accepts_same_prompt_from_a_stored_fork(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    original = daemon.store.create_thread(title="Original")
    prompt = daemon.store.append_turn(original.id, "user", "Describe the synthetic widget.")
    chosen = daemon.store.append_turn(original.id, "assistant", "A widget has three gears.")
    fork = daemon.store.fork_thread(original.id, from_turn_id=prompt.id)
    rejected = daemon.store.append_turn(fork.id, "assistant", "A widget has one gear.")

    manifest = _capture_dataset_raw(
        daemon, {"captures": [{"chosen_turn_id": chosen.id, "rejected_turn_id": rejected.id}]}
    )
    (pair,) = daemon.preference_dataset_detail(manifest["dataset_id"])["pairs"]
    assert (pair["prompt"], pair["chosen"], pair["rejected"]) == (
        prompt.content,
        chosen.content,
        rejected.content,
    )


@pytest.mark.parametrize("prompt_field", ["prompt", "prompt_turn_id"])
def test_capture_accepts_explicit_shared_prompt(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], prompt_field: str
) -> None:
    daemon, _o, _m = lab_daemon
    chosen_thread = daemon.store.create_thread(title="First candidate")
    chosen = daemon.store.append_turn(chosen_thread.id, "assistant", "Three gears.")
    rejected_thread = daemon.store.create_thread(title="Second candidate")
    rejected = daemon.store.append_turn(rejected_thread.id, "assistant", "One gear.")
    prompt = daemon.store.append_turn(chosen_thread.id, "user", "How many gears are there?")
    manifest = _capture_dataset_raw(
        daemon,
        {
            "captures": [
                {
                    "chosen_turn_id": chosen.id,
                    "rejected_turn_id": rejected.id,
                    prompt_field: prompt.content if prompt_field == "prompt" else prompt.id,
                }
            ]
        },
    )
    (pair,) = daemon.preference_dataset_detail(manifest["dataset_id"])["pairs"]
    assert pair["prompt"] == prompt.content


def _capture_dataset_raw(daemon: ChatDaemon, body: dict[str, Any]) -> dict[str, Any]:
    status, _h, out = _http_request(
        daemon.port, "POST", "/v1/labs/preferences", body, headers=_auth(daemon)
    )
    assert status == 201, out
    return out


def test_capture_import_path_via_http_and_held_out_leakage_is_409(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], tmp_path: Path
) -> None:
    daemon, _o, _m = lab_daemon
    jsonl = tmp_path / "import.jsonl"
    jsonl.write_text(
        "\n".join(json.dumps(p) for p in _synthetic_pairs(3, prefix="imp ")) + "\n",
        encoding="utf-8",
    )
    imported = _capture_dataset_raw(daemon, {"import_path": str(jsonl), "name": "Imported"})
    assert imported["pair_count"] == 3

    # Seed a held-out pair, then try to train on the identical text.
    held_pair = {
        "prompt": "held prompt for firewall",
        "chosen": "held chosen answer",
        "rejected": "held rejected answer",
        "held_out": True,
    }
    seeded = _capture_dataset_raw(daemon, {"pairs": [held_pair, *_synthetic_pairs(1, prefix="s ")]})
    dataset_id = seeded["dataset_id"]
    assert seeded["held_out_count"] == 1

    leak = {k: v for k, v in held_pair.items() if k != "held_out"}
    status, _h, body = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/preferences",
        {"dataset_id": dataset_id, "pairs": [leak]},
        headers=_auth(daemon),
    )
    assert status == 409, body
    assert body["error"]["code"] == "held_out_leakage"

    # A pair-level validation failure is a 400 with the preference error code.
    status, _h, body = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/preferences",
        {"pairs": [{"prompt": "q", "chosen": "x", "rejected": "x"}]},
        headers=_auth(daemon),
    )
    assert status == 400
    assert body["error"]["code"] == "preference_capture_error"


def test_http_capture_redacts_secret_and_preserves_clean_pairs(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    secret = "sk-test1234567890abcdef"
    pairs = _synthetic_pairs(2)
    pairs.append(
        {
            "prompt": f"My key is {secret}; set it up.",
            "chosen": "Use a secrets manager.",
            "rejected": "Hardcode it.",
        }
    )
    manifest = _capture_dataset_raw(daemon, {"pairs": pairs})
    assert manifest["redaction_count"] > 0
    stored = Path(manifest["pairs_path"])
    assert secret not in stored.read_text(encoding="utf-8")
    assert secret not in json.dumps(manifest)


# MARK: - 9. Full bounded DPO run through the fake worker (criterion 2)


def test_bounded_dpo_run_on_24_pairs_raises_margin_and_saves_adapter(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, models_root = lab_daemon
    base_weights = models_root / BASE_MODEL / "model.safetensors"
    mtime_before = base_weights.stat().st_mtime_ns

    manifest = _capture_dataset(daemon, _synthetic_pairs(24))
    held = [
        {
            "prompt": f"held out question {i}",
            "chosen": f"held good {i}",
            "rejected": f"held bad {i}",
            "held_out": True,
            "template_family": "held_family",
        }
        for i in range(2)
    ]
    manifest = _capture_dataset(daemon, held, dataset_id=manifest["dataset_id"])
    assert manifest["pair_count"] == 24 and manifest["held_out_count"] == 2

    started = _start_dpo(daemon, manifest["dataset_id"], iters=40, batch_size=4)
    job_id, adapter_id = started["job_id"], started["adapter_id"]
    assert adapter_id.startswith("dpo_")
    assert started["pair_count"] == 24
    assert started["job"]["metadata"]["method"] == "dpo"
    assert started["job"]["metadata"]["shared_base_weights"] is True
    # Budget: the lease estimate fits the 37.35 GiB envelope.
    assert started["estimated_memory_bytes"] <= default_48gb_envelope().available_for_model_bytes

    status, frames = _read_sse_events(
        daemon.port, f"/v1/labs/jobs/{job_id}/events", headers=_auth(daemon)
    )
    assert status == 200
    names = [f["event"] for f in frames]
    assert "completed" in names and "failed" not in names
    steps = [f["payload"]["data"] for f in frames if f["event"] == "step"]
    assert [s["step"] for s in steps] == list(range(1, 41))
    for key in (
        "dpo_loss",
        "reward_margin",
        "chosen_reward",
        "rejected_reward",
        "win_accuracy",
        "kl_divergence",
        "kl_estimator",
        "kl_units",
        "learning_rate",
        "grad_norm",
        "peak_memory_gb",
        "beta_is_measured_kl",
    ):
        assert key in steps[0], key
    assert all(s["beta_is_measured_kl"] is False for s in steps)

    # The reference cache is announced (shared base, units in nats).
    assert "reference_cache" in names

    # Margin genuinely rises under the real DPO objective + analytic gradients.
    head = sum(s["reward_margin"] for s in steps[:5]) / 5
    tail = sum(s["reward_margin"] for s in steps[-5:]) / 5
    assert tail > head, (head, tail)
    assert steps[-1]["dpo_loss"] < steps[0]["dpo_loss"]

    # KL is measured, non-negative-ish, and not the stand-in for beta.
    kls = [s["kl_divergence"] for s in steps]
    assert all(k is not None for k in kls)
    assert all(s["kl_estimator"] == "schulman_k3_nats" for s in steps)
    assert all(k >= 0.0 for k in kls)  # k3 is non-negative by construction
    assert max(kls) > 0.0
    assert any(abs(k - 0.1) > 1e-9 for k in kls)  # not just echoing beta
    assert kls[-1] > kls[0]  # drift from the frozen reference grows

    # Artifacts: a standard loadable LoRA adapter directory.
    adapter_dir = daemon.adapters_dir / adapter_id
    weights = adapter_dir / "adapters.safetensors"
    assert weights.is_file()
    raw = weights.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    assert len(json.loads(raw[8 : 8 + header_len].decode("utf-8"))) >= 1
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["fine_tune_type"] == "lora"
    man = json.loads((adapter_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["method"] == "dpo"
    assert man["provenance"] == "numpy_reference"
    assert man["adapter_id"] == adapter_id
    assert man["base_model"] == BASE_MODEL
    assert man["dataset_sha256"] == manifest["dataset_sha256"]
    assert man["reference_check"]["tolerance"] == REFERENCE_LOGPROB_TOLERANCE
    assert man["reference_check"]["within_tolerance"] is True
    assert man["initial_reward_margin"] is not None
    assert man["pair_count"] == 24
    assert not (adapter_dir / "checkpoint").exists()  # transient checkpoint cleaned

    # Base weights untouched; lease released; adapter listed.
    assert base_weights.stat().st_mtime_ns == mtime_before
    _wait_leases_released(daemon)
    status, _h, adapters = _http_request(
        daemon.port, "GET", "/v1/labs/adapters", headers=_auth(daemon)
    )
    assert status == 200
    assert adapter_id in [a["adapter_id"] for a in adapters["adapters"]]


def test_precache_mode_and_kl_none_report_honestly(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(8))
    started = _start_dpo(
        daemon,
        manifest["dataset_id"],
        iters=4,
        reference_mode="precache",
        kl_estimator="none",
    )
    final = _wait_for_job_status(daemon, started["job_id"], {"completed", "failed"})
    assert final["status"] == "completed", final
    steps = [
        e.data for e in daemon.jobs.buffered_events(started["job_id"]) if e.event == "step"
    ]
    assert len(steps) == 4
    for step in steps:
        # No estimator -> KL is absent with a reason, never a fabricated number.
        assert step["kl_divergence"] is None
        assert step["kl_absent_reason"]
    cache = [
        e.data
        for e in daemon.jobs.buffered_events(started["job_id"])
        if e.event == "reference_cache"
    ]
    assert cache and cache[0]["mode"] == "precache"
    assert cache[0]["shared_base_weights"] is True


def test_start_dpo_validation_errors(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(3))

    def _post(body: dict[str, Any]) -> tuple[int, Any]:
        status, _h, out = _http_request(
            daemon.port, "POST", "/v1/labs/training/dpo", body, headers=_auth(daemon)
        )
        return status, out

    status, out = _post(dict(CFG))
    assert status == 400 and out["error"]["code"] == "preference_capture_error"
    status, out = _post({**CFG, "dataset_id": "pref_missing"})
    assert status == 404
    status, out = _post(
        {
            "base_model": BASE_MODEL,
            "dataset_id": manifest["dataset_id"],
            "max_prompt_length": 300,
            "max_seq_length": 256,
        }
    )
    assert status in {400, 422}
    assert daemon.memory_lease.active_leases() == []
    assert daemon.jobs.list_jobs() == [] or all(
        j.kind != "dpo_training" for j in daemon.jobs.list_jobs()
    )


@pytest.mark.parametrize(
    ("verify_reference", "extra_reserve"), [(False, 0), (True, 0), (True, 4096)]
)
def test_start_dpo_reserves_server_floor_and_standalone_reference_weights(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    verify_reference: bool,
    extra_reserve: int,
) -> None:
    daemon, _o, models_root = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(3))
    settings = {**CFG, "iters": 2, "checkpoint_every": 2, "verify_reference": verify_reference}
    checkpoint = models_root / BASE_MODEL
    shared_estimate = estimate_dpo_training_memory_bytes(
        config=MlxDpoConfig.model_validate(settings),
        weight_bytes=estimate_model_bytes(BASE_MODEL, checkpoint_path=checkpoint),
    )
    standalone_bytes = (checkpoint / "model.safetensors").stat().st_size
    required = shared_estimate + (standalone_bytes if verify_reference else 0)
    requested = required + extra_reserve if extra_reserve else 0

    status, _h, started = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/dpo",
        {**settings, "dataset_id": manifest["dataset_id"], "estimated_memory_bytes": requested},
        headers=_auth(daemon),
    )
    assert status == 202, started
    assert started["estimated_memory_bytes"] == required + extra_reserve
    assert started["lease"]["estimated_bytes"] == required + extra_reserve
    status, frames = _read_sse_events(
        daemon.port, f"/v1/labs/jobs/{started['job_id']}/events", headers=_auth(daemon)
    )
    assert status == 200
    assert frames[-1]["event"] == "completed"
    _wait_leases_released(daemon)


def test_start_dpo_zero_override_cannot_bypass_budget_rejection(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(3))
    monkeypatch.setattr(
        "pip_chat.daemon.estimate_model_bytes",
        lambda *args, **kwargs: daemon.memory_lease.available_for_model_bytes,
    )
    status, _h, rejected = _http_request(
        daemon.port,
        "POST",
        "/v1/labs/training/dpo",
        {**CFG, "dataset_id": manifest["dataset_id"], "estimated_memory_bytes": 0},
        headers=_auth(daemon),
    )
    assert status == 409, rejected
    assert rejected["error"]["code"] == "memory_pressure"
    assert daemon.memory_lease.active_leases() == []
    assert not daemon.jobs.list_jobs()


# MARK: - 10. Cancel, pause/resume and lease release


@pytest.mark.parametrize("failure", ["lease", "launch"])
def test_dpo_start_failures_remove_prepared_inputs(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    daemon, _o, _m = lab_daemon
    dataset = _capture_dataset(daemon, _synthetic_pairs(2))
    prepared: list[Path] = []

    def _snapshot(root: Path, dataset_id: str, destination: Path) -> dict[str, Any]:
        manifest = mlx_dpo.snapshot_preference_dataset(root, dataset_id, destination)
        prepared.append(destination)
        return manifest

    def _fail_launch(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected DPO launch failure")

    monkeypatch.setattr("pip_chat.daemon.snapshot_preference_dataset", _snapshot)
    if failure == "lease":
        monkeypatch.setattr(
            "pip_chat.daemon.estimate_model_bytes",
            lambda *args, **kwargs: daemon.memory_lease.available_for_model_bytes,
        )
    else:
        monkeypatch.setattr(daemon.jobs, "run_in_background", _fail_launch)

    status, _h, body = _http_request(
        daemon.port, "POST", "/v1/labs/training/dpo",
        {**CFG, "dataset_id": dataset["dataset_id"]}, headers=_auth(daemon),
    )
    assert status == (409 if failure == "lease" else 500), body
    (inputs,) = prepared
    _wait_job_inputs_removed(inputs)
    assert daemon.memory_lease.active_leases() == []
    assert all(job.status.is_terminal for job in daemon.jobs.list_jobs())


def test_dpo_worker_reads_revision_bound_before_concurrent_append(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon, _o, _m = lab_daemon
    train = {**_synthetic_pairs(1)[0], "pair_id": "start-train"}
    held = {
        "prompt": "Describe the held-out synthetic gear.",
        "chosen": "A synthetic gear rotates around its axle.",
        "rejected": "A synthetic gear consists of paper petals.",
        "pair_id": "start-held",
        "held_out": True,
        "template_family": "held_family",
    }
    initial = _capture_dataset(daemon, [train, held])
    expected_train = Path(initial["pairs_path"]).read_bytes()
    expected_held = Path(initial["held_out_path"]).read_bytes()
    worker_ready, read_inputs = Event(), Event()
    worker_params: list[dict[str, Any]] = []
    original_train = daemon.mlx_worker.train_dpo

    def _train(params: dict[str, Any], **kwargs: Any) -> Iterator[Any]:
        worker_params.append(params)
        worker_ready.set()
        assert read_inputs.wait(5)
        yield from original_train(params, **kwargs)

    monkeypatch.setattr(daemon.mlx_worker, "train_dpo", _train)
    started = _start_dpo(daemon, initial["dataset_id"], iters=2)
    try:
        assert worker_ready.wait(5)
        updated = _capture_dataset(
            daemon,
            [
                _synthetic_pairs(1, prefix="Later ")[0],
                {
                    **held,
                    "prompt": "Explain a second held-out synthetic widget.",
                    "pair_id": "later-held",
                },
            ],
            dataset_id=initial["dataset_id"],
        )
        assert updated["pair_count"] == updated["held_out_count"] == 2
        assert updated["dataset_sha256"] != initial["dataset_sha256"]
        assert not Path(initial["pairs_path"]).exists()
        snapshot = Path(worker_params[0]["pairs_path"])
        assert snapshot.read_bytes() == expected_train
        assert Path(worker_params[0]["held_out_path"]).read_bytes() == expected_held
    finally:
        read_inputs.set()

    metadata = started["job"]["metadata"]
    assert metadata["pair_count"] == metadata["held_out_count"] == 1
    assert metadata["dataset_sha256"] == initial["dataset_sha256"]
    job_id = started["job_id"]
    final = _wait_for_job_status(daemon, job_id, {"completed", "failed"})
    assert final["status"] == "completed", final
    (pairs,) = [
        event.data for event in daemon.jobs.buffered_events(job_id) if event.event == "pairs"
    ]
    assert [pair["pair_id"] for pair in pairs["pairs"]] == ["start-train"]
    adapter_manifest = daemon.adapters_dir / started["adapter_id"] / "manifest.json"
    assert json.loads(adapter_manifest.read_text())["dataset_sha256"] == initial["dataset_sha256"]
    _wait_job_inputs_removed(snapshot.parent)


def test_incomplete_preference_revision_cannot_start_training(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    initial = _capture_dataset(daemon, _synthetic_pairs(2))
    Path(initial["held_out_path"]).unlink()
    dataset_id = initial["dataset_id"]
    for method, route, payload in (
        ("GET", f"/v1/labs/preferences/{dataset_id}", None),
        ("POST", "/v1/labs/training/dpo", {**CFG, "dataset_id": dataset_id}),
    ):
        status, _h, result = _http_request(
            daemon.port, method, route, payload, headers=_auth(daemon)
        )
        assert status == 400, result
        assert "incomplete preference revision" in result["error"]["message"]
    assert daemon.jobs.list_jobs() == []
    assert daemon.memory_lease.active_leases() == []


def test_dpo_worker_rejects_damaged_snapshot_and_cleans_up(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon, _o, _m = lab_daemon
    initial = _capture_dataset(daemon, _synthetic_pairs(2))
    original_train = daemon.mlx_worker.train_dpo
    snapshots: list[Path] = []

    def _train(params: dict[str, Any], **kwargs: Any) -> Iterator[Any]:
        path = Path(params["pairs_path"])
        snapshots.append(path.parent)
        path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
        yield from original_train(params, **kwargs)

    monkeypatch.setattr(daemon.mlx_worker, "train_dpo", _train)
    started = _start_dpo(daemon, initial["dataset_id"], iters=2)
    final = _wait_for_job_status(daemon, started["job_id"], {"completed", "failed"})
    assert final["status"] == "failed", final
    assert "do not match the validated preference revision" in final["error"]
    _wait_job_inputs_removed(snapshots[0])
    _wait_leases_released(daemon)


@pytest.mark.parametrize("pause_before_cancel", [False, True])
def test_dpo_cancel_is_fast_and_releases_lease(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    monkeypatch: pytest.MonkeyPatch,
    pause_before_cancel: bool,
) -> None:
    daemon, _o, _m = lab_daemon
    manifest = _capture_dataset(daemon, _synthetic_pairs(8))
    original_train = daemon.mlx_worker.train_dpo
    snapshots: list[Path] = []

    def _train(params: dict[str, Any], **kwargs: Any) -> Iterator[Any]:
        snapshots.append(Path(params["pairs_path"]).parent)
        yield from original_train(params, **kwargs)

    monkeypatch.setattr(daemon.mlx_worker, "train_dpo", _train)
    started = _start_dpo(
        daemon,
        manifest["dataset_id"],
        iters=200,
        extra_options={"step_delay_s": 0.1},
    )
    job_id = started["job_id"]
    _wait_for_steps(daemon, job_id, 1)
    if pause_before_cancel:
        status, _h, paused = _http_request(
            daemon.port, "POST", f"/v1/labs/jobs/{job_id}/pause", {}, headers=_auth(daemon)
        )
        assert status == 200 and paused["status"] == "paused", paused
    assert snapshots[0].is_dir()

    t0 = time.perf_counter()
    status, _h, body = _http_request(
        daemon.port,
        "POST",
        f"/v1/labs/jobs/{job_id}/cancel",
        {"reason": "stop"},
        headers=_auth(daemon),
    )
    elapsed = time.perf_counter() - t0
    assert status == 200, body
    assert body["status"] == "cancelled"
    assert elapsed < 2.0
    _wait_leases_released(daemon)
    _wait_job_inputs_removed(snapshots[0])
    assert daemon.mlx_worker.memory_stats().active_bytes == 0
    # No finished adapter is published for a cancelled run.
    assert not (daemon.adapters_dir / started["adapter_id"] / "manifest.json").exists()


def test_dpo_pause_then_resume_completes_all_steps(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon, _o, _m = lab_daemon
    held = {
        "prompt": "Which direction does the held-out spring stretch?",
        "chosen": "The spring stretches along its main axis.",
        "rejected": "The spring stretches towards the floor in every case.",
        "held_out": True,
        "template_family": "held_family",
    }
    manifest = _capture_dataset(daemon, [*_synthetic_pairs(8), held])
    original_train = daemon.mlx_worker.train_dpo
    attempts: list[tuple[Path, bytes, bytes, str]] = []

    def _train(params: dict[str, Any], **kwargs: Any) -> Iterator[Any]:
        path = Path(params["pairs_path"])
        held_path = Path(params["held_out_path"])
        attempts.append((path, path.read_bytes(), held_path.read_bytes(), params["dataset_sha256"]))
        yield from original_train(params, **kwargs)

    monkeypatch.setattr(daemon.mlx_worker, "train_dpo", _train)
    started = _start_dpo(
        daemon,
        manifest["dataset_id"],
        iters=14,
        checkpoint_every=7,
        extra_options={"step_delay_s": 0.04},
    )
    job_id, adapter_id = started["job_id"], started["adapter_id"]
    _wait_for_steps(daemon, job_id, 2)

    status, _h, paused = _http_request(
        daemon.port,
        "POST",
        f"/v1/labs/jobs/{job_id}/pause",
        {"reason": "break"},
        headers=_auth(daemon),
    )
    assert status == 200, paused
    assert paused["status"] == "paused"
    paused_step = paused["job"]["metadata"]["paused_step"]
    assert 2 <= paused_step < 14
    ckpt = Path(paused["job"]["metadata"]["checkpoint_path"])
    assert (ckpt / "adapters.safetensors").is_file()
    assert (ckpt / "checkpoint_state.json").is_file()
    _wait_leases_released(daemon)

    dataset_id = manifest["dataset_id"]
    new_manifest = _capture_dataset(
        daemon, _synthetic_pairs(1, prefix="Later "), dataset_id=dataset_id
    )
    assert new_manifest["dataset_sha256"] != manifest["dataset_sha256"]
    status, _h, deleted = _http_request(
        daemon.port, "DELETE", f"/v1/labs/preferences/{dataset_id}", headers=_auth(daemon)
    )
    assert status == 200 and deleted["deleted"] == dataset_id
    assert attempts[0][0].is_file()

    status, _h, resumed = _http_request(
        daemon.port, "POST", f"/v1/labs/jobs/{job_id}/resume", {}, headers=_auth(daemon)
    )
    assert status == 200, resumed
    final = _wait_for_job_status(daemon, job_id, {"completed", "failed"})
    assert final["status"] == "completed", final
    steps = [e.data["step"] for e in daemon.jobs.buffered_events(job_id) if e.event == "step"]
    assert steps[-1] == 14
    assert set(steps) == set(range(1, 15))
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    pairs_events = [e for e in daemon.jobs.buffered_events(job_id) if e.event == "pairs"]
    assert [e.data["pair_count"] for e in pairs_events] == [8, 8]
    man = json.loads(
        (daemon.adapters_dir / adapter_id / "manifest.json").read_text(encoding="utf-8")
    )
    assert man["method"] == "dpo"
    assert man["dataset_sha256"] == manifest["dataset_sha256"]
    _wait_job_inputs_removed(attempts[0][0].parent)
    _wait_leases_released(daemon)


# MARK: - 11. Capabilities & worker surface


def test_worker_capabilities_advertise_dpo_and_labs_capability_flag(
    lab_daemon: tuple[ChatDaemon, _StubOllamaControl, Path],
) -> None:
    daemon, _o, _m = lab_daemon
    from pip_chat.mlx_worker import FakeMlxBackend

    assert FakeMlxBackend().capabilities().get("supports_dpo") is True
    assert daemon.mlx_worker is not None

    status, _h, cap = _http_request(
        daemon.port, "GET", "/v1/labs/capabilities", headers=_auth(daemon)
    )
    assert status == 200
    assert "dpo_supported" in cap
    # Default provider is a black-box endpoint, so DPO is honestly unavailable.
    assert cap["dpo_supported"] is False
    assert "dpo" in cap["unavailable_reasons"]
