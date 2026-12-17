"""MLX implementation of the GRPO objective for private, bounded job inputs.

This module is not exposed by the daemon until job lifecycle integration is
complete. It performs no downloads and imports MLX only inside the worker.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pip_workbenches.training.errors import TrainingBudgetExceededError, TrainingCancelledError
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.methods.dpo.mlx_dpo import (
    _sequence_and_token_logprobs,
    collect_lora_modules,
    compute_reference_logprobs,
)
from pip_workbenches.training.methods.grpo.mlx_grpo import (
    MlxGrpoConfig,
    TrustedTask,
    collate_rollout_tokens,
    load_task_snapshot,
    mlx_grpo_loss,
    sample_group,
    score_group,
)
from pip_workbenches.training.mlx_lora import (
    LORA_ADAPTER_MANIFEST_SCHEMA,
    PRIVATE_DIR_MODE,
    PRIVATE_FILE_MODE,
    _file_sha256,
    _fingerprint_model_dir,
    _global_grad_norm,
    _now_ms,
    _render_messages_for_sft,
    _reversible_grad_checkpoint,
    _save_adapter_config,
    _save_mlx_checkpoint,
    _verify_model_dir_untouched,
    compute_learning_rate,
    resolve_lora_keys,
)


def _model_revision(path: Path) -> str:
    """Hash checkpoint files so pause/resume cannot silently change the base."""
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise ValueError("empty model checkpoint")
    for item in files:
        name = item.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(bytes.fromhex(_file_sha256(item)))
    return digest.hexdigest()


def validate_resume_checkpoint(
    resume_path: Path,
    adapter_dir: Path,
    *,
    config: MlxGrpoConfig,
    snapshot_sha256: str,
    base_revision: str,
) -> tuple[int, int]:
    """Verify checkpoint ownership, revisions and bounds before loading weights."""
    expected_path = adapter_dir / "checkpoint"
    if expected_path.is_symlink() or resume_path.resolve() != expected_path.resolve():
        raise ValueError("checkpoint is not owned by this adapter")
    state = json.loads((resume_path / "checkpoint_state.json").read_text(encoding="utf-8"))
    expected_config = config.model_dump(mode="json")
    expected_config["resume_from"] = None
    if (
        state.get("dataset_sha256") != snapshot_sha256
        or state.get("adapter_id") != adapter_dir.name
        or state.get("hyperparameters") != expected_config
        or state.get("base_revision_sha256") != base_revision
    ):
        raise ValueError("checkpoint does not match the job revision and configuration")
    weights_path = resume_path / "adapters.safetensors"
    opt_path = resume_path / "optimizer_state.safetensors"
    if (
        state.get("adapter_weights_sha256") != _file_sha256(weights_path)
        or state.get("optimizer_state_sha256")
        != (_file_sha256(opt_path) if opt_path.is_file() else None)
    ):
        raise ValueError("checkpoint weights do not match the saved revision")
    completed = int(state["step"])
    tokens_used = int(state["trained_tokens"])
    if not 0 <= completed <= config.iters or not 0 <= tokens_used <= config.max_rollout_tokens:
        raise ValueError("invalid checkpoint progress")
    return completed, tokens_used


def run_mlx_grpo_training(
    *,
    config: MlxGrpoConfig,
    snapshot_path: Path,
    snapshot_sha256: str,
    model_path: Path,
    max_peak_bytes: int,
    cancel_event: threading.Event,
    emit: Callable[[str, dict[str, Any]], None],
    adapter_dir: Path | None = None,
    pause_event: threading.Event | None = None,
    job_owner: str | None = None,
) -> dict[str, Any]:
    """Perform bounded group updates; caller supplies the private worker context.

    Memory is sampled at model/load, generation and evaluated update boundaries;
    it is not a hard instantaneous allocation cap. The caller must additionally
    enforce a wall watchdog and retain the memory lease for the entire job.
    """
    if max_peak_bytes <= 0 or not model_path.is_dir():
        raise ValueError("invalid worker memory budget or model path")
    if config.resume_from and adapter_dir is None:
        raise ValueError("GRPO resume requires its original adapter directory")
    dataset = load_task_snapshot(snapshot_path, snapshot_sha256, SplitFirewall())
    records = dataset["train"]
    mx = importlib.import_module("mlx.core")
    nn = importlib.import_module("mlx.nn")
    optim = importlib.import_module("mlx.optimizers")
    mlx_lm = importlib.import_module("mlx_lm")
    tuner = importlib.import_module("mlx_lm.tuner.utils")
    sampler_module = importlib.import_module("mlx_lm.sample_utils")
    started = time.monotonic()
    tokens_used = 0

    def check_budget() -> None:
        if cancel_event.is_set():
            raise TrainingCancelledError("GRPO job cancelled")
        if time.monotonic() - started > config.max_wall_seconds:
            raise TrainingBudgetExceededError("wall time exceeded", stage="max_wall_seconds")
        peak = int(mx.get_peak_memory())
        if peak > max_peak_bytes:
            raise TrainingBudgetExceededError("measured MLX peak exceeded", stage="max_peak_bytes")

    before = _fingerprint_model_dir(model_path)
    base_revision = _model_revision(model_path)
    mx.reset_peak_memory()
    mx.random.seed(config.seed)
    model, tokenizer = mlx_lm.load(str(model_path))[:2]
    check_budget()
    model.freeze()
    layers, keys = resolve_lora_keys(model, config.num_layers, config.target_modules)
    tuner.linear_to_lora_layers(model, layers, {
        "rank": config.lora_rank, "scale": config.lora_scale,
        "dropout": config.lora_dropout, "keys": keys,
    })
    if not collect_lora_modules(model):
        raise ValueError("no LoRA modules were injected")
    mlx_utils = importlib.import_module("mlx.utils")
    adapter_bytes = sum(
        int(value.nbytes) for _, value in mlx_utils.tree_flatten(model.trainable_parameters())
    )
    # Covers staging and previous checkpoints, two optimizer moments, final
    # weights and metadata. Refuse before creating any adapter files.
    if adapter_bytes * 24 + 8 * 1024 * 1024 > config.max_disk_bytes:
        raise TrainingBudgetExceededError("adapter storage budget insufficient", stage="disk")
    optimizer = optim.AdamW(learning_rate=config.learning_rate, weight_decay=config.weight_decay)
    if adapter_dir is not None and not config.resume_from:
        adapter_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=False, exist_ok=False)
        if job_owner:
            marker = adapter_dir / ".grpo-owner"
            marker.write_text(job_owner, encoding="utf-8")
            os.chmod(marker, PRIVATE_FILE_MODE)
    sampler = sampler_module.make_sampler(temp=config.temperature)
    eos_raw = getattr(tokenizer, "eos_token_ids", None)
    if eos_raw is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        eos_raw = [] if eos is None else [eos]
    eos_ids = frozenset(int(token) for token in eos_raw)
    pad = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(pad) if isinstance(pad, int) else (next(iter(eos_ids)) if eos_ids else 0)

    def objective(
        active_model: Any, inputs: Any, targets: Any, mask: Any,
        old: Any, reference: Any, advantages: Any,
    ) -> tuple[Any, Any]:
        _, current = _sequence_and_token_logprobs(active_model, inputs, targets, mask, mx=mx)
        return mlx_grpo_loss(
            mx, current_logprobs=current, old_logprobs=old, reference_logprobs=reference,
            token_mask=mask, advantages=advantages, clip_epsilon=config.clip_epsilon,
            beta=config.beta,
        )

    loss_and_grad = nn.value_and_grad(model, objective)
    last_step: dict[str, Any] = {}
    completed = 0
    if config.resume_from:
        assert adapter_dir is not None
        resume_path = Path(config.resume_from).resolve()
        completed, tokens_used = validate_resume_checkpoint(
            resume_path, adapter_dir, config=config,
            snapshot_sha256=snapshot_sha256, base_revision=base_revision,
        )
        weights_path = resume_path / "adapters.safetensors"
        opt_path = resume_path / "optimizer_state.safetensors"
        weights = list(mx.load(str(weights_path)).items())
        model.load_weights(weights, strict=False)
        if opt_path.is_file():
            optimizer.state = mlx_utils.tree_unflatten(list(mx.load(str(opt_path)).items()))
        mx.eval(model.state, optimizer.state)
        emit("resumed", {"step": completed, "checkpoint_path": str(resume_path)})

    def save_checkpoint(step: int) -> Path:
        if adapter_dir is None:
            raise ValueError("checkpoint requires a private adapter directory")
        # Resume paths are runtime state, not part of the frozen job config.
        checkpoint_config = config.model_copy(update={"resume_from": None})
        checkpoint = _save_mlx_checkpoint(
            checkpoint_dir=adapter_dir / "checkpoint", model=model, optimizer=optimizer,
            effective_layers=layers, config=checkpoint_config, resolved_keys=keys, step=step,
            adapter_id=adapter_dir.name, dataset_id=None, dataset_sha256=snapshot_sha256,
            last_train_loss=None, last_val_loss=None, initial_train_loss=None,
            initial_val_loss=None, trained_tokens=tokens_used,
        )
        state_path = checkpoint / "checkpoint_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        weights_path = checkpoint / "adapters.safetensors"
        opt_path = checkpoint / "optimizer_state.safetensors"
        state.update({
            "base_revision_sha256": base_revision,
            "adapter_weights_sha256": _file_sha256(weights_path),
            "optimizer_state_sha256": _file_sha256(opt_path) if opt_path.is_file() else None,
        })
        staged = checkpoint / ".checkpoint-state.pending"
        staged.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
        os.chmod(staged, PRIVATE_FILE_MODE)
        staged.replace(state_path)
        check_disk()
        return checkpoint

    def check_disk() -> None:
        if adapter_dir is not None:
            used = sum(path.stat().st_size for path in adapter_dir.rglob("*") if path.is_file())
            if used > config.max_disk_bytes:
                raise TrainingBudgetExceededError("adapter storage limit exceeded", stage="disk")

    for step in range(completed + 1, config.iters + 1):
        check_budget()
        if pause_event is not None and pause_event.is_set():
            checkpoint = save_checkpoint(completed)
            _verify_model_dir_untouched(model_path, before)
            if _model_revision(model_path) != base_revision:
                raise ValueError("base checkpoint changed during training")
            data = {"status": "paused", "step": completed, "checkpoint_path": str(checkpoint)}
            emit("paused", data)
            return data
        mx.random.seed(config.seed + step)
        row = records[(step - 1) % len(records)]
        expected = row["expected"]
        if row["verifier"] == "math":
            task = TrustedTask.math(expected)
        elif row["verifier"] == "json":
            task = TrustedTask.json(expected)
        else:
            task = TrustedTask.python(expected)
        prompt = _render_messages_for_sft(
            tokenizer, [{"role": "user", "content": row["prompt"]}], add_generation_prompt=True
        )
        prompt_ids = tuple(int(value) for value in tokenizer.encode(prompt))
        if not prompt_ids or len(prompt_ids) + config.max_new_tokens > config.max_seq_length:
            raise ValueError("prompt and generation exceed the configured sequence limit")
        model.eval()

        if tokens_used + config.group_size * config.max_new_tokens > config.max_rollout_tokens:
            raise TrainingBudgetExceededError(
                "rollout token limit exceeded", stage="rollout_tokens"
            )

        def generate(tokens: tuple[int, ...] = prompt_ids) -> Any:
            return mlx_lm.stream_generate(
                model, tokenizer, list(tokens), max_tokens=config.max_new_tokens, sampler=sampler
            )

        attempts, completions = sample_group(
            generate, group_size=config.group_size, abort_check=check_budget,
            max_new_tokens=config.max_new_tokens, eos_token_ids=eos_ids,
        )
        tokens_used += sum(len(tokens) for tokens in completions)
        if tokens_used > config.max_rollout_tokens:
            raise TrainingBudgetExceededError(
                "rollout token limit exceeded", stage="rollout_tokens"
            )
        group = score_group(task, attempts, check_budget)
        statuses = tuple(item["status"] for item in group.event_rollouts())
        measured_kl: float | None = None
        if any(status == "completed" for status in statuses):
            inputs, targets, masks = collate_rollout_tokens(
                prompt_ids, completions, statuses, pad_token_id=pad_id
            )
            x, y, mask = mx.array(inputs), mx.array(targets), mx.array(masks)
            _, old = _sequence_and_token_logprobs(model, x, y, mask, mx=mx)
            _, reference = compute_reference_logprobs(model, x, y, mask, mx=mx)
            mx.eval(old, reference)
            check_budget()
            advantages = mx.array(group.advantages.advantages, dtype=mx.float32)
            model.train()
            if group.advantages.update_skipped:
                loss, kl = objective(model, x, y, mask, old, reference, advantages)
                mx.eval(loss, kl)
            else:
                with _reversible_grad_checkpoint(model, config.grad_checkpoint):
                    (loss, kl), gradients = loss_and_grad(
                        model, x, y, mask, old, reference, advantages
                    )
                    mx.eval(loss, kl, gradients)
                tree_flatten = importlib.import_module("mlx.utils").tree_flatten
                arrays = [value for _, value in tree_flatten(gradients)]
                if not math.isfinite(float(loss.item())) or not all(
                    bool(mx.all(mx.isfinite(value)).item()) for value in arrays
                ):
                    raise ValueError("non-finite GRPO loss or gradient")
                grad_norm = _global_grad_norm(gradients, mx, tree_flatten)
                if not math.isfinite(grad_norm):
                    raise ValueError("non-finite GRPO gradient norm")
                if config.max_grad_norm is not None and grad_norm > config.max_grad_norm:
                    scale = config.max_grad_norm / (grad_norm + 1e-6)
                    gradients = mlx_utils.tree_map(lambda value, s=scale: value * s, gradients)
                optimizer.learning_rate = compute_learning_rate(
                    step, total_steps=config.iters, base_lr=config.learning_rate,
                    schedule=config.lr_schedule, warmup_steps=config.warmup_steps,
                )
                check_budget()
                optimizer.update(model, gradients)
                mx.eval(model.state, optimizer.state)
            measured_kl = float(kl.item())
            if not math.isfinite(measured_kl):
                raise ValueError("non-finite KL measurement")
            check_budget()
        row_events = group.event_rollouts()
        last_step = {
            "step": step, "total_steps": config.iters, "task_id": row["task_id"],
            "mean_reward": group.advantages.group_mean,
            "pass_rate": sum(result.passed for result in group.verifications) / len(attempts),
            "advantage_std": (
                sum(value * value for value in group.advantages.advantages) / len(attempts)
            ) ** 0.5,
            "kl_divergence": measured_kl,
            "kl_estimator": "schulman_k3_nats" if measured_kl is not None else None,
            "kl_units": "nats" if measured_kl is not None else None,
            "kl_sampling_provenance": (
                "sampled completion tokens from temperature-scaled policy; "
                "log probabilities measured under untempered policy and adapter-off reference"
            ) if measured_kl is not None else None,
            "kl_absent_reason": None if measured_kl is not None else "no trainable tokens",
            "mean_response_len": sum(len(row) for row in completions) / len(attempts),
            "update_skipped": group.advantages.update_skipped,
            "progress": step / config.iters, "peak_memory_bytes": int(mx.get_peak_memory()),
            "rollouts": row_events,
        }
        emit("step", last_step)
        completed = step
        if adapter_dir is not None and step % config.checkpoint_every == 0:
            checkpoint = save_checkpoint(step)
            emit("checkpoint", {"step": step, "checkpoint_path": str(checkpoint)})
    _verify_model_dir_untouched(model_path, before)
    if _model_revision(model_path) != base_revision:
        raise ValueError("base checkpoint changed during training")
    result = {
        "steps_completed": config.iters, "rollout_tokens": tokens_used,
        "peak_memory_bytes": int(mx.get_peak_memory()), "last_step": last_step,
        "base_weights_verified_untouched": True,
    }
    if adapter_dir is not None:
        weight_path = adapter_dir / "adapters.safetensors"
        mx.save_safetensors(
            str(weight_path), dict(mlx_utils.tree_flatten(model.trainable_parameters()))
        )
        os.chmod(weight_path, PRIVATE_FILE_MODE)
        _save_adapter_config(
            adapter_dir, effective_layers=layers, config=config, resolved_keys=keys
        )
        manifest = {
            "schema_version": LORA_ADAPTER_MANIFEST_SCHEMA, "adapter_id": adapter_dir.name,
            "name": adapter_dir.name, "base_model": config.base_model,
            "base_model_path": str(model_path), "dataset_sha256": snapshot_sha256,
            "base_revision_sha256": base_revision,
            "created_at_ms": _now_ms(), "updated_at_ms": _now_ms(),
            "provenance": "live_mlx", "status": "completed", "method": "grpo",
            "hyperparameters": config.model_dump(mode="json"),
            "resolved_lora_keys": list(keys), "effective_layers": layers,
            "steps_completed": config.iters, "total_steps": config.iters,
            "trainable_parameters": sum(
                int(value.size) for _, value in mlx_utils.tree_flatten(model.trainable_parameters())
            ),
            "total_parameters": sum(
                int(value.size) for _, value in mlx_utils.tree_flatten(model.parameters())
            ),
            "peak_memory_gb": int(mx.get_peak_memory()) / (1024 ** 3),
            "adapter_path": str(adapter_dir), "weights_file": weight_path.name,
            "config_file": "adapter_config.json", "weights_sha256": _file_sha256(weight_path),
            "base_weights_verified_untouched": True,
        }
        # The daemon publishes this manifest only while atomically completing
        # the job; a simultaneous cancel cannot expose partial artifacts.
        manifest_path = adapter_dir / ".manifest.pending"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        os.chmod(manifest_path, PRIVATE_FILE_MODE)
        check_disk()
        result["adapter_path"] = str(adapter_dir)
    return result
