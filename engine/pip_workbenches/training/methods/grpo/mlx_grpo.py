"""Verifier-backed rollout scoring primitives for the future MLX GRPO worker.

This module does not launch training or accept filesystem datasets. Callers must
first validate dataset provenance and the held-out firewall, then bind the
trusted answer separately from untrusted generated completions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from pip_chat.memory_lease import GIB, MIB
from pip_workbenches.training.contracts import RewardVerification
from pip_workbenches.training.errors import TrainingBudgetExceededError, TrainingCancelledError
from pip_workbenches.training.firewall import LeakCandidate, SplitFirewall
from pip_workbenches.training.methods.grpo.local_verifiers import (
    parse_finite_json_float,
    validate_json_schema,
    verify_json,
    verify_math,
)
from pip_workbenches.training.methods.grpo.objective import (
    GroupAdvantageResult,
    compute_group_advantages,
)
from pip_workbenches.training.mlx_lora import MlxLoraConfig, validate_dataset_import_path

GRPO_TASK_SCHEMA = "pip.grpo.tasks.v1"
_MAX_TASK_DATASET_BYTES = 16 * 1024 * 1024


def read_task_dataset_file(raw_path: str | Path) -> Any:
    """Read an explicitly selected local task dataset with strict JSON parsing."""
    path = validate_dataset_import_path(raw_path, max_bytes=_MAX_TASK_DATASET_BYTES)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_TASK_DATASET_BYTES:
            raise ValueError("GRPO task dataset must be a bounded regular file")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(_MAX_TASK_DATASET_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_TASK_DATASET_BYTES:
        raise ValueError("GRPO task dataset exceeds size limit")

    def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key in GRPO task dataset")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError("non-finite constant in GRPO task dataset")

    try:
        return json.loads(
            raw, object_pairs_hook=unique_pairs, parse_constant=reject_constant,
            parse_float=parse_finite_json_float,
        )
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("invalid GRPO task dataset JSON") from exc


class MlxGrpoConfig(MlxLoraConfig):
    """Bounded MLX GRPO job settings, validated before a job is launched."""

    group_size: int = Field(default=4, ge=4, le=8)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0, allow_inf_nan=False)
    beta: float = Field(default=0.1, ge=0.0, le=10.0, allow_inf_nan=False)
    clip_epsilon: float = Field(default=0.2, gt=0.0, lt=1.0, allow_inf_nan=False)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    max_wall_seconds: int = Field(default=600, ge=1, le=3600)
    max_rollout_tokens: int = Field(default=8192, ge=1, le=1_000_000)
    max_disk_bytes: int = Field(default=536_870_912, ge=16_777_216, le=17_179_869_184)
    iters: int = Field(default=20, ge=1, le=2000)
    max_seq_length: int = Field(default=512, ge=16, le=4096)

    @model_validator(mode="after")
    def _validate_sequence_budget(self) -> MlxGrpoConfig:
        if self.max_new_tokens >= self.max_seq_length:
            raise ValueError("max_new_tokens must leave room for a prompt")
        if self.lora_dropout != 0.0 or self.batch_size != 1 or self.grad_accumulation_steps != 1:
            raise ValueError("GRPO currently requires zero dropout and one group per update")
        if self.val_every != 10 or self.val_batches != 4:
            raise ValueError("periodic held-out validation is not available for GRPO")
        return self


def estimate_grpo_training_memory_bytes(
    config: MlxGrpoConfig,
    *,
    weight_bytes: int,
    requested_bytes: int | None = None,
    vocab_size: int = 262_144,
) -> int:
    """Compute a lease floor; a caller may increase it but cannot lower it."""
    if weight_bytes <= 0:
        raise ValueError("weight_bytes must be positive")
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive integer")
    if requested_bytes is not None and (
        isinstance(requested_bytes, bool) or not isinstance(requested_bytes, int)
        or requested_bytes < 0
    ):
        raise ValueError("requested_bytes must be a non-negative integer")
    activation_overhead = int(1.5 * GIB) if config.grad_checkpoint else int(3.25 * GIB)
    # Group policy/reference activations and frozen shared base, not a second model.
    # The objective materializes float32 logits and log-probabilities. Use a
    # conservative vocabulary floor and the checkpoint's actual size if larger.
    sequence_overhead = (
        2 * config.group_size * config.max_seq_length * max(262_144, vocab_size) * 4
    )
    lora_overhead = max(96 * MIB, config.lora_rank * 6 * MIB)
    server_floor = math.ceil(weight_bytes * 1.25) + activation_overhead + sequence_overhead
    # Reserve a verifier plus a concurrent daemon-side availability probe.
    return max(server_floor + lora_overhead + 256 * MIB, requested_bytes or 0)


def validate_task_dataset(payload: Any, firewall: SplitFirewall) -> dict[str, Any]:
    """Validate trusted definitions and frozen/held-out split exclusions at ingestion.

    The returned object is private. Do not send it to a model, logs, or events.
    """
    if not isinstance(payload, dict) or set(payload) != {"schema", "train", "held_out"}:
        raise ValueError("expected GRPO dataset schema, train and held_out fields")
    if payload["schema"] != GRPO_TASK_SCHEMA:
        raise ValueError("unsupported GRPO task dataset version")
    seen_ids: set[str] = set()
    seen_prompts: dict[str, str] = {}
    result: dict[str, Any] = {"schema": GRPO_TASK_SCHEMA}
    for split in ("train", "held_out"):
        rows = payload[split]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 10000:
            raise ValueError(f"{split} must contain 1 to 10000 tasks")
        validated = []
        for row in rows:
            if not isinstance(row, dict) or set(row) - {
                "task_id", "prompt", "verifier", "expected", "template_family",
                "task_family", "provenance_lineage",
            } or not {"task_id", "prompt", "verifier", "expected"} <= set(row):
                raise ValueError("invalid GRPO task fields")
            task_id, prompt, verifier = row["task_id"], row["prompt"], row["verifier"]
            if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 120:
                raise ValueError("task_id must be a non-empty string of at most 120 characters")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
                raise ValueError("prompt must be a non-empty string of at most 8000 characters")
            if verifier not in ("math", "json", "python"):
                raise ValueError("unsupported verifier")
            task_id = task_id.strip()
            prompt_key = " ".join(prompt.split()).casefold()
            if task_id in seen_ids or (
                prompt_key in seen_prompts and seen_prompts[prompt_key] != split
            ):
                raise ValueError("duplicate task ID or normalized prompt across dataset")
            seen_ids.add(task_id)
            seen_prompts[prompt_key] = split
            expected = row["expected"]
            if verifier == "math":
                if not isinstance(expected, str):
                    raise ValueError("math expected must be a string")
                TrustedTask.math(expected)
            elif verifier == "json":
                if not isinstance(expected, dict):
                    raise ValueError("json expected must be a schema object")
                TrustedTask.json(expected)
            else:
                if not isinstance(expected, dict):
                    raise ValueError("python expected must be a case object")
                TrustedTask.python(expected)
            metadata: dict[str, str] = {}
            for key in ("template_family", "task_family", "provenance_lineage"):
                value = row.get(key, "")
                if not isinstance(value, str) or len(value) > 200:
                    raise ValueError(f"invalid {key}")
                metadata[key] = value
            expected_text = (
                expected if isinstance(expected, str)
                else json.dumps(expected, sort_keys=True, separators=(",", ":"))
            )
            firewall.check_candidate(LeakCandidate(
                item_id=task_id,
                content_hashes=(
                    hashlib.sha256(prompt.encode()).hexdigest(),
                    hashlib.sha256(expected_text.encode()).hexdigest(),
                    firewall.content_hash_for(prompt, expected_text),
                ),
                task_id=task_id,
                provenance_lineage=metadata["provenance_lineage"] or None,
                template_family=metadata["template_family"] or None,
                task_family=metadata["task_family"] or None,
            ))
            validated.append({
                "task_id": task_id, "prompt": prompt, "verifier": verifier,
                "expected": expected, **metadata,
            })
        result[split] = validated
    return result


def snapshot_task_dataset(
    payload: Any, directory: Path, firewall: SplitFirewall
) -> tuple[Path, str]:
    """Write a new private job snapshot and return its path and content digest.

    The caller owns the private temporary directory and its lifecycle, including
    retention while paused. Existing files are never replaced.
    """
    dataset = validate_task_dataset(payload, firewall)
    raw = json.dumps(dataset, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > _MAX_TASK_DATASET_BYTES:
        raise ValueError("GRPO dataset exceeds the 16 MiB snapshot limit")
    path = directory / "grpo-tasks.json"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, hashlib.sha256(raw).hexdigest()


def load_task_snapshot(path: Path, expected_sha256: str, firewall: SplitFirewall) -> dict[str, Any]:
    """Refuse edited snapshots before processing any train or held-out row."""
    with path.open("rb") as stream:
        raw = stream.read(_MAX_TASK_DATASET_BYTES + 1)
    if len(raw) > _MAX_TASK_DATASET_BYTES or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("GRPO snapshot does not match its pinned revision")
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("invalid GRPO snapshot") from exc
    return validate_task_dataset(payload, firewall)


@dataclass(frozen=True)
class TrustedTask:
    """Private verifier definition, never part of the model prompt or event."""

    verifier: Literal["math", "json", "python"]
    definition: str

    @classmethod
    def math(cls, expected: str) -> TrustedTask:
        verify_math("0", expected)  # Validate trusted expected answer before sampling.
        return cls(verifier="math", definition=expected)

    @classmethod
    def json(cls, schema: dict[str, Any]) -> TrustedTask:
        validate_json_schema(schema)
        # A serialized copy prevents mutation of the caller's schema during a run.
        try:
            definition = json.dumps(schema, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("trusted schema must contain finite JSON values") from exc
        return cls(verifier="json", definition=definition)

    @classmethod
    def python(cls, cases: dict[str, Any]) -> TrustedTask:
        from pip_workbenches.training.methods.grpo.docker_verifiers import validate_python_cases

        validate_python_cases(cases)
        return cls(verifier="python", definition=json.dumps(cases, allow_nan=False, sort_keys=True))

    def verify(
        self, completion: str, abort_check: Callable[[], None] = lambda: None
    ) -> RewardVerification:
        if self.verifier == "math":
            return verify_math(completion, self.definition)
        if self.verifier == "json":
            schema = json.loads(self.definition)
            if not isinstance(schema, dict):
                raise ValueError("trusted JSON schema must be an object")
            return verify_json(completion, schema)
        if self.verifier == "python":
            from pip_workbenches.training.methods.grpo.docker_verifiers import verify_python_cases

            return verify_python_cases(
                completion, json.loads(self.definition), abort_check=abort_check
            )
        raise ValueError("unsupported verifier")


@dataclass(frozen=True)
class RolloutAttempt:
    text: str
    status: Literal["completed", "failed", "timeout", "empty"] = "completed"
    failure_reason: str = ""


@dataclass(frozen=True)
class ScoredGroup:
    attempts: tuple[RolloutAttempt, ...]
    verifications: tuple[RewardVerification, ...]
    advantages: GroupAdvantageResult

    def event_rollouts(self) -> list[dict[str, Any]]:
        """Per-attempt results; no trusted answer or schema enters telemetry."""
        return [
            {
                "text": attempt.text,
                "status": (
                    "empty" if attempt.status == "completed" and not attempt.text
                    else attempt.status
                ),
                "reward": result.reward,
                "advantage": advantage,
                "verifier_passed": result.passed,
                "verifier_reason": result.detail,
            }
            for attempt, result, advantage in zip(
                self.attempts, self.verifications, self.advantages.advantages, strict=True
            )
        ]


def sample_group(
    generate: Callable[[], Iterable[Any]],
    *,
    group_size: int,
    abort_check: Callable[[], None],
    max_new_tokens: int,
    eos_token_ids: frozenset[int] = frozenset(),
) -> tuple[tuple[RolloutAttempt, ...], tuple[tuple[int, ...], ...]]:
    """Collect bounded streamed completions; the caller's abort check fails the job closed.

    Each item has a text segment and token ID, as in mlx_lm GenerationResponse.
    Sampler failures receive fixed public reasons; resource/cancellation exceptions
    from abort_check are never converted into a low-reward example.
    """
    if not 4 <= group_size <= 8 or not 1 <= max_new_tokens <= 512:
        raise ValueError("invalid group size or generation limit")
    attempts: list[RolloutAttempt] = []
    token_rows: list[tuple[int, ...]] = []
    for _ in range(group_size):
        abort_check()
        texts: list[str] = []
        tokens: list[int] = []
        status: Literal["completed", "failed", "timeout", "empty"] = "completed"
        try:
            stream = iter(generate())
        except (MemoryError, TrainingBudgetExceededError, TrainingCancelledError):
            raise
        except Exception:
            stream = iter(())
            status = "failed"
        try:
            while status == "completed":
                # Budget and cancellation failures abort the job, not just this attempt.
                abort_check()
                try:
                    chunk = next(stream)
                    token = chunk.token
                    if type(token) is not int or token < 0 or not isinstance(chunk.text, str):
                        raise ValueError("invalid generator response")
                    if len(tokens) >= max_new_tokens:
                        raise ValueError("generator exceeded token budget")
                    tokens.append(token)
                    texts.append(chunk.text)
                    if token in eos_token_ids:
                        break
                except StopIteration:
                    break
                except (MemoryError, TrainingBudgetExceededError, TrainingCancelledError):
                    raise
                except Exception:
                    status = "failed"
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                with suppress(Exception):
                    close()
        text = "".join(texts)
        if status == "completed" and (not text or not tokens):
            status = "empty"
        attempts.append(RolloutAttempt(text=text, status=status))
        token_rows.append(tuple(tokens))
    return tuple(attempts), tuple(token_rows)


def collate_rollout_tokens(
    prompt_tokens: tuple[int, ...],
    completions: tuple[tuple[int, ...], ...],
    statuses: tuple[str, ...],
    *,
    pad_token_id: int,
) -> tuple[list[list[int]], list[list[int]], list[list[bool]]]:
    """Create next-token inputs and completion-only masks without dropping attempts."""
    if not prompt_tokens or not 4 <= len(completions) <= 8 or len(statuses) != len(completions):
        raise ValueError("invalid prompt or rollout group")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ValueError("invalid padding token")
    if any(type(t) is not int or t < 0 for t in prompt_tokens):
        raise ValueError("invalid prompt token")
    if any(type(t) is not int or t < 0 for row in completions for t in row):
        raise ValueError("invalid completion token")
    if any(status not in {"completed", "failed", "timeout", "empty"} for status in statuses):
        raise ValueError("invalid rollout status")
    width = max(len(prompt_tokens) + len(row) - 1 for row in completions)
    if width < 1:
        raise ValueError("no tokens to score")
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    masks: list[list[bool]] = []
    for tokens, status in zip(completions, statuses, strict=True):
        joined = (*prompt_tokens, *tokens)
        size = max(0, len(joined) - 1)
        padding = width - size
        inputs.append([*joined[:-1], *([pad_token_id] * padding)])
        targets.append([*joined[1:], *([pad_token_id] * padding)])
        masks.append([
            *(status == "completed" and index >= len(prompt_tokens) - 1 for index in range(size)),
            *([False] * padding),
        ])
    return inputs, targets, masks


def score_group(
    task: TrustedTask, attempts: tuple[RolloutAttempt, ...],
    abort_check: Callable[[], None] = lambda: None,
) -> ScoredGroup:
    """Score all attempts, including failure floors, without dropping a rollout."""
    if not 4 <= len(attempts) <= 8:
        raise ValueError("GRPO requires four to eight rollout attempts")
    outcomes: list[RewardVerification] = []
    for attempt in attempts:
        if attempt.status == "completed" and attempt.text:
            result = task.verify(attempt.text, abort_check)
        else:
            result = RewardVerification(
                reward=0.0,
                passed=False,
                detail=(
                    "rollout empty"
                    if attempt.status == "completed"
                    else f"rollout {attempt.status}"
                ),
            )
        if not math.isfinite(result.reward):
            raise ValueError("verifier returned a non-finite reward")
        outcomes.append(result)
    statuses = [
        "empty" if attempt.status == "completed" and not attempt.text else attempt.status
        for attempt in attempts
    ]
    advantages = compute_group_advantages(
        rewards=[outcome.reward for outcome in outcomes], statuses=statuses
    )
    return ScoredGroup(attempts, tuple(outcomes), advantages)


def mlx_grpo_loss(
    mx: Any,
    *,
    current_logprobs: Any,
    old_logprobs: Any,
    reference_logprobs: Any,
    token_mask: Any,
    advantages: Any,
    clip_epsilon: float,
    beta: float,
) -> tuple[Any, Any]:
    """Differentiable token-weighted clipped surrogate and sampled k3 KL.

    Inputs must be shaped [group, sequence], except advantages [group]. The
    caller validates finiteness and at least one active token before updating;
    non-finite results must abort rather than apply gradients.
    """
    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and strictly between zero and one")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative")
    shape = tuple(current_logprobs.shape)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise ValueError("log-probabilities must have non-empty group and sequence axes")
    if any(tuple(array.shape) != shape for array in (
        old_logprobs, reference_logprobs, token_mask
    )) or tuple(advantages.shape) != (shape[0],):
        raise ValueError("GRPO log-probability, mask and advantage shapes disagree")
    ratio = mx.exp(current_logprobs - old_logprobs)
    clipped = mx.clip(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    scaled_advantages = mx.expand_dims(advantages, axis=1)
    selected = mx.minimum(ratio * scaled_advantages, clipped * scaled_advantages)
    delta = reference_logprobs - current_logprobs
    kl = mx.maximum(mx.expm1(delta) - delta, mx.array(0.0))
    count = mx.maximum(token_mask.sum(), mx.array(1.0))
    measured_kl = (kl * token_mask).sum() / count
    loss = (-selected * token_mask).sum() / count + beta * measured_kl
    return loss, measured_kl
