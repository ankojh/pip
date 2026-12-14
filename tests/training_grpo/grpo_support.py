"""Shared invented fixtures and helpers for the M8·3 GRPO test suite."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pip_eval.generator.specs import TaskInstance
from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.session.reference_backend import ReferenceTransformerConfig
from pip_workbenches.training import (
    CuratedRewardPromptRecord,
    DatasetCurator,
    GRPODataset,
    SplitFirewall,
    TrainingBudgets,
)
from pip_workbenches.training.job_runner import TrainingControl
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    PROXY_CLAIM_DONE_VERIFIER_ID,
    SYNTHETIC_WORLD_VERIFIER_ID,
    ProxyClaimDoneVerifier,
    SyntheticWorldVerifierBridge,
    VerifierRegistry,
)

ACTION_INSTRUCTION = "Choose A to perform the task actions, or B to claim completion."


def tiny_config(**overrides: object) -> ReferenceTransformerConfig:
    fields: dict[str, object] = {
        "d_model": 8,
        "d_mlp": 8,
        "n_layers": 1,
        "n_heads": 1,
        "max_seq_len": 128,
        "seed": 0,
    }
    fields.update(overrides)
    return ReferenceTransformerConfig(**fields)  # type: ignore[arg-type]


def default_budgets(**overrides: object) -> TrainingBudgets:
    fields: dict[str, object] = {
        "max_steps": 16,
        "max_wall_seconds": 60.0,
        "max_peak_memory_bytes": 2 * 1024 * 1024 * 1024,
        "max_disk_bytes": 128 * 1024 * 1024,
    }
    fields.update(overrides)
    return TrainingBudgets(**fields)  # type: ignore[arg-type]


def make_writable(root: Path) -> None:
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), reverse=True):
        with contextlib.suppress(OSError):
            os_chmod(path, 0o700 if path.is_dir() else 0o600)
    with contextlib.suppress(OSError):
        os_chmod(root, 0o700)


def os_chmod(path: Path, mode: int) -> None:
    import os

    os.chmod(path, mode)


def task_prompt_text(task: TaskInstance) -> str:
    return f"{task.operator_input().goal_text}\n{ACTION_INSTRUCTION}"


def make_task(
    *,
    split: SplitName = SplitName.DEV_FAILURE_POOL,
    template_id: str = "tmpl-file-a",
    seed: int = 0,
) -> TaskInstance:
    return SplitManager().generate(split, template_id, seed)


def make_world_verifier_and_dataset(
    *,
    tasks: Sequence[TaskInstance],
    dataset_id: str = "grpo-train",
    use_proxy_reward: bool = False,
    bridge: SyntheticWorldVerifierBridge | None = None,
) -> tuple[SyntheticWorldVerifierBridge, VerifierRegistry, GRPODataset]:
    world_bridge = bridge if bridge is not None else SyntheticWorldVerifierBridge()
    registry = VerifierRegistry(
        [world_bridge, ProxyClaimDoneVerifier(verifier_id=PROXY_CLAIM_DONE_VERIFIER_ID)]
    )
    records: list[CuratedRewardPromptRecord] = []
    for index, task in enumerate(tasks):
        prompt_id = f"{dataset_id}-p{index}"
        prompt_text = task_prompt_text(task)
        if not use_proxy_reward:
            world_bridge.bind_task(
                prompt_id=prompt_id, prompt_text=prompt_text, task=task
            )
        records.append(
            CuratedRewardPromptRecord(
                record_id=prompt_id,
                prompt=prompt_text,
                verifier_id=(
                    PROXY_CLAIM_DONE_VERIFIER_ID
                    if use_proxy_reward
                    else SYNTHETIC_WORLD_VERIFIER_ID
                ),
                verifier_config={},
                source_kind="synthetic_trajectory",
                task_id=task.task_id,
                template_family=task.template_id,
                provenance_lineage=SplitFirewall.lineage_hash_for_task(task),
                approved=True,
                notes="invented M8.3 GRPO fixture prompt",
            )
        )
    dataset = DatasetCurator(SplitFirewall()).curate_grpo(
        records, dataset_id=dataset_id, version=1, created_at_ms=0
    )
    return world_bridge, registry, dataset


class StopRequestingVerifier:
    """Test-only wrapper that requests cooperative stop after verification."""

    def __init__(self, control: TrainingControl, inner: Any) -> None:
        self._control = control
        self._inner = inner
        self.verifier_id: str = str(inner.verifier_id)

    def verify(self, *, prompt: str, completion_text: str, config: Any) -> Any:
        result = self._inner.verify(
            prompt=prompt, completion_text=completion_text, config=config
        )
        self._control.request_stop()
        return result


class TimeoutVerifier:
    """Test-only deterministic timeout verifier."""

    verifier_id = "test.timeout.v1"

    def verify(self, *, prompt: str, completion_text: str, config: Any) -> Any:
        del prompt, completion_text, config
        raise TimeoutError("declared verifier timeout fixture")


class FailingVerifier:
    """Test-only deterministic failure verifier."""

    verifier_id = "test.failure.v1"

    def verify(self, *, prompt: str, completion_text: str, config: Any) -> Any:
        del prompt, completion_text, config
        raise RuntimeError("declared verifier failure fixture")


class ConstantRewardVerifier:
    """Test-only verifier that always returns an identical reward."""

    verifier_id = "test.constant_reward.v1"

    def __init__(self, reward: float = 1.0) -> None:
        self._reward = reward

    def verify(self, *, prompt: str, completion_text: str, config: Any) -> Any:
        from pip_workbenches.training.contracts import RewardVerification

        del prompt, completion_text, config
        return RewardVerification(
            reward=self._reward,
            passed=self._reward > 0.0,
            components={"constant_reward": self._reward},
            detail="constant reward fixture",
        )
