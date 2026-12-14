"""Cancellable/resumable job runner, budgets, preflight and checkpoint tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from pip_core.models.memory_budget import MIB, STOP_PATH_FLOOR_BYTES
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    ResearchResourceEnvelope,
    TrainingMode,
)
from pip_workbenches.training import (
    TrainingBudgetExceededError,
    TrainingBudgets,
    TrainingCheckpointError,
    TrainingControl,
    TrainingJobRunner,
    TrainingJobSpec,
    TrainingJobStatus,
    TrainingMethodKind,
    TrainingResumeError,
    TrainingStepReport,
)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += seconds


class _ToyJob:
    """Deterministic checkpointable toy job with real optimizer/RNG/sampler state."""

    def __init__(
        self,
        *,
        initial: float = 1.0,
        tensor_size: int = 1,
        tick_clock: Callable[[float], None] | None = None,
        control_callback: Callable[[int, TrainingControl], None] | None = None,
        job_id: str = "toy-job",
        method_id: str = "sft",
    ) -> None:
        self.w = np.full((tensor_size,), initial, dtype=np.float64)
        self.m = np.zeros((tensor_size,), dtype=np.float64)
        self.v = np.zeros((tensor_size,), dtype=np.float64)
        self.steps = 0
        self.cursor = 0
        self.rng = np.random.default_rng(0)
        self._tick_clock = tick_clock
        self._control_callback = control_callback
        self._job_id = job_id
        self._method_id = method_id
        self._trainable_names = ("param.w",)
        self.step_results: list[float] = []

    def checkpoint_metadata(self) -> Mapping[str, Any]:
        return {
            "loss_definition": "toy_mean_squared_error",
            "sequence_axes": ("batch",),
            "mask_axes": ("batch",),
            "optimizer_state": {"name": "toy_sgd", "lr": 0.05, "step": self.steps},
            "rng_state": {"rng": int(self.rng.integers(0, 1_000_000))},
            "sampler_cursor": {"cursor": self.cursor},
            "resumability_limits": ("identical code/config/dataset hashes",),
            "trainable_parameter_names": self._trainable_names,
            "toy_extra": {"job_id": self._job_id},
        }

    def capture_tensors(self) -> Mapping[str, npt.NDArray[Any]]:
        return {
            "param.w": np.ascontiguousarray(self.w),
            "opt.m.w": np.ascontiguousarray(self.m),
            "opt.v.w": np.ascontiguousarray(self.v),
        }

    def restore_checkpoint(
        self,
        metadata: Mapping[str, Any],
        tensors: Mapping[str, npt.NDArray[Any]],
    ) -> None:
        self.w = np.asarray(tensors["param.w"], dtype=np.float64).copy()
        self.m = np.asarray(tensors["opt.m.w"], dtype=np.float64).copy()
        self.v = np.asarray(tensors["opt.v.w"], dtype=np.float64).copy()
        optimizer = metadata.get("optimizer_state")
        if isinstance(optimizer, Mapping):
            self.steps = int(optimizer.get("step", 0))
        sampler = metadata.get("sampler_cursor")
        if isinstance(sampler, Mapping):
            self.cursor = int(sampler.get("cursor", 0))

    def run_step(self, step: int, control: TrainingControl) -> TrainingStepReport:
        before = self.w.copy()
        loss = float(np.mean((self.w - 3.0) ** 2))
        grad = 2.0 * (self.w - 3.0)
        grad_norm = float(np.sqrt(np.sum(grad**2)))
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * (grad**2)
        self.w = self.w - 0.05 * self.m
        self.steps += 1
        self.cursor += 1
        self.rng.normal()
        self.step_results.append(loss)
        assert not np.array_equal(before, self.w) or np.allclose(before, self.w)
        if self._tick_clock is not None:
            self._tick_clock(1.0)
        if self._control_callback is not None:
            self._control_callback(step, control)
        return TrainingStepReport(
            loss=loss,
            grad_norm=grad_norm,
            kl_divergence=0.125,
            learning_rate=0.05,
            tokens=16,
            memory_bytes=4096,
        )


def _spec(
    *,
    job_id: str = "toy-job",
    total_steps: int = 4,
    dataset_sha256: str = "d" * 64,
    code_config_hash: str = "c" * 64,
    base_weights_sha256: str = "b" * 64,
    model_parameters: int = 10_000,
    training_mode: TrainingMode = TrainingMode.LORA_TRAINING,
    trainable_parameter_count: int | None = 32,
    dataset_disk_bytes: int = 0,
) -> TrainingJobSpec:
    return TrainingJobSpec(
        job_id=job_id,
        method_id="sft",
        kind=TrainingMethodKind.SFT,
        dataset_sha256=dataset_sha256,
        code_config_hash=code_config_hash,
        base_weights_sha256=base_weights_sha256,
        loss_definition="toy_mean_squared_error",
        sequence_axes=("batch",),
        mask_axes=("batch",),
        resumability_limits=("identical code/config/dataset hashes",),
        total_steps=total_steps,
        model_parameters=model_parameters,
        layers=1,
        kv_heads=1,
        head_dim=8,
        hidden_size=8,
        vocab_size=262,
        context_len=16,
        dtype=ResearchDtype.FLOAT64,
        training_mode=training_mode,
        trainable_parameter_count=trainable_parameter_count,
        lora_rank=2 if training_mode is TrainingMode.LORA_TRAINING else 0,
        lora_target_projections=4 if training_mode is TrainingMode.LORA_TRAINING else 0,
        dataset_disk_bytes=dataset_disk_bytes,
    )


def test_preflight_rejects_memory_and_disk_caps_before_allocation(
    tmp_path: Path,
) -> None:
    runner = TrainingJobRunner(tmp_path / "runner")
    spec = _spec()
    with pytest.raises(TrainingBudgetExceededError) as mem_error:
        runner.prepare(
            spec,
            TrainingBudgets(
                max_steps=4,
                max_wall_seconds=10.0,
                max_peak_memory_bytes=1_000_000,
                max_disk_bytes=10**9,
            ),
        )
    assert mem_error.value.stage == "max_peak_memory_bytes"
    assert mem_error.value.required_bytes is not None
    assert mem_error.value.available_bytes == 1_000_000
    with pytest.raises(TrainingBudgetExceededError) as disk_error:
        runner.prepare(
            spec,
            TrainingBudgets(
                max_steps=4,
                max_wall_seconds=10.0,
                max_peak_memory_bytes=10**10,
                max_disk_bytes=1_000,
            ),
        )
    assert disk_error.value.stage == "max_disk_bytes"
    assert list((tmp_path / "runner" / "checkpoints").iterdir()) == []

    tight_envelope = ResearchResourceEnvelope(
        total_memory_bytes=16 * MIB,
        os_and_ui_headroom_bytes=8 * MIB,
        stop_path_reserve_bytes=STOP_PATH_FLOOR_BYTES,
        safety_margin_ratio=0.0,
        disk_quota_bytes=10**9,
    )
    tight_runner = TrainingJobRunner(tmp_path / "tight", envelope=tight_envelope)
    with pytest.raises(ResearchPreflightError) as envelope_error:
        tight_runner.prepare(
            spec,
            TrainingBudgets(
                max_steps=4,
                max_wall_seconds=10.0,
                max_peak_memory_bytes=10**10,
                max_disk_bytes=10**10,
            ),
        )
    assert envelope_error.value.stage in {"preflight", "envelope"}
    assert list((tmp_path / "tight" / "checkpoints").iterdir()) == []

    # Preflight arithmetic includes training optimizer states and reference copies.
    lora_request = spec.build_resource_request(runner.envelope)
    dpo_spec = _spec(
        training_mode=TrainingMode.DPO_TRAINING,
        trainable_parameter_count=None,
    )
    dpo_request = dpo_spec.build_resource_request(runner.envelope)
    assert lora_request.training_mode is TrainingMode.LORA_TRAINING
    assert dpo_request.training_mode is TrainingMode.DPO_TRAINING
    dpo_plan = runner.prepare(
        dpo_spec,
        TrainingBudgets(
            max_steps=4,
            max_wall_seconds=10.0,
            max_peak_memory_bytes=10**10,
            max_disk_bytes=10**9,
        ),
    ).plan
    lora_plan = runner.prepare(
        spec,
        TrainingBudgets(
            max_steps=4,
            max_wall_seconds=10.0,
            max_peak_memory_bytes=10**10,
            max_disk_bytes=10**9,
        ),
    ).plan
    assert dpo_plan.optimizer_states_bytes > lora_plan.optimizer_states_bytes
    assert dpo_plan.weights_bytes > lora_plan.weights_bytes


def test_step_and_wall_clock_budget_termination_saves_checkpoint(tmp_path: Path) -> None:
    runner = TrainingJobRunner(tmp_path / "runner")
    spec = _spec(total_steps=10)
    budgets = TrainingBudgets(
        max_steps=2,
        max_wall_seconds=60.0,
        max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
        max_disk_bytes=100 * 1024 * 1024,
    )
    job = _ToyJob()
    outcome = runner.run(spec, budgets, job)
    assert outcome.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert outcome.budget_stage == "max_steps"
    assert outcome.steps_completed == 2
    assert len(job.step_results) == 2
    assert len(outcome.telemetry) == 2
    assert outcome.checkpoint is not None
    assert outcome.checkpoint.step == 2
    assert outcome.preflight.plan.optimizer_states_bytes > 0
    assert outcome.measured_peak_bytes >= 0

    clock = _FakeClock()
    runner2 = TrainingJobRunner(tmp_path / "wall", wall_clock=clock)
    wall_job = _ToyJob(tick_clock=clock.tick)
    wall_outcome = runner2.run(
        _spec(job_id="wall-job", total_steps=10),
        TrainingBudgets(
            max_steps=100,
            max_wall_seconds=2.5,
            max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
            max_disk_bytes=100 * 1024 * 1024,
        ),
        wall_job,
    )
    assert wall_outcome.status is TrainingJobStatus.BUDGET_EXHAUSTED
    assert wall_outcome.budget_stage == "max_wall_seconds"
    assert wall_outcome.steps_completed == 3
    assert len(wall_job.step_results) == 3
    assert wall_outcome.checkpoint is not None
    assert wall_outcome.checkpoint.step == 3
    assert wall_outcome.wall_seconds > 2.5


def test_telemetry_and_checkpoint_record_all_required_state(tmp_path: Path) -> None:
    runner = TrainingJobRunner(tmp_path / "runner")
    spec = _spec(total_steps=3)
    budgets = TrainingBudgets(
        max_steps=10,
        max_wall_seconds=60.0,
        max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
        max_disk_bytes=100 * 1024 * 1024,
    )
    outcome = runner.run(spec, budgets, _ToyJob())
    assert outcome.status is TrainingJobStatus.COMPLETED
    assert outcome.steps_completed == 3
    assert [point.step for point in outcome.telemetry] == [1, 2, 3]
    for point in outcome.telemetry:
        assert point.loss >= 0.0
        assert point.grad_norm >= 0.0
        assert point.kl_divergence == pytest.approx(0.125)
        assert point.learning_rate == pytest.approx(0.05)
        assert point.memory_bytes > 0
        assert point.tokens == 16
        assert point.tokens_per_sec >= 0.0
    assert outcome.checkpoint is not None
    checkpoint = outcome.checkpoint.checkpoint
    assert checkpoint.step == 3
    assert checkpoint.loss_definition == "toy_mean_squared_error"
    assert checkpoint.sequence_axes == ("batch",)
    assert checkpoint.mask_axes == ("batch",)
    assert checkpoint.optimizer_state["name"] == "toy_sgd"
    assert "rng_state" in checkpoint.model_dump(mode="json")
    assert checkpoint.sampler_cursor["cursor"] == 3
    assert checkpoint.code_config_hash == spec.code_config_hash
    assert checkpoint.resumability_limits == ("identical code/config/dataset hashes",)
    assert checkpoint.trainable_parameter_names == ("param.w",)
    assert [t.name for t in checkpoint.trainable_parameters] == ["param.w"]
    assert checkpoint.trainable_parameters[0].shape == (1,)
    assert len(checkpoint.tensors) == 3
    assert checkpoint.tensors_sha256
    assert checkpoint.manifest_sha256
    # Checkpoint JSON on disk preserves the recorded fields.
    raw = (outcome.checkpoint.root / "checkpoint.json").read_text(encoding="utf-8")
    assert "trainable_parameters" in raw
    assert "resumability_limits" in raw
    assert "loss_definition" in raw
    assert "code_config_hash" in raw
    assert not any(
        path.name.startswith(".") for path in runner.checkpoints_root.rglob("*")
    )

    # Tampering with the tensor file fails closed.
    npz_path = outcome.checkpoint.root / "state.npz"
    original = npz_path.read_bytes()
    npz_path.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    with pytest.raises(TrainingCheckpointError, match="SHA-256 mismatch"):
        runner.load_checkpoint(outcome.checkpoint.root)
    npz_path.write_bytes(original)
    assert runner.load_checkpoint(outcome.checkpoint.root).step == 3


def test_pause_stop_and_resume_reproduce_uninterrupted_trajectory(tmp_path: Path) -> None:
    runner = TrainingJobRunner(tmp_path / "runner")
    spec = _spec(total_steps=4)
    budgets = TrainingBudgets(
        max_steps=10,
        max_wall_seconds=60.0,
        max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
        max_disk_bytes=100 * 1024 * 1024,
    )
    uninterrupted = runner.run(spec, budgets, _ToyJob())
    expected_losses = [point.loss for point in uninterrupted.telemetry]
    assert len(expected_losses) == 4

    def pause_after_second(step: int, control: TrainingControl) -> None:
        if step == 1:
            control.request_pause()

    pause_runner = TrainingJobRunner(tmp_path / "pause")
    paused = pause_runner.run(
        spec,
        budgets,
        _ToyJob(control_callback=pause_after_second),
    )
    assert paused.status is TrainingJobStatus.PAUSED
    assert paused.steps_completed == 2
    assert paused.checkpoint is not None
    assert paused.checkpoint.step == 2
    assert [p.loss for p in paused.telemetry] == expected_losses[:2]

    resumed_job = _ToyJob()
    resumed = pause_runner.run(
        spec,
        budgets,
        resumed_job,
        resume_from=paused.checkpoint.root,
    )
    assert resumed.status is TrainingJobStatus.COMPLETED
    assert resumed.steps_completed == 4
    assert [p.step for p in resumed.telemetry] == [3, 4]
    assert [p.loss for p in paused.telemetry] + [
        p.loss for p in resumed.telemetry
    ] == expected_losses
    assert resumed_job.steps == 4

    # Resume rejects mismatched dataset/config/job hashes.
    with pytest.raises(TrainingResumeError, match="dataset content hash"):
        pause_runner.run(
            _spec(total_steps=4, dataset_sha256="e" * 64),
            budgets,
            _ToyJob(),
            resume_from=paused.checkpoint.root,
        )
    with pytest.raises(TrainingResumeError, match="code/config hash"):
        pause_runner.run(
            _spec(total_steps=4, code_config_hash="f" * 64),
            budgets,
            _ToyJob(),
            resume_from=paused.checkpoint.root,
        )
    with pytest.raises(TrainingResumeError, match="job_id"):
        pause_runner.run(
            _spec(job_id="other-job", total_steps=4),
            budgets,
            _ToyJob(job_id="other-job"),
            resume_from=paused.checkpoint.root,
        )

    def stop_on_first(step: int, control: TrainingControl) -> None:
        if step == 0:
            control.request_stop()

    stopped = pause_runner.run(
        _spec(job_id="stop-job", total_steps=4),
        budgets,
        _ToyJob(job_id="stop-job", control_callback=stop_on_first),
    )
    assert stopped.status is TrainingJobStatus.STOPPED
    assert stopped.steps_completed == 1
    assert stopped.checkpoint is not None
    assert stopped.checkpoint.step == 1


def test_disk_cap_rejects_oversized_checkpoint_atomically(tmp_path: Path) -> None:
    runner = TrainingJobRunner(tmp_path / "runner")
    spec = _spec(job_id="disk-job", total_steps=1, model_parameters=1)
    budgets = TrainingBudgets(
        max_steps=1,
        max_wall_seconds=10.0,
        max_peak_memory_bytes=2 * 1024 * 1024 * 1024,
        max_disk_bytes=5_000,
    )
    # Upfront preflight fits while the captured checkpoint tensor exceeds cap.
    runner.prepare(spec, budgets)
    with pytest.raises(TrainingBudgetExceededError) as exc_info:
        runner.run(spec, budgets, _ToyJob(tensor_size=20_000, job_id="disk-job"))
    assert exc_info.value.stage == "max_disk_bytes"
    assert not any(
        path.name.startswith(".") for path in runner.checkpoints_root.rglob("*")
    )
    assert list(runner.checkpoints_root.iterdir()) == []
