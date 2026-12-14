"""No-code Compare selection, retained-data blocking and M0·4 delegation."""

from __future__ import annotations

import hashlib

import pytest
from compare_support import (
    HASH_A,
    HASH_B,
    build_compare_spec,
    build_experiment_spec,
    planned_arm,
)

from pip_core.models.contracts import BackendKind, ModelIdentity, RuntimeDtype
from pip_core.schemas import AbsentField, AbsentReason
from pip_eval.experiments.io import export_experiment_manifest
from pip_eval.experiments.models import (
    ExperimentResult,
)
from pip_eval.experiments.runner import ExperimentRunner
from pip_eval.experiments.spec import ArmRole, ExperimentSpec
from pip_workbenches.compare import (
    MISSING_BASELINE_HASH_REASON,
    MISSING_FRAME_REASON,
    MISSING_SNAPSHOT_REASON,
    PRUNED_INPUT_REASON,
    REASONING_NOT_RETAINED_REASON,
    CompareIntegrityError,
    CompareRerunIntegrityError,
    CompareRunner,
    FrozenInput,
    FrozenInputKind,
    MissingRetainedDataError,
    RetainedDataCatalog,
    RetainedDataEntry,
)
from pip_workbenches.compare.retention import HASH_MISMATCH_REASON
from pip_workbenches.session.identity import CrossModelDisclosure
from pip_workbenches.session.reference_backend import ReferenceTransformer


class CountingExperimentRunner(ExperimentRunner):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def run(self, spec: ExperimentSpec, *, adapters=None) -> ExperimentResult:
        self.calls += 1
        return super().run(spec, adapters=adapters)


def _everyday_identity() -> ModelIdentity:
    return ModelIdentity(
        adapter_id="everyday:vlm",
        backend_id="invented_vlm_backend",
        backend_kind=BackendKind.MLX_VLM,
        backend_revision="invented-vlm-rev-1",
        checkpoint_id="invented/everyday-vlm",
        checkpoint_revision="rev-1",
        tokenizer_revision="tok-1",
        processor_revision="proc-1",
        chat_template_revision="tpl-1",
        dtype=RuntimeDtype.BF16,
        quantization=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
    )


def test_no_code_selection_declares_arms_hypothesis_metric_effect_and_hash() -> None:
    spec = build_compare_spec()
    assert spec.compare_version == "1.0"
    assert spec.hypothesis
    assert spec.primary_metric.metric_id == "verified_completion_rate"
    assert spec.minimum_meaningful_effect == 0.5
    assert spec.baseline_arm_id == "baseline"
    assert spec.control_arm_ids() == ("control",)
    assert [arm.role for arm in spec.arms] == [
        ArmRole.BASELINE,
        ArmRole.VARIANT,
        ArmRole.NO_OP_CONTROL,
    ]
    assert [item.input_id for item in spec.frozen_inputs] == [
        "fixture-snapshot",
        "fixture-baseline",
    ]
    assert spec.verify_compare_hash() is True
    tampered = spec.model_copy(update={"requested_settings": {"temperature": 0.9}})
    assert tampered.verify_compare_hash() is False
    with pytest.raises(CompareIntegrityError):
        tampered.assert_intact()


def test_compare_requires_a_control_arm_before_run() -> None:
    spec = build_experiment_spec(
        arms=[
            planned_arm("baseline", ArmRole.BASELINE, default="noop"),
            planned_arm("variant", ArmRole.VARIANT, default="noop"),
        ],
        candidate_arm_ids=["variant"],
    )
    with pytest.raises(ValueError, match="control arm"):
        build_compare_spec(experiment_spec=spec)


def test_requested_vs_effective_settings_preserve_changes() -> None:
    spec = build_compare_spec(
        requested_settings={"temperature": 0.0, "seed": 0, "max_seq_len": 1024},
        effective_settings={"temperature": 0.0, "seed": 0, "max_seq_len": 512},
    )
    changes = {item.key: item for item in spec.setting_changes()}
    assert changes["temperature"].changed is False
    assert changes["max_seq_len"].changed is True
    assert changes["max_seq_len"].requested == 1024
    assert changes["max_seq_len"].effective == 512


def test_missing_retained_snapshot_frame_and_baseline_hash_block_rerun() -> None:
    frozen = (
        FrozenInput(
            input_id="snap-1",
            kind=FrozenInputKind.WORLD_SNAPSHOT,
            sha256=HASH_B,
            label="invented snapshot",
        ),
        FrozenInput(
            input_id="frame-1",
            kind=FrozenInputKind.FRAME,
            sha256="c" * 64,
            label="invented frame",
        ),
        FrozenInput(
            input_id="baseline-1",
            kind=FrozenInputKind.BASELINE_HASH,
            sha256=HASH_A,
            label="invented baseline hash",
        ),
    )
    spec = build_compare_spec(
        frozen_inputs=frozen,
        baseline_hash=HASH_A,
    )
    runner = CountingExperimentRunner()
    compare_runner = CompareRunner(experiment_runner=runner)
    with pytest.raises(MissingRetainedDataError) as exc_info:
        compare_runner.run(spec, retained_data=RetainedDataCatalog(entries=()))
    error = exc_info.value
    assert runner.calls == 0
    assert MISSING_SNAPSHOT_REASON in error.reasons
    assert MISSING_FRAME_REASON in error.reasons
    assert MISSING_BASELINE_HASH_REASON in error.reasons
    payload = error.to_dict()
    assert payload["error_code"] == "missing_retained_data"
    assert "never reconstructed" in str(error)
    # Present snapshot + baseline but a pruned frame still blocks rerun.
    pruned_catalog = RetainedDataCatalog(
        entries=(
            RetainedDataEntry(
                input_id="snap-1",
                kind=FrozenInputKind.WORLD_SNAPSHOT,
                sha256=HASH_B,
                retained=True,
            ),
            RetainedDataEntry(
                input_id="frame-1",
                kind=FrozenInputKind.FRAME,
                retained=False,
                absent_reason=AbsentReason.PRUNED,
            ),
            RetainedDataEntry(
                input_id="baseline-1",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=HASH_A,
                retained=True,
            ),
        )
    )
    with pytest.raises(MissingRetainedDataError) as exc_info:
        compare_runner.rerun(spec, retained_data=pruned_catalog)
    assert runner.calls == 0
    assert PRUNED_INPUT_REASON in exc_info.value.reasons


def test_hash_mismatch_and_unretained_reasoning_never_reconstruct() -> None:
    spec = build_compare_spec(
        frozen_inputs=(
            FrozenInput(
                input_id="prompt-1",
                kind=FrozenInputKind.MODEL_PROMPT,
                sha256=HASH_B,
                label="invented frozen prompt",
            ),
            FrozenInput(
                input_id="thinking-1",
                kind=FrozenInputKind.REASONING_TRACE,
                sha256="d" * 64,
                label="invented reasoning trace",
            ),
            FrozenInput(
                input_id="baseline-1",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=HASH_A,
                label="invented baseline hash",
            ),
        ),
        baseline_hash=HASH_A,
    )
    catalog = RetainedDataCatalog(
        entries=(
            RetainedDataEntry(
                input_id="prompt-1",
                kind=FrozenInputKind.MODEL_PROMPT,
                sha256="e" * 64,
                retained=True,
            ),
            RetainedDataEntry(
                input_id="thinking-1",
                kind=FrozenInputKind.REASONING_TRACE,
                retained=False,
                absent_reason=AbsentReason.PRUNED,
            ),
            RetainedDataEntry(
                input_id="baseline-1",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=HASH_A,
                retained=True,
            ),
        )
    )
    with pytest.raises(MissingRetainedDataError) as exc_info:
        CompareRunner().run(spec, retained_data=catalog)
    assert HASH_MISMATCH_REASON in exc_info.value.reasons
    assert REASONING_NOT_RETAINED_REASON in exc_info.value.reasons
    with pytest.raises(ValueError):
        RetainedDataEntry(
            input_id="bad",
            kind=FrozenInputKind.FRAME,
            retained=False,
        )


def test_compare_runner_delegates_all_execution_and_statistics_to_m04() -> None:
    spec = build_compare_spec()
    catalog = RetainedDataCatalog.from_frozen_inputs(spec.frozen_inputs)
    runner = CountingExperimentRunner()
    compare_runner = CompareRunner(experiment_runner=runner)
    run = compare_runner.run(spec, retained_data=catalog)
    assert runner.calls == 1
    assert isinstance(run.result, ExperimentResult)
    assert run.result.experiment_id == spec.experiment_id
    assert run.declaration_hash == spec.experiment_spec.declaration_hash
    assert run.result_hash == run.result.result_hash
    assert run.trial_ids == tuple(trial.trial_id for trial in run.result.trials)
    assert run.retained_input_hashes == {"fixture-snapshot": HASH_B, "fixture-baseline": HASH_A}
    assert run.result.verdict.value == "inconclusive"  # one cluster is never directional
    manifest = run.export_manifest()
    manifest_payload = export_experiment_manifest(run.result)
    assert manifest == manifest_payload
    assert hashlib.sha256(
        __import__("pip_core.store", fromlist=["canonical_json"]).canonical_json(manifest)
    ).hexdigest() == run.manifest_sha256
    run.assert_intact()
    # The M0·4 result identical to a direct ExperimentRunner call.
    direct = ExperimentRunner().run(spec.experiment_spec)
    assert direct.result_hash == run.result_hash


def test_wrong_kind_or_changed_baseline_blocks_rerun_integrity() -> None:
    spec = build_compare_spec()
    catalog = RetainedDataCatalog.from_frozen_inputs(spec.frozen_inputs)
    run = CompareRunner().run(spec, retained_data=catalog)
    # Wrong retained kind for a snapshot is treated as missing input data.
    wrong = RetainedDataCatalog(
        entries=(
            RetainedDataEntry(
                input_id="fixture-snapshot",
                kind=FrozenInputKind.FRAME,
                sha256=HASH_B,
                retained=True,
            ),
            RetainedDataEntry(
                input_id="fixture-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256=HASH_A,
                retained=True,
            ),
        )
    )
    with pytest.raises(MissingRetainedDataError):
        CompareRunner().rerun(spec, retained_data=wrong)
    # A changed baseline/input hash is refused with a typed integrity error.
    changed = build_compare_spec(
        compare_id="compare-fixture-changed",
        frozen_inputs=(
            FrozenInput(
                input_id="fixture-snapshot",
                kind=FrozenInputKind.WORLD_SNAPSHOT,
                sha256="f" * 64,
                label="changed snapshot",
            ),
            FrozenInput(
                input_id="fixture-baseline",
                kind=FrozenInputKind.BASELINE_HASH,
                sha256="9" * 64,
                label="changed baseline",
            ),
        ),
        baseline_hash="9" * 64,
    )
    changed_catalog = RetainedDataCatalog.from_frozen_inputs(changed.frozen_inputs)
    with pytest.raises(CompareRerunIntegrityError) as exc_info:
        CompareRunner().rerun(
            changed, retained_data=changed_catalog, original_result=run
        )
    assert exc_info.value.to_dict()["error_code"] == "compare_rerun_integrity_error"
    # Missing retained baseline hash is still blocked before integrity logic.
    changed_no_baseline = RetainedDataCatalog(
        entries=(
            RetainedDataEntry(
                input_id="fixture-snapshot",
                kind=FrozenInputKind.WORLD_SNAPSHOT,
                sha256="f" * 64,
                retained=True,
            ),
        )
    )
    with pytest.raises(MissingRetainedDataError):
        CompareRunner().rerun(
            changed, retained_data=changed_no_baseline, original_result=run
        )


def test_stochastic_and_cross_model_limits_are_explicit_and_enforced() -> None:
    research = ReferenceTransformer().identity
    disclosure = CrossModelDisclosure.between(research, _everyday_identity())
    spec = build_compare_spec(
        stochastic=True,
        cross_model=True,
        cross_model_disclosure=disclosure,
        determinism_limits=(
            "sampling seed is pinned; stochastic sampling still varies across seeds",
        ),
    )
    limits = spec.comparison_limits()
    joined = " ".join(limits)
    assert "stochastic" in joined.lower()
    assert disclosure.research_model in joined
    assert disclosure.everyday_model in joined
    assert "cross_model_claim_allowed=false" in joined
    assert "does not reveal" in joined
    assert spec.cross_model_disclosure is not None

    with pytest.raises(ValueError, match="stochastic"):
        build_compare_spec(
            stochastic=True,
            determinism_limits=("CPU NumPy repeats exactly for fixed inputs.",),
        )
    with pytest.raises(ValueError, match="CrossModelDisclosure"):
        build_compare_spec(cross_model=True)
    with pytest.raises(ValueError, match="cross_model_disclosure may only"):
        build_compare_spec(
            cross_model=False,
            cross_model_disclosure=disclosure,
        )


def test_retained_catalog_hashes_real_payloads_without_synthesis() -> None:
    catalog = RetainedDataCatalog.from_payloads(
        {
            "snap": (FrozenInputKind.WORLD_SNAPSHOT, b"invented snapshot bytes"),
            "prompt": (FrozenInputKind.MODEL_PROMPT, "invented prompt text"),
        }
    )
    assert catalog.entry("snap") is not None
    assert catalog.entry("snap").sha256 == hashlib.sha256(
        b"invented snapshot bytes"
    ).hexdigest()
    with pytest.raises(MissingRetainedDataError) as exc_info:
        catalog.require(
            [
                FrozenInput(
                    input_id="missing-frame",
                    kind=FrozenInputKind.FRAME,
                    sha256="a" * 64,
                    label="missing frame",
                )
            ]
        )
    assert exc_info.value.reasons == (MISSING_FRAME_REASON,)


def test_compare_frozen_inputs_must_include_matching_baseline_hash() -> None:
    with pytest.raises(ValueError, match="baseline"):
        build_compare_spec(
            frozen_inputs=(
                FrozenInput(
                    input_id="snapshot",
                    kind=FrozenInputKind.WORLD_SNAPSHOT,
                    sha256=HASH_B,
                    label="snapshot",
                ),
                FrozenInput(
                    input_id="baseline",
                    kind=FrozenInputKind.BASELINE_HASH,
                    sha256="c" * 64,
                    label="different baseline",
                ),
            ),
            baseline_hash=HASH_A,
        )
