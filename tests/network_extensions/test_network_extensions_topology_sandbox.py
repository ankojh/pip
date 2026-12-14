"""Reinitialized scratch topology sandbox tests (M7·4)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from pip_workbenches.network_extensions import (
    SCRATCH_ONLY_TOPOLOGY_BADGE,
    PretrainedTopologyEditForbiddenError,
    ReferenceMoETransformer,
    ScratchActivation,
    ScratchTopologySandbox,
    TopologyEditRequest,
    TopologySandboxCancelledError,
    TopologySandboxError,
    TopologySpec,
    scratch_parameter_count,
)
from pip_workbenches.session.preflight import (
    ResearchPreflightError,
    ResearchResourceEnvelope,
)
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSessionManager

BASE_SPEC = TopologySpec(
    vocab_size=262,
    d_model=16,
    n_layers=2,
    n_heads=2,
    d_ff=24,
    max_seq_len=64,
    activation=ScratchActivation.GELU,
    kv_head_ratio=1.0,
    seed=0,
)
TOKENS = (1, 2, 3, 4, 5)


def test_pretrained_or_base_checkpoint_shape_edits_are_forbidden() -> None:
    sandbox = ScratchTopologySandbox()
    request = TopologyEditRequest(n_heads=4, d_model=32)
    dense = ReferenceTransformer(ReferenceTransformerConfig())
    with pytest.raises(PretrainedTopologyEditForbiddenError) as dense_error:
        sandbox.edit_pretrained_topology(dense, request)
    assert dense_error.value.reason_code == "pretrained_topology_edit_forbidden"
    assert "newly reinitialized scratch models" in str(dense_error.value)

    moe = ReferenceMoETransformer()
    with pytest.raises(PretrainedTopologyEditForbiddenError) as moe_error:
        sandbox.edit_pretrained_topology(
            moe, TopologyEditRequest(activation=ScratchActivation.RELU)
        )
    assert moe_error.value.reason_code == "pretrained_topology_edit_forbidden"

    manager = ModelSessionManager(backend=ReferenceTransformer())
    try:
        session = manager.open_session(session_id="topology-session-boundary")
        with pytest.raises(PretrainedTopologyEditForbiddenError):
            sandbox.edit_pretrained_topology(session, TopologyEditRequest(n_layers=3))
    finally:
        manager.close()

    with pytest.raises(PretrainedTopologyEditForbiddenError):
        sandbox.edit_pretrained_topology(object(), TopologyEditRequest(d_ff=32))
    with pytest.raises(TopologySandboxError) as empty:
        sandbox.edit_pretrained_topology(dense, TopologyEditRequest())
    assert empty.value.reason_code == "empty_topology_edit"
    assert sandbox.active_artifacts() == ()


def test_topology_spec_validates_shapes_and_kv_head_ratios() -> None:
    request = TopologyEditRequest(n_heads=4, d_model=32, kv_head_ratio=0.5)
    changed = request.changed_fields(BASE_SPEC)
    assert set(changed) == {"n_heads", "d_model", "kv_head_ratio"}
    updated = request.apply_to(BASE_SPEC)
    assert updated.n_heads == 4
    assert updated.d_model == 32
    assert updated.head_dim == 8
    assert updated.n_kv_heads == 2
    assert updated.kv_head_ratio == 0.5

    with pytest.raises(ValidationError):
        TopologySpec(d_model=15, n_heads=2)
    with pytest.raises(ValidationError):
        TopologySpec(d_model=8, n_heads=2)  # head_dim 4 < 8
    with pytest.raises(ValidationError):
        TopologySpec(d_model=16, n_heads=2, kv_head_ratio=0.3)
    with pytest.raises(ValidationError):
        TopologySpec(d_model=16, n_heads=4, kv_head_ratio=1.0)  # head_dim 4
    with pytest.raises(ValidationError):
        TopologyEditRequest(n_heads=0)


@pytest.mark.parametrize(
    ("request_payload", "expected_fields"),
    [
        (
            {"n_heads": 4, "d_model": 32},
            {"n_heads": 4, "d_model": 32, "n_kv_heads": 4, "n_layers": 2},
        ),
        ({"n_layers": 3}, {"n_layers": 3}),
        ({"d_model": 24}, {"d_model": 24, "head_dim": 12}),
        ({"d_ff": 32}, {"d_ff": 32}),
        ({"activation": ScratchActivation.SWIGLU}, {"activation": ScratchActivation.SWIGLU}),
        ({"activation": ScratchActivation.RELU}, {"activation": ScratchActivation.RELU}),
        (
            {"kv_head_ratio": 0.5},
            {"kv_head_ratio": 0.5, "n_kv_heads": 1},
        ),
    ],
)
def test_scratch_topology_edits_supported_on_newly_reinitialized_models(
    request_payload: dict[str, object], expected_fields: dict[str, object]
) -> None:
    sandbox = ScratchTopologySandbox()
    request = TopologyEditRequest(**request_payload)  # type: ignore[arg-type]
    artifact = sandbox.create_scratch(
        base_spec=BASE_SPEC,
        request=request,
        scratch_id="scratch-edit-test",
    )
    try:
        for field_name, expected in expected_fields.items():
            assert getattr(artifact.spec, field_name) == expected
        assert artifact.parameter_count == scratch_parameter_count(artifact.spec)
        assert artifact.parameter_count == artifact.model.parameter_count
        assert artifact.evidence_class == "scratch_reinitialized"
        assert artifact.topology_badge == SCRATCH_ONLY_TOPOLOGY_BADGE
        assert "Scratch-only" in artifact.topology_badge
        assert artifact.profile_mutations == ()
        assert sandbox.live_profile_mutated is False
        logits = artifact.logits(TOKENS)
        assert logits.shape == (1, len(TOKENS), artifact.spec.vocab_size)
        assert np.all(np.isfinite(logits))
        repeated = artifact.logits(TOKENS)
        assert np.array_equal(logits, repeated)
        descriptor = artifact.descriptor()
        assert descriptor["evidence_class"] == "scratch_reinitialized"
        assert descriptor["topology_badge"] == SCRATCH_ONLY_TOPOLOGY_BADGE
        assert descriptor["live_profile_mutated"] is False
    finally:
        report = sandbox.discard(artifact)
    assert report.discarded is True
    assert report.residual_files == ()
    assert report.profile_mutations_remaining == 0
    assert sandbox.active_artifacts() == ()


def test_resource_preflight_caps_run_before_allocation() -> None:
    tiny_disk = ScratchTopologySandbox(
        envelope=ResearchResourceEnvelope(disk_quota_bytes=1)
    )
    with pytest.raises(ResearchPreflightError) as disk_error:
        tiny_disk.create_scratch(base_spec=BASE_SPEC, scratch_id="too-big-disk")
    assert disk_error.value.stage == "disk"
    assert tiny_disk.active_artifacts() == ()
    assert tiny_disk.residual_files() == ()

    tiny_memory = ScratchTopologySandbox(
        envelope=ResearchResourceEnvelope(
            total_memory_bytes=256 * 1024 * 1024,
            os_and_ui_headroom_bytes=250 * 1024 * 1024,
            stop_path_reserve_bytes=64 * 1024 * 1024,
            safety_margin_ratio=0.0,
        )
    )
    with pytest.raises(ResearchPreflightError) as memory_error:
        tiny_memory.create_scratch(base_spec=BASE_SPEC, scratch_id="too-big-memory")
    assert memory_error.value.stage == "preflight"
    assert tiny_memory.active_artifacts() == ()


def test_scratch_cooperative_cancellation_leaves_no_artifacts_or_files(
    tmp_path: Path,
) -> None:
    stop = threading.Event()
    stop.set()
    sandbox = ScratchTopologySandbox(scratch_root=tmp_path, stop_event=stop)
    with pytest.raises(TopologySandboxCancelledError) as cancelled:
        sandbox.create_scratch(base_spec=BASE_SPEC, scratch_id="cancelled-artifact")
    assert cancelled.value.reason_code == "topology_sandbox_cancelled"
    assert sandbox.active_artifacts() == ()
    assert list(tmp_path.rglob("*")) == []

    local_stop = threading.Event()
    local_stop.set()
    sandbox2 = ScratchTopologySandbox(scratch_root=tmp_path)
    with pytest.raises(TopologySandboxCancelledError):
        sandbox2.create_scratch(
            base_spec=BASE_SPEC,
            scratch_id="cancelled-local",
            stop_event=local_stop,
            persist=True,
        )
    assert list(tmp_path.rglob("*")) == []
    assert sandbox2.active_artifacts() == ()


def test_scratch_persistence_atomic_discard_and_no_residual_files(tmp_path: Path) -> None:
    sandbox = ScratchTopologySandbox(scratch_root=tmp_path)
    artifact = sandbox.create_scratch(
        base_spec=BASE_SPEC,
        request=TopologyEditRequest(kv_head_ratio=0.5, activation=ScratchActivation.SWIGLU),
        scratch_id="persisted-scratch",
        persist=True,
    )
    assert artifact.persisted is True
    assert artifact.artifact_dir == tmp_path / "persisted-scratch"
    assert artifact.artifact_dir is not None and artifact.artifact_dir.is_dir()
    manifest_path = artifact.artifact_dir / "manifest.json"
    weights_path = artifact.artifact_dir / "weights.npz"
    assert manifest_path.is_file()
    assert weights_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["artifact_id"] == "persisted-scratch"
    assert manifest["evidence_class"] == "scratch_reinitialized"
    assert manifest["topology_badge"] == SCRATCH_ONLY_TOPOLOGY_BADGE
    assert manifest["spec"]["kv_head_ratio"] == 0.5
    assert manifest["live_profile_mutated"] is False
    with np.load(weights_path, allow_pickle=False) as arrays:
        assert "wte" in arrays
        assert arrays["wte"].shape == (BASE_SPEC.vocab_size, BASE_SPEC.d_model)

    report = sandbox.discard(artifact)
    assert report.discarded is True
    assert report.removed_file_count == 2
    assert report.residual_files == ()
    assert report.profile_mutations_remaining == 0
    assert report.live_profile_mutated is False
    assert sandbox.active_artifacts() == ()
    assert sandbox.residual_files() == ()
    assert list(tmp_path.rglob("*")) == []
    assert artifact.discarded is True
    with pytest.raises(TopologySandboxError) as discarded:
        artifact.logits(TOKENS)
    assert discarded.value.reason_code == "artifact_discarded"
    again = artifact.discard()
    assert again.discarded is True
    assert again.removed_file_count == 0

    second = sandbox.create_scratch(base_spec=BASE_SPEC, scratch_id="second")
    third = sandbox.create_scratch(base_spec=BASE_SPEC, scratch_id="third")
    with pytest.raises(TopologySandboxError) as duplicate:
        sandbox.create_scratch(base_spec=BASE_SPEC, scratch_id="second")
    assert duplicate.value.reason_code == "duplicate_scratch_id"
    reports = sandbox.discard_all()
    assert len(reports) == 2
    assert sandbox.active_artifacts() == ()
    assert second.discarded is True and third.discarded is True

    with pytest.raises(TopologySandboxError) as namespace:
        sandbox.create_scratch(base_spec=BASE_SPEC, scratch_id="bad id!")
    assert namespace.value.reason_code == "invalid_scratch_id"
    with pytest.raises(TopologySandboxError) as unknown:
        sandbox.discard("missing-artifact")
    assert unknown.value.reason_code == "artifact_not_found"
