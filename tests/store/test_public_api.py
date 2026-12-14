"""Public M0·3 contract imports consumed by M1·1 and M0·4."""

from __future__ import annotations


def test_store_public_surface_is_importable() -> None:
    from pip_core.store import (
        ArtifactSensitivity,
        BlobStore,
        EvidenceStore,
        RecordingDepth,
        RecordingPolicy,
        RunRecord,
        StepState,
        export_run_manifest,
        validate_manifest,
    )

    assert EvidenceStore is not None
    assert BlobStore is not None
    assert RecordingDepth.MINIMAL.value == "minimal"
    assert RecordingPolicy(depth=RecordingDepth.MINIMAL).allows(
        ArtifactSensitivity.METADATA_ONLY
    )
    assert RunRecord(run_id="run_api").run_id == "run_api"
    assert StepState.OPEN.value == "open"
    assert callable(export_run_manifest)
    assert callable(validate_manifest)


def test_hooks_public_surface_is_importable() -> None:
    from pip_core.hooks import (
        HookContext,
        HookResponse,
        ImmutableProposalRevalidator,
        RegisteredHook,
        StageHookBus,
        allow_policy,
    )

    assert StageHookBus is not None
    assert callable(allow_policy)
    assert callable(ImmutableProposalRevalidator)
    assert HookContext is not None
    assert HookResponse is not None
    assert RegisteredHook is not None


def test_replay_and_testing_public_surface_is_importable() -> None:
    from pip_core.replay import (
        REPLAY_FIXTURE_VERSION,
        EventReader,
        ReplayReader,
        build_replay_fixture,
        replay_fixture_json,
    )
    from pip_core.testing import (
        CancellationRaceHarness,
        MockPredictor,
        MockScenario,
        MockScenarioKind,
    )

    assert REPLAY_FIXTURE_VERSION == "1.0"
    assert EventReader is not None
    assert ReplayReader is not None
    assert callable(build_replay_fixture)
    assert callable(replay_fixture_json)
    assert CancellationRaceHarness is not None
    assert MockPredictor is not None
    assert MockScenario is not None
    assert MockScenarioKind.VALID_ACTION.value == "valid_action"
