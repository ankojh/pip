"""Golden fixture round-trip tests — the Python half of the cross-language contract.

The committed fixtures under ``schemas/v1/goldens`` are generated from the Python
models and must round-trip byte-for-byte through them. The Swift test target reads
the *same* files, so a passing pair of suites is real cross-language evidence for
the wire shapes, while neither suite alone is.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from pip_core.ipc.envelope import Envelope
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ApprovalGrant,
    ArtifactRef,
    ConfigCatalog,
    ConfigItem,
    ConfigSnapshot,
    Constraint,
    ContextBlock,
    DispatchAck,
    DispatchIntent,
    Event,
    Goal,
    HookContractFixture,
    HookInvocationRecord,
    HookRegistration,
    Observation,
    Outcome,
    PolicyDecision,
    Proposal,
    ReasoningTrace,
    generate_goldens,
)
from pip_core.schemas.goldens import goldens_dir, load_golden, load_manifest
from pip_core.schemas.jsonio import validate_json

MODEL_REGISTRY: dict[str, type[BaseModel]] = {
    "AbsentField[str]": AbsentField[str],
    "ApprovalGrant": ApprovalGrant,
    "ArtifactRef": ArtifactRef,
    "ConfigCatalog": ConfigCatalog,
    "ConfigItem": ConfigItem,
    "ConfigSnapshot": ConfigSnapshot,
    "Constraint": Constraint,
    "ContextBlock": ContextBlock,
    "DispatchAck": DispatchAck,
    "DispatchIntent": DispatchIntent,
    "Envelope": Envelope,
    "Event": Event,
    "Goal": Goal,
    "HookContractFixture": HookContractFixture,
    "HookInvocationRecord": HookInvocationRecord,
    "HookRegistration": HookRegistration,
    "Observation": Observation,
    "Outcome": Outcome,
    "PolicyDecision": PolicyDecision,
    "Proposal": Proposal,
    "ReasoningTrace": ReasoningTrace,
}


def _fixture_files() -> list[str]:
    return [fixture.file for fixture in load_manifest()]


def test_manifest_declares_every_committed_fixture() -> None:
    fixtures = load_manifest()
    assert fixtures, "golden manifest is empty"
    declared = {fixture.file for fixture in fixtures}
    committed = {path.name for path in goldens_dir().glob("*.json") if path.name != "manifest.json"}
    assert declared == committed, (
        "manifest and committed goldens disagree; regenerate with "
        "`python -m pip_core.schemas.generate_goldens`"
    )
    for fixture in fixtures:
        assert fixture.description.strip(), f"{fixture.file} needs a description"
        assert fixture.model in MODEL_REGISTRY, (
            f"{fixture.file} names model {fixture.model!r}, which the Python suite "
            "does not know"
        )


def test_manifest_schema_version_is_v1() -> None:
    raw = json.loads((goldens_dir() / "manifest.json").read_text(encoding="utf-8"))
    assert raw["schema_version"] == "1.0"
    assert raw["generated_by"] == "python -m pip_core.schemas.generate_goldens"


@pytest.mark.parametrize("fixture_file", _fixture_files())
def test_golden_round_trips_without_loss(fixture_file: str) -> None:
    fixtures = {fixture.file: fixture for fixture in load_manifest()}
    fixture = fixtures[fixture_file]
    model = MODEL_REGISTRY[fixture.model]
    raw = load_golden(fixture_file)
    instance = validate_json(model, raw)
    dumped = instance.model_dump(mode="json")
    assert dumped == raw, f"{fixture_file} did not round-trip losslessly"


@pytest.mark.parametrize("fixture_file", _fixture_files())
def test_golden_rejects_an_unknown_member(fixture_file: str) -> None:
    fixtures = {fixture.file: fixture for fixture in load_manifest()}
    fixture = fixtures[fixture_file]
    model = MODEL_REGISTRY[fixture.model]
    raw = load_golden(fixture_file)
    raw["unexpected_member"] = "screen text cannot add fields"
    with pytest.raises(ValidationError):
        validate_json(model, raw)


@pytest.mark.parametrize("fixture_file", _fixture_files())
def test_golden_rejects_a_wrong_schema_version(fixture_file: str) -> None:
    fixtures = {fixture.file: fixture for fixture in load_manifest()}
    fixture = fixtures[fixture_file]
    model = MODEL_REGISTRY[fixture.model]
    raw = load_golden(fixture_file)
    if "schema_version" not in raw:
        # Models without a stamp must still forbid the member rather than ignore it.
        raw["schema_version"] = "1.0"
        with pytest.raises(ValidationError):
            validate_json(model, raw)
        return
    raw["schema_version"] = "2.0"
    with pytest.raises(ValidationError):
        validate_json(model, raw)


def test_generation_is_deterministic(golden_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regenerating into a scratch directory must reproduce the committed bytes."""

    scratch = golden_dir.parent / "_regenerated"
    scratch.mkdir(exist_ok=True)
    try:
        monkeypatch.setenv("PIP_GOLDENS_DIR", str(scratch))
        assert generate_goldens.main() == 0
        committed = {
            path.name
            for path in golden_dir.glob("*.json")
            if path.name != "manifest.json"
        }
        regenerated = {path.name for path in scratch.glob("*.json") if path.name != "manifest.json"}
        assert committed == regenerated
        for name in committed:
            assert (scratch / name).read_bytes() == (golden_dir / name).read_bytes(), (
                f"{name} drifted from its committed bytes"
            )
    finally:
        for path in scratch.glob("*"):
            path.unlink()
        scratch.rmdir()


def test_absent_marker_is_never_a_zero_or_empty_string() -> None:
    raw = load_golden("artifact_ref_missing.json")
    storage_uri = raw["storage_uri"]
    assert isinstance(storage_uri, dict)
    assert storage_uri["absent_reason"] == AbsentReason.EXPIRED.value
    assert "value" not in storage_uri
    assert raw["missing_reason"] == "expired"


def test_present_artifact_has_a_private_uri_and_no_missing_reason() -> None:
    raw = load_golden("artifact_ref.json")
    assert isinstance(raw["storage_uri"], str)
    assert raw["storage_uri"].startswith("artifact://")
    assert raw["missing_reason"] is None


def test_observation_records_retina_geometry_and_untrusted_trust() -> None:
    raw = load_golden("observation.json")
    transform = raw["coordinate_transform"]
    assert transform["source_space"] == "image_pixels"
    assert transform["target_space"] == "desktop_points"
    assert transform["scale_x"] > 0
    assert raw["trust_label"] == "untrusted_screen"
    assert raw["mask_version"] == "mask-v1"
    assert raw["active_display_id"] == "disp_synthetic_main"


@pytest.mark.parametrize(
    "fixture_file",
    [
        "reasoning_trace_provider_summarized.json",
        "reasoning_trace_redacted_by_provider.json",
    ],
)
def test_summarized_or_redacted_reasoning_never_carries_raw_text(fixture_file: str) -> None:
    raw = load_golden(fixture_file)
    for member in ("raw_text", "raw_token_count"):
        value = raw[member]
        assert isinstance(value, dict), f"{member} must be an absence marker"
        assert value["absent_reason"] in {
            AbsentReason.NOT_EXPOSED.value,
            AbsentReason.REDACTED_BY_PROVIDER.value,
        }
        assert "value" not in value


def test_redacted_reasoning_exposes_no_text_at_all() -> None:
    raw = load_golden("reasoning_trace_redacted_by_provider.json")
    assert raw["provenance"] == "redacted_by_provider"
    for member in ("raw_text", "summary_text", "edited_text", "raw_token_count"):
        assert isinstance(raw[member], dict)
        assert raw[member]["absent_reason"] == AbsentReason.REDACTED_BY_PROVIDER.value
    assert raw["thinking_token_count"]["absent_reason"] == (
        AbsentReason.REDACTED_BY_PROVIDER.value
    )


def test_provider_summarized_reasoning_carries_a_real_summary() -> None:
    raw = load_golden("reasoning_trace_provider_summarized.json")
    assert raw["provenance"] == "provider_summarized"
    assert isinstance(raw["summary_text"], str)
    assert raw["summary_text"].strip()
    assert isinstance(raw["raw_text"], dict)


def test_unresolved_outcome_states_its_gap() -> None:
    raw = load_golden("outcome_unresolved.json")
    assert raw["ack_received"] is False
    assert raw["unresolved"] is True
    assert raw["verdict"] == "unknown"
    assert raw["dispatch_id"] == "dsp_synthetic_013"
    assert raw["after_observation_id"]["absent_reason"] == AbsentReason.NOT_APPLICABLE.value
    assert raw["human_correction"]["absent_reason"] == AbsentReason.NOT_APPLICABLE.value
    assert raw["settling_time_ms"]["absent_reason"] == AbsentReason.NOT_EXPOSED.value
    assert raw["verifier_evidence"][0]["verdict"] == "unknown"


def test_hook_fixture_pins_revalidation_and_ordering() -> None:
    raw = load_golden("hook_contract_fixture.json")
    assert raw["expected_order"] == [
        "hook.context.tap",
        "hook.context.redact",
        "hook.context.inject",
    ]
    for record in raw["invocation_records"]:
        assert record["requires_fresh_revalidation"] is True
        assert record["result_is_untrusted_proposal"] is True
        assert record["result_authority"] == "none"
    tap = raw["registrations"][0]
    assert tap["mode"] == "read_only_tap"
    assert tap["max_mutation_bytes"] == 0


def _dict_like_fields(model: type[BaseModel]) -> set[str]:
    """Top-level members whose declared type accepts an arbitrary object."""

    return {
        name
        for name, field in model.model_fields.items()
        if "dict[" in str(field.annotation)
    }


@pytest.mark.parametrize("fixture_file", _fixture_files())
def test_each_required_member_rejects_a_structural_replacement(fixture_file: str) -> None:
    """A deterministic structural fuzz: every non-map member rejects a wrong shape.

    This is not exhaustive fuzzing; it targets the class of bug the contract cares
    about — a member silently accepting a value of the wrong JSON kind.
    """

    fixtures = {fixture.file: fixture for fixture in load_manifest()}
    fixture = fixtures[fixture_file]
    model = MODEL_REGISTRY[fixture.model]
    raw = load_golden(fixture_file)
    skippable = _dict_like_fields(model)
    replaced = 0
    for member in list(raw):
        if member in skippable:
            continue
        mutated: dict[str, Any] = dict(raw)
        mutated[member] = {"__invalid_shape__": True}
        with pytest.raises(ValidationError):
            validate_json(model, mutated)
        replaced += 1
    assert replaced >= 1, f"{fixture_file} had no mutable member"
