"""Versioned named profiles: save/load round-trip and forward-compatible migration."""

from __future__ import annotations

import json

import pytest

from pip_core.catalog import (
    BUILTIN_PROFILES,
    PROFILE_SCHEMA_VERSION,
    ControlValueError,
    NamedProfile,
    ProfileMigrationError,
    ProfileStore,
    builtin_profile,
    profile_values,
)


def test_create_save_and_reload_is_a_clean_round_trip(tmp_path) -> None:
    store = ProfileStore()
    profile = store.create(
        "Work",
        {"perception.input_resolution": 1536, "reasoning.temperature": 0},
        now_ms=1_234,
        description="A saved precise profile.",
    )
    assert profile.profile_schema_version == PROFILE_SCHEMA_VERSION
    assert profile.values["reasoning.temperature"] == 0.0
    path = tmp_path / "work_profile.json"
    store.save_to_path(path, profile)
    loaded = store.load_from_path(path)
    assert loaded.profile == profile
    assert loaded.report.is_clean
    assert loaded.report.from_version == PROFILE_SCHEMA_VERSION
    assert loaded.report.to_version == PROFILE_SCHEMA_VERSION
    assert json.loads(path.read_text(encoding="utf-8"))["profile_id"] == profile.profile_id


def test_an_older_profile_migrates_renamed_fields_and_skips_deprecated_ones() -> None:
    store = ProfileStore()
    document = {
        "profile_schema_version": "0.9",
        "profile_id": "profile_legacy",
        "name": "Legacy",
        "created_at_ms": 10,
        "values": {
            "perception.target_long_edge": 1280,
            "perception.frame_count": 3,
            "agent.mode": "observe",
            "agent.action_budget": 30,
            "reasoning.thinking_effort": "low",
            "perception.zoom_refine_passes": 2,
            "future.unknown": True,
        },
    }
    loaded = store.load(json.dumps(document))
    assert loaded.profile.profile_schema_version == PROFILE_SCHEMA_VERSION
    assert loaded.profile.values == {
        "perception.input_resolution": 1280,
        "perception.frame_history": 3,
        "runtime.execution_mode": "observe",
        "runtime.action_budget": 30,
        "reasoning.effort": "low",
    }
    assert set(loaded.report.migrated_fields) == {
        "perception.input_resolution",
        "perception.frame_history",
        "runtime.execution_mode",
        "runtime.action_budget",
        "reasoning.effort",
    }
    assert loaded.report.renamed_fields["perception.target_long_edge"] == (
        "perception.input_resolution"
    )
    assert set(loaded.report.skipped_fields) == {
        "perception.zoom_refine_passes",
        "future.unknown",
    }
    assert "removed rather than silently mapped" in (
        loaded.report.skipped_details["perception.zoom_refine_passes"]
    )
    assert "profile schema 0.9" in loaded.report.skipped_details["future.unknown"]


def test_a_newer_profile_accepts_known_fields_and_skips_unknown_ones() -> None:
    store = ProfileStore()
    document = {
        "profile_schema_version": "2.0",
        "profile_id": "profile_from_future",
        "name": "Future",
        "created_at_ms": 20,
        "values": {
            "perception.input_resolution": 900,
            "reasoning.future_knob": 7,
        },
    }
    loaded = store.load(json.dumps(document))
    assert loaded.profile.values == {"perception.input_resolution": 900}
    assert loaded.report.migrated_fields == []
    assert loaded.report.skipped_fields == ["reasoning.future_knob"]
    assert "profile schema 2.0" in (
        loaded.report.skipped_details["reasoning.future_knob"]
    )


def test_invalid_and_non_scalar_values_are_skipped_with_reasons() -> None:
    store = ProfileStore()
    document = {
        "profile_schema_version": "1.0",
        "profile_id": "profile_broken_values",
        "name": "Broken values",
        "created_at_ms": 0,
        "values": {
            "perception.input_resolution": 99,
            "reasoning.effort": "extreme",
            "perception.compression_format": ["png"],
            "perception.frame_history": 2,
        },
    }
    loaded = store.load(json.dumps(document))
    assert loaded.profile.values == {"perception.frame_history": 2}
    assert set(loaded.report.skipped_fields) == {
        "perception.input_resolution",
        "reasoning.effort",
        "perception.compression_format",
    }
    assert "outside" in loaded.report.skipped_details["perception.input_resolution"]
    assert "expected one of" in loaded.report.skipped_details["reasoning.effort"]
    assert "not a JSON scalar" in (
        loaded.report.skipped_details["perception.compression_format"]
    )


@pytest.mark.parametrize(
    "document",
    [
        "not json",
        json.dumps({"profile_id": "p1", "name": "x", "values": {}}),
        json.dumps(
            {
                "profile_schema_version": "1.0",
                "name": "x",
                "values": {},
            }
        ),
        json.dumps(
            {
                "profile_schema_version": "1.0",
                "profile_id": "p1",
                "values": {},
            }
        ),
        json.dumps(
            {
                "profile_schema_version": "one",
                "profile_id": "p1",
                "name": "x",
                "values": {},
            }
        ),
        json.dumps(
            {
                "profile_schema_version": "1.0",
                "profile_id": "p1",
                "name": "x",
                "values": [],
            }
        ),
    ],
)
def test_a_structurally_broken_document_raises_a_typed_error(document: str) -> None:
    with pytest.raises(ProfileMigrationError):
        ProfileStore().load(document)


def test_create_rejects_unknown_controls_and_bad_ids() -> None:
    store = ProfileStore()
    with pytest.raises(ControlValueError):
        store.create("Bad", {"perception.unknown": 1})
    with pytest.raises(ControlValueError):
        store.create("Bad", {"perception.input_resolution": 99})
    with pytest.raises(ValueError):
        NamedProfile(
            profile_schema_version="1.0",
            profile_id="-bad id-",
            name="Bad",
            created_at_ms=0,
        )


def test_builtin_profiles_seed_real_values() -> None:
    assert {profile.profile_id for profile in BUILTIN_PROFILES} == {
        "default",
        "precise",
        "fast",
    }
    default = profile_values("default")
    assert default["perception.input_resolution"] == 1024
    precise = profile_values("precise")
    assert precise["perception.input_resolution"] == 1536
    assert precise["reasoning.effort"] == "high"
    fast = profile_values("fast")
    assert fast["perception.input_resolution"] == 768
    assert fast["reasoning.max_output_tokens"] == 256
    assert builtin_profile("fast").name == "Fast"
    with pytest.raises(KeyError):
        profile_values("nope")


def test_saved_profile_json_is_stable_and_sorted() -> None:
    store = ProfileStore()
    profile = store.create(
        "Stable",
        {"reasoning.greedy": True, "perception.frame_history": 2},
        profile_id="profile_stable",
    )
    first = store.save(profile)
    second = store.save(profile)
    assert first == second
    assert first.index('"created_at_ms"') < first.index('"profile_id"')
    assert store.load(first).report.is_clean
