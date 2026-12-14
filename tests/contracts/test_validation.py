"""Malformed-input and invariant tests for every Schema v1 record.

Each case starts from a valid, invented fixture, applies exactly one mutation and
asserts a typed ``ValidationError``. The suite is deliberately hostile: absent data
must never be smuggled in as ``0``/``""``, and no record may gain authority from
screen text or memory.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from pip_core.ipc.samples import sample_approval_grant, sample_dispatch_intent, sha256_hex
from pip_core.schemas import (
    MAX_TEXT_PAYLOAD_CHARS,
    AbsentField,
    AbsentReason,
    ActionType,
    ApprovalGrant,
    ArtifactRef,
    ConfigCatalog,
    ConfigItem,
    ConfigSnapshot,
    Constraint,
    ContextBlock,
    DispatchIntent,
    Event,
    EventType,
    Goal,
    Observation,
    Outcome,
    PolicyDecision,
    Proposal,
    ReasoningTrace,
    TrustLabel,
    validate_event_stream,
)
from pip_core.schemas.goldens import load_golden
from pip_core.schemas.jsonio import validate_json

Model = type[BaseModel]


def golden(name: str) -> dict[str, Any]:
    return copy.deepcopy(load_golden(name))


def check_rejected(model: Model, raw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        validate_json(model, raw)


def check_accepted(model: Model, raw: dict[str, Any]) -> None:
    validate_json(model, raw)


# --------------------------------------------------------------------------- goals


def test_goal_rejects_an_unknown_mode() -> None:
    raw = golden("goal.json")
    raw["mode"] = "fully_autonomous_without_review"
    check_rejected(Goal, raw)


def test_goal_rejects_duplicate_constraint_ids() -> None:
    raw = golden("goal.json")
    raw["constraints"].append(copy.deepcopy(raw["constraints"][0]))
    check_rejected(Goal, raw)


@pytest.mark.parametrize("trust", ["untrusted_screen", "memory"])
def test_constraints_cannot_originate_from_screen_or_memory(trust: str) -> None:
    raw = golden("constraint.json")
    raw["source"] = trust
    check_rejected(Constraint, raw)


def test_constraints_accept_user_and_system_sources() -> None:
    for trust in ("user", "system"):
        raw = golden("constraint.json")
        raw["source"] = trust
        check_accepted(Constraint, raw)


def test_constraint_rejects_an_empty_text() -> None:
    raw = golden("constraint.json")
    raw["text"] = ""
    check_rejected(Constraint, raw)


# --------------------------------------------------------------------- observations


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda raw: raw["displays"][0]["origin_desktop_points"].update({"x": -1.0}), "x<ge0"),
        (lambda raw: raw["displays"][0]["native_size"].update({"width": 0.0}), "zero size"),
        (lambda raw: raw["displays"][0].update({"backing_scale": 9.0}), "scale bound"),
        (lambda raw: raw["displays"].append(copy.deepcopy(raw["displays"][0])), "dup display"),
        (lambda raw: raw.update({"active_display_id": "disp_missing"}), "unknown display"),
        (lambda raw: raw["windows"].append(copy.deepcopy(raw["windows"][0])), "dup window"),
        (lambda raw: raw.update({"scoped_window_id": "win_missing"}), "unknown window"),
        (
            lambda raw: raw["enabled_perception_channels"].append(
                raw["enabled_perception_channels"][0]
            ),
            "dup channel",
        ),
        (lambda raw: raw.update({"trust_label": "user"}), "screen data is untrusted"),
        (lambda raw: raw["crop_region"].update({"width": 0.0}), "empty crop"),
        (lambda raw: raw["coordinate_transform"].update({"scale_x": 0.0}), "zero scale"),
        (lambda raw: raw["displays"][0]["native_size"].update({"width": 200_000.0}), "cap"),
    ],
)
def test_observation_rejects_incoherent_geometry(mutate: Any, reason: str) -> None:
    raw = golden("observation.json")
    mutate(raw)
    check_rejected(Observation, raw)


def test_observation_accepts_a_full_frame_capture() -> None:
    check_accepted(Observation, golden("observation.json"))


# ----------------------------------------------------------------- context blocks


@pytest.mark.parametrize("trust", ["user", "system", "memory"])
def test_screen_context_blocks_must_be_untrusted(trust: str) -> None:
    raw = golden("context_block.json")
    raw["source_type"] = "screen_observation"
    raw["trust_label"] = trust
    check_rejected(ContextBlock, raw)


def test_context_block_rejects_excluded_but_untruncated() -> None:
    raw = golden("context_block.json")
    raw["truncation"] = "none"
    raw["included"] = False
    check_rejected(ContextBlock, raw)


def test_context_block_requires_an_explicit_payload_gap() -> None:
    raw = golden("context_block.json")
    raw["payload_ref"] = None
    raw["payload_absent_reason"] = None
    check_rejected(ContextBlock, raw)


def test_context_block_rejects_payload_and_reason_together() -> None:
    raw = golden("context_block.json")
    raw["payload_absent_reason"] = "not_exposed"
    check_rejected(ContextBlock, raw)


def test_memory_context_block_keeps_memory_trust() -> None:
    raw = golden("context_block.json")
    raw["source_type"] = "memory"
    raw["trust_label"] = "memory"
    raw["payload_ref"] = None
    raw["payload_absent_reason"] = "not_exposed"
    check_accepted(ContextBlock, raw)


# --------------------------------------------------------------------- reasoning


def test_summarized_reasoning_cannot_carry_raw_text() -> None:
    raw = golden("reasoning_trace_provider_summarized.json")
    raw["raw_text"] = "chain of thought the provider never exposed"
    check_rejected(ReasoningTrace, raw)


def test_summarized_reasoning_cannot_carry_raw_token_counts() -> None:
    raw = golden("reasoning_trace_provider_summarized.json")
    raw["raw_token_count"] = 12
    check_rejected(ReasoningTrace, raw)


def test_summarized_reasoning_requires_a_summary() -> None:
    raw = golden("reasoning_trace_provider_summarized.json")
    raw["summary_text"] = {
        "absent_reason": AbsentReason.NOT_EXPOSED.value,
        "type_hint": "str",
        "field_hint": None,
    }
    check_rejected(ReasoningTrace, raw)


def test_redacted_reasoning_cannot_carry_a_summary() -> None:
    raw = golden("reasoning_trace_redacted_by_provider.json")
    raw["summary_text"] = "a summary of something never exposed"
    check_rejected(ReasoningTrace, raw)


def test_redacted_reasoning_cannot_populate_raw_fields() -> None:
    raw = golden("reasoning_trace_redacted_by_provider.json")
    raw["raw_text"] = "leaked thinking"
    check_rejected(ReasoningTrace, raw)


def test_human_edited_reasoning_requires_the_edit() -> None:
    raw = golden("reasoning_trace_human_edited.json")
    raw["edited_text"] = {
        "absent_reason": AbsentReason.NOT_APPLICABLE.value,
        "type_hint": "str",
        "field_hint": None,
    }
    check_rejected(ReasoningTrace, raw)


def test_best_of_n_requires_candidate_scores() -> None:
    raw = golden("reasoning_trace_best_of_n.json")
    raw["candidate_scores"] = []
    check_rejected(ReasoningTrace, raw)


def test_best_of_n_rejects_duplicate_candidates() -> None:
    raw = golden("reasoning_trace_best_of_n.json")
    raw["candidate_scores"].append(copy.deepcopy(raw["candidate_scores"][0]))
    check_rejected(ReasoningTrace, raw)


def test_candidate_score_must_be_a_probability() -> None:
    raw = golden("reasoning_trace_best_of_n.json")
    raw["candidate_scores"][0]["score"] = 1.5
    check_rejected(ReasoningTrace, raw)


def test_unknown_provenance_is_rejected() -> None:
    raw = golden("reasoning_trace_native.json")
    raw["provenance"] = "believed_sincere"
    check_rejected(ReasoningTrace, raw)


# ---------------------------------------------------------------------- proposals


@pytest.mark.parametrize(
    ("action_type", "mutation", "label"),
    [
        ("click", lambda raw: raw.update({"target": None}), "click without a target"),
        ("wait", lambda raw: raw["target"].update({}), "wait must not target"),
        ("type_text", lambda raw: raw.update({"payload": None}), "type_text without payload"),
        ("key_press", lambda raw: raw.update({"payload": None}), "key_press without payload"),
    ],
)
def test_proposal_action_shape_is_enforced(
    action_type: str, mutation: Any, label: str
) -> None:
    raw = golden("proposal.json") if action_type != "type_text" else golden(
        "proposal_type_text.json"
    )
    raw["action_type"] = action_type
    mutation(raw)
    check_rejected(Proposal, raw)


def test_proposal_rejects_two_target_forms() -> None:
    raw = golden("proposal.json")
    raw["target"]["region"] = {"x": 0.0, "y": 0.0, "width": 10.0, "height": 10.0}
    check_rejected(Proposal, raw)


def test_proposal_rejects_a_point_outside_its_display_bounds() -> None:
    raw = golden("proposal.json")
    raw["target"]["coordinates"]["point"] = {"x": 999_999.0, "y": 1.0}
    raw["target"]["coordinates"]["display_bounds"] = {
        "x": 0.0,
        "y": 0.0,
        "width": 100.0,
        "height": 100.0,
    }
    check_rejected(Proposal, raw)


def test_scroll_requires_a_scroll_delta() -> None:
    raw = golden("proposal.json")
    raw["action_type"] = "scroll"
    raw["payload"] = {
        "text": {"absent_reason": "not_applicable", "type_hint": "str", "field_hint": None},
        "keys": None,
        "duration_ms": {"absent_reason": "not_applicable", "type_hint": "int", "field_hint": None},
        "scroll_dx": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
        "scroll_dy": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
    }
    check_rejected(Proposal, raw)


def test_type_text_payload_is_bounded() -> None:
    raw = golden("proposal_type_text.json")
    raw["payload"]["text"] = "x" * (MAX_TEXT_PAYLOAD_CHARS + 1)
    check_rejected(Proposal, raw)


def test_type_text_rejects_an_empty_payload() -> None:
    raw = golden("proposal_type_text.json")
    raw["payload"]["text"] = ""
    check_rejected(Proposal, raw)


def test_hotkey_needs_at_least_two_keys() -> None:
    raw = golden("proposal.json")
    raw["action_type"] = "hotkey"
    raw["payload"] = {
        "text": {"absent_reason": "not_applicable", "type_hint": "str", "field_hint": None},
        "keys": ["Meta"],
        "duration_ms": {"absent_reason": "not_applicable", "type_hint": "int", "field_hint": None},
        "scroll_dx": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
        "scroll_dy": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
    }
    check_rejected(Proposal, raw)


def test_key_chord_is_bounded_and_sane() -> None:
    raw = golden("proposal.json")
    raw["action_type"] = "hotkey"
    raw["payload"] = {
        "text": {"absent_reason": "not_applicable", "type_hint": "str", "field_hint": None},
        "keys": ["Meta", "K", "L", "M", "N", "O", "P", "Q", "R"],
        "duration_ms": {"absent_reason": "not_applicable", "type_hint": "int", "field_hint": None},
        "scroll_dx": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
        "scroll_dy": {"absent_reason": "not_applicable", "type_hint": "float", "field_hint": None},
    }
    check_rejected(Proposal, raw)


def test_unknown_action_type_is_rejected() -> None:
    raw = golden("proposal.json")
    raw["action_type"] = "rm_rf"
    check_rejected(Proposal, raw)


# --------------------------------------------------------------------- policy data


def test_policy_decision_rejects_an_unknown_verdict() -> None:
    raw = golden("policy_decision.json")
    raw["verdict"] = "probably_fine"
    check_rejected(PolicyDecision, raw)


def test_policy_decision_requires_a_bound_hash() -> None:
    raw = golden("policy_decision.json")
    raw["bound_target_hash"] = "not-a-hash"
    check_rejected(PolicyDecision, raw)


# ----------------------------------------------------------------- approval grants


@pytest.mark.parametrize("origin_trust", ["untrusted_screen", "memory"])
def test_approval_grant_cannot_come_from_screen_or_memory(origin_trust: str) -> None:
    raw = golden("approval_grant.json")
    raw["origin_trust"] = origin_trust
    check_rejected(ApprovalGrant, raw)


def test_approval_grant_expiry_must_be_after_grant_time() -> None:
    raw = golden("approval_grant.json")
    raw["expires_at_ms"] = raw["granted_at_ms"]
    check_rejected(ApprovalGrant, raw)


def test_approval_grant_must_bind_one_dispatch() -> None:
    raw = golden("approval_grant.json")
    raw["dispatch_id"] = ""
    check_rejected(ApprovalGrant, raw)


def test_approval_grant_requires_a_real_content_fingerprint() -> None:
    raw = golden("approval_grant.json")
    raw["displayed_content_fingerprint"] = "shown to the user, trust me"
    check_rejected(ApprovalGrant, raw)


# ----------------------------------------------------------------- dispatch intent


def test_intent_observation_hash_must_match_the_proposal() -> None:
    intent = sample_dispatch_intent(with_grant=True)
    raw = intent.model_dump(mode="json")
    raw["observation_hash"] = sha256_hex("a different frame")
    check_rejected(DispatchIntent, raw)


def test_intent_generation_must_match_the_proposal() -> None:
    raw = sample_dispatch_intent().model_dump(mode="json")
    raw["generation"] = 99
    check_rejected(DispatchIntent, raw)


def test_intent_grant_must_bind_this_dispatch() -> None:
    raw = sample_dispatch_intent(with_grant=True).model_dump(mode="json")
    raw["approval_grant"]["dispatch_id"] = "dsp_other"
    check_rejected(DispatchIntent, raw)


def test_intent_grant_must_not_be_expired() -> None:
    raw = sample_dispatch_intent(with_grant=True).model_dump(mode="json")
    raw["created_at_monotonic_ms"] = raw["approval_grant"]["expires_at_ms"] + 1
    check_rejected(DispatchIntent, raw)


def test_intent_grant_target_hash_must_match() -> None:
    raw = sample_dispatch_intent(with_grant=True).model_dump(mode="json")
    raw["approval_grant"]["bound_target_hash"] = sha256_hex("another target")
    check_rejected(DispatchIntent, raw)


def test_intent_rejects_stale_unknown_focus() -> None:
    raw = sample_dispatch_intent().model_dump(mode="json")
    raw["focus_state"] = "unknown"
    raw["observation_age_ms"] = 6_000
    check_rejected(DispatchIntent, raw)


def test_intent_accepts_the_synthetic_golden_shape() -> None:
    check_accepted(DispatchIntent, golden("dispatch_intent.json"))


# ------------------------------------------------------------------------ outcomes


def test_missing_acknowledgement_must_be_unresolved() -> None:
    raw = golden("outcome.json")
    raw["ack_received"] = False
    raw["unresolved"] = False
    check_rejected(Outcome, raw)


def test_unresolved_outcome_cannot_claim_a_verdict() -> None:
    raw = golden("outcome_unresolved.json")
    raw["verdict"] = "confirmed"
    check_rejected(Outcome, raw)


def test_verdict_needs_a_supporting_signal() -> None:
    raw = golden("outcome.json")
    for signal in raw["verifier_evidence"]:
        signal["verdict"] = "contradicted"
    check_rejected(Outcome, raw)


def test_signal_weight_is_a_probability() -> None:
    raw = golden("outcome.json")
    raw["verifier_evidence"][0]["weight"] = 1.5
    check_rejected(Outcome, raw)


def test_duplicate_signal_ids_are_rejected() -> None:
    raw = golden("outcome.json")
    raw["verifier_evidence"].append(copy.deepcopy(raw["verifier_evidence"][0]))
    check_rejected(Outcome, raw)


def test_outcome_requires_independent_evidence() -> None:
    raw = golden("outcome.json")
    raw["verifier_evidence"] = []
    check_rejected(Outcome, raw)


# -------------------------------------------------------------------------- events


def test_event_seq_gaps_are_caught() -> None:
    base = golden("event.json")
    second = copy.deepcopy(base)
    second["event_id"] = "evt_synthetic_002"
    second["seq"] = 2
    with pytest.raises(ValueError):
        validate_event_stream([validate_json(Event, base), validate_json(Event, second)])


def test_event_stream_accepts_a_gapless_sequence() -> None:
    base = golden("event.json")
    base["seq"] = 0
    second = copy.deepcopy(base)
    second["event_id"] = "evt_synthetic_002"
    second["seq"] = 1
    events = [validate_json(Event, base), validate_json(Event, second)]
    assert validate_event_stream(events) == events


def test_event_rejects_a_negative_sequence() -> None:
    raw = golden("event.json")
    raw["seq"] = -1
    check_rejected(Event, raw)


def test_event_payload_accepts_nested_json_values() -> None:
    raw = golden("event.json")
    raw["event_type"] = EventType.ERROR.value
    raw["payload"] = {"nested": {"a": [1, 2.5, True, None, "text"]}}
    check_accepted(Event, raw)


# ------------------------------------------------------------------------- config


def test_enum_control_requires_choices() -> None:
    raw = golden("config_item_enum.json")
    raw["choices"] = None
    check_rejected(ConfigItem, raw)


def test_enum_default_must_be_a_choice() -> None:
    raw = golden("config_item_enum.json")
    raw["default_value"] = "unlisted"
    check_rejected(ConfigItem, raw)


def test_numeric_control_requires_bounds() -> None:
    raw = golden("config_item.json")
    raw["bounds"] = None
    check_rejected(ConfigItem, raw)


def test_numeric_default_must_lie_inside_bounds() -> None:
    raw = golden("config_item.json")
    raw["default_value"] = 99_999
    check_rejected(ConfigItem, raw)


def test_bool_control_requires_a_bool_default() -> None:
    raw = golden("config_item_enum.json")
    raw["value_type"] = "bool"
    raw["choices"] = None
    raw["default_value"] = 1
    check_rejected(ConfigItem, raw)


def test_l1_controls_take_effect_immediately() -> None:
    raw = golden("config_item_enum.json")
    raw["effect_scope"] = "model_reload"
    check_rejected(ConfigItem, raw)


def test_every_control_declares_a_real_reset_rule() -> None:
    raw = golden("config_item.json")
    raw["reset_rule"] = "not_resettable"
    check_rejected(ConfigItem, raw)


def test_catalog_rejects_duplicate_item_ids() -> None:
    raw = golden("config_catalog.json")
    raw["items"].append(copy.deepcopy(raw["items"][0]))
    check_rejected(ConfigCatalog, raw)


def test_catalog_rejects_an_unknown_dependency() -> None:
    raw = golden("config_catalog.json")
    raw["items"][0]["dependencies"] = ["ghost.control"]
    check_rejected(ConfigCatalog, raw)


def test_snapshot_rejects_a_disabled_control_with_an_effective_value() -> None:
    raw = golden("config_snapshot.json")
    raw["effective_values"]["perception.max_image_edge"] = 2048
    check_rejected(ConfigSnapshot, raw)


def test_snapshot_records_every_unapplied_request() -> None:
    raw = golden("config_snapshot.json")
    raw["requested_values"]["decoding.temperature"] = 0.7
    check_rejected(ConfigSnapshot, raw)


# ---------------------------------------------------------------------- artifacts


def test_absent_artifact_uri_requires_a_reason() -> None:
    raw = golden("artifact_ref.json")
    raw["storage_uri"] = {
        "absent_reason": AbsentReason.EXPIRED.value,
        "type_hint": "str",
        "field_hint": None,
    }
    check_rejected(ArtifactRef, raw)


def test_present_artifact_uri_cannot_claim_to_be_missing() -> None:
    raw = golden("artifact_ref.json")
    raw["missing_reason"] = "expired"
    check_rejected(ArtifactRef, raw)


def test_artifact_uri_must_stay_private() -> None:
    raw = golden("artifact_ref.json")
    raw["storage_uri"] = "file:///Users/someone/screenshot.png"
    check_rejected(ArtifactRef, raw)


def test_artifact_size_is_bounded() -> None:
    raw = golden("artifact_ref.json")
    raw["size_bytes"] = 256 * 1024 * 1024 + 1
    check_rejected(ArtifactRef, raw)


# ---------------------------------------------------------------- absence contract


def test_absent_field_requires_an_explicit_reason() -> None:
    with pytest.raises(ValidationError):
        validate_json(AbsentField[str], {"type_hint": "str"})


def test_absent_field_carries_no_value_member() -> None:
    absent = validate_json(
        AbsentField[str], {"absent_reason": "expired", "type_hint": "str", "field_hint": None}
    )
    assert absent.absent_reason is AbsentReason.EXPIRED
    with pytest.raises(ValidationError):
        validate_json(
            AbsentField[str],
            {"absent_reason": "expired", "value": "sneaky", "type_hint": "str"},
        )


def test_empty_string_is_data_not_absence() -> None:
    grant = sample_approval_grant()
    raw: dict[str, Any] = grant.model_dump(mode="json")
    raw["dispatch_id"] = ""
    check_rejected(ApprovalGrant, raw)


def test_screen_text_can_never_construct_a_grant() -> None:
    raw = sample_approval_grant().model_dump(mode="json")
    raw["origin_trust"] = TrustLabel.UNTRUSTED_SCREEN.value
    check_rejected(ApprovalGrant, raw)


def test_action_enum_is_closed() -> None:
    assert {action.value for action in ActionType} == {
        "click",
        "double_click",
        "right_click",
        "move",
        "drag",
        "scroll",
        "type_text",
        "key_press",
        "hotkey",
        "wait",
        "finish",
        "abort",
    }


def test_json_round_trip_preserves_absent_reasons_for_every_golden() -> None:
    for name in (
        "artifact_ref_missing.json",
        "reasoning_trace_redacted_by_provider.json",
        "outcome_unresolved.json",
        "envelope_hello.json",
    ):
        raw = load_golden(name)
        dumped = json.dumps(raw)
        assert json.loads(dumped) == raw
