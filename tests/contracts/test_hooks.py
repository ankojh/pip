"""Stage-hook contract tests (contract freeze only; the executable bus is M0.3).

A hook result is structurally a *fresh untrusted proposal*: the three literal
fields ``requires_fresh_revalidation``, ``result_is_untrusted_proposal`` and
``result_authority`` make a policy override unrepresentable rather than merely
discouraged.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from pip_core.schemas import (
    MAX_HOOK_MUTATION_BYTES,
    MAX_HOOK_TIMEOUT_MS,
    HookContractFixture,
    HookInvocationRecord,
    HookRegistration,
)
from pip_core.schemas.goldens import load_golden
from pip_core.schemas.jsonio import validate_json

Model = type[BaseModel]


def golden(name: str) -> dict[str, Any]:
    return copy.deepcopy(load_golden(name))


def rejected(model: Model, raw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        validate_json(model, raw)


def test_registration_round_trips() -> None:
    raw = golden("hook_registration.json")
    registration = validate_json(HookRegistration, raw)
    assert registration.requires_fresh_revalidation is True
    assert registration.max_mutation_bytes == 0


def test_read_only_tap_cannot_declare_a_mutation_budget() -> None:
    raw = golden("hook_registration.json")
    raw["max_mutation_bytes"] = 128
    rejected(HookRegistration, raw)


def test_mutating_middleware_needs_a_bounded_budget() -> None:
    raw = golden("hook_registration.json")
    raw["mode"] = "mutating_middleware"
    raw["max_mutation_bytes"] = 0
    rejected(HookRegistration, raw)


def test_mutation_budget_is_capped() -> None:
    raw = golden("hook_registration.json")
    raw["mode"] = "mutating_middleware"
    raw["max_mutation_bytes"] = MAX_HOOK_MUTATION_BYTES + 1
    rejected(HookRegistration, raw)


def test_timeout_is_capped() -> None:
    raw = golden("hook_registration.json")
    raw["timeout_ms"] = MAX_HOOK_TIMEOUT_MS + 1
    rejected(HookRegistration, raw)


def test_priority_is_bounded_and_deterministic() -> None:
    raw = golden("hook_registration.json")
    raw["priority"] = 10_000
    rejected(HookRegistration, raw)


def test_hook_id_has_a_stable_namespace_shape() -> None:
    raw = golden("hook_registration.json")
    raw["hook_id"] = "Injected By Screen Text"
    rejected(HookRegistration, raw)


def test_revalidation_cannot_be_disabled() -> None:
    raw = golden("hook_registration.json")
    raw["requires_fresh_revalidation"] = False
    rejected(HookRegistration, raw)


def test_invocation_round_trips_and_pins_provenance() -> None:
    raw = golden("hook_invocation.json")
    record = validate_json(HookInvocationRecord, raw)
    assert record.requires_fresh_revalidation is True
    assert record.result_is_untrusted_proposal is True
    assert record.result_authority == "none"
    assert record.mutated is True
    assert record.mutation_bytes > 0


def test_applied_hook_cannot_exceed_its_timeout() -> None:
    raw = golden("hook_invocation.json")
    raw["duration_ms"] = raw["timeout_ms"] + 1
    rejected(HookInvocationRecord, raw)


def test_a_tap_cannot_mutate() -> None:
    raw = golden("hook_invocation.json")
    raw["mode"] = "read_only_tap"
    rejected(HookInvocationRecord, raw)


def test_a_tap_cannot_produce_an_after_hash() -> None:
    raw = golden("hook_invocation.json")
    raw["mode"] = "read_only_tap"
    raw["mutated"] = False
    raw["mutation_bytes"] = 0
    rejected(HookInvocationRecord, raw)


def test_a_mutated_result_needs_after_hash_evidence() -> None:
    raw = golden("hook_invocation.json")
    raw["after_hash"] = {
        "absent_reason": "not_applicable",
        "type_hint": "str",
        "field_hint": None,
    }
    rejected(HookInvocationRecord, raw)


def test_a_mutated_result_needs_positive_byte_count() -> None:
    raw = golden("hook_invocation.json")
    raw["mutation_bytes"] = 0
    rejected(HookInvocationRecord, raw)


def test_only_an_applied_hook_may_report_a_mutation() -> None:
    raw = golden("hook_invocation.json")
    raw["outcome"] = "skipped"
    rejected(HookInvocationRecord, raw)


def test_an_unmutated_invocation_cannot_carry_an_after_hash() -> None:
    raw = golden("hook_invocation.json")
    raw["mutated"] = False
    raw["mutation_bytes"] = 0
    rejected(HookInvocationRecord, raw)


def test_unmutated_invocation_cannot_report_bytes() -> None:
    raw = golden("hook_invocation.json")
    raw["mutated"] = False
    raw["after_hash"] = {
        "absent_reason": "not_applicable",
        "type_hint": "str",
        "field_hint": None,
    }
    rejected(HookInvocationRecord, raw)


@pytest.mark.parametrize("outcome", ["timeout", "error"])
def test_failed_invocations_record_a_reason(outcome: str) -> None:
    raw = golden("hook_invocation.json")
    raw["outcome"] = outcome
    raw["mutated"] = False
    raw["mutation_bytes"] = 0
    raw["after_hash"] = {
        "absent_reason": "not_applicable",
        "type_hint": "str",
        "field_hint": None,
    }
    raw["error_message"] = {
        "absent_reason": "not_applicable",
        "type_hint": "str",
        "field_hint": None,
    }
    rejected(HookInvocationRecord, raw)


def test_an_applied_invocation_cannot_carry_an_error() -> None:
    raw = golden("hook_invocation.json")
    raw["error_message"] = "something went wrong"
    rejected(HookInvocationRecord, raw)


def test_hook_result_authority_is_structurally_none() -> None:
    raw = golden("hook_invocation.json")
    raw["result_authority"] = "policy_override"
    rejected(HookInvocationRecord, raw)


def test_result_cannot_be_marked_trusted() -> None:
    raw = golden("hook_invocation.json")
    raw["result_is_untrusted_proposal"] = False
    rejected(HookInvocationRecord, raw)


# ------------------------------------------------------------------- stage fixture


def test_contract_fixture_is_ordered_and_bounded() -> None:
    raw = golden("hook_contract_fixture.json")
    fixture = validate_json(HookContractFixture, raw)
    assert fixture.expected_order == [
        "hook.context.tap",
        "hook.context.redact",
        "hook.context.inject",
    ]
    assert [registration.priority for registration in fixture.registrations] == [900, 500, 100]
    for registration in fixture.registrations:
        assert registration.stage is fixture.stage
        assert 1 <= registration.timeout_ms <= MAX_HOOK_TIMEOUT_MS
        assert registration.max_mutation_bytes <= MAX_HOOK_MUTATION_BYTES
    assert {record.hook_id for record in fixture.invocation_records} <= set(
        fixture.expected_order
    )


def test_fixture_derives_order_from_priority_then_id() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["registrations"][0]["priority"] = 100
    raw["registrations"][2]["priority"] = 900
    rejected(HookContractFixture, raw)


def test_fixture_rejects_duplicate_registrations() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["registrations"].append(copy.deepcopy(raw["registrations"][0]))
    rejected(HookContractFixture, raw)


def test_fixture_rejects_a_registration_for_another_stage() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["registrations"][0]["stage"] = "on_prompt"
    rejected(HookContractFixture, raw)


def test_fixture_rejects_an_expected_order_mismatch() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["expected_order"] = list(reversed(raw["expected_order"]))
    rejected(HookContractFixture, raw)


def test_fixture_rejects_an_unregistered_invocation() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["invocation_records"][0]["hook_id"] = "hook.context.smuggled"
    rejected(HookContractFixture, raw)


def test_fixture_requires_at_least_one_registration() -> None:
    raw = golden("hook_contract_fixture.json")
    raw["registrations"] = []
    raw["expected_order"] = []
    raw["invocation_records"] = []
    rejected(HookContractFixture, raw)


def test_every_stage_is_supported_by_the_contract() -> None:
    from pip_core.schemas import HookStage

    assert {stage.value for stage in HookStage} == {
        "on_observe",
        "on_context",
        "on_prompt",
        "on_reason",
        "on_propose",
        "on_review",
        "on_verify",
        "on_memory",
    }
