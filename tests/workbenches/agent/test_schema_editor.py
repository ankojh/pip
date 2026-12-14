"""Action/tool schema editor: policy routing and non-authoritative verifiers."""

from __future__ import annotations

import pytest
from agent_support import (
    DEFAULT_ALLOWED_BOUNDS,
    make_policy_gate,
    make_proposal,
    make_world_observation,
    sha,
)

from pip_core.schemas import ActionType, PolicyVerdict, Region
from pip_workbenches.agent.schema_editor import (
    IMMUTABLE_EVALUATOR_AUTHORITY,
    ActionSchemaEditor,
    ExperimentVerifierRule,
    SchemaEditorError,
    ToolDefinition,
    VerifierAuthorityError,
    default_action_definitions,
    require_independent_verdict,
)


def _editor(allowed_bounds: Region | None = DEFAULT_ALLOWED_BOUNDS) -> ActionSchemaEditor:
    gate = make_policy_gate(allowed_bounds=allowed_bounds)
    observation = make_world_observation()
    return ActionSchemaEditor(policy=lambda proposal: gate.evaluate(proposal, observation))


def test_enabled_in_scope_action_is_decided_by_the_immutable_policy_gate() -> None:
    editor = _editor()
    proposal = make_proposal()
    decision = editor.evaluate(proposal)
    assert decision.verdict is PolicyVerdict.ALLOW
    assert decision.allowed is True
    assert decision.routed_through_policy is True
    assert decision.editor_authority == "none"
    assert decision.editor_can_only_narrow is True
    assert decision.denied_by_editor is False
    assert decision.policy_decision is not None
    assert decision.policy_decision.proposal_id == proposal.proposal_id
    assert decision.rule_id == decision.policy_decision.rule_id
    assert decision.policy_version


def test_disabled_definition_only_narrows_an_allow() -> None:
    editor = _editor()
    editor.disable(ActionType.CLICK)
    decision = editor.evaluate(make_proposal())
    assert decision.verdict is PolicyVerdict.DENY
    assert decision.allowed is False
    assert decision.denied_by_editor is True
    assert decision.rule_id == "schema_editor.action_disabled"
    assert decision.routed_through_policy is True
    assert decision.policy_decision is not None
    assert decision.policy_decision.verdict is PolicyVerdict.ALLOW
    editor.enable(ActionType.CLICK)
    assert editor.evaluate(make_proposal()).verdict is PolicyVerdict.ALLOW


def test_editor_cannot_widen_a_policy_denial() -> None:
    editor = _editor()
    denied = editor.evaluate(make_proposal(x=700.0, y=700.0))
    assert denied.verdict is PolicyVerdict.DENY
    assert denied.allowed is False
    assert denied.denied_by_editor is False
    assert denied.policy_decision is not None
    assert denied.policy_decision.verdict is PolicyVerdict.DENY
    # An edited label is bookkeeping only and cannot change the gate's scope.
    editor.edit(ActionType.CLICK, label="Invented primary click", description="edited")
    still_denied = editor.evaluate(make_proposal(x=700.0, y=700.0))
    assert still_denied.verdict is PolicyVerdict.DENY
    assert still_denied.allowed is False


def test_definitions_cannot_redefine_the_frozen_schema_shape() -> None:
    editor = _editor()
    with pytest.raises(SchemaEditorError):
        editor.edit(ActionType.CLICK, requires_target=False)
    with pytest.raises(SchemaEditorError):
        editor.edit(ActionType.WAIT, requires_payload=True)
    definitions = editor.definitions
    assert {definition.action_type for definition in definitions} == set(ActionType)
    assert all(
        definition.definition_id == f"action.{definition.action_type.value}"
        for definition in definitions
    )


def test_injected_tools_are_typed_and_still_route_through_the_gate() -> None:
    editor = _editor()
    tool = ToolDefinition(
        tool_id="tool.submit_invented_form",
        action_type=ActionType.CLICK,
        label="Submit invented form",
        description="Injected typed tool bound to a click; still policy-gated.",
        argument_hints={"target": "submit control"},
    )
    editor.inject_tool(tool)
    assert editor.tools == (tool,)
    decision = editor.evaluate(make_proposal(), tool_id=tool.tool_id)
    assert decision.tool_id == tool.tool_id
    assert decision.verdict is PolicyVerdict.ALLOW
    assert decision.routed_through_policy is True

    editor.set_tool_enabled(tool.tool_id, False)
    narrowed = editor.evaluate(make_proposal(), tool_id=tool.tool_id)
    assert narrowed.verdict is PolicyVerdict.DENY
    assert narrowed.rule_id == "schema_editor.tool_disabled"
    assert narrowed.denied_by_editor is True
    assert narrowed.policy_decision is not None
    assert narrowed.policy_decision.verdict is PolicyVerdict.ALLOW

    with pytest.raises(SchemaEditorError):
        editor.evaluate(make_proposal(), tool_id="tool.unknown")
    wrong = ToolDefinition(
        tool_id="tool.wrong",
        action_type=ActionType.TYPE_TEXT,
        label="Type",
        description="bound to a different action",
    )
    editor.inject_tool(wrong)
    with pytest.raises(SchemaEditorError):
        editor.evaluate(make_proposal(), tool_id=wrong.tool_id)
    assert editor.remove_tool(tool.tool_id).tool_id == tool.tool_id
    assert editor.remove_tool("tool.wrong").tool_id == "tool.wrong"


def test_user_edited_verifier_is_never_the_independent_evaluator() -> None:
    editor = _editor()
    rule = ExperimentVerifierRule(
        rule_id="experiment.submit_visible",
        label="Submit visible",
        description="Invented experiment rule; not ground truth.",
        check=lambda payload: payload.get("submit_visible") is True,
    )
    editor.add_experiment_verifier_rule(rule)
    verdict = editor.evaluate_experiment_verifier(
        rule.rule_id, {"submit_visible": True}
    )
    assert verdict.passed is True
    assert verdict.authoritative is False
    assert verdict.role == "experiment_component"
    assert "ground truth remains" in verdict.detail
    with pytest.raises(VerifierAuthorityError):
        require_independent_verdict(verdict)

    failing = ExperimentVerifierRule(
        rule_id="experiment.always_fails",
        label="Always fails",
        description="Invented failing rule.",
        check=lambda payload: 1 / 0,  # type: ignore[operator]
    )
    editor.add_experiment_verifier_rule(failing)
    failed = editor.evaluate_experiment_verifier(failing.rule_id, {})
    assert failed.passed is False
    assert "ZeroDivisionError" in failed.detail

    with pytest.raises(VerifierAuthorityError):
        ExperimentVerifierRule(
            rule_id="evaluator.ground_truth",
            label="Forged",
            description="Tries to claim the evaluator id.",
            check=lambda payload: True,
        )
    with pytest.raises(SchemaEditorError):
        editor.add_experiment_verifier_rule(rule)

    export = editor.export_schema()
    assert export["independent_evaluator_authority"] == IMMUTABLE_EVALUATOR_AUTHORITY
    assert export["experiment_verifier_authoritative"] is False
    assert all(
        definition["routed_through_policy"] is True
        for definition in export["definitions"]
    )
    assert all(not rule["authoritative"] for rule in export["experiment_verifier_rules"])


def test_default_definitions_cover_every_closed_action() -> None:
    definitions = default_action_definitions()
    assert len(definitions) == len(ActionType)
    assert [definition.action_type for definition in definitions] == list(ActionType)
    assert all(definition.enabled for definition in definitions)
    assert all(definition.builtin for definition in definitions)
    assert definitions[0].description.startswith("Typed Schema v1 action")
    assert sha("schema-editor") != ""
