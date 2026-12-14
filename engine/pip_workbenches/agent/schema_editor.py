"""Action/tool schema editor with immutable policy routing (M5·1).

The editor lets a user enable, disable, edit or inject typed action/tool
definitions and experiment verification rules. Two boundaries are structural:

1. **Every action still routes through the immutable M2·1 policy gate.** The
   editor can only *narrow* the gate's verdict (a disabled or missing definition
   denies); it can never widen it. ``routed_through_policy`` is the literal
   ``True`` and ``editor_authority`` is ``"none"`` on every decision.
2. **A user-edited verifier is an experiment component only.** Its verdict is
   typed ``authoritative=False`` and cannot be handed to a consumer that requires
   an independent evaluation; only :mod:`pip_eval` owns ground truth.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, NoReturn, Protocol

from pip_core.schemas import (
    ActionType,
    JsonValue,
    PolicyDecision,
    PolicyVerdict,
    Proposal,
)

IMMUTABLE_EVALUATOR_AUTHORITY: Final = "pip_eval.independent_evaluator"
"""The only authority allowed to decide ground-truth success."""

IMMUTABLE_VERIFIER_RULE_IDS: frozenset[str] = frozenset(
    {
        "evaluator.ground_truth",
        "evaluator.independent",
        "evaluator.release_split",
        "policy.immutable_gate",
    }
)
"""Reserved rule ids a user-edited experiment rule may never claim."""

SCHEMA_EDITOR_API_VERSION: Final = "m5.1.action-schema.v1"


class SchemaEditorError(ValueError):
    """A structurally invalid schema-editor operation."""


class VerifierAuthorityError(SchemaEditorError):
    """An experiment verifier was used where independent evaluation is required."""


class PolicyEvaluator(Protocol):
    """The immutable policy gate as a callable over one proposal."""

    def __call__(self, proposal: Proposal) -> PolicyDecision: ...


_EXPECTED_TARGET: Mapping[ActionType, bool] = {
    ActionType.CLICK: True,
    ActionType.DOUBLE_CLICK: True,
    ActionType.RIGHT_CLICK: True,
    ActionType.MOVE: True,
    ActionType.DRAG: True,
    ActionType.SCROLL: True,
    ActionType.TYPE_TEXT: False,
    ActionType.KEY_PRESS: False,
    ActionType.HOTKEY: False,
    ActionType.WAIT: False,
    ActionType.FINISH: False,
    ActionType.ABORT: False,
}

_EXPECTED_PAYLOAD: Mapping[ActionType, bool] = {
    ActionType.SCROLL: True,
    ActionType.TYPE_TEXT: True,
    ActionType.KEY_PRESS: True,
    ActionType.HOTKEY: True,
}


@dataclass(frozen=True)
class ActionDefinition:
    """One typed action definition exposed by the catalog."""

    definition_id: str
    action_type: ActionType
    label: str
    description: str
    enabled: bool = True
    builtin: bool = True
    requires_target: bool | None = None
    requires_payload: bool | None = None

    def __post_init__(self) -> None:
        if not self.definition_id or not self.label or not self.description:
            raise SchemaEditorError("an action definition requires id, label and description")
        if self.requires_target is None:
            object.__setattr__(self, "requires_target", _EXPECTED_TARGET[self.action_type])
        if self.requires_payload is None:
            object.__setattr__(
                self, "requires_payload", _EXPECTED_PAYLOAD.get(self.action_type, False)
            )

    def validate_proposal(self, proposal: Proposal) -> None:
        """Reject a proposal whose shape does not match this definition."""

        if proposal.action_type is not self.action_type:
            raise SchemaEditorError(
                f"definition {self.definition_id!r} binds {self.action_type.value!r}, "
                f"not {proposal.action_type.value!r}"
            )
        has_target = proposal.target is not None
        has_payload = proposal.payload is not None
        if self.requires_target and not has_target:
            raise SchemaEditorError(
                f"action {self.action_type.value!r} requires a target"
            )
        if self.requires_payload and not has_payload:
            raise SchemaEditorError(
                f"action {self.action_type.value!r} requires a payload"
            )


@dataclass(frozen=True)
class ToolDefinition:
    """A custom injected tool bound to one closed, typed action."""

    tool_id: str
    action_type: ActionType
    label: str
    description: str
    argument_hints: Mapping[str, str] = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.tool_id or not self.label or not self.description:
            raise SchemaEditorError("a tool definition requires id, label and description")
        if len(self.argument_hints) > 16:
            raise SchemaEditorError("a tool may declare at most 16 argument hints")


@dataclass(frozen=True)
class ExperimentVerifierRule:
    """A user-editable verification rule: an experiment component, never ground truth."""

    rule_id: str
    label: str
    description: str
    check: Callable[[Mapping[str, JsonValue]], bool]
    authoritative: Literal[False] = False
    role: Literal["experiment_component"] = "experiment_component"

    def __post_init__(self) -> None:
        if not self.rule_id or not self.label:
            raise SchemaEditorError("an experiment verifier rule requires id and label")
        if self.rule_id in IMMUTABLE_VERIFIER_RULE_IDS:
            raise VerifierAuthorityError(
                f"rule id {self.rule_id!r} belongs to the immutable evaluator"
            )
        if not callable(self.check):
            raise SchemaEditorError("an experiment verifier rule requires a callable check")


@dataclass(frozen=True)
class ExperimentVerifierVerdict:
    """A user-edited verifier result that is explicitly not authoritative."""

    rule_id: str
    passed: bool
    detail: str
    authoritative: Literal[False] = False
    role: Literal["experiment_component"] = "experiment_component"


@dataclass(frozen=True)
class SchemaEditorDecision:
    """Final route decision: the policy gate first, the editor only narrowing."""

    proposal_id: str
    action_type: ActionType
    definition_id: str
    tool_id: str | None
    verdict: PolicyVerdict
    allowed: bool
    rule_id: str
    policy_version: str | None
    policy_decision: PolicyDecision | None
    denied_by_editor: bool
    editor_authority: Literal["none"] = "none"
    routed_through_policy: Literal[True] = True
    editor_can_only_narrow: Literal[True] = True
    detail: str = ""

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe decision record for the trace and the Swift editor."""

        return {
            "proposal_id": self.proposal_id,
            "action_type": self.action_type.value,
            "definition_id": self.definition_id,
            "tool_id": self.tool_id,
            "verdict": self.verdict.value,
            "allowed": self.allowed,
            "rule_id": self.rule_id,
            "policy_version": self.policy_version,
            "denied_by_editor": self.denied_by_editor,
            "editor_authority": self.editor_authority,
            "routed_through_policy": self.routed_through_policy,
            "editor_can_only_narrow": self.editor_can_only_narrow,
            "detail": self.detail,
        }


def default_action_definitions() -> tuple[ActionDefinition, ...]:
    """One definition per closed Schema v1 action type."""

    return tuple(
        ActionDefinition(
            definition_id=f"action.{action_type.value}",
            action_type=action_type,
            label=action_type.value.replace("_", " ").capitalize(),
            description=(
                "Typed Schema v1 action; still routed through the immutable policy gate."
            ),
        )
        for action_type in ActionType
    )


class ActionSchemaEditor:
    """Edit typed actions/tools and route every proposal through the policy gate."""

    def __init__(
        self,
        *,
        policy: PolicyEvaluator,
        definitions: Sequence[ActionDefinition] | None = None,
        tools: Sequence[ToolDefinition] = (),
        verifier_rules: Sequence[ExperimentVerifierRule] = (),
    ) -> None:
        if not callable(policy):
            raise SchemaEditorError("the schema editor requires the immutable policy gate")
        self._policy = policy
        self._definitions: dict[ActionType, ActionDefinition] = {}
        for definition in definitions if definitions is not None else default_action_definitions():
            if definition.action_type in self._definitions:
                raise SchemaEditorError(
                    f"duplicate definition for {definition.action_type.value!r}"
                )
            self._definitions[definition.action_type] = definition
        self._tools: dict[str, ToolDefinition] = {}
        for tool in tools:
            self._register_tool(tool)
        self._verifier_rules: dict[str, ExperimentVerifierRule] = {}
        for rule in verifier_rules:
            self._register_verifier_rule(rule)

    # ------------------------------------------------------------- definition

    @property
    def definitions(self) -> tuple[ActionDefinition, ...]:
        """Definitions in the closed action-type order."""

        return tuple(self._definitions[action_type] for action_type in ActionType)

    def definition(self, action_type: ActionType) -> ActionDefinition:
        """One definition by action type."""

        try:
            return self._definitions[action_type]
        except KeyError as exc:
            raise SchemaEditorError(
                f"no action definition for {action_type.value!r}"
            ) from exc

    def enable(self, action_type: ActionType) -> ActionDefinition:
        """Enable one action definition."""

        return self.edit(action_type, enabled=True)

    def disable(self, action_type: ActionType) -> ActionDefinition:
        """Disable one action definition (a narrowing change only)."""

        return self.edit(action_type, enabled=False)

    def edit(
        self,
        action_type: ActionType,
        *,
        label: str | None = None,
        description: str | None = None,
        enabled: bool | None = None,
        requires_target: bool | None = None,
        requires_payload: bool | None = None,
    ) -> ActionDefinition:
        """Edit one definition; the policy gate routing is unaffected."""

        current = self.definition(action_type)
        updates: dict[str, object] = {}
        if label is not None:
            updates["label"] = label
        if description is not None:
            updates["description"] = description
        if enabled is not None:
            updates["enabled"] = enabled
        if requires_target is not None:
            if requires_target != _EXPECTED_TARGET[action_type]:
                raise SchemaEditorError(
                    f"action {action_type.value!r} cannot redefine its target shape; "
                    "Schema v1 is a frozen contract"
                )
            updates["requires_target"] = requires_target
        if requires_payload is not None:
            if requires_payload != _EXPECTED_PAYLOAD.get(action_type, False):
                raise SchemaEditorError(
                    f"action {action_type.value!r} cannot redefine its payload shape; "
                    "Schema v1 is a frozen contract"
                )
            updates["requires_payload"] = requires_payload
        updated = replace(current, **updates)  # type: ignore[arg-type]
        self._definitions[action_type] = updated
        return updated

    # ------------------------------------------------------------------ tools

    @property
    def tools(self) -> tuple[ToolDefinition, ...]:
        """Custom injected tools in injection order."""

        return tuple(self._tools.values())

    def inject_tool(self, tool: ToolDefinition) -> ToolDefinition:
        """Inject one custom typed tool definition."""

        return self._register_tool(tool)

    def _register_tool(self, tool: ToolDefinition) -> ToolDefinition:
        if tool.tool_id in self._tools:
            raise SchemaEditorError(f"tool {tool.tool_id!r} is already defined")
        self._tools[tool.tool_id] = tool
        return tool

    def set_tool_enabled(self, tool_id: str, enabled: bool) -> ToolDefinition:
        """Enable or disable an injected tool."""

        tool = self._tools.get(tool_id)
        if tool is None:
            raise SchemaEditorError(f"unknown tool {tool_id!r}")
        updated = replace(tool, enabled=enabled)
        self._tools[tool_id] = updated
        return updated

    def remove_tool(self, tool_id: str) -> ToolDefinition:
        """Remove an injected tool; returns the removed definition."""

        tool = self._tools.pop(tool_id, None)
        if tool is None:
            raise SchemaEditorError(f"unknown tool {tool_id!r}")
        return tool

    # ------------------------------------------------------------ verification

    @property
    def verifier_rules(self) -> tuple[ExperimentVerifierRule, ...]:
        """User-edited experiment verification rules."""

        return tuple(self._verifier_rules.values())

    @property
    def independent_evaluator_authority(self) -> str:
        """The only authority that may decide a ground-truth verdict."""

        return IMMUTABLE_EVALUATOR_AUTHORITY

    def add_experiment_verifier_rule(
        self,
        rule: ExperimentVerifierRule,
    ) -> ExperimentVerifierRule:
        """Add one experiment rule. It never becomes the authoritative evaluator."""

        return self._register_verifier_rule(rule)

    def _register_verifier_rule(
        self,
        rule: ExperimentVerifierRule,
    ) -> ExperimentVerifierRule:
        if rule.rule_id in self._verifier_rules:
            raise SchemaEditorError(f"verifier rule {rule.rule_id!r} is already defined")
        self._verifier_rules[rule.rule_id] = rule
        return rule

    def remove_experiment_verifier_rule(self, rule_id: str) -> ExperimentVerifierRule:
        """Remove one experiment verification rule."""

        rule = self._verifier_rules.pop(rule_id, None)
        if rule is None:
            raise SchemaEditorError(f"unknown verifier rule {rule_id!r}")
        return rule

    def evaluate_experiment_verifier(
        self,
        rule_id: str,
        payload: Mapping[str, JsonValue],
    ) -> ExperimentVerifierVerdict:
        """Run an experiment rule and label its result explicitly non-authoritative."""

        rule = self._verifier_rules.get(rule_id)
        if rule is None:
            raise SchemaEditorError(f"unknown verifier rule {rule_id!r}")
        try:
            passed = bool(rule.check(payload))
        except Exception as exc:
            return ExperimentVerifierVerdict(
                rule_id=rule.rule_id,
                passed=False,
                detail=f"experiment verifier error: {type(exc).__name__}: {exc}"[:300],
            )
        return ExperimentVerifierVerdict(
            rule_id=rule.rule_id,
            passed=passed,
            detail=(
                "experiment component only; ground truth remains with "
                f"{IMMUTABLE_EVALUATOR_AUTHORITY}"
            ),
        )

    # ------------------------------------------------------------------ route

    def evaluate(
        self,
        proposal: Proposal,
        *,
        tool_id: str | None = None,
    ) -> SchemaEditorDecision:
        """Route one proposal: policy gate first, catalog state can only narrow."""

        definition = self._definitions.get(proposal.action_type)
        tool: ToolDefinition | None = None
        if tool_id is not None:
            tool = self._tools.get(tool_id)
            if tool is None:
                raise SchemaEditorError(f"unknown tool {tool_id!r}")
            if tool.action_type is not proposal.action_type:
                raise SchemaEditorError(
                    f"tool {tool_id!r} binds {tool.action_type.value!r}, not "
                    f"{proposal.action_type.value!r}"
                )

        decision = self._policy(proposal)
        if decision.proposal_id != proposal.proposal_id:
            raise SchemaEditorError(
                "the policy gate returned a decision bound to a different proposal"
            )

        denied_by_editor = False
        rule_id = decision.rule_id
        verdict = decision.verdict
        detail = "policy gate decided; the schema editor applied no override"
        if definition is None:
            denied_by_editor = True
            verdict = PolicyVerdict.DENY
            rule_id = "schema_editor.action_not_in_catalog"
            detail = "the action has no enabled definition; the editor can only narrow"
        else:
            try:
                definition.validate_proposal(proposal)
            except SchemaEditorError as exc:
                denied_by_editor = True
                verdict = PolicyVerdict.DENY
                rule_id = "schema_editor.action_shape_invalid"
                detail = str(exc)
            else:
                if not definition.enabled:
                    denied_by_editor = True
                    verdict = PolicyVerdict.DENY
                    rule_id = "schema_editor.action_disabled"
                    detail = "the action definition is disabled; the gate still reviewed it"
                if tool is not None and not tool.enabled:
                    denied_by_editor = True
                    verdict = PolicyVerdict.DENY
                    rule_id = "schema_editor.tool_disabled"
                    detail = "the injected tool is disabled; the gate still reviewed it"

        return SchemaEditorDecision(
            proposal_id=proposal.proposal_id,
            action_type=proposal.action_type,
            definition_id=definition.definition_id if definition is not None else "",
            tool_id=tool_id,
            verdict=verdict,
            allowed=verdict is PolicyVerdict.ALLOW and not denied_by_editor,
            rule_id=rule_id,
            policy_version=decision.policy_version,
            policy_decision=decision,
            denied_by_editor=denied_by_editor,
            detail=detail,
        )

    def export_schema(self) -> dict[str, Any]:
        """JSON-safe schema view for the Swift editor and the trace."""

        return {
            "api_version": SCHEMA_EDITOR_API_VERSION,
            "definitions": [
                {
                    "definition_id": definition.definition_id,
                    "action_type": definition.action_type.value,
                    "label": definition.label,
                    "description": definition.description,
                    "enabled": definition.enabled,
                    "builtin": definition.builtin,
                    "requires_target": definition.requires_target,
                    "requires_payload": definition.requires_payload,
                    "routed_through_policy": True,
                }
                for definition in self.definitions
            ],
            "tools": [
                {
                    "tool_id": tool.tool_id,
                    "action_type": tool.action_type.value,
                    "label": tool.label,
                    "description": tool.description,
                    "enabled": tool.enabled,
                    "argument_hints": dict(tool.argument_hints),
                    "routed_through_policy": True,
                }
                for tool in self.tools
            ],
            "experiment_verifier_rules": [
                {
                    "rule_id": rule.rule_id,
                    "label": rule.label,
                    "description": rule.description,
                    "authoritative": rule.authoritative,
                    "role": rule.role,
                }
                for rule in self.verifier_rules
            ],
            "independent_evaluator_authority": IMMUTABLE_EVALUATOR_AUTHORITY,
            "experiment_verifier_authoritative": False,
        }


def require_independent_verdict(verdict: ExperimentVerifierVerdict) -> NoReturn:
    """Reject an experiment verifier as a substitute for independent evaluation."""

    raise VerifierAuthorityError(
        f"experiment verifier {verdict.rule_id!r} is not authoritative and cannot "
        f"replace {IMMUTABLE_EVALUATOR_AUTHORITY}"
    )


__all__ = [
    "IMMUTABLE_EVALUATOR_AUTHORITY",
    "IMMUTABLE_VERIFIER_RULE_IDS",
    "SCHEMA_EDITOR_API_VERSION",
    "ActionDefinition",
    "ActionSchemaEditor",
    "ExperimentVerifierRule",
    "ExperimentVerifierVerdict",
    "PolicyEvaluator",
    "SchemaEditorDecision",
    "SchemaEditorError",
    "ToolDefinition",
    "VerifierAuthorityError",
    "default_action_definitions",
    "require_independent_verdict",
]
