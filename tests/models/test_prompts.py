"""Checkpoint-native prompt templates, phase honesty and grammar negotiation."""

from __future__ import annotations

import pytest
from model_support import absent_int, absent_text, capabilities_for, reference_adapter
from pydantic import ValidationError

from pip_core.models.capabilities import CapabilityFlag
from pip_core.models.contracts import ReasoningMode
from pip_core.models.errors import CapabilityUnavailableError
from pip_core.models.grammar import ACTION_SCHEMA_JSON
from pip_core.models.prompts import (
    DIRECT_TEMPLATE,
    NATIVE_THINKING_TEMPLATE,
    PROMPTED_COT_TEMPLATE,
    PromptRequest,
    PromptTemplate,
    build_prompt,
    select_reasoning_mode,
    template_by_id,
)
from pip_core.schemas import AbsentReason

IDENTITY = reference_adapter().identity


def capabilities(*, thinking: bool = True, grammar: bool = True):
    return capabilities_for(
        IDENTITY,
        flags={
            CapabilityFlag.EXPOSED_THINKING_TOKENS: thinking,
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR: grammar,
        },
    )


def prompt_request(*, attempt: int = 0, failure: str | None = None) -> PromptRequest:
    return PromptRequest(
        run_id="run-1",
        step_id="step-1",
        observation_id="obs-1",
        goal_text="Click the Submit button.",
        success_description="the form reports success",
        constraints=("never type a password",),
        observation_summary="a form with a Submit button",
        image_token_estimate=128,
        attempt=attempt,
        parse_failure_detail=failure if failure is not None else absent_text(),
    )


def test_native_thinking_mode_requires_the_probed_capability() -> None:
    mode, reason = select_reasoning_mode(NATIVE_THINKING_TEMPLATE, capabilities(thinking=True))
    assert mode is ReasoningMode.NATIVE_THINKING
    assert reason is None
    mode, reason = select_reasoning_mode(
        NATIVE_THINKING_TEMPLATE, capabilities(thinking=False)
    )
    assert mode is ReasoningMode.DIRECT
    assert reason is AbsentReason.NOT_EXPOSED


def test_prompted_and_direct_templates_keep_their_mode() -> None:
    assert select_reasoning_mode(
        PROMPTED_COT_TEMPLATE, capabilities(thinking=False)
    ) == (ReasoningMode.PROMPTED_COT, None)
    assert select_reasoning_mode(DIRECT_TEMPLATE, capabilities()) == (
        ReasoningMode.DIRECT,
        None,
    )


def test_native_prompt_has_separated_phases_and_pinned_goal() -> None:
    prompt = build_prompt(
        NATIVE_THINKING_TEMPLATE,
        prompt_request(),
        capabilities(),
        require_grammar=True,
    )
    assert prompt.reasoning_mode_effective is ReasoningMode.NATIVE_THINKING
    assert prompt.reasoning_absent_reason is None
    assert prompt.reasoning_open_tag == "<thinking>"
    assert prompt.action_open_tag == "<action>"
    assert prompt.grammar_requested is True
    assert prompt.grammar_absent_reason is None
    assert prompt.untrusted_observation_included is True
    assert "<untrusted_screen>" in prompt.prompt_text
    assert "Click the Submit button." in prompt.prompt_text
    assert "never type a password" in prompt.prompt_text
    assert "Think inside <thinking>...</thinking>" in prompt.prompt_text
    assert ACTION_SCHEMA_JSON in prompt.prompt_text
    assert "Retry" not in prompt.prompt_text
    assert len(prompt.messages) == 2


def test_direct_prompt_declares_absent_reasoning_and_no_tags() -> None:
    prompt = build_prompt(
        DIRECT_TEMPLATE, prompt_request(), capabilities(), require_grammar=True
    )
    assert prompt.reasoning_mode_effective is ReasoningMode.DIRECT
    assert prompt.reasoning_absent_reason is AbsentReason.NOT_EXPOSED
    assert prompt.reasoning_open_tag is None
    assert prompt.action_open_tag is None
    assert "<thinking>" not in prompt.prompt_text
    assert "<reasoning>" not in prompt.prompt_text
    assert "exactly one JSON object" in prompt.prompt_text


def test_missing_native_thinking_degrades_to_direct_without_synthesizing() -> None:
    prompt = build_prompt(
        NATIVE_THINKING_TEMPLATE,
        prompt_request(),
        capabilities(thinking=False),
        require_grammar=True,
    )
    assert prompt.reasoning_mode_requested is ReasoningMode.NATIVE_THINKING
    assert prompt.reasoning_mode_effective is ReasoningMode.DIRECT
    assert prompt.reasoning_absent_reason is AbsentReason.NOT_EXPOSED
    assert "<thinking>" not in prompt.prompt_text
    assert "Think inside" not in prompt.prompt_text


def test_prompted_cot_is_labelled_as_a_prompted_rationale() -> None:
    prompt = build_prompt(
        PROMPTED_COT_TEMPLATE,
        prompt_request(),
        capabilities(thinking=False),
        require_grammar=True,
    )
    assert prompt.reasoning_mode_effective is ReasoningMode.PROMPTED_COT
    assert prompt.reasoning_open_tag == "<reasoning>"
    assert "prompted rationale" in prompt.prompt_text
    assert prompt.grammar_requested is True


def test_required_grammar_without_capability_is_a_typed_refusal() -> None:
    with pytest.raises(CapabilityUnavailableError) as captured:
        build_prompt(
            DIRECT_TEMPLATE,
            prompt_request(),
            capabilities(grammar=False),
            require_grammar=True,
        )
    assert captured.value.capability == "structured_output_grammar"
    assert captured.value.absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY


def test_optional_grammar_records_the_absent_reason() -> None:
    prompt = build_prompt(
        DIRECT_TEMPLATE,
        prompt_request(),
        capabilities(grammar=False),
        require_grammar=False,
    )
    assert prompt.grammar_requested is False
    assert prompt.grammar_absent_reason is AbsentReason.UNSUPPORTED_CAPABILITY
    assert "No grammar constraint is available" in prompt.prompt_text


def test_retry_prompt_carries_the_bounded_failure_detail() -> None:
    prompt = build_prompt(
        DIRECT_TEMPLATE,
        prompt_request(attempt=1, failure="json decode failed"),
        capabilities(),
        require_grammar=True,
    )
    assert prompt.attempt == 1
    assert "Retry 1: json decode failed" in prompt.prompt_text


def test_observation_summary_is_optional_and_marked_when_absent() -> None:
    request = prompt_request().model_copy(update={"observation_summary": ""})
    prompt = build_prompt(
        DIRECT_TEMPLATE, request, capabilities(), require_grammar=True
    )
    assert prompt.untrusted_observation_included is False
    assert "no textual screen channel" in prompt.prompt_text


def test_template_registry_and_validation_rules() -> None:
    assert template_by_id(NATIVE_THINKING_TEMPLATE.template_id) is NATIVE_THINKING_TEMPLATE
    with pytest.raises(KeyError):
        template_by_id("missing-template")
    with pytest.raises(ValidationError, match="direct template"):
        PromptTemplate(
            template_id="bad-direct",
            revision="r1",
            description="bad",
            reasoning_mode=ReasoningMode.DIRECT,
            system_prompt="system",
            action_schema_json=ACTION_SCHEMA_JSON,
            reasoning_open="<thinking>",
            reasoning_close="</thinking>",
            action_open="<action>",
            action_close="</action>",
        )
    with pytest.raises(ValidationError, match="needs reasoning and action tags"):
        PromptTemplate(
            template_id="bad-native",
            revision="r1",
            description="bad",
            reasoning_mode=ReasoningMode.NATIVE_THINKING,
            system_prompt="system",
            action_schema_json=ACTION_SCHEMA_JSON,
        )
    drifted = ACTION_SCHEMA_JSON.replace('"click"', '"tap"')
    with pytest.raises(ValidationError, match="documented ACTION_SCHEMA"):
        PromptTemplate(
            template_id="drifted",
            revision="r1",
            description="bad",
            reasoning_mode=ReasoningMode.DIRECT,
            system_prompt="system",
            action_schema_json=drifted,
        )


def test_prompt_request_bounds_constraints() -> None:
    with pytest.raises(ValidationError):
        PromptRequest(
            run_id="r",
            step_id="s",
            observation_id="o",
            goal_text="g",
            success_description="s",
            constraints=("x" * 2_001,),
            image_token_estimate=absent_int(),
            parse_failure_detail=absent_text(),
        )
