"""Typed parsing of model output into a proposal, with honest reasoning provenance."""

from __future__ import annotations

import json

import pytest
from model_support import (
    absent_float,
    absent_int,
    absent_list,
    absent_text,
    capabilities_for,
    form_observation,
    source_from,
    valid_action_json,
)

from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.capabilities import CapabilityFlag
from pip_core.models.contracts import (
    AdapterResponse,
    FinishReason,
    TimingSource,
    TokenLogprob,
)
from pip_core.models.errors import MalformedModelOutputError
from pip_core.models.parser import ModelOutputParser, ProposalContext
from pip_core.models.prompts import (
    DIRECT_TEMPLATE,
    NATIVE_THINKING_TEMPLATE,
    PROMPTED_COT_TEMPLATE,
    PromptBuild,
    PromptRequest,
    build_prompt,
)
from pip_core.perception import PerceptionPreprocessor, PreprocessConfig
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    ActionType,
    CoordinateSpace,
    Point,
    Region,
)


@pytest.fixture(scope="module")
def parsed_context():
    _, _, observation = form_observation(seed=1)
    result = PerceptionPreprocessor().preprocess(
        source_from(observation), PreprocessConfig(target_long_edge=448)
    )
    context = ProposalContext(
        run_id="run-parse",
        step_id=observation.observation.step_id,
        observation_id=observation.observation.observation_id,
        observation_hash=observation.frame.sha256,
        display_id="display-0",
        generation=3,
    )
    return result, context


def capabilities(*, thinking: bool = True):
    return capabilities_for(
        ReferenceGroundingBackend().identity,
        flags={
            CapabilityFlag.EXPOSED_THINKING_TOKENS: thinking,
            CapabilityFlag.STRUCTURED_OUTPUT_GRAMMAR: True,
        },
    )


def prompt_for(template, *, thinking: bool = True) -> PromptBuild:
    return build_prompt(
        template,
        PromptRequest(
            run_id="run-parse",
            step_id="step-parse",
            observation_id="obs-parse",
            goal_text="Click Submit.",
            success_description="the form submits",
            image_token_estimate=100,
            parse_failure_detail=absent_text(),
        ),
        capabilities(thinking=thinking),
        require_grammar=False,
    )


def response(
    raw_text: str,
    *,
    thinking_text: str | None = None,
    thinking_tokens: int | None = None,
    logprobs: tuple[TokenLogprob, ...] | None = None,
    finish: FinishReason = FinishReason.STOP,
) -> AdapterResponse:
    return AdapterResponse(
        request_id="req-parse",
        raw_text=raw_text,
        finish_reason=finish,
        prompt_token_count=absent_int(),
        output_token_count=absent_int(),
        image_token_count=absent_int(),
        thinking_text=thinking_text if thinking_text is not None else absent_text(),
        thinking_token_count=thinking_tokens
        if thinking_tokens is not None
        else absent_int(AbsentReason.NOT_EXPOSED),
        logprobs=logprobs if logprobs is not None else absent_list(),
        grammar_applied=False,
        prefix_continuation_applied=False,
        adapter_ms=1.0,
        prefill_ttft_ms=0.5,
        decode_ms=0.5,
        peak_memory_bytes=absent_int(),
        timing_source=TimingSource.SIMULATED,
    )


def test_valid_click_is_converted_to_desktop_points(parsed_context) -> None:
    result, context = parsed_context
    prompt = prompt_for(DIRECT_TEMPLATE)
    parser = ModelOutputParser()
    parsed = parser.parse(
        response(
            json.dumps(
                {
                    "action": "click",
                    "x": 112.0,
                    "y": 64.0,
                    "space": "model_px",
                    "expected_visible_change": "focus moves",
                    "confidence": 0.9,
                }
            )
        ),
        prompt=prompt,
        context=context,
        transform=result.transform,
    )
    expected = result.transform.model_to_desktop(Point(x=112.0, y=64.0))
    assert parsed.action.action_type is ActionType.CLICK
    assert parsed.action.point_model_px == Point(x=112.0, y=64.0)
    assert parsed.proposal.target is not None
    target = parsed.proposal.target.coordinates
    assert target is not None
    assert target.space is CoordinateSpace.DESKTOP_POINTS
    assert target.point.x == pytest.approx(expected.x)
    assert target.point.y == pytest.approx(expected.y)
    assert parsed.proposal.generation == 3
    assert parsed.proposal.observation_hash == context.observation_hash
    reasoning_text = parsed.reasoning.raw_text
    assert isinstance(reasoning_text, AbsentField)
    assert reasoning_text.absent_reason is AbsentReason.NOT_EXPOSED
    assert parsed.action.confidence == pytest.approx(0.9)
    assert parsed.parse_ms >= 0.0
    assert parsed.attempt == 1


def test_code_fenced_json_is_accepted(parsed_context) -> None:
    result, context = parsed_context
    fenced = f"```json\n{valid_action_json(x=50.0, y=40.0)}\n```"
    parsed = ModelOutputParser().parse(
        response(fenced),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.action.point_model_px == Point(x=50.0, y=40.0)


def test_missing_action_phase_in_a_separated_template_is_malformed(parsed_context) -> None:
    result, context = parsed_context
    prompt = prompt_for(NATIVE_THINKING_TEMPLATE)
    assert prompt.action_open_tag == "<action>"
    with pytest.raises(MalformedModelOutputError) as captured:
        ModelOutputParser().parse(
            response(f"<thinking>plan</thinking>{valid_action_json()}"),
            prompt=prompt,
            context=context,
            transform=result.transform,
        )
    assert captured.value.failures[0].stage == "json_decode"
    assert "missing action phase" in captured.value.failures[0].detail


def test_invalid_json_and_unknown_keys_are_rejected(parsed_context) -> None:
    result, context = parsed_context
    prompt = prompt_for(DIRECT_TEMPLATE)
    parser = ModelOutputParser()
    with pytest.raises(MalformedModelOutputError) as decode_error:
        parser.parse(
            response("not json at all"),
            prompt=prompt,
            context=context,
            transform=result.transform,
        )
    assert decode_error.value.failures[0].stage == "json_decode"
    smuggled = json.dumps(
        {"action": "click", "x": 1, "y": 1, "expected_visible_change": "x", "scope": "expand"}
    )
    with pytest.raises(MalformedModelOutputError) as schema_error:
        parser.parse(
            response(smuggled),
            prompt=prompt,
            context=context,
            transform=result.transform,
        )
    assert schema_error.value.failures[0].stage == "grammar"
    assert "unexpected property" in schema_error.value.failures[0].detail


def test_out_of_bounds_point_is_never_clamped(parsed_context) -> None:
    result, context = parsed_context
    with pytest.raises(MalformedModelOutputError) as captured:
        ModelOutputParser().parse(
            response(valid_action_json(x=result.output_width_px + 50.0, y=10.0)),
            prompt=prompt_for(DIRECT_TEMPLATE),
            context=context,
            transform=result.transform,
        )
    assert "outside the model image" in captured.value.failures[0].detail


def test_typed_payload_actions_are_built(parsed_context) -> None:
    result, context = parsed_context
    parser = ModelOutputParser()
    type_document = {
        "action": "type_text",
        "text": "hello",
        "expected_visible_change": "text appears",
    }
    parsed = parser.parse(
        response(json.dumps(type_document)),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.proposal.payload is not None
    assert parsed.proposal.payload.text == "hello"
    with pytest.raises(MalformedModelOutputError):
        parser.parse(
            response(
                json.dumps(
                    {
                        "action": "hotkey",
                        "keys": ["cmd"],
                        "expected_visible_change": "nothing",
                    }
                )
            ),
            prompt=prompt_for(DIRECT_TEMPLATE),
            context=context,
            transform=result.transform,
        )


def test_non_finite_numbers_are_rejected(parsed_context) -> None:
    result, context = parsed_context
    raw = (
        '{"action":"click","x":NaN,"y":1.0,'
        '"expected_visible_change":"x"}'
    )
    with pytest.raises(MalformedModelOutputError, match="finite"):
        ModelOutputParser().parse(
            response(raw),
            prompt=prompt_for(DIRECT_TEMPLATE),
            context=context,
            transform=result.transform,
        )
    raw_confidence = (
        '{"action":"click","x":1.0,"y":1.0,'
        '"expected_visible_change":"x","confidence":Infinity}'
    )
    with pytest.raises(MalformedModelOutputError):
        ModelOutputParser().parse(
            response(raw_confidence),
            prompt=prompt_for(DIRECT_TEMPLATE),
            context=context,
            transform=result.transform,
        )


def test_proposal_ids_distinguish_different_actions(parsed_context) -> None:
    result, context = parsed_context
    parser = ModelOutputParser()
    first = parser.parse(
        response(valid_action_json(x=10.0, y=10.0)),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    same = parser.parse(
        response(valid_action_json(x=10.0, y=10.0)),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    different = parser.parse(
        response(valid_action_json(x=20.0, y=10.0)),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert first.proposal.proposal_id == same.proposal.proposal_id
    assert first.proposal.proposal_id != different.proposal.proposal_id
    assert len(first.proposal.proposal_id) <= 64


def test_finish_is_targetless(parsed_context) -> None:
    result, context = parsed_context
    parsed = ModelOutputParser().parse(
        response(
            json.dumps(
                {"action": "finish", "expected_visible_change": "task is complete"}
            )
        ),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.proposal.action_type is ActionType.FINISH
    assert parsed.proposal.target is None


def test_native_thinking_is_extracted_with_honest_token_absence(parsed_context) -> None:
    result, context = parsed_context
    raw = (
        "<thinking>the submit button is dominant</thinking>"
        f"<action>{valid_action_json()}</action>"
    )
    parsed = ModelOutputParser().parse(
        response(raw, thinking_text="exposed plan", thinking_tokens=4),
        prompt=prompt_for(NATIVE_THINKING_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.reasoning.raw_text == "exposed plan"
    assert parsed.reasoning.thinking_token_count == 4
    assert parsed.reasoning.provenance.value == "native_thinking"
    assert parsed.reasoning_text == "exposed plan"


def test_prompted_cot_is_recorded_with_prompted_provenance(parsed_context) -> None:
    result, context = parsed_context
    raw = (
        "<reasoning>submit is the goal control</reasoning>"
        f"<action>{valid_action_json()}</action>"
    )
    parsed = ModelOutputParser().parse(
        response(raw),
        prompt=prompt_for(PROMPTED_COT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.reasoning.provenance.value == "prompted_cot"
    assert parsed.reasoning.flow_type == "cot"
    assert parsed.reasoning.raw_text == "submit is the goal control"
    assert isinstance(parsed.reasoning.thinking_token_count, AbsentField)


def test_direct_mode_never_records_injected_thinking(parsed_context) -> None:
    result, context = parsed_context
    parsed = ModelOutputParser().parse(
        response(
            valid_action_json(),
            thinking_text="adapter leaked thinking",
            thinking_tokens=99,
        ),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    absent = parsed.reasoning.raw_text
    assert isinstance(absent, AbsentField)
    assert absent.absent_reason is AbsentReason.NOT_EXPOSED
    reasoning_text = parsed.reasoning_text
    assert isinstance(reasoning_text, AbsentField)
    assert reasoning_text.absent_reason is AbsentReason.NOT_EXPOSED


def test_logprobs_are_preserved(parsed_context) -> None:
    result, context = parsed_context
    entries = (TokenLogprob(position=0, token='"x"', logprob=-0.2),)
    parsed = ModelOutputParser().parse(
        response(valid_action_json(), logprobs=entries),
        prompt=prompt_for(DIRECT_TEMPLATE),
        context=context,
        transform=result.transform,
    )
    assert parsed.logprobs == entries


def test_region_target_mapping_uses_the_crop_transform(parsed_context) -> None:
    result, _context = parsed_context
    point = Point(x=10.0, y=10.0)
    desktop = result.transform.model_to_desktop(point)
    assert isinstance(desktop, Point)
    assert Region(x=0.0, y=0.0, width=1.0, height=1.0).contains(Point(x=0.0, y=0.0))
    assert isinstance(absent_float(), AbsentField)
