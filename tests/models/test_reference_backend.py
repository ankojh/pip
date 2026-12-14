"""The deterministic CPU reference backend: real pixel grounding and honest limits."""

from __future__ import annotations

import hashlib
import io
import json

import pytest
from model_support import form_task
from PIL import Image, ImageDraw

from pip_core.models.backends.reference import (
    ReferenceBackendConfig,
    ReferenceBehaviour,
    ReferenceClaims,
    ReferenceGroundingBackend,
)
from pip_core.models.contracts import (
    AdapterRequest,
    GrammarConstraint,
    ImagePayload,
    ReasoningMode,
    SamplingConfig,
)
from pip_core.models.errors import (
    AdapterRequestError,
    BackendInferenceError,
    CapabilityUnavailableError,
)
from pip_core.schemas import AbsentField, Point
from pip_eval.worlds import SyntheticWorld


def png_for(width: int, height: int, *, draw_accent: bool = True) -> bytes:
    image = Image.new("RGB", (width, height), (246, 246, 244))
    if draw_accent:
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (width // 4, height // 3, width // 2, height // 2),
            fill=(37, 99, 235),
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def request(
    *,
    image_bytes: bytes,
    width: int,
    height: int,
    reasoning_mode: ReasoningMode = ReasoningMode.DIRECT,
    grammar: GrammarConstraint | None = None,
    assistant_prefix: str | None = None,
    want_logprobs: bool = False,
    want_thinking: bool = False,
    cache_key: str | None = None,
) -> AdapterRequest:
    return AdapterRequest(
        request_id="req-reference",
        run_id="run-reference",
        step_id="step-reference",
        observation_id="obs-reference",
        prompt_text="Ground the dominant control.",
        images=(
            ImagePayload(
                media_type="image/png",
                width_px=width,
                height_px=height,
                sha256=hashlib.sha256(image_bytes).hexdigest(),
                data=image_bytes,
            ),
        ),
        reasoning_mode=reasoning_mode,
        sampling=SamplingConfig(),
        max_output_tokens=128,
        grammar=grammar,
        assistant_prefix=assistant_prefix,
        want_logprobs=want_logprobs,
        want_thinking=want_thinking,
        cache_key=cache_key,
    )


def test_reference_backend_is_deterministic_for_identical_requests() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64)
    first = adapter.generate(request(image_bytes=image, width=96, height=64))
    second = adapter.generate(request(image_bytes=image, width=96, height=64))
    assert first.raw_text == second.raw_text
    assert first.adapter_ms >= 0.0
    assert first.prefill_ttft_ms is not None
    assert first.image_token_count is not None


def test_reference_backend_grounds_the_dominant_button_in_a_real_world() -> None:
    task = form_task(1)
    world = SyntheticWorld(task.spec)
    observation = world.reset(task.seed)
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(vision_max_long_edge=4_096)
    )
    response = adapter.generate(
        request(
            image_bytes=observation.png_bytes,
            width=observation.frame.width_px,
            height=observation.frame.height_px,
        )
    )
    document = json.loads(response.raw_text)
    assert document["action"] == "click"
    center = observation.coordinate_transform.image_to_desktop(
        Point(x=document["x"], y=document["y"])
    )
    controls = world.hidden_snapshot().controls
    submit = next(
        control
        for control in controls.values()
        if control.kind.value == "button" and control.label == "Submit"
    )
    assert submit.bounds.contains(center)
    assert 0.0 <= document["confidence"] <= 1.0


def test_reference_backend_aborts_when_no_accent_region_exists() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64, draw_accent=False)
    response = adapter.generate(request(image_bytes=image, width=96, height=64))
    document = json.loads(response.raw_text)
    assert document["action"] == "abort"
    assert "x" not in document


def test_grammar_is_enforced_and_can_fail_honestly() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64)
    good_schema = {
        "type": "object",
        "required": ["action", "expected_visible_change"],
        "properties": {
            "action": {"type": "string"},
            "expected_visible_change": {"type": "string"},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "space": {"type": "string"},
            "confidence": {"type": "number"},
        },
    }
    good = adapter.generate(
        request(
            image_bytes=image,
            width=96,
            height=64,
            grammar=GrammarConstraint(
                name="good", schema_text=json.dumps(good_schema)
            ),
        )
    )
    assert good.grammar_applied is True
    impossible = {
        "type": "object",
        "required": ["missing"],
        "properties": {"missing": {"type": "string"}},
    }
    with pytest.raises(BackendInferenceError, match="grammar"):
        adapter.generate(
            request(
                image_bytes=image,
                width=96,
                height=64,
                grammar=GrammarConstraint(
                    name="bad", schema_text=json.dumps(impossible)
                ),
            )
        )


def test_assistant_prefix_is_retained_in_the_continuation() -> None:
    adapter = ReferenceGroundingBackend()
    response = adapter.generate(
        request(image_bytes=png_for(96, 64), width=96, height=64, assistant_prefix="{")
    )
    assert response.prefix_continuation_applied is True
    assert response.raw_text.startswith("{")
    assert json.loads(response.raw_text)["action"] in {"click", "abort"}


def test_logprobs_are_real_candidate_region_probabilities() -> None:
    adapter = ReferenceGroundingBackend()
    response = adapter.generate(
        request(
            image_bytes=png_for(96, 64),
            width=96,
            height=64,
            want_logprobs=True,
        )
    )
    assert not isinstance(response.logprobs, AbsentField)
    assert response.logprobs
    assert all(entry.logprob <= 0.0 for entry in response.logprobs)


def test_prefix_cache_reports_measured_hits_and_resets() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64)
    first = adapter.generate(
        request(image_bytes=image, width=96, height=64, cache_key="prefix-a")
    )
    second = adapter.generate(
        request(image_bytes=image, width=96, height=64, cache_key="prefix-a")
    )
    assert first.cache_hit is False
    assert second.cache_hit is True
    stats = adapter.kv_cache_stats()
    assert stats.enabled is True
    assert stats.entries == 1
    assert stats.hits == 1
    assert stats.misses == 1
    adapter.close()
    assert adapter.kv_cache_stats().entries == 0


def test_thinking_is_exposed_with_a_real_token_count_or_absent() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64)
    thinking = adapter.generate(
        request(
            image_bytes=image,
            width=96,
            height=64,
            reasoning_mode=ReasoningMode.NATIVE_THINKING,
            want_thinking=True,
        )
    )
    assert isinstance(thinking.thinking_text, str)
    assert isinstance(thinking.thinking_token_count, int)
    assert "<thinking>" in thinking.raw_text
    plain = ReferenceGroundingBackend(
        ReferenceBackendConfig(behaviour=ReferenceBehaviour(emit_thinking=False))
    ).generate(
        request(
            image_bytes=image,
            width=96,
            height=64,
            reasoning_mode=ReasoningMode.NATIVE_THINKING,
            want_thinking=True,
        )
    )
    assert isinstance(plain.thinking_text, AbsentField)


def test_nondeterministic_behaviour_changes_repeated_output() -> None:
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(behaviour=ReferenceBehaviour(deterministic=False))
    )
    image = png_for(160, 96)
    first = adapter.generate(request(image_bytes=image, width=160, height=96))
    second = adapter.generate(request(image_bytes=image, width=160, height=96))
    assert first.raw_text != second.raw_text


def test_oversized_image_is_refused_without_grounding() -> None:
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(vision_max_long_edge=128)
    )
    image = png_for(200, 100)
    with pytest.raises(AdapterRequestError, match="declared vision limit"):
        adapter.generate(request(image_bytes=image, width=200, height=100))


def test_image_metadata_must_match_decoded_pixels() -> None:
    adapter = ReferenceGroundingBackend()
    image = png_for(96, 64)
    with pytest.raises(AdapterRequestError, match="declares"):
        adapter.generate(request(image_bytes=image, width=480, height=320))


def test_disabled_capabilities_raise_typed_errors() -> None:
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(
            claims=ReferenceClaims(
                structured_output_grammar=False,
                exposed_logprobs=False,
                assistant_prefix_continuation=False,
                deterministic_repeat=False,
                kv_cache_controls=False,
                exposed_thinking_tokens=False,
                activation_layer_hooks=False,
            )
        )
    )
    image = png_for(96, 64)
    with pytest.raises(CapabilityUnavailableError):
        adapter.generate(
            request(
                image_bytes=image,
                width=96,
                height=64,
                reasoning_mode=ReasoningMode.NATIVE_THINKING,
                want_thinking=True,
            )
        )
    with pytest.raises(CapabilityUnavailableError):
        adapter.kv_cache_stats()
    with pytest.raises(CapabilityUnavailableError):
        adapter.list_activation_layers()


def test_activation_layers_are_exposed_only_when_configured() -> None:
    adapter = ReferenceGroundingBackend(
        ReferenceBackendConfig(
            claims=ReferenceClaims(activation_layer_hooks=True),
            activation_layers=("blocks.0",),
        )
    )
    assert adapter.list_activation_layers() == ("blocks.0",)
    health = adapter.preflight()
    assert isinstance(health.detail, str)
    assert "not a neural VLM" in health.detail
