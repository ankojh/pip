"""Tests for the local loopback VLM adapter and live IPC engine daemon."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from pip_core.ipc.client import IpcClient
from pip_core.ipc.control import ControlPlane, capabilities_with_predictor, default_capabilities
from pip_core.ipc.daemon import LivePredictionService
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import PredictPayload
from pip_core.ipc.server import IpcServer
from pip_core.models.backends.local_vlm import (
    LocalOpenAIVLMAdapter,
    LocalVLMEndpointConfig,
    select_preferred_vision_model,
)
from pip_core.models.contracts import (
    AdapterRequest,
    FinishReason,
    ImagePayload,
    ReasoningMode,
    SamplingConfig,
)
from pip_core.schemas import ActionType, is_absent


def _make_png_bytes(width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(245, 243, 236))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _write_staged_capture(
    staging_dir: Path,
    observation_id: str,
    *,
    png_bytes: bytes,
    goal_text: str = "Click the Start button",
    width_px: int = 320,
    height_px: int = 200,
    backing_scale: float = 2.0,
) -> str:
    digest = hashlib.sha256(png_bytes).hexdigest()
    (staging_dir / f"{observation_id}.png").write_bytes(png_bytes)
    meta = {
        "observation_id": observation_id,
        "run_id": "run_test_live",
        "step_id": "step_001",
        "goal_id": "goal_test",
        "goal_text": goal_text,
        "mode": "step",
        "display_id": "display_main",
        "origin": {"x": 0.0, "y": 0.0},
        "frame_size_px": {"width": width_px, "height": height_px},
        "logical_size_pt": {
            "width": width_px / backing_scale,
            "height": height_px / backing_scale,
        },
        "backing_scale": backing_scale,
        "captured_at_ms": 1_000,
        "geometry_epoch": 1,
        "frontmost_app": "Finder",
        "prior_actions": [],
        "constraints": [],
    }
    (staging_dir / f"{observation_id}.json").write_text(json.dumps(meta), encoding="utf-8")
    return digest


class _FakeHTTPResponse:
    def __init__(self, body: dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(body).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_local_vlm_config_enforces_loopback_only() -> None:
    cfg = LocalVLMEndpointConfig(
        base_url="http://127.0.0.1:11434/v1",
        model_id="gemma4:12b-mlx",
    )
    assert cfg.base_url == "http://127.0.0.1:11434/v1"

    cfg_localhost = LocalVLMEndpointConfig(
        base_url="http://localhost:11434/v1",
        model_id="gemma4:12b-mlx",
    )
    assert cfg_localhost.model_id == "gemma4:12b-mlx"

    for remote_url in (
        "https://api.openai.com/v1",
        "http://192.168.1.50:11434/v1",
        "http://example.com:8080/v1",
    ):
        with pytest.raises(ValidationError, match="loopback"):
            LocalVLMEndpointConfig(base_url=remote_url, model_id="gemma4:12b-mlx")


def test_select_preferred_vision_model_prioritizes_vision_models() -> None:
    models = ["qwen3-coder:30b", "gemma4:26b", "gemma4:12b-mlx"]
    assert select_preferred_vision_model(models) == "gemma4:12b-mlx"
    assert select_preferred_vision_model(["qwen3-coder:30b", "llava:13b"]) == "llava:13b"
    assert select_preferred_vision_model([]) is None


def test_local_openai_adapter_adds_pixel_bounds_and_thinking_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        if req.full_url.endswith("/api/tags"):
            return _FakeHTTPResponse({"models": [{"name": "gemma4:12b-mlx"}]})
        if req.full_url.endswith("/api/tags"):
            return _FakeHTTPResponse({"models": [{"name": "gemma4:12b-mlx"}]})
        if req.full_url.endswith("/models"):
            return _FakeHTTPResponse({"data": [{"id": "gemma4:12b-mlx"}]})
        raw_body = req.data or b"{}"
        captured_payloads.append(json.loads(raw_body.decode("utf-8")))
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"action": "click", "target_xy": [100, 50]}',
                            "reasoning": "Located target button at (100, 50).",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 35},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    adapter = LocalOpenAIVLMAdapter(LocalVLMEndpointConfig(model_id="gemma4:12b-mlx"))
    health = adapter.preflight()
    assert health.loaded is True

    png = _make_png_bytes(320, 200)
    resp = adapter.generate(
        AdapterRequest(
            request_id="req_001",
            run_id="run_001",
            step_id="step_001",
            observation_id="obs_001",
            prompt_text="Click Start",
            images=(
                ImagePayload(
                    media_type="image/png",
                    data=png,
                    width_px=320,
                    height_px=200,
                    sha256=hashlib.sha256(png).hexdigest(),
                ),
            ),
            reasoning_mode=ReasoningMode.DIRECT,
            sampling=SamplingConfig(temperature=0.0, top_p=1.0, seed=42),
            max_output_tokens=256,
        )
    )
    assert resp.finish_reason is FinishReason.STOP
    assert resp.thinking_text == "Located target button at (100, 50)."
    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["max_tokens"] >= 2_048
    user_parts = sent["messages"][-1]["content"]
    assert any(
        part.get("type") == "text" and "320x200" in part.get("text", "")
        for part in user_parts
    )
    assert any(part.get("type") == "image_url" for part in user_parts)


def test_live_prediction_service_over_unix_socket_predict_and_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(mode=0o700)
    sock_dir = tempfile.TemporaryDirectory(prefix="pip-test-", dir="/tmp")
    sock_path = Path(sock_dir.name) / "pip.sock"

    raw_action = json.dumps(
        {
            "action": "click",
            "x": 640,
            "y": 400,
            "space": "model_px",
            "expected_visible_change": "Start button activates",
        }
    )

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        if req.full_url.endswith("/api/tags"):
            return _FakeHTTPResponse({"models": [{"name": "gemma4:12b-mlx"}]})
        if req.full_url.endswith("/models"):
            return _FakeHTTPResponse({"data": [{"id": "gemma4:12b-mlx"}]})
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": raw_action,
                            "reasoning": "The Start button is centered at (160, 100).",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 42},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    service = LivePredictionService(
        staging_dir,
        default_model_id="gemma4:12b-mlx",
        adapter_factory=lambda model: LocalOpenAIVLMAdapter(
            LocalVLMEndpointConfig(model_id=model)
        ),
    )
    control_plane = ControlPlane(
        capabilities=capabilities_with_predictor(
            default_capabilities(), predictor_bound=True
        ),
        predictor=service,
    )
    server = IpcServer(sock_path, plane=control_plane)
    server.start()

    try:
        png = _make_png_bytes(1280, 800)
        obs_id = "obs_live_001"
        digest = _write_staged_capture(
            staging_dir, obs_id, png_bytes=png, width_px=1280, height_px=800, backing_scale=2.0
        )

        with IpcClient(sock_path) as client:
            client.hello()
            res = client.predict(
                PredictPayload(
                    prediction_id="pred_live_1",
                    mode="step",
                    observation_id=obs_id,
                    observation_hash=digest,
                    context_digest="a" * 64,
                    config_snapshot_id="cfg_live_1",
                    model_id="gemma4:12b-mlx",
                )
            )
            assert res.prediction_id == "pred_live_1"
            assert res.proposal.observation_id == obs_id
            assert res.parse_ok is True
            assert res.proposal.action_type is ActionType.CLICK
            assert res.proposal.target is not None
            assert res.proposal.target.coordinates is not None
            # 1280x800 Retina capture at 2x backing scale -> desktop 640x400, center -> (320, 200)
            assert abs(res.proposal.target.coordinates.point.x - 320.0) < 0.5
            assert abs(res.proposal.target.coordinates.point.y - 200.0) < 0.5
            # Under DIRECT_TEMPLATE, reasoning_trace.raw_text stays honestly NOT_EXPOSED.
            assert is_absent(res.reasoning_trace.raw_text)

        # Staged files must be cleaned up after serving.
        assert not (staging_dir / f"{obs_id}.png").exists()
        assert not (staging_dir / f"{obs_id}.json").exists()
    finally:
        server.stop()
        sock_dir.cleanup()


def test_live_prediction_service_rejects_hash_mismatch_and_unsafe_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(mode=0o700)
    calls = 0

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeHTTPResponse:
        nonlocal calls
        calls += 1
        return _FakeHTTPResponse({"data": [{"id": "gemma4:12b-mlx"}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    service = LivePredictionService(
        staging_dir,
        default_model_id="gemma4:12b-mlx",
        adapter_factory=lambda model: LocalOpenAIVLMAdapter(
            LocalVLMEndpointConfig(model_id=model)
        ),
    )

    # Path traversal observation_id must be rejected fail-closed.
    with pytest.raises(ProtocolError) as exc_info:
        service.predict(
            PredictPayload(
                prediction_id="pred_bad_id",
                mode="predict",
                observation_id="../escape",
                observation_hash="0" * 64,
                context_digest="a" * 64,
                config_snapshot_id="cfg_live_1",
                model_id="gemma4:12b-mlx",
            ),
            generation=1,
        )
    assert exc_info.value.code is ErrorCode.INVALID_ENVELOPE

    # Hash mismatch must fail closed and still clean up staged files.
    png = _make_png_bytes(100, 100)
    _write_staged_capture(staging_dir, "obs_tampered", png_bytes=png, width_px=100, height_px=100)
    with pytest.raises(ProtocolError) as mismatch_exc:
        service.predict(
            PredictPayload(
                prediction_id="pred_tampered",
                mode="predict",
                observation_id="obs_tampered",
                observation_hash="f" * 64,
                context_digest="a" * 64,
                config_snapshot_id="cfg_live_1",
                model_id="gemma4:12b-mlx",
            ),
            generation=1,
        )
    assert mismatch_exc.value.code is ErrorCode.INVALID_ENVELOPE
    assert not (staging_dir / "obs_tampered.png").exists()
    assert not (staging_dir / "obs_tampered.json").exists()
    assert calls == 0
