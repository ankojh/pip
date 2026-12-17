"""Live desktop engine daemon serving Schema v1 IPC over a private Unix socket.

Bridges the native macOS ``PipApp`` shell to a real VLM backend (local loopback
Ollama / LM Studio by default, or opt-in remote OpenAI-compatible API when
explicitly enabled via environment variables).

Flow per step:
1. ``PipApp`` captures a live screenshot via ScreenCaptureKit, excludes its own
   windows, encodes PNG, and writes ``<staging_dir>/<observation_id>.png`` +
   ``<staging_dir>/<observation_id>.json`` (owner-only ``0o700`` dir).
2. ``PipApp`` sends the frozen Schema v1 ``predict`` IPC message referencing
   ``observation_id`` and ``observation_hash`` (SHA-256 of the PNG bytes).
3. :class:`LivePredictionService` verifies the SHA-256 digest (fail-closed),
   builds a :class:`~pip_core.catalog.frames.FrameBundle` + :class:`Goal`, runs
   :class:`~pip_core.catalog.wiring.CatalogPredictor` through the probed real
   VLM adapter, cleans up the staged image, and returns the frozen Schema v1
   :class:`~pip_core.ipc.messages.ResultPayload`.

The Python engine holds no native actuator and never posts desktop input; the
macOS shell owns ``PreDispatchGate`` and ``HIDActuator``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pip_core.catalog.controls import M1_CATALOG
from pip_core.catalog.frames import FrameBundle, FrameCapture
from pip_core.catalog.values import baseline_values
from pip_core.catalog.wiring import CatalogPrediction, CatalogPredictor
from pip_core.ipc.control import ControlPlane, capabilities_with_predictor, default_capabilities
from pip_core.ipc.errors import ErrorCode, ProtocolError
from pip_core.ipc.messages import Capability, PredictPayload, ResultPayload
from pip_core.ipc.paths import PRIVATE_DIR_MODE
from pip_core.ipc.prediction import result_payload_for
from pip_core.ipc.server import IpcServer
from pip_core.models.backends.local_vlm import (
    DEFAULT_OLLAMA_BASE_URL,
    LocalOpenAIVLMAdapter,
    LocalVLMEndpointConfig,
    discover_local_ollama_models,
    resolve_local_vlm_config,
)
from pip_core.models.backends.openai_compatible import (
    OpenAICompatibleRemoteAdapter,
    RemoteProviderConfig,
)
from pip_core.models.capabilities import (
    CapabilityProbeReport,
    ProbeStatus,
    probe_adapter_capabilities,
)
from pip_core.models.contracts import ModelAdapter
from pip_core.models.errors import ModelAdapterError
from pip_core.models.prompts import DIRECT_TEMPLATE, PromptTemplate
from pip_core.schemas import (
    AbsentField,
    AbsentReason,
    Constraint,
    CoordinateTransform,
    DisplayInfo,
    Goal,
    JsonScalar,
    Observation,
    PerceptionChannel,
    Point,
    Region,
    Size,
    TrustLabel,
    is_absent,
)
from pip_core.store.depth import RecordingDepth

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _safe_observation_id(observation_id: str) -> str:
    if not _SAFE_ID_RE.match(observation_id) or ".." in observation_id:
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            f"unsafe observation_id {observation_id!r}",
            retryable=False,
        )
    return observation_id


def _load_staged_bundle(
    staging_dir: Path,
    observation_id: str,
    expected_hash: str,
    *,
    cleanup: bool = True,
) -> tuple[FrameBundle, Goal, dict[str, Any]]:
    """Read and hash-verify one staged capture written by PipApp."""

    safe_id = _safe_observation_id(observation_id)
    meta_path = staging_dir / f"{safe_id}.json"
    image_path = staging_dir / f"{safe_id}.png"
    if not meta_path.is_file() or not image_path.is_file():
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            f"staged observation {safe_id!r} not found in staging directory",
            retryable=False,
        )
    try:
        meta_raw = meta_path.read_text(encoding="utf-8")
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        raise ProtocolError(
            ErrorCode.INTERNAL_ERROR,
            f"failed reading staged observation {safe_id!r}: {exc}",
            retryable=False,
        ) from exc
    finally:
        if cleanup:
            for path in (meta_path, image_path):
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)

    actual_hash = hashlib.sha256(image_bytes).hexdigest()
    if actual_hash != expected_hash:
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            "staged observation SHA-256 mismatch (refusing stale or tampered pixels)",
            retryable=False,
            detail=f"expected={expected_hash} actual={actual_hash}",
        )

    try:
        meta: dict[str, Any] = json.loads(meta_raw)
    except ValueError as exc:
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            f"invalid staged observation metadata JSON: {exc}",
            retryable=False,
        ) from exc

    run_id = str(meta.get("run_id") or "run_live")[:64]
    step_id = str(meta.get("step_id") or f"step_{safe_id}")[:64]
    display_id = str(meta.get("display_id") or "display_main")[:64]
    origin_raw = meta.get("origin") or {}
    frame_raw = meta.get("frame_size_px") or {}
    logical_raw = meta.get("logical_size_pt") or {}
    backing_scale = float(meta.get("backing_scale") or 2.0)
    captured_at_ms = max(0, int(meta.get("captured_at_ms") or 0))
    geometry_epoch = max(0, int(meta.get("geometry_epoch") or 0))

    width_px = max(1, int(frame_raw.get("width") or 1280))
    height_px = max(1, int(frame_raw.get("height") or 800))
    logical_w = float(logical_raw.get("width") or (width_px / max(backing_scale, 0.5)))
    logical_h = float(logical_raw.get("height") or (height_px / max(backing_scale, 0.5)))
    origin_x = float(origin_raw.get("x") or 0.0)
    origin_y = float(origin_raw.get("y") or 0.0)

    scale_x = logical_w / float(width_px)
    scale_y = logical_h / float(height_px)
    display = DisplayInfo(
        display_id=display_id,
        native_size=Size(width=float(width_px), height=float(height_px)),
        backing_scale=backing_scale,
        origin_desktop_points=Point(x=origin_x, y=origin_y),
        is_primary=True,
    )
    transform = CoordinateTransform(
        scale_x=scale_x,
        scale_y=scale_y,
        offset_x=origin_x,
        offset_y=origin_y,
    )
    observation = Observation(
        observation_id=safe_id,
        run_id=run_id,
        step_id=step_id,
        captured_at_monotonic_ms=captured_at_ms,
        geometry_epoch=geometry_epoch,
        displays=[display],
        windows=[],
        active_display_id=display_id,
        scoped_window_id=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
        crop_region=Region(
            x=origin_x, y=origin_y, width=logical_w, height=logical_h
        ),
        coordinate_transform=transform,
        mask_version=AbsentField[str](
            absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
        ),
        enabled_perception_channels=[PerceptionChannel.PIXELS],
        artifact_refs=[],
    )

    frame = FrameCapture(
        frame_id=f"frame_{safe_id}",
        captured_at_monotonic_ms=captured_at_ms,
        width_px=width_px,
        height_px=height_px,
        media_type="image/png",
        sha256=actual_hash,
        retained_bytes=image_bytes,
    )
    bundle = FrameBundle(
        bundle_id=f"bundle_{safe_id}",
        observation=observation,
        frames=(frame,),
        recording_depth=RecordingDepth.MINIMAL,
    )

    goal_text = str(meta.get("goal_text") or "").strip()
    if not goal_text:
        raise ProtocolError(
            ErrorCode.INVALID_ENVELOPE,
            "staged observation metadata missing goal_text",
            retryable=False,
        )

    constraints: list[Constraint] = []
    idx = 0
    constraints_raw = meta.get("constraints")
    if isinstance(constraints_raw, list):
        for item in constraints_raw:
            text = str(item).strip()
            if text:
                idx += 1
                constraints.append(
                    Constraint(
                        constraint_id=f"c_user_{idx}",
                        text=text[:2_000],
                        hard=True,
                        source=TrustLabel.USER,
                    )
                )
    history_raw = meta.get("prior_actions")
    if isinstance(history_raw, list) and history_raw:
        recent = [str(item)[:240] for item in history_raw[-6:] if str(item).strip()]
        if recent:
            idx += 1
            constraints.append(
                Constraint(
                    constraint_id=f"c_history_{idx}",
                    text="Recent actions already executed: " + " | ".join(recent),
                    hard=False,
                    source=TrustLabel.SYSTEM,
                )
            )
    frontmost_app = meta.get("frontmost_app")
    if isinstance(frontmost_app, str) and frontmost_app.strip():
        idx += 1
        constraints.append(
            Constraint(
                constraint_id=f"c_app_{idx}",
                text=f"Current frontmost app: {frontmost_app.strip()}",
                hard=False,
                source=TrustLabel.SYSTEM,
            )
        )

    mode_raw = str(meta.get("mode") or "step").lower()
    goal_mode = mode_raw if mode_raw in ("step", "autonomy", "observe", "predict") else "step"
    goal = Goal(
        goal_id=str(meta.get("goal_id") or f"goal_{run_id}")[:64],
        text=goal_text[:4_000],
        success_description=str(meta.get("success_description") or goal_text)[:2_000],
        mode=goal_mode,  # type: ignore[arg-type]
        constraints=constraints[:64],
        created_at_monotonic_ms=captured_at_ms,
    )
    return bundle, goal, meta


def _build_adapter_for_model(
    model_id: str,
    *,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    remote_opt_in: bool = False,
    remote_api_key_env: str = "PIP_REMOTE_API_KEY",
) -> ModelAdapter:
    if remote_opt_in:
        return OpenAICompatibleRemoteAdapter(
            RemoteProviderConfig(
                provider_label="opt-in-remote",
                base_url=base_url,
                model_id=model_id,
                api_key_env=remote_api_key_env,
                allow_remote=True,
                send_images=True,
                timeout_ms=120_000,
                declared_vision_long_edge=1_568,
                declared_max_output_tokens=2_048,
            )
        )
    return LocalOpenAIVLMAdapter(
        LocalVLMEndpointConfig(
            base_url=base_url,
            model_id=model_id,
        )
    )


def _quick_probed_report(adapter: ModelAdapter) -> CapabilityProbeReport:
    """Validate preflight and run capability probe for ``adapter``."""

    return probe_adapter_capabilities(
        adapter,
        probed_at_ms=int(time.monotonic() * 1_000),
    )


class LivePredictionService:
    """Live ``PredictionHandler`` serving staged screenshots via a real VLM."""

    def __init__(
        self,
        staging_dir: Path,
        *,
        default_model_id: str,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        remote_opt_in: bool = False,
        remote_api_key_env: str = "PIP_REMOTE_API_KEY",
        template: PromptTemplate = DIRECT_TEMPLATE,
        values: Mapping[str, JsonScalar] | None = None,
        adapter_factory: Callable[[str], ModelAdapter] | None = None,
        probe_fn: Callable[[ModelAdapter], CapabilityProbeReport] = _quick_probed_report,
        keep_staged: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._staging_dir = staging_dir
        self._default_model_id = default_model_id
        self._base_url = base_url
        self._remote_opt_in = remote_opt_in
        self._remote_api_key_env = remote_api_key_env
        self._template = template
        self._base_values = baseline_values(
            M1_CATALOG,
            dict(values)
            if values is not None
            else {
                "perception.input_resolution": 1280,
                "reasoning.max_output_tokens": 1024,
                "reasoning.greedy": True,
                "reasoning.effort": "low",
            },
        )
        self._adapter_factory = adapter_factory
        self._probe_fn = probe_fn
        self._keep_staged = keep_staged
        self._clock = clock
        self._lock = threading.Lock()
        self._predictors: dict[str, tuple[CatalogPredictor, CapabilityProbeReport]] = {}
        self._results: dict[str, CatalogPrediction] = {}
        self._last: CatalogPrediction | None = None

    @property
    def default_model_id(self) -> str:
        return self._default_model_id

    @property
    def last_prediction(self) -> CatalogPrediction | None:
        return self._last

    def _get_predictor(self, model_id: str) -> tuple[CatalogPredictor, CapabilityProbeReport]:
        with self._lock:
            existing = self._predictors.get(model_id)
            if existing is not None:
                return existing
        adapter = (
            self._adapter_factory(model_id)
            if self._adapter_factory is not None
            else _build_adapter_for_model(
                model_id,
                base_url=self._base_url,
                remote_opt_in=self._remote_opt_in,
                remote_api_key_env=self._remote_api_key_env,
            )
        )
        report = self._probe_fn(adapter)
        if report.status is not ProbeStatus.PROBED or not report.capabilities.supports_vision:
            raise ProtocolError(
                ErrorCode.UNSUPPORTED_CAPABILITY,
                f"model {model_id!r} failed capability probe",
                retryable=False,
                detail=report.failure_detail
                or "vision capability probe did not pass for this model",
            )
        predictor = CatalogPredictor(
            adapter,
            self._template,
            report,
            self._base_values,
            profile_id=f"live:{model_id}",
            recording_depth=RecordingDepth.MINIMAL,
            clock=self._clock,
        )
        pair = (predictor, report)
        with self._lock:
            self._predictors[model_id] = pair
        return pair

    def warmup(self) -> CapabilityProbeReport:
        """Probe the default model eagerly on startup so readiness is honest."""

        _, report = self._get_predictor(self._default_model_id)
        return report

    def predict(self, request: PredictPayload, *, generation: int) -> ResultPayload:
        """Serve one live ``predict`` or ``step`` request from staged capture bytes."""

        if request.mode not in ("predict", "step"):
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"unsupported predict mode {request.mode!r}",
                retryable=False,
            )
        if request.prediction_id in self._results:
            raise ProtocolError(
                ErrorCode.INVALID_ENVELOPE,
                f"prediction_id {request.prediction_id!r} was already served",
                retryable=False,
            )

        bundle, goal, meta = _load_staged_bundle(
            self._staging_dir,
            request.observation_id,
            request.observation_hash,
            cleanup=not self._keep_staged,
        )
        requested_model = (
            request.model_id
            if not is_absent(request.model_id) and isinstance(request.model_id, str)
            else None
        )
        meta_model = meta.get("model_id")
        model_id = (
            requested_model
            or (str(meta_model) if isinstance(meta_model, str) and meta_model else None)
            or self._default_model_id
        )

        try:
            predictor, _ = self._get_predictor(model_id)
            prediction = predictor.predict(bundle, goal, generation=generation)
            result = result_payload_for(request.prediction_id, prediction)
        except ProtocolError:
            raise
        except ModelAdapterError as exc:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                f"model prediction failed ({exc.code}): {exc.message[:1600]}",
                retryable=exc.code in {"inference_timeout", "memory_pressure"},
                detail=exc.message[:2_000],
            ) from exc
        except Exception as exc:
            raise ProtocolError(
                ErrorCode.INTERNAL_ERROR,
                f"unexpected prediction error: {exc}",
                retryable=False,
            ) from exc

        self._results[request.prediction_id] = prediction
        self._last = prediction
        return result


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, PRIVATE_DIR_MODE)


def _live_capabilities(model_id: str) -> list[Capability]:
    base = capabilities_with_predictor(default_capabilities(), predictor_bound=True)
    base.append(
        Capability(
            name=f"model:{model_id[:48]}",
            version="1.0",
            supported=True,
            reason=AbsentField[str](
                absent_reason=AbsentReason.NOT_APPLICABLE, type_hint="str"
            ),
        )
    )
    return base


def run_daemon(
    *,
    socket_path: Path,
    staging_dir: Path,
    model_id: str | None = None,
    base_url: str | None = None,
    remote_opt_in: bool = False,
    remote_api_key_env: str = "PIP_REMOTE_API_KEY",
    skip_warmup: bool = False,
    keep_staged: bool = False,
) -> int:
    """Start the live IPC engine daemon and block until SIGINT/SIGTERM."""

    _ensure_private_dir(socket_path.parent)
    _ensure_private_dir(staging_dir)

    if socket_path.exists():
        try:
            socket_path.unlink()
        except OSError as exc:
            print(
                f"PIP_ENGINE_ERROR could not remove stale socket {socket_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return 1

    if remote_opt_in:
        resolved_url = base_url or os.environ.get("PIP_REMOTE_BASE_URL") or ""
        chosen_model = model_id or os.environ.get("PIP_REMOTE_MODEL") or ""
        available_models = [chosen_model] if chosen_model else []
    else:
        config, available_models = resolve_local_vlm_config(
            model_id=model_id, base_url=base_url
        )
        resolved_url = config.base_url
        chosen_model = config.model_id

    service = LivePredictionService(
        staging_dir,
        default_model_id=chosen_model,
        base_url=resolved_url,
        remote_opt_in=remote_opt_in,
        remote_api_key_env=remote_api_key_env,
        keep_staged=keep_staged,
    )

    if not skip_warmup:
        try:
            service.warmup()
        except ProtocolError as exc:
            print(
                f"PIP_ENGINE_WARN warmup failed for {chosen_model}: {exc.message} "
                f"({exc.detail or ''})",
                file=sys.stderr,
                flush=True,
            )

    plane = ControlPlane(
        capabilities=_live_capabilities(chosen_model),
        predictor=service,
    )
    server = IpcServer(socket_path, plane=plane, frame_timeout_s=120.0)
    server.start()

    ready_payload = {
        "socket": str(socket_path),
        "staging_dir": str(staging_dir),
        "model": chosen_model,
        "models": available_models
        if available_models
        else discover_local_ollama_models(resolved_url),
        "base_url": resolved_url,
        "remote_opt_in": remote_opt_in,
        "pid": os.getpid(),
    }
    print(f"PIP_ENGINE_READY {json.dumps(ready_payload)}", flush=True)

    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)
    finally:
        server.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pip_core.ipc.daemon",
        description="Run Pip's live local VLM IPC engine daemon.",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=Path(
            os.environ.get(
                "PIP_IPC_SOCKET",
                str(Path.home() / "Library" / "Application Support" / "Pip" / "pip.sock"),
            )
        ),
        help="Unix domain socket path (must fit in sun_path, <=104 bytes on macOS).",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "PIP_STAGING_DIR",
                str(Path.home() / "Library" / "Application Support" / "Pip" / "staging"),
            )
        ),
        help="Private 0o700 directory for staged capture PNG + metadata files.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="VLM model id (defaults to auto-detected local Ollama vision model).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (default: http://127.0.0.1:11434/v1).",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        default=os.environ.get("PIP_ALLOW_REMOTE", "").lower() in {"1", "true", "yes"},
        help="Explicit opt-in to use a non-local OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--remote-api-key-env",
        type=str,
        default=os.environ.get("PIP_REMOTE_API_KEY_ENV", "PIP_REMOTE_API_KEY"),
        help="Environment variable name holding the remote API key.",
    )
    parser.add_argument(
        "--skip-warmup",
        action="store_true",
        help="Skip eager model capability probe on startup (probe on first predict).",
    )
    parser.add_argument(
        "--keep-staged",
        action="store_true",
        default=os.environ.get("PIP_KEEP_STAGED", "").lower() in {"1", "true", "yes"},
        help="Keep staged capture files after inference (for debugging).",
    )
    args = parser.parse_args(argv)
    return run_daemon(
        socket_path=args.socket,
        staging_dir=args.staging_dir,
        model_id=args.model,
        base_url=args.base_url,
        remote_opt_in=args.allow_remote,
        remote_api_key_env=args.remote_api_key_env,
        skip_warmup=args.skip_warmup,
        keep_staged=args.keep_staged,
    )


if __name__ == "__main__":
    raise SystemExit(main())
