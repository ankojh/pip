"""Crash-isolated Apple-Silicon MLX worker subprocess and typed RPC client.

The worker runs in its own process group (``python -m pip_chat.mlx_worker``) so
heavy Metal allocations, model loads, and future LoRA/DPO/GRPO/probe jobs can
never crash or freeze the HTTP chat daemon. On startup the worker duplicates
stdout (fd 1) for its length-prefixed JSON-lines RPC channel and redirects fd 1
to stderr so any library logging (``transformers``, ``huggingface_hub``,
``tqdm``, Metal warnings) can never corrupt framing.

Protocol framing (both directions):

    <utf8_byte_length>\n
    <json_object_bytes>\n

Requests carry ``{"id", "method", "params"}``. Single-shot RPCs return a
``result`` or ``error`` frame; streaming RPCs emit zero or more ``event``
frames followed by one terminal ``done``, ``cancelled``, or ``error`` frame.
Control RPCs (``cancel``, ``memory_stats``, ``ping``) run immediately on the
worker's reader thread while MLX compute stays serialized on a single compute
thread, enabling sub-500 ms cancellation with automatic ``SIGTERM``/``SIGKILL``
escalation if Metal compute does not yield in time.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib
import importlib.util
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Protocol

from pip_chat.errors import (
    ProviderError,
    ProviderProtocolError,
    ProviderUnavailableError,
    RunCancelled,
)
from pip_chat.memory_lease import (
    MlxMemorySnapshot,
    measure_checkpoint_weight_bytes,
)

MAX_FRAME_BYTES = 16 * 1024 * 1024
DEFAULT_STARTUP_TIMEOUT_S = 15.0
DEFAULT_RPC_TIMEOUT_S = 120.0
DEFAULT_CANCEL_GRACE_S = 0.25
DEFAULT_TERM_GRACE_S = 0.10

TOKENIZER_MARKER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
)
WEIGHT_GLOB_PATTERNS = ("*.safetensors", "*.npz")


# MARK: - Framing


def write_frame(stream: IO[bytes], payload: Mapping[str, Any]) -> None:
    """Write one length-prefixed JSON line frame to ``stream``."""

    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise ProviderProtocolError(
            f"MLX worker frame too large ({len(body)} > {MAX_FRAME_BYTES} bytes)"
        )
    header = f"{len(body)}\n".encode("ascii")
    stream.write(header + body + b"\n")
    stream.flush()


def _read_exact(stream: IO[bytes], size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: IO[bytes]) -> dict[str, Any] | None:
    """Read one length-prefixed JSON line frame, or ``None`` on clean EOF."""

    raw_header = stream.readline(64)
    if not raw_header:
        return None
    try:
        length = int(raw_header.strip())
    except ValueError as exc:
        raise ProviderProtocolError(
            f"Malformed MLX worker frame length header: {raw_header!r}"
        ) from exc
    if length <= 0 or length > MAX_FRAME_BYTES:
        raise ProviderProtocolError(f"Invalid MLX worker frame length: {length}")
    body = _read_exact(stream, length)
    if len(body) < length:
        raise ProviderProtocolError("Truncated MLX worker frame payload")
    trailing = stream.read(1)
    if trailing not in {b"\n", b""}:
        raise ProviderProtocolError(f"Expected newline terminator after frame, got {trailing!r}")
    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderProtocolError(f"Malformed JSON in MLX worker frame: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ProviderProtocolError("MLX worker frame payload must be a JSON object")
    return decoded


# MARK: - Local model discovery


@dataclass(frozen=True)
class LocalMlxModel:
    """One locally cached MLX-compatible checkpoint discovered on disk."""

    model_id: str
    path: str
    source: str
    size_bytes: int
    model_type: str | None = None
    quantization_bits: int | None = None
    has_chat_template: bool = False
    adapters: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "path": self.path,
            "source": self.source,
            "size_bytes": self.size_bytes,
            "model_type": self.model_type,
            "quantization_bits": self.quantization_bits,
            "has_chat_template": self.has_chat_template,
            "adapters": list(self.adapters),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LocalMlxModel:
        adapters_raw = payload.get("adapters")
        adapters = (
            tuple(str(item) for item in adapters_raw)
            if isinstance(adapters_raw, list)
            else ()
        )
        quant = payload.get("quantization_bits")
        quant_bits = (
            quant if isinstance(quant, int) and not isinstance(quant, bool) else None
        )
        return cls(
            model_id=str(payload.get("model_id", "")),
            path=str(payload.get("path", "")),
            source=str(payload.get("source", "local")),
            size_bytes=max(0, int(payload.get("size_bytes", 0))),
            model_type=(
                str(payload["model_type"])
                if isinstance(payload.get("model_type"), str)
                else None
            ),
            quantization_bits=quant_bits,
            has_chat_template=bool(payload.get("has_chat_template", False)),
            adapters=adapters,
        )


def default_hf_cache_dir() -> Path:
    """Resolve the local Hugging Face hub cache directory."""

    env_path = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_path:
        return Path(env_path).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def default_pip_models_dir() -> Path:
    """Resolve Pip's per-user local models directory."""

    env_path = os.environ.get("PIP_MODELS_DIR")
    if env_path:
        return Path(env_path).expanduser()
    return Path.home() / "Library" / "Application Support" / "Pip" / "models"


def default_model_search_dirs() -> list[tuple[str, Path]]:
    """Default directories scanned for local MLX checkpoints."""

    return [
        ("huggingface_cache", default_hf_cache_dir()),
        ("pip_models", default_pip_models_dir()),
    ]


def _inspect_checkpoint_dir(
    directory: Path,
    *,
    model_id: str,
    source: str,
) -> LocalMlxModel | None:
    if not directory.is_dir():
        return None
    config_file = directory / "config.json"
    if not config_file.is_file():
        return None
    has_weights = any(any(directory.glob(pattern)) for pattern in WEIGHT_GLOB_PATTERNS)
    if not has_weights:
        return None
    has_tokenizer = any((directory / marker).is_file() for marker in TOKENIZER_MARKER_FILES)
    if not has_tokenizer:
        return None

    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(config, dict):
        return None

    model_type = config.get("model_type")
    quant_bits: int | None = None
    for key in ("quantization", "quantization_config"):
        q = config.get(key)
        if isinstance(q, dict) and isinstance(q.get("bits"), int):
            quant_bits = int(q["bits"])
            break

    has_chat_template = (directory / "chat_template.jinja").is_file()
    if not has_chat_template:
        tok_cfg = directory / "tokenizer_config.json"
        if tok_cfg.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                tok_data = json.loads(tok_cfg.read_text(encoding="utf-8"))
                if isinstance(tok_data, dict) and bool(tok_data.get("chat_template")):
                    has_chat_template = True

    adapters: list[str] = []
    adapters_root = directory / "adapters"
    if adapters_root.is_dir():
        for child in sorted(adapters_root.iterdir()):
            if child.is_dir() and (
                (child / "adapter_config.json").is_file()
                or (child / "adapters.safetensors").is_file()
            ):
                adapters.append(str(child))

    size_bytes = measure_checkpoint_weight_bytes(directory)
    return LocalMlxModel(
        model_id=model_id,
        path=str(directory),
        source=source,
        size_bytes=size_bytes,
        model_type=str(model_type) if isinstance(model_type, str) else None,
        quantization_bits=quant_bits,
        has_chat_template=has_chat_template,
        adapters=tuple(adapters),
    )


def _select_hf_snapshot(repo_dir: Path) -> Path | None:
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        with contextlib.suppress(OSError):
            commit = ref_main.read_text(encoding="utf-8").strip()
            if commit:
                candidate = snapshots_dir / commit
                if candidate.is_dir():
                    return candidate
    snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not snapshots:
        return None
    snapshots.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return snapshots[0]


def _scan_hf_cache(root: Path) -> list[LocalMlxModel]:
    found: list[LocalMlxModel] = []
    if not root.is_dir():
        return found
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        parts = entry.name[len("models--") :].split("--")
        model_id = "/".join(part for part in parts if part)
        if not model_id:
            continue
        snapshot = _select_hf_snapshot(entry)
        if snapshot is None:
            continue
        model = _inspect_checkpoint_dir(
            snapshot,
            model_id=model_id,
            source="huggingface_cache",
        )
        if model is not None:
            found.append(model)
    return found


def _scan_pip_models(root: Path) -> list[LocalMlxModel]:
    found: list[LocalMlxModel] = []
    if not root.is_dir():
        return found
    for first in sorted(root.iterdir()):
        if not first.is_dir() or first.name.startswith("."):
            continue
        direct = _inspect_checkpoint_dir(
            first,
            model_id=first.name,
            source="pip_models",
        )
        if direct is not None:
            found.append(direct)
            continue
        for second in sorted(first.iterdir()):
            if not second.is_dir() or second.name.startswith("."):
                continue
            nested = _inspect_checkpoint_dir(
                second,
                model_id=f"{first.name}/{second.name}",
                source="pip_models",
            )
            if nested is not None:
                found.append(nested)
    return found


def discover_local_mlx_models(
    search_dirs: Sequence[Path | str] | None = None,
) -> list[LocalMlxModel]:
    """Discover locally cached MLX checkpoints across HF cache and Pip models dir."""

    by_id: dict[str, LocalMlxModel] = {}
    if search_dirs is None:
        roots = default_model_search_dirs()
    else:
        roots = []
        for raw in search_dirs:
            path = Path(raw).expanduser()
            source = (
                "huggingface_cache"
                if any(
                    child.is_dir() and child.name.startswith("models--")
                    for child in (path.iterdir() if path.is_dir() else [])
                )
                else "pip_models"
            )
            roots.append((source, path))

    for source, root in roots:
        items = _scan_hf_cache(root) if source == "huggingface_cache" else _scan_pip_models(root)
        for item in items:
            if item.model_id not in by_id or item.source == "pip_models":
                by_id[item.model_id] = item
    return [by_id[key] for key in sorted(by_id)]


def resolve_local_model_path(
    model_id: str,
    *,
    search_dirs: Sequence[Path | str] | None = None,
) -> Path | None:
    """Resolve a local path or cached HF repo id to an on-disk checkpoint directory."""

    if not model_id:
        return None
    direct = Path(model_id).expanduser()
    if direct.is_dir():
        return direct.resolve()
    for discovered in discover_local_mlx_models(search_dirs=search_dirs):
        if discovered.model_id == model_id or discovered.path == model_id:
            return Path(discovered.path)
    return None


def mlx_runtime_available() -> bool:
    """True when ``mlx`` and ``mlx_lm`` are importable in this Python environment."""

    return (
        importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mlx_lm") is not None
    )


# MARK: - Worker backends


class _StreamCancelledError(Exception):
    """Internal signal that a streaming generation was cooperatively cancelled."""


class _WorkerBackendError(Exception):
    """Structured backend error surfaced to the parent process."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})


class WorkerBackend(Protocol):
    """Pluggable execution backend inside :class:`MlxWorkerServer`."""

    def capabilities(self) -> dict[str, Any]: ...

    def memory_stats(self) -> dict[str, Any]: ...

    def load_model(
        self,
        model_id: str,
        *,
        adapter_path: str | None = None,
        adapter_scale: float = 1.0,
        trust_remote_code: bool = False,
        extra_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def unload_model(self) -> dict[str, Any]: ...

    def attach_adapter(
        self,
        adapter_path: str,
        *,
        scale: float = 1.0,
    ) -> dict[str, Any]: ...

    def detach_adapter(self) -> dict[str, Any]: ...

    def set_adapter_scale(self, scale: float) -> dict[str, Any]: ...

    def fuse_adapter(
        self,
        *,
        base_model: str,
        adapter_path: str,
        output_dir: str,
        scale: float = 1.0,
        dequantize: bool = False,
        trust_remote_code: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]: ...

    def stream_chat(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]: ...

    def train_lora(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]: ...

    def train_dpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]: ...

    def train_grpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]: ...

    def decoder_trace(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]: ...

    def internals_probe(
        self,
        operation: str,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]: ...


# P3·2 white-box internals RPC methods -> ``mlx_whitebox`` operation names.
INTERNALS_RPC_METHODS: dict[str, str] = {
    "internals_tokenize": "tokenize",
    "internals_logit_lens": "logit_lens",
    "internals_steer": "steer",
    "internals_saliency": "saliency",
}


def _parse_internals_request(operation: str, params: Mapping[str, Any]) -> Any:
    """Validate an ``internals_*`` RPC payload into its ``mlx_whitebox`` request model."""

    from pydantic import ValidationError

    from pip_workbenches.session.mlx_whitebox import (
        WhiteboxError,
        parse_internals_request,
        validation_message,
    )

    raw_request = params.get("request")
    if not isinstance(raw_request, dict):
        raise _WorkerBackendError(
            "invalid_request", f"internals {operation} requires a 'request' object"
        )
    try:
        return parse_internals_request(operation, raw_request)
    except ValidationError as exc:
        raise _WorkerBackendError(
            "invalid_request", f"invalid internals {operation} request: {validation_message(exc)}"
        ) from exc
    except WhiteboxError as exc:
        raise _WorkerBackendError(exc.code, exc.message, details=exc.details) from exc


def _parse_decoder_trace_request(params: Mapping[str, Any]) -> Any:
    """Validate the ``decoder_trace`` RPC payload into a ``DecoderTraceRequest``."""

    from pydantic import ValidationError

    from pip_workbenches.decoder.mlx_decoder import DecoderTraceRequest

    raw_request = params.get("request")
    if not isinstance(raw_request, dict):
        raise _WorkerBackendError("invalid_request", "decoder_trace requires a 'request' object")
    try:
        return DecoderTraceRequest.model_validate(raw_request)
    except ValidationError as exc:
        raise _WorkerBackendError(
            "invalid_request", f"invalid decoder trace request: {exc}"
        ) from exc


def _decoder_error_code(exc: Exception) -> str:
    from pip_workbenches.decoder.processors import UnsupportedGrammarConstructError

    if isinstance(exc, UnsupportedGrammarConstructError):
        return "unsupported_grammar"
    return "decoder_config_error"


def _format_fallback_chat_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "system":
            lines.append(f"System: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        elif role == "tool":
            name = str(msg.get("name", "tool"))
            lines.append(f"Tool ({name}): {content}")
        else:
            lines.append(f"User: {content}")
    lines.append("Assistant:")
    return "\n".join(lines)


def _format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    reasoning_effort: str,
) -> str:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if callable(apply_fn) and has_template:
        msg_list = [dict(m) for m in messages]
        enable_thinking = reasoning_effort.lower() != "off"
        attempts: list[dict[str, Any]] = []
        base_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if tools:
            attempts.append(
                {**base_kwargs, "tools": list(tools), "enable_thinking": enable_thinking}
            )
            attempts.append({**base_kwargs, "tools": list(tools)})
        attempts.append({**base_kwargs, "enable_thinking": enable_thinking})
        attempts.append(base_kwargs)
        for kwargs in attempts:
            try:
                rendered = apply_fn(msg_list, **kwargs)
                if isinstance(rendered, str):
                    return rendered
            except TypeError:
                continue
            except Exception:
                break
    return _format_fallback_chat_prompt(messages)


def _validate_adapter_scale(scale: Any) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise _WorkerBackendError(
            "invalid_scale", "adapter scale must be a number between 0.0 and 2.0"
        )
    value = float(scale)
    if not math.isfinite(value) or value < 0.0 or value > 2.0:
        raise _WorkerBackendError(
            "invalid_scale",
            f"adapter scale must be within 0.0...2.0 (got {scale!r})",
        )
    return value


def _collect_lora_modules(model: Any) -> list[tuple[str, Any]]:
    named_modules = getattr(model, "named_modules", None)
    if not callable(named_modules):
        return []
    found: list[tuple[str, Any]] = []
    for name, module in named_modules():
        cls_name = type(module).__name__
        if ("LoRA" in cls_name or "DoRA" in cls_name) and hasattr(module, "scale"):
            found.append((str(name), module))
    return found


def _unwrap_lora_layers(model: Any) -> int:
    """Unwrap all LoRA/DoRA wrapper modules back to their immutable base layers in place."""

    named_modules = getattr(model, "named_modules", None)
    update_modules = getattr(model, "update_modules", None)
    if not callable(named_modules) or not callable(update_modules):
        return 0
    reset_layers: list[tuple[str, Any]] = []
    for name, module in named_modules():
        cls_name = type(module).__name__
        if "LoRA" not in cls_name and "DoRA" not in cls_name:
            continue
        if hasattr(module, "linear"):
            reset_layers.append((str(name), module.linear))
        elif hasattr(module, "embedding"):
            reset_layers.append((str(name), module.embedding))
    if not reset_layers:
        return 0
    tree_unflatten = importlib.import_module("mlx.utils").tree_unflatten
    update_modules(tree_unflatten(reset_layers))
    return len(reset_layers)


def _build_dpo_context(params: Mapping[str, Any], *, resolved_model_path: Path | None) -> Any:
    """Validate a ``train_dpo`` RPC payload into a P4·1 ``DpoTrainingContext``."""

    from pip_workbenches.training.methods.dpo.mlx_dpo import (
        DpoTrainingContext,
        MlxDpoConfig,
    )
    from pip_workbenches.training.mlx_lora import default_adapters_dir

    raw_cfg = params.get("config")
    if not isinstance(raw_cfg, dict):
        raise _WorkerBackendError("invalid_request", "train_dpo requires a 'config' object")
    try:
        config = MlxDpoConfig.model_validate(raw_cfg)
    except Exception as exc:
        raise _WorkerBackendError("invalid_config", f"Invalid DPO config: {exc}") from exc

    pairs_raw = params.get("pairs_path")
    if not isinstance(pairs_raw, str) or not pairs_raw.strip():
        raise _WorkerBackendError("invalid_request", "train_dpo requires 'pairs_path'")
    held_raw = params.get("held_out_path")
    adapters_raw = params.get("adapters_dir")
    adapters_dir = (
        Path(adapters_raw).expanduser()
        if isinstance(adapters_raw, str) and adapters_raw.strip()
        else default_adapters_dir()
    )
    return DpoTrainingContext(
        config=config,
        pairs_path=Path(pairs_raw).expanduser(),
        held_out_path=(
            Path(held_raw).expanduser()
            if isinstance(held_raw, str) and held_raw.strip()
            else None
        ),
        adapters_dir=adapters_dir,
        adapter_id=str(params.get("adapter_id") or f"dpo_{uuid.uuid4().hex[:12]}"),
        adapter_name=str(params.get("adapter_name") or ""),
        dataset_id=(
            str(params["dataset_id"]) if isinstance(params.get("dataset_id"), str) else None
        ),
        dataset_sha256=(
            str(params["dataset_sha256"])
            if isinstance(params.get("dataset_sha256"), str)
            else None
        ),
        resolved_model_path=resolved_model_path,
        extra_options=(
            dict(params["extra_options"])
            if isinstance(params.get("extra_options"), dict)
            else {}
        ),
    )


class RealMlxBackend:
    """Real Apple-Silicon MLX + ``mlx-lm`` execution backend."""

    def __init__(self, *, search_dirs: Sequence[Path | str] | None = None) -> None:
        self._search_dirs = list(search_dirs) if search_dirs is not None else None
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_model_id: str | None = None
        self._loaded_path: str | None = None
        self._loaded_adapter_path: str | None = None
        self._adapter_scale: float = 1.0
        self._base_lora_scales: dict[str, float] = {}
        self._base_load_count: int = 0
        self._decoder_vocab_cache: Any = None

    def _import_mlx(self) -> tuple[Any, Any, Any]:
        try:
            mx = importlib.import_module("mlx.core")
            mlx_lm = importlib.import_module("mlx_lm")
            sample_utils = importlib.import_module("mlx_lm.sample_utils")
            make_sampler = sample_utils.make_sampler
        except Exception as exc:
            raise _WorkerBackendError(
                "mlx_unavailable",
                f"MLX runtime is not available in this environment: {exc}",
            ) from exc
        return mx, mlx_lm, make_sampler

    def capabilities(self) -> dict[str, Any]:
        mlx_ver: str | None = None
        mlx_lm_ver: str | None = None
        available = False
        try:
            mx = importlib.import_module("mlx.core")
            mlx_lm = importlib.import_module("mlx_lm")
            available = True
            mlx_ver = str(getattr(mx, "__version__", "")) or None
            mlx_lm_ver = str(getattr(mlx_lm, "__version__", "")) or None
        except Exception:
            available = False
        return {
            "backend": "mlx",
            "mlx_available": available,
            "mlx_version": mlx_ver,
            "mlx_lm_version": mlx_lm_ver,
            "loaded_model_id": self._loaded_model_id,
            "loaded_adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "base_load_count": self._base_load_count,
            "supports_adapters": True,
            "supports_streaming": True,
            "supports_cancel": True,
            "supports_memory_stats": available,
            "supports_decoder_trace": available,
            "supports_internals": available,
            "supports_dpo": available,
        }

    def memory_stats(self) -> dict[str, Any]:
        try:
            mx = importlib.import_module("mlx.core")
        except Exception:
            return {
                "active_bytes": 0,
                "peak_bytes": 0,
                "cache_bytes": 0,
                "memory_limit_bytes": 0,
                "loaded_model_id": self._loaded_model_id,
                "loaded_adapter_path": self._loaded_adapter_path,
                "adapter_scale": self._adapter_scale,
                "available": False,
                "pid": os.getpid(),
            }

        def _read(name: str) -> int:
            fn = getattr(mx, name, None)
            if not callable(fn):
                return 0
            try:
                return max(0, int(fn()))
            except Exception:
                return 0

        return {
            "active_bytes": _read("get_active_memory"),
            "peak_bytes": _read("get_peak_memory"),
            "cache_bytes": _read("get_cache_memory"),
            "memory_limit_bytes": _read("get_memory_limit"),
            "loaded_model_id": self._loaded_model_id,
            "loaded_adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "available": True,
            "pid": os.getpid(),
        }

    def _apply_adapter_scale(self, scale: float) -> None:
        if self._model is None or not self._loaded_adapter_path:
            self._adapter_scale = scale
            return
        for name, module in _collect_lora_modules(self._model):
            base = self._base_lora_scales.setdefault(name, float(module.scale))
            module.scale = base * scale
        self._adapter_scale = scale

    def load_model(
        self,
        model_id: str,
        *,
        adapter_path: str | None = None,
        adapter_scale: float = 1.0,
        trust_remote_code: bool = False,
        extra_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not model_id:
            raise _WorkerBackendError("invalid_request", "model_id is required")
        mx, mlx_lm, _make_sampler = self._import_mlx()
        opts = extra_options or {}
        allow_download = bool(opts.get("allow_download", False))

        resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs)
        if resolved is None:
            if not allow_download:
                searched = (
                    [str(path) for _src, path in default_model_search_dirs()]
                    if self._search_dirs is None
                    else [str(Path(p).expanduser()) for p in self._search_dirs]
                )
                raise _WorkerBackendError(
                    "missing_weights",
                    f"Local MLX model {model_id!r} was not found in local caches; "
                    "no implicit download was attempted.",
                    details={
                        "model_id": model_id,
                        "download_attempted": False,
                        "searched_dirs": searched,
                    },
                )
            load_target = model_id
        else:
            load_target = str(resolved)

        norm_adapter = str(Path(adapter_path).expanduser().resolve()) if adapter_path else None
        if norm_adapter is not None and not Path(norm_adapter).exists():
            raise _WorkerBackendError(
                "missing_adapter",
                f"Adapter path does not exist: {adapter_path!r}",
            )

        adapter_scale = _validate_adapter_scale(adapter_scale)

        if self._model is not None and self._loaded_path == load_target:
            if self._loaded_adapter_path == norm_adapter:
                if self._adapter_scale != adapter_scale:
                    self._apply_adapter_scale(adapter_scale)
                return {
                    "model_id": model_id,
                    "resolved_path": load_target,
                    "adapter_path": norm_adapter,
                    "adapter_scale": self._adapter_scale,
                    "reused": True,
                    "base_reloaded": False,
                    "hot_swapped": False,
                    "base_load_count": self._base_load_count,
                    "load_ms": 0.0,
                    "memory": self.memory_stats(),
                }
            # Hot-swap adapter in place without reloading base weights from disk.
            swap_started = time.perf_counter()
            if norm_adapter is None:
                self.detach_adapter()
            else:
                self.attach_adapter(norm_adapter, scale=adapter_scale)
            swap_ms = round((time.perf_counter() - swap_started) * 1000, 3)
            return {
                "model_id": model_id,
                "resolved_path": load_target,
                "adapter_path": self._loaded_adapter_path,
                "adapter_scale": self._adapter_scale,
                "reused": True,
                "base_reloaded": False,
                "hot_swapped": True,
                "base_load_count": self._base_load_count,
                "load_ms": swap_ms,
                "memory": self.memory_stats(),
            }

        if self._model is not None:
            self.unload_model()

        if hasattr(mx, "reset_peak_memory"):
            with contextlib.suppress(Exception):
                mx.reset_peak_memory()

        started = time.perf_counter()
        try:
            loaded = mlx_lm.load(
                load_target,
                adapter_path=norm_adapter,
                trust_remote_code=trust_remote_code,
            )
            model, tokenizer = loaded[0], loaded[1]
        except Exception as exc:
            raise _WorkerBackendError(
                "load_failed",
                f"Failed to load MLX model {model_id!r}: {exc}",
            ) from exc

        load_ms = round((time.perf_counter() - started) * 1000, 3)
        self._model = model
        self._tokenizer = tokenizer
        self._loaded_model_id = model_id
        self._loaded_path = load_target
        self._loaded_adapter_path = norm_adapter
        self._base_load_count += 1
        self._base_lora_scales = {
            name: float(module.scale) for name, module in _collect_lora_modules(model)
        }
        self._apply_adapter_scale(adapter_scale)

        return {
            "model_id": model_id,
            "resolved_path": load_target,
            "adapter_path": norm_adapter,
            "adapter_scale": self._adapter_scale,
            "reused": False,
            "base_reloaded": True,
            "hot_swapped": False,
            "base_load_count": self._base_load_count,
            "load_ms": load_ms,
            "memory": self.memory_stats(),
        }

    def attach_adapter(
        self,
        adapter_path: str,
        *,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        effective_scale = _validate_adapter_scale(scale)
        if not adapter_path or not isinstance(adapter_path, str):
            raise _WorkerBackendError("invalid_request", "adapter_path is required")
        norm_adapter = str(Path(adapter_path).expanduser().resolve())
        adapter_dir = Path(norm_adapter)
        if not adapter_dir.is_dir() or not (adapter_dir / "adapter_config.json").is_file():
            raise _WorkerBackendError(
                "missing_adapter",
                f"Adapter path does not exist or is missing adapter_config.json: {adapter_path!r}",
            )
        if not (adapter_dir / "adapters.safetensors").is_file():
            raise _WorkerBackendError(
                "missing_adapter",
                f"Adapter path is missing adapters.safetensors: {adapter_path!r}",
            )
        if self._model is None:
            raise _WorkerBackendError(
                "no_model_loaded",
                "No MLX model is currently loaded; load a base model before "
                "hot-swapping an adapter.",
            )

        started = time.perf_counter()
        if self._loaded_adapter_path == norm_adapter:
            self._apply_adapter_scale(effective_scale)
            return {
                "attached": True,
                "model_id": self._loaded_model_id,
                "adapter_path": norm_adapter,
                "adapter_scale": self._adapter_scale,
                "lora_layer_count": len(self._base_lora_scales),
                "base_reloaded": False,
                "base_load_count": self._base_load_count,
                "swap_ms": round((time.perf_counter() - started) * 1000, 3),
                "memory": self.memory_stats(),
            }

        mx, _mlx_lm, _make_sampler = self._import_mlx()
        tuner_utils = importlib.import_module("mlx_lm.tuner.utils")

        if self._loaded_adapter_path is not None:
            _unwrap_lora_layers(self._model)
            self._loaded_adapter_path = None
            self._base_lora_scales.clear()

        try:
            tuner_utils.load_adapters(self._model, norm_adapter)
            if hasattr(mx, "eval"):
                mx.eval(self._model.parameters())
        except Exception as exc:
            # Fail closed: unwrap any partially applied LoRA layers back to clean base weights.
            with contextlib.suppress(Exception):
                _unwrap_lora_layers(self._model)
            self._loaded_adapter_path = None
            self._base_lora_scales.clear()
            self._adapter_scale = 1.0
            raise _WorkerBackendError(
                "adapter_attach_failed",
                f"Failed to hot-swap LoRA adapter {adapter_path!r}: {exc}",
            ) from exc

        self._loaded_adapter_path = norm_adapter
        self._base_lora_scales = {
            name: float(module.scale) for name, module in _collect_lora_modules(self._model)
        }
        self._apply_adapter_scale(effective_scale)
        swap_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "attached": True,
            "model_id": self._loaded_model_id,
            "adapter_path": norm_adapter,
            "adapter_scale": self._adapter_scale,
            "lora_layer_count": len(self._base_lora_scales),
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "swap_ms": swap_ms,
            "memory": self.memory_stats(),
        }

    def set_adapter_scale(self, scale: float) -> dict[str, Any]:
        effective_scale = _validate_adapter_scale(scale)
        self._apply_adapter_scale(effective_scale)
        return {
            "model_id": self._loaded_model_id,
            "adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "lora_layer_count": len(self._base_lora_scales),
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "memory": self.memory_stats(),
        }

    def detach_adapter(self) -> dict[str, Any]:
        previous = self._loaded_adapter_path
        unwrapped = 0
        if self._model is not None:
            unwrapped = _unwrap_lora_layers(self._model)
        self._loaded_adapter_path = None
        self._adapter_scale = 1.0
        self._base_lora_scales.clear()
        return {
            "detached": True,
            "previous_adapter_path": previous,
            "unwrapped_layers": unwrapped,
            "model_id": self._loaded_model_id,
            "adapter_path": None,
            "adapter_scale": 1.0,
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "memory": self.memory_stats(),
        }

    def fuse_adapter(
        self,
        *,
        base_model: str,
        adapter_path: str,
        output_dir: str,
        scale: float = 1.0,
        dequantize: bool = False,
        trust_remote_code: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        from pip_workbenches.training.mlx_lora import fuse_lora_adapter

        effective_scale = _validate_adapter_scale(scale)
        resolved = resolve_local_model_path(base_model, search_dirs=self._search_dirs)
        if resolved is None:
            raise _WorkerBackendError(
                "missing_weights",
                f"Local MLX base model {base_model!r} was not found in local caches.",
            )
        # Release any currently loaded inference model so Metal has headroom for fusing.
        if self._model is not None:
            self.unload_model()
        try:
            return fuse_lora_adapter(
                base_model=base_model,
                adapter_path=adapter_path,
                output_dir=output_dir,
                scale=effective_scale,
                dequantize=dequantize,
                trust_remote_code=trust_remote_code,
                resolved_base_path=resolved,
                overwrite=overwrite,
            )
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "fuse_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    def unload_model(self) -> dict[str, Any]:
        previous = self._loaded_model_id
        had_model = self._model is not None
        self._model = None
        self._tokenizer = None
        if self._decoder_vocab_cache is not None:
            self._decoder_vocab_cache.clear()
        self._loaded_model_id = None
        self._loaded_path = None
        self._loaded_adapter_path = None
        self._adapter_scale = 1.0
        self._base_lora_scales.clear()
        gc.collect()
        try:
            mx = importlib.import_module("mlx.core")
            if hasattr(mx, "synchronize"):
                with contextlib.suppress(Exception):
                    mx.synchronize()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        except Exception:
            pass
        return {
            "unloaded": had_model,
            "previous_model_id": previous,
            "memory": self.memory_stats(),
        }

    def stream_chat(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        mx, mlx_lm, make_sampler = self._import_mlx()

        model_id = str(params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError("invalid_request", "No model_id provided for stream_chat")
        adapter_path_raw = params.get("adapter_path")
        adapter_path = (
            str(adapter_path_raw)
            if isinstance(adapter_path_raw, str) and adapter_path_raw
            else None
        )
        adapter_scale_raw = params.get("adapter_scale")
        adapter_scale = (
            float(adapter_scale_raw)
            if isinstance(adapter_scale_raw, (int, float))
            and not isinstance(adapter_scale_raw, bool)
            else 1.0
        )

        self.load_model(
            model_id,
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
            trust_remote_code=bool(params.get("trust_remote_code", False)),
            extra_options=(
                params.get("extra_options")
                if isinstance(params.get("extra_options"), dict)
                else None
            ),
        )
        if cancel_event.is_set():
            raise _StreamCancelledError("cancelled before generation")

        messages = params.get("messages")
        if not isinstance(messages, list):
            raise _WorkerBackendError("invalid_request", "messages must be a list")
        raw_tools = params.get("tools")
        tools: list[Mapping[str, Any]] = (
            [t for t in raw_tools if isinstance(t, Mapping)]
            if isinstance(raw_tools, list)
            else []
        )
        reasoning_effort = str(params.get("reasoning_effort", "off"))
        temperature = float(params.get("temperature", 0.7))
        top_p = float(params.get("top_p", 1.0))
        max_tokens = max(1, int(params.get("max_tokens", 1024)))
        stop_sequences = [
            str(seq)
            for seq in (params.get("stop_sequences") or [])
            if isinstance(seq, str) and seq
        ]

        prompt = _format_chat_prompt(self._tokenizer, messages, tools, reasoning_effort)
        detokenizer = getattr(self._tokenizer, "detokenizer", None)
        if detokenizer is not None and callable(getattr(detokenizer, "reset", None)):
            detokenizer.reset()

        raw_seed = params.get("seed")
        if raw_seed is None and isinstance(params.get("extra_options"), dict):
            raw_seed = params["extra_options"].get("seed")
        if isinstance(raw_seed, int) and not isinstance(raw_seed, bool):
            rnd = getattr(mx, "random", None)
            seed_fn = getattr(rnd, "seed", None)
            if callable(seed_fn):
                seed_fn(raw_seed)

        sampler = make_sampler(temp=temperature, top_p=top_p)

        started = time.perf_counter()
        first_token_at: float | None = None
        prompt_tokens: int | None = None
        completion_tokens = 0
        prompt_tps = 0.0
        generation_tps = 0.0
        finish_reason = "stop"
        accumulated = ""

        gen = mlx_lm.stream_generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        )
        try:
            for response in gen:
                if cancel_event.is_set():
                    raise _StreamCancelledError("cancelled while streaming")

                text = str(getattr(response, "text", "") or "")
                prompt_tokens = int(getattr(response, "prompt_tokens", 0))
                completion_tokens = int(getattr(response, "generation_tokens", completion_tokens))
                prompt_tps = float(getattr(response, "prompt_tps", 0.0))
                generation_tps = float(getattr(response, "generation_tps", 0.0))
                resp_finish = getattr(response, "finish_reason", None)
                if isinstance(resp_finish, str) and resp_finish:
                    finish_reason = resp_finish

                stop_hit = False
                if text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    if stop_sequences:
                        candidate = accumulated + text
                        for seq in stop_sequences:
                            idx = candidate.find(seq)
                            if idx != -1:
                                text = candidate[len(accumulated) : idx]
                                stop_hit = True
                                finish_reason = "stop"
                                break
                    accumulated += text
                    if text:
                        emit(
                            "delta",
                            {
                                "text": text,
                                "token": int(getattr(response, "token", -1)),
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "prompt_tps": round(prompt_tps, 3),
                                "generation_tps": round(generation_tps, 3),
                                "peak_memory_bytes": int(mx.get_peak_memory()),
                                "active_memory_bytes": int(mx.get_active_memory()),
                            },
                        )

                if cancel_event.is_set():
                    raise _StreamCancelledError("cancelled while streaming")
                if stop_hit:
                    break
        finally:
            with contextlib.suppress(Exception):
                gen.close()
            if cancel_event.is_set() and hasattr(mx, "clear_cache"):
                with contextlib.suppress(Exception):
                    mx.clear_cache()

        finished = time.perf_counter()
        total_ms = round((finished - started) * 1000, 3)
        ttft_ms = (
            None
            if first_token_at is None
            else round((first_token_at - started) * 1000, 3)
        )
        mem = self.memory_stats()
        return {
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tps": round(prompt_tps, 3),
            "generation_tps": round(generation_tps, 3),
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "active_memory_bytes": mem["active_bytes"],
            "peak_memory_bytes": mem["peak_bytes"],
            "cache_memory_bytes": mem["cache_bytes"],
        }

    def decoder_trace(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """Run one live decoder trace through ``mlx_lm`` logits-processor hooks."""

        from pip_workbenches.decoder.mlx_decoder import (
            DecoderTraceCancelled,
            DecoderVocabularyCache,
            run_mlx_decoder_trace,
        )
        from pip_workbenches.decoder.processors import DecoderError

        mx, _mlx_lm, _make_sampler = self._import_mlx()
        request = _parse_decoder_trace_request(params)
        model_id = str(request.model_id or params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError("invalid_request", "No model_id provided for decoder_trace")
        adapter_raw = params.get("adapter_path")
        adapter_path = str(adapter_raw) if isinstance(adapter_raw, str) and adapter_raw else None
        scale_raw = params.get("adapter_scale")
        adapter_scale = (
            float(scale_raw)
            if isinstance(scale_raw, (int, float)) and not isinstance(scale_raw, bool)
            else 1.0
        )
        try:
            request.compile_grammar()
        except DecoderError as exc:
            raise _WorkerBackendError(_decoder_error_code(exc), str(exc)) from exc
        self.load_model(
            model_id,
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
            trust_remote_code=bool(params.get("trust_remote_code", False)),
        )
        if cancel_event.is_set():
            raise _StreamCancelledError("cancelled before decoder trace")
        if self._decoder_vocab_cache is None:
            self._decoder_vocab_cache = DecoderVocabularyCache()
        try:
            return run_mlx_decoder_trace(
                self._model,
                self._tokenizer,
                request,
                model_id=model_id,
                cancel_event=cancel_event,
                vocabulary_cache=self._decoder_vocab_cache,
                cache_key=str(self._loaded_path or model_id),
                adapter_path=self._loaded_adapter_path,
                adapter_scale=self._adapter_scale if self._loaded_adapter_path else None,
            )
        except DecoderTraceCancelled as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except DecoderError as exc:
            raise _WorkerBackendError(_decoder_error_code(exc), str(exc)) from exc
        finally:
            if hasattr(mx, "clear_cache"):
                with contextlib.suppress(Exception):
                    mx.clear_cache()

    def internals_probe(
        self,
        operation: str,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """Run one white-box residual-hook probe (P3·2) on the loaded MLX checkpoint."""

        from pip_workbenches.session.mlx_whitebox import (
            MlxWhiteboxEngine,
            WhiteboxCancelled,
            WhiteboxError,
            run_internals_operation,
        )

        mx, _mlx_lm, _make_sampler = self._import_mlx()
        request = _parse_internals_request(operation, params)
        model_id = str(request.model_id or params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError(
                "invalid_request", f"No model_id provided for internals {operation}"
            )
        adapter_raw = params.get("adapter_path")
        adapter_path = str(adapter_raw) if isinstance(adapter_raw, str) and adapter_raw else None
        scale_raw = params.get("adapter_scale")
        adapter_scale = (
            float(scale_raw)
            if isinstance(scale_raw, (int, float)) and not isinstance(scale_raw, bool)
            else 1.0
        )
        self.load_model(
            model_id,
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
            trust_remote_code=bool(params.get("trust_remote_code", False)),
        )
        if cancel_event.is_set():
            raise _StreamCancelledError(f"cancelled before internals {operation}")
        if hasattr(mx, "reset_peak_memory"):
            with contextlib.suppress(Exception):
                mx.reset_peak_memory()
        try:
            engine = MlxWhiteboxEngine(self._model, self._tokenizer)
            return run_internals_operation(
                engine,
                operation,
                request,
                model_id=model_id,
                cancel_event=cancel_event,
                adapter_path=self._loaded_adapter_path,
                adapter_scale=self._adapter_scale if self._loaded_adapter_path else None,
            )
        except WhiteboxCancelled as exc:
            raise _StreamCancelledError(exc.message) from exc
        except WhiteboxError as exc:
            raise _WorkerBackendError(exc.code, exc.message, details=exc.details) from exc
        finally:
            if hasattr(mx, "clear_cache"):
                with contextlib.suppress(Exception):
                    mx.clear_cache()

    def train_lora(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        from pip_workbenches.training.errors import TrainingCancelledError
        from pip_workbenches.training.mlx_lora import (
            LoraTrainingContext,
            MlxLoraConfig,
            default_adapters_dir,
            run_mlx_lora_training,
        )

        mx_mod, _, _ = self._import_mlx()
        raw_cfg = params.get("config")
        if not isinstance(raw_cfg, dict):
            raise _WorkerBackendError("invalid_request", "train_lora requires a 'config' object")
        try:
            config = MlxLoraConfig.model_validate(raw_cfg)
        except Exception as exc:
            raise _WorkerBackendError("invalid_config", f"Invalid LoRA config: {exc}") from exc

        dataset_dir_raw = params.get("dataset_dir")
        if not isinstance(dataset_dir_raw, str) or not dataset_dir_raw.strip():
            raise _WorkerBackendError("invalid_request", "train_lora requires 'dataset_dir'")
        adapters_dir_raw = params.get("adapters_dir")
        adapters_dir = (
            Path(adapters_dir_raw).expanduser()
            if isinstance(adapters_dir_raw, str) and adapters_dir_raw.strip()
            else default_adapters_dir()
        )
        adapter_id = str(params.get("adapter_id") or f"lora_{uuid.uuid4().hex[:12]}")
        adapter_name = str(params.get("adapter_name") or "")

        resolved = resolve_local_model_path(config.base_model, search_dirs=self._search_dirs)
        if resolved is None:
            searched = (
                [str(p) for _src, p in default_model_search_dirs()]
                if self._search_dirs is None
                else [str(Path(p).expanduser()) for p in self._search_dirs]
            )
            raise _WorkerBackendError(
                "missing_weights",
                f"Local MLX base model {config.base_model!r} was not found in local caches; "
                "no implicit download was attempted.",
                details={"model_id": config.base_model, "searched_dirs": searched},
            )

        # Release any currently loaded inference checkpoint before allocating training tensors.
        if self._model is not None:
            self.unload_model()

        ctx = LoraTrainingContext(
            config=config,
            dataset_dir=Path(dataset_dir_raw).expanduser(),
            adapters_dir=adapters_dir,
            adapter_id=adapter_id,
            adapter_name=adapter_name,
            dataset_id=(
                str(params["dataset_id"])
                if isinstance(params.get("dataset_id"), str)
                else None
            ),
            dataset_sha256=(
                str(params["dataset_sha256"])
                if isinstance(params.get("dataset_sha256"), str)
                else None
            ),
            resolved_model_path=resolved,
            extra_options=(
                dict(params["extra_options"])
                if isinstance(params.get("extra_options"), dict)
                else {}
            ),
        )
        try:
            return run_mlx_lora_training(
                ctx,
                cancel_event=cancel_event,
                pause_event=pause_event,
                emit=emit,
            )
        except TrainingCancelledError as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "training_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc
        finally:
            # Clear Metal buffer cache after the training frame has unwound.
            gc.collect()
            if mx_mod is not None:
                if hasattr(mx_mod, "synchronize"):
                    with contextlib.suppress(Exception):
                        mx_mod.synchronize()
                if hasattr(mx_mod, "clear_cache"):
                    with contextlib.suppress(Exception):
                        mx_mod.clear_cache()

    def train_dpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        """Run P4·1 shared-base MLX LoRA DPO on a locally cached checkpoint."""

        from pip_workbenches.training.errors import TrainingCancelledError
        from pip_workbenches.training.methods.dpo.mlx_dpo import run_mlx_dpo_training

        mx_mod, _, _ = self._import_mlx()
        probe = _build_dpo_context(params, resolved_model_path=None)
        resolved = resolve_local_model_path(
            probe.config.base_model, search_dirs=self._search_dirs
        )
        if resolved is None:
            searched = (
                [str(p) for _src, p in default_model_search_dirs()]
                if self._search_dirs is None
                else [str(Path(p).expanduser()) for p in self._search_dirs]
            )
            raise _WorkerBackendError(
                "missing_weights",
                f"Local MLX base model {probe.config.base_model!r} was not found in "
                "local caches; no implicit download was attempted.",
                details={
                    "model_id": probe.config.base_model,
                    "searched_dirs": searched,
                },
            )
        ctx = _build_dpo_context(params, resolved_model_path=resolved)

        # Release any loaded inference checkpoint before allocating DPO tensors.
        if self._model is not None:
            self.unload_model()
        try:
            return run_mlx_dpo_training(
                ctx,
                cancel_event=cancel_event,
                pause_event=pause_event,
                emit=emit,
            )
        except TrainingCancelledError as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "dpo_training_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc
        finally:
            gc.collect()
            if mx_mod is not None:
                if hasattr(mx_mod, "synchronize"):
                    with contextlib.suppress(Exception):
                        mx_mod.synchronize()
                if hasattr(mx_mod, "clear_cache"):
                    with contextlib.suppress(Exception):
                        mx_mod.clear_cache()

    def train_grpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        from pip_workbenches.training.errors import TrainingCancelledError
        from pip_workbenches.training.methods.grpo.mlx_grpo import MlxGrpoConfig
        from pip_workbenches.training.methods.grpo.mlx_runtime import run_mlx_grpo_training
        from pip_workbenches.training.mlx_lora import _validate_safe_id

        emit("grpo_started", {})
        try:
            config = MlxGrpoConfig.model_validate(params.get("config"))
            snapshot_path = Path(str(params["snapshot_path"]))
            sha = str(params["dataset_sha256"])
            adapter_id = _validate_safe_id(str(params["adapter_id"]), "adapter_id")
            adapter_dir = Path(str(params["adapters_dir"])) / adapter_id
            peak_budget = params["max_peak_bytes"]
            if (
                isinstance(peak_budget, bool)
                or not isinstance(peak_budget, int)
                or peak_budget <= 0
            ):
                raise ValueError("invalid peak budget")
        except Exception as exc:
            raise _WorkerBackendError("invalid_config", "Invalid GRPO worker parameters") from exc
        resolved = resolve_local_model_path(config.base_model, search_dirs=self._search_dirs)
        if resolved is None:
            raise _WorkerBackendError("missing_weights", "Local MLX checkpoint was not found")
        mx_mod, _, _ = self._import_mlx()
        if self._model is not None:
            self.unload_model()
        try:
            return run_mlx_grpo_training(
                config=config, snapshot_path=snapshot_path, snapshot_sha256=sha,
                model_path=resolved, max_peak_bytes=peak_budget, cancel_event=cancel_event,
                pause_event=pause_event, emit=emit, adapter_dir=adapter_dir,
                job_owner=str(params.get("job_owner") or ""),
            )
        except TrainingCancelledError as exc:
            raise _StreamCancelledError("GRPO cancelled") from exc
        except Exception as exc:
            # Verifier definitions are private and must never reach job SSE errors.
            raise _WorkerBackendError("grpo_training_failed", "GRPO worker failed") from exc
        finally:
            gc.collect()
            if mx_mod is not None:
                if hasattr(mx_mod, "synchronize"):
                    with contextlib.suppress(Exception):
                        mx_mod.synchronize()
                if hasattr(mx_mod, "clear_cache"):
                    with contextlib.suppress(Exception):
                        mx_mod.clear_cache()


class FakeMlxBackend:
    """Deterministic lightweight backend for fast real-subprocess integration tests."""

    def __init__(self, *, search_dirs: Sequence[Path | str] | None = None) -> None:
        self._search_dirs = list(search_dirs) if search_dirs is not None else None
        self._loaded_model_id: str | None = None
        self._loaded_adapter_path: str | None = None
        self._adapter_scale: float = 1.0
        self._active_bytes: int = 0
        self._peak_bytes: int = 0
        self._cache_bytes: int = 0
        self._base_load_count: int = 0

    def capabilities(self) -> dict[str, Any]:
        return {
            "backend": "fake",
            "mlx_available": False,
            "mlx_version": None,
            "mlx_lm_version": None,
            "loaded_model_id": self._loaded_model_id,
            "loaded_adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "base_load_count": self._base_load_count,
            "supports_adapters": True,
            "supports_streaming": True,
            "supports_cancel": True,
            "supports_memory_stats": True,
            "supports_decoder_trace": True,
            "supports_internals": True,
            "supports_dpo": True,
        }

    def memory_stats(self) -> dict[str, Any]:
        return {
            "active_bytes": self._active_bytes,
            "peak_bytes": self._peak_bytes,
            "cache_bytes": self._cache_bytes,
            "memory_limit_bytes": 48 * 1024**3,
            "loaded_model_id": self._loaded_model_id,
            "loaded_adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "available": True,
            "pid": os.getpid(),
        }

    def load_model(
        self,
        model_id: str,
        *,
        adapter_path: str | None = None,
        adapter_scale: float = 1.0,
        trust_remote_code: bool = False,
        extra_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not model_id:
            raise _WorkerBackendError("invalid_request", "model_id is required")
        opts = extra_options or {}
        if opts.get("emit_stdout_noise"):
            # Proves worker fd-1 redirection prevents stdout noise from corrupting RPC.
            print("NOISY_LIBRARY_STDOUT_LINE", flush=True)
        adapter_scale = _validate_adapter_scale(adapter_scale)
        same_base = self._loaded_model_id == model_id
        hot_swapped = same_base and self._loaded_adapter_path != adapter_path
        if not same_base:
            self._base_load_count += 1
        self._loaded_model_id = model_id
        self._loaded_adapter_path = adapter_path
        self._adapter_scale = adapter_scale
        simulated_bytes = int(opts.get("simulated_bytes", 128 * 1024 * 1024))
        self._active_bytes = simulated_bytes
        self._peak_bytes = max(self._peak_bytes, simulated_bytes)
        self._cache_bytes = simulated_bytes // 8
        return {
            "model_id": model_id,
            "resolved_path": model_id,
            "adapter_path": adapter_path,
            "adapter_scale": adapter_scale,
            "reused": same_base,
            "base_reloaded": not same_base,
            "hot_swapped": hot_swapped,
            "base_load_count": self._base_load_count,
            "load_ms": 0.0 if same_base else 0.5,
            "memory": self.memory_stats(),
        }

    def attach_adapter(
        self,
        adapter_path: str,
        *,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        effective_scale = _validate_adapter_scale(scale)
        if not adapter_path or not isinstance(adapter_path, str):
            raise _WorkerBackendError("invalid_request", "adapter_path is required")
        adapter_dir = Path(adapter_path).expanduser().resolve()
        if not adapter_dir.exists():
            raise _WorkerBackendError(
                "missing_adapter", f"Adapter path does not exist: {adapter_path!r}"
            )
        if self._loaded_model_id is None:
            raise _WorkerBackendError(
                "no_model_loaded",
                "No MLX model is currently loaded; load a base model before "
                "hot-swapping an adapter.",
            )
        self._loaded_adapter_path = str(adapter_dir)
        self._adapter_scale = effective_scale
        return {
            "attached": True,
            "model_id": self._loaded_model_id,
            "adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "lora_layer_count": 4,
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "swap_ms": 0.2,
            "memory": self.memory_stats(),
        }

    def set_adapter_scale(self, scale: float) -> dict[str, Any]:
        effective_scale = _validate_adapter_scale(scale)
        self._adapter_scale = effective_scale
        return {
            "model_id": self._loaded_model_id,
            "adapter_path": self._loaded_adapter_path,
            "adapter_scale": self._adapter_scale,
            "lora_layer_count": 4 if self._loaded_adapter_path else 0,
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "memory": self.memory_stats(),
        }

    def detach_adapter(self) -> dict[str, Any]:
        prev = self._loaded_adapter_path
        self._loaded_adapter_path = None
        self._adapter_scale = 1.0
        return {
            "detached": True,
            "previous_adapter_path": prev,
            "unwrapped_layers": 4 if prev else 0,
            "model_id": self._loaded_model_id,
            "adapter_path": None,
            "adapter_scale": 1.0,
            "base_reloaded": False,
            "base_load_count": self._base_load_count,
            "memory": self.memory_stats(),
        }

    def fuse_adapter(
        self,
        *,
        base_model: str,
        adapter_path: str,
        output_dir: str,
        scale: float = 1.0,
        dequantize: bool = False,
        trust_remote_code: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        from pip_workbenches.training.mlx_lora import fuse_fake_lora_adapter

        effective_scale = _validate_adapter_scale(scale)
        resolved = resolve_local_model_path(base_model, search_dirs=self._search_dirs)
        try:
            return fuse_fake_lora_adapter(
                base_model=base_model,
                adapter_path=adapter_path,
                output_dir=output_dir,
                scale=effective_scale,
                dequantize=dequantize,
                resolved_base_path=resolved,
                overwrite=overwrite,
            )
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "fuse_failed", f"{type(exc).__name__}: {exc}"
            ) from exc

    def unload_model(self) -> dict[str, Any]:
        prev = self._loaded_model_id
        had = prev is not None
        self._loaded_model_id = None
        self._loaded_adapter_path = None
        self._adapter_scale = 1.0
        self._active_bytes = 0
        self._cache_bytes = 0
        return {
            "unloaded": had,
            "previous_model_id": prev,
            "memory": self.memory_stats(),
        }

    def stream_chat(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        model_id = str(params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError("invalid_request", "model_id is required")
        raw_extra = params.get("extra_options")
        extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        adapter_path = params.get("adapter_path")
        adapter_scale = params.get("adapter_scale")
        self.load_model(
            model_id,
            adapter_path=str(adapter_path) if isinstance(adapter_path, str) else None,
            adapter_scale=(
                float(adapter_scale)
                if isinstance(adapter_scale, (int, float))
                and not isinstance(adapter_scale, bool)
                else 1.0
            ),
            extra_options=extra,
        )

        if extra.get("simulate_hang"):
            # Ignores cooperative cancel_event to verify client hard SIGTERM/SIGKILL escalation.
            time.sleep(30.0)

        if extra.get("simulate_crash"):
            os._exit(137)

        messages = params.get("messages") or []
        last_user = ""
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                last_user = str(msg.get("content", ""))
                break

        raw_tokens = extra.get("tokens")
        if isinstance(raw_tokens, list) and all(isinstance(t, str) for t in raw_tokens):
            tokens = list(raw_tokens)
        else:
            suffix = (
                f" [adapter={self._loaded_adapter_path} scale={self._adapter_scale}]"
                if (self._loaded_adapter_path and self._adapter_scale > 0.0)
                else ""
            )
            tokens = [
                f"mlx({model_id}): ",
                last_user or "hello",
                suffix,
            ]
            tokens = [t for t in tokens if t]

        max_tokens = max(1, int(params.get("max_tokens", 1024)))
        token_delay_s = float(extra.get("token_delay_s", 0.0))
        prompt_tokens = max(
            1,
            sum(
                len(str(m.get("content", "")).split())
                for m in messages
                if isinstance(m, dict)
            ),
        )
        started = time.perf_counter()
        first_token_at: float | None = None
        emitted = 0

        for idx, piece in enumerate(tokens[:max_tokens]):
            if cancel_event.is_set():
                raise _StreamCancelledError("cancelled while streaming")
            if token_delay_s > 0 and cancel_event.wait(token_delay_s):
                raise _StreamCancelledError("cancelled while streaming")
            if first_token_at is None:
                first_token_at = time.perf_counter()
            emitted += 1
            elapsed = max(1e-6, time.perf_counter() - started)
            emit(
                "delta",
                {
                    "text": piece,
                    "token": idx + 1,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": emitted,
                    "prompt_tps": round(prompt_tokens / elapsed, 3),
                    "generation_tps": round(emitted / elapsed, 3),
                    "peak_memory_bytes": self._peak_bytes,
                    "active_memory_bytes": self._active_bytes,
                },
            )

        finished = time.perf_counter()
        total_ms = round((finished - started) * 1000, 3)
        ttft_ms = (
            None
            if first_token_at is None
            else round((first_token_at - started) * 1000, 3)
        )
        finish_reason = "length" if len(tokens) > max_tokens else "stop"
        return {
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": emitted,
            "prompt_tps": round(prompt_tokens / max(1e-6, finished - started), 3),
            "generation_tps": round(emitted / max(1e-6, finished - started), 3),
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "active_memory_bytes": self._active_bytes,
            "peak_memory_bytes": self._peak_bytes,
            "cache_memory_bytes": self._cache_bytes,
        }

    def decoder_trace(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """Synthetic-fixture decoder trace (deterministic numpy logits, no weights)."""

        from pip_workbenches.decoder.mlx_decoder import (
            DecoderTraceCancelled,
            run_fake_decoder_trace,
        )
        from pip_workbenches.decoder.processors import DecoderError

        request = _parse_decoder_trace_request(params)
        model_id = str(request.model_id or params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError("invalid_request", "model_id is required")
        raw_extra = params.get("extra_options")
        extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        if extra.get("simulate_missing_weights"):
            raise _WorkerBackendError(
                "missing_weights",
                f"Local MLX model {model_id!r} was not found in local caches; "
                "no implicit download was attempted.",
            )
        try:
            request.compile_grammar()
        except DecoderError as exc:
            raise _WorkerBackendError(_decoder_error_code(exc), str(exc)) from exc
        adapter_raw = params.get("adapter_path")
        self.load_model(
            model_id,
            adapter_path=str(adapter_raw) if isinstance(adapter_raw, str) and adapter_raw else None,
            extra_options=extra,
        )
        try:
            result = run_fake_decoder_trace(request, model_id=model_id, cancel_event=cancel_event)
        except DecoderTraceCancelled as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except DecoderError as exc:
            raise _WorkerBackendError(_decoder_error_code(exc), str(exc)) from exc
        result["memory"] = {
            "active_bytes": self._active_bytes,
            "peak_bytes": self._peak_bytes,
            "cache_bytes": self._cache_bytes,
        }
        return result

    def internals_probe(
        self,
        operation: str,
        params: dict[str, Any],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """Synthetic-fixture white-box probe (numpy toy residual model, no weights)."""

        from pip_workbenches.session.mlx_whitebox import (
            SyntheticWhiteboxEngine,
            WhiteboxCancelled,
            WhiteboxError,
            run_internals_operation,
        )

        request = _parse_internals_request(operation, params)
        model_id = str(request.model_id or params.get("model_id") or self._loaded_model_id or "")
        if not model_id:
            raise _WorkerBackendError("invalid_request", "model_id is required")
        raw_extra = params.get("extra_options")
        extra: dict[str, Any] = dict(raw_extra) if isinstance(raw_extra, dict) else {}
        if extra.get("simulate_missing_weights"):
            raise _WorkerBackendError(
                "missing_weights",
                f"Local MLX model {model_id!r} was not found in local caches; "
                "no implicit download was attempted.",
            )
        if extra.get("simulate_unsupported_architecture"):
            raise _WorkerBackendError(
                "unsupported_architecture",
                "model_type 'mamba' is not a supported white-box decoder family (simulated).",
                details={"model_type": "mamba"},
            )
        adapter_raw = params.get("adapter_path")
        self.load_model(
            model_id,
            adapter_path=str(adapter_raw) if isinstance(adapter_raw, str) and adapter_raw else None,
            extra_options=extra,
        )
        try:
            result = run_internals_operation(
                SyntheticWhiteboxEngine(),
                operation,
                request,
                model_id=model_id,
                cancel_event=cancel_event,
                adapter_path=self._loaded_adapter_path,
            )
        except WhiteboxCancelled as exc:
            raise _StreamCancelledError(exc.message) from exc
        except WhiteboxError as exc:
            raise _WorkerBackendError(exc.code, exc.message, details=exc.details) from exc
        result["memory"] = {
            "active_bytes": self._active_bytes,
            "peak_bytes": self._peak_bytes,
            "cache_bytes": self._cache_bytes,
        }
        return result

    def train_lora(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        from pip_workbenches.training.errors import TrainingCancelledError
        from pip_workbenches.training.mlx_lora import (
            LoraTrainingContext,
            MlxLoraConfig,
            default_adapters_dir,
            run_fake_lora_training,
        )

        raw_cfg = params.get("config")
        if not isinstance(raw_cfg, dict):
            raise _WorkerBackendError("invalid_request", "train_lora requires a 'config' object")
        try:
            config = MlxLoraConfig.model_validate(raw_cfg)
        except Exception as exc:
            raise _WorkerBackendError("invalid_config", f"Invalid LoRA config: {exc}") from exc

        dataset_dir_raw = params.get("dataset_dir")
        if not isinstance(dataset_dir_raw, str) or not dataset_dir_raw.strip():
            raise _WorkerBackendError("invalid_request", "train_lora requires 'dataset_dir'")
        adapters_dir_raw = params.get("adapters_dir")
        adapters_dir = (
            Path(adapters_dir_raw).expanduser()
            if isinstance(adapters_dir_raw, str) and adapters_dir_raw.strip()
            else default_adapters_dir()
        )
        adapter_id = str(params.get("adapter_id") or f"lora_{uuid.uuid4().hex[:12]}")
        adapter_name = str(params.get("adapter_name") or "")
        resolved = resolve_local_model_path(config.base_model, search_dirs=self._search_dirs)

        def _update_mem(active_b: int, peak_b: int) -> None:
            self._active_bytes = active_b
            self._peak_bytes = max(self._peak_bytes, peak_b)
            self._cache_bytes = active_b // 8

        ctx = LoraTrainingContext(
            config=config,
            dataset_dir=Path(dataset_dir_raw).expanduser(),
            adapters_dir=adapters_dir,
            adapter_id=adapter_id,
            adapter_name=adapter_name,
            dataset_id=(
                str(params["dataset_id"])
                if isinstance(params.get("dataset_id"), str)
                else None
            ),
            dataset_sha256=(
                str(params["dataset_sha256"])
                if isinstance(params.get("dataset_sha256"), str)
                else None
            ),
            resolved_model_path=resolved,
            extra_options=(
                dict(params["extra_options"])
                if isinstance(params.get("extra_options"), dict)
                else {}
            ),
        )
        try:
            return run_fake_lora_training(
                ctx,
                cancel_event=cancel_event,
                pause_event=pause_event,
                emit=emit,
                on_memory_update=_update_mem,
            )
        except TrainingCancelledError as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "training_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc

    def train_dpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        """Deterministic NumPy-reference DPO for fast real-subprocess tests."""

        from pip_workbenches.training.errors import TrainingCancelledError
        from pip_workbenches.training.methods.dpo.mlx_dpo import (
            run_reference_dpo_training,
        )

        ctx = _build_dpo_context(
            params,
            resolved_model_path=resolve_local_model_path(
                str((params.get("config") or {}).get("base_model") or ""),
                search_dirs=self._search_dirs,
            ),
        )

        def _update_mem(active_b: int, peak_b: int) -> None:
            self._active_bytes = active_b
            self._peak_bytes = max(self._peak_bytes, peak_b)
            self._cache_bytes = active_b // 8

        try:
            return run_reference_dpo_training(
                ctx,
                cancel_event=cancel_event,
                pause_event=pause_event,
                emit=emit,
                on_memory_update=_update_mem,
            )
        except TrainingCancelledError as exc:
            raise _StreamCancelledError(str(exc)) from exc
        except _WorkerBackendError:
            raise
        except Exception as exc:
            raise _WorkerBackendError(
                "dpo_training_failed",
                f"{type(exc).__name__}: {exc}",
            ) from exc


    def train_grpo(
        self,
        params: dict[str, Any],
        cancel_event: threading.Event,
        pause_event: threading.Event,
        emit: Callable[[str, dict[str, Any]], None],
    ) -> dict[str, Any]:
        raise _WorkerBackendError("unsupported", "Fake GRPO training is not implemented")


# MARK: - Worker server (subprocess side)


RpcHandler = Callable[[str, dict[str, Any], threading.Event], None]
_ComputeJob = tuple[str, str, dict[str, Any], threading.Event]


class MlxWorkerServer:
    """Framed JSON-lines RPC server executed inside the MLX child process.

    Control RPCs (``ping``, ``cancel``, ``memory_stats``, ``discover_local_models``,
    ``shutdown``) run immediately on the reader loop. Heavy compute RPCs
    (``load_model``, ``unload_model``, ``stream_chat``) run on a dedicated
    compute thread so ``cancel`` interrupts generation without waiting.
    Future phases can register additional methods via :meth:`register_method`.
    """

    def __init__(
        self,
        backend: WorkerBackend,
        *,
        in_stream: IO[bytes],
        out_stream: IO[bytes],
        search_dirs: Sequence[Path | str] | None = None,
    ) -> None:
        self._backend = backend
        self._in = in_stream
        self._out = out_stream
        self._search_dirs = list(search_dirs) if search_dirs is not None else None
        self._write_lock = threading.Lock()
        self._stop = threading.Event()
        self._compute_queue: queue.Queue[_ComputeJob | None] = queue.Queue()
        self._active_lock = threading.Lock()
        self._active_cancels: dict[str, threading.Event] = {}
        self._active_pauses: dict[str, threading.Event] = {}
        self._extra_compute_handlers: dict[str, RpcHandler] = {}
        self.register_method("train_lora", self._handle_train_lora)
        self.register_method("train_dpo", self._handle_train_dpo)
        self.register_method("train_grpo", self._handle_train_grpo)
        self.register_method("decoder_trace", self._handle_decoder_trace)
        for rpc_name, operation in INTERNALS_RPC_METHODS.items():
            self.register_method(rpc_name, self._make_internals_handler(operation))

    def register_method(self, name: str, handler: RpcHandler) -> None:
        """Register an extensible compute RPC method (for Phase 2-4 Labs jobs)."""

        self._extra_compute_handlers[name] = handler

    def _send(self, frame: Mapping[str, Any]) -> None:
        with self._write_lock:
            write_frame(self._out, frame)

    def _send_result(self, req_id: str, result: Mapping[str, Any]) -> None:
        self._send({"id": req_id, "type": "result", "result": dict(result)})

    def _send_error(
        self,
        req_id: str,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self._send(
            {
                "id": req_id,
                "type": "error",
                "error": {
                    "code": code,
                    "message": message,
                    "details": dict(details or {}),
                },
            }
        )

    def _cancel_request(self, target_id: str | None) -> bool:
        with self._active_lock:
            if target_id is None:
                cancelled_any = False
                for active_event in self._active_cancels.values():
                    active_event.set()
                    cancelled_any = True
                return cancelled_any
            target_event = self._active_cancels.get(target_id)
            if target_event is None:
                return False
            target_event.set()
            return True

    def _pause_request(self, target_id: str | None) -> bool:
        with self._active_lock:
            if target_id is None:
                paused_any = False
                for active_event in self._active_pauses.values():
                    active_event.set()
                    paused_any = True
                return paused_any
            target_event = self._active_pauses.get(target_id)
            if target_event is None:
                return False
            target_event.set()
            return True

    def _handle_train_lora(
        self, req_id: str, params: dict[str, Any], cancel_event: threading.Event
    ) -> None:
        with self._active_lock:
            pause_event = self._active_pauses.get(req_id) or threading.Event()
        summary = self._backend.train_lora(
            params, cancel_event, pause_event, self._make_emitter(req_id)
        )
        self._send({"id": req_id, "type": "done", "result": summary})

    def _handle_train_dpo(
        self, req_id: str, params: dict[str, Any], cancel_event: threading.Event
    ) -> None:
        with self._active_lock:
            pause_event = self._active_pauses.get(req_id) or threading.Event()
        summary = self._backend.train_dpo(
            params, cancel_event, pause_event, self._make_emitter(req_id)
        )
        self._send({"id": req_id, "type": "done", "result": summary})

    def _handle_train_grpo(
        self, req_id: str, params: dict[str, Any], cancel_event: threading.Event
    ) -> None:
        with self._active_lock:
            pause_event = self._active_pauses.get(req_id) or threading.Event()
        summary = self._backend.train_grpo(
            params, cancel_event, pause_event, self._make_emitter(req_id)
        )
        self._send({"id": req_id, "type": "done", "result": summary})

    def _handle_decoder_trace(
        self, req_id: str, params: dict[str, Any], cancel_event: threading.Event
    ) -> None:
        self._send_result(req_id, self._backend.decoder_trace(params, cancel_event))

    def _make_internals_handler(self, operation: str) -> RpcHandler:
        def _handle(req_id: str, params: dict[str, Any], cancel_event: threading.Event) -> None:
            self._send_result(
                req_id, self._backend.internals_probe(operation, params, cancel_event)
            )

        return _handle

    def stop(self) -> None:
        self._stop.set()
        self._cancel_request(None)
        self._compute_queue.put(None)

    def serve(self) -> int:
        compute_thread = threading.Thread(
            target=self._compute_loop,
            name="pip-mlx-compute",
            daemon=True,
        )
        compute_thread.start()

        self._send(
            {
                "id": "__ready__",
                "type": "ready",
                "result": {
                    "status": "ok",
                    "pid": os.getpid(),
                    **self._backend.capabilities(),
                },
            }
        )

        try:
            while not self._stop.is_set():
                try:
                    frame = read_frame(self._in)
                except ProviderProtocolError as exc:
                    self._send_error("__protocol__", "protocol_error", str(exc))
                    break
                if frame is None:
                    break
                self._dispatch(frame)
        finally:
            self.stop()
            compute_thread.join(timeout=2.0)
            with contextlib.suppress(Exception):
                self._backend.unload_model()
        return 0

    def _dispatch(self, frame: dict[str, Any]) -> None:
        req_id = str(frame.get("id") or uuid.uuid4().hex)
        method = str(frame.get("method") or "")
        params = frame.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            self._send_error(req_id, "invalid_request", "params must be a JSON object")
            return

        if method == "ping":
            self._send_result(
                req_id,
                {"status": "ok", "pid": os.getpid(), **self._backend.capabilities()},
            )
            return
        if method == "memory_stats":
            self._send_result(req_id, self._backend.memory_stats())
            return
        if method == "discover_local_models":
            raw_dirs = params.get("search_dirs")
            dirs = raw_dirs if isinstance(raw_dirs, list) else self._search_dirs
            models = discover_local_mlx_models(search_dirs=dirs)
            self._send_result(req_id, {"models": [m.to_dict() for m in models]})
            return
        if method == "cancel":
            target = params.get("request_id")
            target_id = str(target) if isinstance(target, str) and target else None
            cancelled = self._cancel_request(target_id)
            self._send_result(req_id, {"cancelled": cancelled, "request_id": target})
            return
        if method == "pause":
            target = params.get("request_id")
            target_id = str(target) if isinstance(target, str) and target else None
            paused = self._pause_request(target_id)
            self._send_result(req_id, {"paused": paused, "request_id": target})
            return
        if method == "shutdown":
            self._send_result(req_id, {"status": "shutting_down"})
            self.stop()
            return

        compute_methods = {
            "load_model",
            "unload_model",
            "attach_adapter",
            "detach_adapter",
            "set_adapter_scale",
            "fuse_adapter",
            "stream_chat",
        }
        if method in compute_methods or method in self._extra_compute_handlers:
            cancel_event = threading.Event()
            pause_event = threading.Event()
            with self._active_lock:
                self._active_cancels[req_id] = cancel_event
                self._active_pauses[req_id] = pause_event
            self._compute_queue.put((req_id, method, params, cancel_event))
            return

        self._send_error(req_id, "unknown_method", f"Unknown MLX worker method: {method!r}")

    def _make_emitter(self, req_id: str) -> Callable[[str, dict[str, Any]], None]:
        def _emit(event_name: str, data: dict[str, Any]) -> None:
            self._send(
                {
                    "id": req_id,
                    "type": "event",
                    "event": event_name,
                    "data": data,
                }
            )

        return _emit

    def _compute_loop(self) -> None:
        while True:
            item = self._compute_queue.get()
            if item is None:
                return
            req_id, method, params, cancel_event = item
            try:
                if method == "load_model":
                    result = self._backend.load_model(
                        str(params.get("model_id", "")),
                        adapter_path=(
                            str(params["adapter_path"])
                            if isinstance(params.get("adapter_path"), str)
                            and params.get("adapter_path")
                            else None
                        ),
                        adapter_scale=float(params.get("adapter_scale", 1.0)),
                        trust_remote_code=bool(params.get("trust_remote_code", False)),
                        extra_options=(
                            params.get("extra_options")
                            if isinstance(params.get("extra_options"), dict)
                            else None
                        ),
                    )
                    self._send_result(req_id, result)
                elif method == "unload_model":
                    result = self._backend.unload_model()
                    self._send_result(req_id, result)
                elif method == "attach_adapter":
                    result = self._backend.attach_adapter(
                        str(params.get("adapter_path", "")),
                        scale=float(params.get("scale", 1.0)),
                    )
                    self._send_result(req_id, result)
                elif method == "detach_adapter":
                    result = self._backend.detach_adapter()
                    self._send_result(req_id, result)
                elif method == "set_adapter_scale":
                    result = self._backend.set_adapter_scale(
                        float(params.get("scale", 1.0))
                    )
                    self._send_result(req_id, result)
                elif method == "fuse_adapter":
                    result = self._backend.fuse_adapter(
                        base_model=str(params.get("base_model", "")),
                        adapter_path=str(params.get("adapter_path", "")),
                        output_dir=str(params.get("output_dir", "")),
                        scale=float(params.get("scale", 1.0)),
                        dequantize=bool(params.get("dequantize", False)),
                        trust_remote_code=bool(params.get("trust_remote_code", False)),
                        overwrite=bool(params.get("overwrite", False)),
                    )
                    self._send_result(req_id, result)
                elif method == "stream_chat":
                    summary = self._backend.stream_chat(
                        params, cancel_event, self._make_emitter(req_id)
                    )
                    self._send({"id": req_id, "type": "done", "result": summary})
                else:
                    handler = self._extra_compute_handlers[method]
                    handler(req_id, params, cancel_event)
            except _StreamCancelledError as exc:
                self._send({"id": req_id, "type": "cancelled", "reason": str(exc) or "cancelled"})
            except _WorkerBackendError as exc:
                self._send_error(req_id, exc.code, exc.message, details=exc.details)
            except Exception as exc:
                self._send_error(req_id, "worker_error", f"{type(exc).__name__}: {exc}")
            finally:
                with self._active_lock:
                    self._active_cancels.pop(req_id, None)
                    self._active_pauses.pop(req_id, None)


# MARK: - Client (parent process side)


@dataclass(frozen=True)
class MlxStreamEvent:
    """One event yielded by :meth:`MlxWorkerClient.stream_chat` / ``stream_rpc``."""

    kind: str  # "delta" | "reasoning" | "tool_call" | "done" | custom event name
    data: dict[str, Any] = field(default_factory=dict)


class _WorkerClosedSentinel:
    def __init__(self, reason: str) -> None:
        self.reason = reason


class MlxWorkerClient:
    """Lifecycle manager and framed RPC client for the MLX worker subprocess.

    Automatically spawns the child process on first use, routes concurrent RPC
    responses via a dedicated reader thread, guarantees sub-500 ms cancellation
    (cooperative ``cancel`` RPC with automatic ``SIGTERM``/``SIGKILL`` fallback),
    and recovers transparently on the next request after worker death.
    """

    def __init__(
        self,
        *,
        python_executable: str | None = None,
        backend: str = "mlx",
        search_dirs: Sequence[Path | str] | None = None,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        rpc_timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        cancel_grace_s: float = DEFAULT_CANCEL_GRACE_S,
        term_grace_s: float = DEFAULT_TERM_GRACE_S,
    ) -> None:
        self._python = python_executable or sys.executable
        self._backend = backend
        self._search_dirs = (
            [str(Path(p).expanduser()) for p in search_dirs]
            if search_dirs is not None
            else None
        )
        self._startup_timeout_s = startup_timeout_s
        self._rpc_timeout_s = rpc_timeout_s
        self._cancel_grace_s = cancel_grace_s
        self._term_grace_s = term_grace_s

        self._lifecycle_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, queue.Queue[dict[str, Any] | _WorkerClosedSentinel]] = {}

        self._process: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._ready_info: dict[str, Any] = {}

    @property
    def is_alive(self) -> bool:
        with self._lifecycle_lock:
            return self._process is not None and self._process.poll() is None

    @property
    def pid(self) -> int | None:
        with self._lifecycle_lock:
            if self._process is None or self._process.poll() is not None:
                return None
            return self._process.pid

    @property
    def ready_info(self) -> dict[str, Any]:
        return dict(self._ready_info)

    def __enter__(self) -> MlxWorkerClient:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def start(self) -> dict[str, Any]:
        """Ensure the MLX worker subprocess is running and ready."""

        with self._lifecycle_lock:
            if self._process is not None and self._process.poll() is None:
                return dict(self._ready_info)
            self._cleanup_dead_locked()

            cmd = [self._python, "-m", "pip_chat.mlx_worker", "--backend", self._backend]
            if self._search_dirs is not None:
                for directory in self._search_dirs:
                    cmd.extend(["--search-dir", directory])

            env = dict(os.environ)
            engine_dir = str(Path(__file__).resolve().parent.parent)
            existing_pp = env.get("PYTHONPATH", "")
            if engine_dir not in existing_pp.split(os.pathsep):
                env["PYTHONPATH"] = (
                    f"{engine_dir}{os.pathsep}{existing_pp}" if existing_pp else engine_dir
                )
            env.setdefault("PYTHONUNBUFFERED", "1")

            ready_queue: queue.Queue[dict[str, Any] | _WorkerClosedSentinel] = queue.Queue()
            with self._pending_lock:
                self._pending["__ready__"] = ready_queue

            self._stderr_tail = []
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    start_new_session=True,
                )
            except OSError as exc:
                with self._pending_lock:
                    self._pending.pop("__ready__", None)
                raise ProviderUnavailableError(
                    f"mlx_local failed to spawn worker subprocess: {exc}"
                ) from exc

            self._process = proc
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                name="pip-mlx-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
            self._reader_thread = threading.Thread(
                target=self._read_loop,
                args=(proc,),
                name="pip-mlx-reader",
                daemon=True,
            )
            self._reader_thread.start()

            try:
                first = ready_queue.get(timeout=self._startup_timeout_s)
            except queue.Empty:
                self.kill()
                raise ProviderUnavailableError(
                    f"mlx_local worker timed out during startup ({self._startup_timeout_s}s)"
                ) from None
            finally:
                with self._pending_lock:
                    self._pending.pop("__ready__", None)

            if isinstance(first, _WorkerClosedSentinel):
                self._cleanup_dead_locked()
                raise ProviderUnavailableError(
                    f"mlx_local worker exited during startup: {first.reason}"
                )
            if first.get("type") != "ready":
                self.kill()
                raise ProviderProtocolError(
                    f"Unexpected MLX worker startup frame: {first.get('type')!r}"
                )
            self._ready_info = dict(first.get("result") or {})
            return dict(self._ready_info)

    def close(self) -> None:
        """Gracefully shut down the worker subprocess, falling back to SIGTERM/SIGKILL."""

        with self._lifecycle_lock:
            proc = self._process
            if proc is None:
                return
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    self._send_raw({"id": uuid.uuid4().hex, "method": "shutdown", "params": {}})
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self._terminate_process(proc)
            self._cleanup_dead_locked()

    def kill(self) -> None:
        """Immediately terminate the worker process group (SIGTERM -> SIGKILL)."""

        with self._lifecycle_lock:
            proc = self._process
            if proc is None:
                return
            self._terminate_process(proc)
            self._cleanup_dead_locked()

    def _terminate_process(self, proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=self._term_grace_s)
            return
        except subprocess.TimeoutExpired:
            pass
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=1.0)

    def _cleanup_dead_locked(self) -> None:
        proc = self._process
        self._process = None
        if proc is not None:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
            if proc.poll() is None:
                self._terminate_process(proc)
            else:
                with contextlib.suppress(OSError):
                    proc.wait(timeout=0.5)
        self._fail_all_pending("worker stopped")

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        try:
            for raw in stderr:
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail.append(line)
                    if len(self._stderr_tail) > 40:
                        self._stderr_tail = self._stderr_tail[-40:]
        except OSError:
            pass

    def _read_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stdout = proc.stdout
        if stdout is None:
            self._fail_all_pending("worker stdout closed")
            return
        reason = "worker exited"
        try:
            while True:
                frame = read_frame(stdout)
                if frame is None:
                    code = proc.poll()
                    tail = "; ".join(self._stderr_tail[-3:])
                    reason = (
                        f"worker exited (code={code})"
                        + (f": {tail}" if tail else "")
                    )
                    break
                req_id = str(frame.get("id", ""))
                with self._pending_lock:
                    target = self._pending.get(req_id)
                if target is not None:
                    target.put(frame)
        except Exception as exc:
            reason = f"worker stream error: {exc}"
        finally:
            self._fail_all_pending(reason)

    def _fail_all_pending(self, reason: str) -> None:
        sentinel = _WorkerClosedSentinel(reason)
        with self._pending_lock:
            queues = list(self._pending.values())
        for q in queues:
            q.put(sentinel)

    def _send_raw(self, payload: Mapping[str, Any]) -> None:
        with self._write_lock:
            proc = self._process
            if proc is None or proc.poll() is not None or proc.stdin is None:
                raise ProviderUnavailableError("mlx_local worker is not running")
            try:
                write_frame(proc.stdin, payload)
            except (BrokenPipeError, OSError) as exc:
                raise ProviderUnavailableError(f"mlx_local worker pipe closed: {exc}") from exc

    # MARK: - Generic RPC methods

    def call(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Invoke a single-response RPC method on the worker."""

        self.start()
        req_id = uuid.uuid4().hex
        response_queue: queue.Queue[dict[str, Any] | _WorkerClosedSentinel] = queue.Queue()
        with self._pending_lock:
            self._pending[req_id] = response_queue
        try:
            self._send_raw({"id": req_id, "method": method, "params": dict(params or {})})
            try:
                frame = response_queue.get(
                    timeout=self._rpc_timeout_s if timeout_s is None else timeout_s
                )
            except queue.Empty:
                raise ProviderUnavailableError(
                    f"mlx_local worker RPC {method!r} timed out"
                ) from None
            if isinstance(frame, _WorkerClosedSentinel):
                with self._lifecycle_lock:
                    self._cleanup_dead_locked()
                raise ProviderUnavailableError(f"mlx_local {frame.reason}")
            frame_type = frame.get("type")
            if frame_type == "result":
                result = frame.get("result")
                return dict(result) if isinstance(result, dict) else {}
            if frame_type == "error":
                raise self._error_from_frame(frame)
            raise ProviderProtocolError(f"Unexpected MLX worker response type: {frame_type!r}")
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

    def stream_rpc(
        self,
        method: str,
        params: Mapping[str, Any] | None = None,
        *,
        cancel: threading.Event | None = None,
        pause: threading.Event | None = None,
        cancel_grace_s: float | None = None,
    ) -> Iterator[MlxStreamEvent]:
        """Invoke a streaming RPC method with fast cancellation and optional cooperative pause."""

        cancel_flag = cancel if cancel is not None else threading.Event()
        pause_flag = pause if pause is not None else threading.Event()
        effective_cancel_grace = (
            self._cancel_grace_s if cancel_grace_s is None else max(0.05, float(cancel_grace_s))
        )
        if cancel_flag.is_set():
            raise RunCancelled("cancelled before MLX stream started")

        self.start()
        req_id = uuid.uuid4().hex
        response_queue: queue.Queue[dict[str, Any] | _WorkerClosedSentinel] = queue.Queue()
        stream_done = threading.Event()
        with self._pending_lock:
            self._pending[req_id] = response_queue

        def _watch_control() -> None:
            pause_sent = False
            while not stream_done.is_set():
                if cancel_flag.is_set():
                    if stream_done.is_set():
                        return
                    with contextlib.suppress(Exception):
                        self._send_raw(
                            {
                                "id": uuid.uuid4().hex,
                                "method": "cancel",
                                "params": {"request_id": req_id},
                            }
                        )
                    # Escalate to hard kill if cooperative cancel does not complete in time.
                    if not stream_done.wait(effective_cancel_grace):
                        self.kill()
                    return
                if not pause_sent and pause_flag.is_set():
                    pause_sent = True
                    with contextlib.suppress(Exception):
                        self._send_raw(
                            {
                                "id": uuid.uuid4().hex,
                                "method": "pause",
                                "params": {"request_id": req_id},
                            }
                        )
                cancel_flag.wait(0.02)

        watcher = threading.Thread(
            target=_watch_control,
            name=f"pip-mlx-cancel-{req_id[:8]}",
            daemon=True,
        )
        watcher.start()

        try:
            self._send_raw({"id": req_id, "method": method, "params": dict(params or {})})
            wait_limit = effective_cancel_grace + self._term_grace_s
            while True:
                if cancel_flag.is_set():
                    try:
                        frame = response_queue.get(timeout=wait_limit)
                    except queue.Empty:
                        self.kill()
                        raise RunCancelled("cancelled while streaming") from None
                    if isinstance(frame, _WorkerClosedSentinel) or frame.get("type") == "cancelled":
                        raise RunCancelled("cancelled while streaming")
                    if frame.get("type") in {"done", "error"}:
                        raise RunCancelled("cancelled while streaming")
                    continue

                try:
                    frame = response_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                if isinstance(frame, _WorkerClosedSentinel):
                    with self._lifecycle_lock:
                        self._cleanup_dead_locked()
                    if cancel_flag.is_set():
                        raise RunCancelled("cancelled while streaming")
                    raise ProviderUnavailableError(f"mlx_local {frame.reason}")

                frame_type = frame.get("type")
                if frame_type == "event":
                    if cancel_flag.is_set():
                        raise RunCancelled("cancelled while streaming")
                    event_name = str(frame.get("event") or "delta")
                    data = frame.get("data")
                    yield MlxStreamEvent(
                        kind=event_name,
                        data=dict(data) if isinstance(data, dict) else {},
                    )
                elif frame_type == "done":
                    result = frame.get("result")
                    yield MlxStreamEvent(
                        kind="done",
                        data=dict(result) if isinstance(result, dict) else {},
                    )
                    return
                elif frame_type == "cancelled":
                    raise RunCancelled(str(frame.get("reason") or "cancelled"))
                elif frame_type == "error":
                    if cancel_flag.is_set():
                        raise RunCancelled("cancelled while streaming")
                    raise self._error_from_frame(frame)
                else:
                    raise ProviderProtocolError(
                        f"Unexpected MLX worker stream frame type: {frame_type!r}"
                    )
        finally:
            stream_done.set()
            with self._pending_lock:
                self._pending.pop(req_id, None)
            watcher.join(timeout=0.5)

    def _error_from_frame(self, frame: Mapping[str, Any]) -> ProviderError:
        err = frame.get("error")
        if not isinstance(err, dict):
            return ProviderError("mlx_local worker reported an unknown error")
        code = str(err.get("code") or "provider_error")
        message = str(err.get("message") or "mlx_local worker error")
        raw_details = err.get("details")
        details = raw_details if isinstance(raw_details, dict) else None
        if code in {"mlx_unavailable", "missing_weights", "missing_adapter", "load_failed"}:
            return ProviderUnavailableError(message, code=code, details=details)
        return ProviderError(message, code=code, details=details)

    # MARK: - Typed convenience RPCs

    def ping(self) -> dict[str, Any]:
        return self.call("ping", timeout_s=5.0)

    def memory_stats(self) -> MlxMemorySnapshot:
        """Query live Metal memory statistics from the running worker (no spawn if idle)."""

        if not self.is_alive:
            return MlxMemorySnapshot(available=False)
        data = self.call("memory_stats", timeout_s=5.0)
        return MlxMemorySnapshot(
            active_bytes=max(0, int(data.get("active_bytes", 0))),
            peak_bytes=max(0, int(data.get("peak_bytes", 0))),
            cache_bytes=max(0, int(data.get("cache_bytes", 0))),
            loaded_model_id=(
                str(data["loaded_model_id"])
                if isinstance(data.get("loaded_model_id"), str)
                else None
            ),
            available=bool(data.get("available", False)),
        )

    def discover_local_models(
        self, search_dirs: Sequence[Path | str] | None = None
    ) -> list[LocalMlxModel]:
        params: dict[str, Any] = {}
        if search_dirs is not None:
            params["search_dirs"] = [str(Path(p).expanduser()) for p in search_dirs]
        data = self.call("discover_local_models", params, timeout_s=15.0)
        raw = data.get("models")
        if not isinstance(raw, list):
            return []
        return [LocalMlxModel.from_dict(item) for item in raw if isinstance(item, dict)]

    def load_model(
        self,
        model_id: str,
        *,
        adapter_path: str | None = None,
        adapter_scale: float = 1.0,
        trust_remote_code: bool = False,
        extra_options: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "load_model",
            {
                "model_id": model_id,
                "adapter_path": adapter_path,
                "adapter_scale": adapter_scale,
                "trust_remote_code": trust_remote_code,
                "extra_options": dict(extra_options or {}),
            },
            timeout_s=timeout_s,
        )

    def unload_model(self) -> dict[str, Any]:
        if not self.is_alive:
            return {
                "unloaded": False,
                "previous_model_id": None,
                "memory": MlxMemorySnapshot(available=False).to_dict(),
            }
        return self.call("unload_model", timeout_s=15.0)

    def attach_adapter(
        self,
        adapter_path: str,
        *,
        scale: float = 1.0,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "attach_adapter",
            {"adapter_path": adapter_path, "scale": float(scale)},
            timeout_s=timeout_s or 30.0,
        )

    def detach_adapter(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        if not self.is_alive:
            return {
                "detached": True,
                "previous_adapter_path": None,
                "unwrapped_layers": 0,
                "model_id": None,
                "adapter_path": None,
                "adapter_scale": 1.0,
                "base_reloaded": False,
            }
        return self.call("detach_adapter", timeout_s=timeout_s or 15.0)

    def set_adapter_scale(
        self,
        scale: float,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "set_adapter_scale",
            {"scale": float(scale)},
            timeout_s=timeout_s or 15.0,
        )

    def fuse_adapter(
        self,
        *,
        base_model: str,
        adapter_path: str,
        output_dir: str,
        scale: float = 1.0,
        dequantize: bool = False,
        trust_remote_code: bool = False,
        overwrite: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "fuse_adapter",
            {
                "base_model": base_model,
                "adapter_path": adapter_path,
                "output_dir": output_dir,
                "scale": float(scale),
                "dequantize": bool(dequantize),
                "trust_remote_code": bool(trust_remote_code),
                "overwrite": bool(overwrite),
            },
            timeout_s=timeout_s or 600.0,
        )

    def cancel(self, request_id: str | None = None) -> bool:
        if not self.is_alive:
            return False
        data = self.call("cancel", {"request_id": request_id}, timeout_s=5.0)
        return bool(data.get("cancelled", False))

    def stream_chat(
        self,
        *,
        model_id: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
        temperature: float = 0.7,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        reasoning_effort: str = "off",
        adapter_path: str | None = None,
        adapter_scale: float | None = None,
        stop_sequences: Sequence[str] = (),
        extra_options: Mapping[str, Any] | None = None,
        cancel: threading.Event | None = None,
    ) -> Iterator[MlxStreamEvent]:
        params: dict[str, Any] = {
            "model_id": model_id,
            "messages": [dict(m) for m in messages],
            "tools": [dict(t) for t in tools],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "stop_sequences": list(stop_sequences),
        }
        if adapter_path is not None:
            params["adapter_path"] = adapter_path
        if adapter_scale is not None:
            params["adapter_scale"] = adapter_scale
        if extra_options:
            params["extra_options"] = dict(extra_options)
        yield from self.stream_rpc("stream_chat", params, cancel=cancel)

    def decoder_trace(
        self,
        request: Mapping[str, Any],
        *,
        model_id: str | None = None,
        adapter_path: str | None = None,
        adapter_scale: float | None = None,
        extra_options: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run one decoder trace (P3·1) on the worker and return the trace payload."""

        params: dict[str, Any] = {"request": dict(request)}
        if model_id is not None:
            params["model_id"] = model_id
        if adapter_path is not None:
            params["adapter_path"] = adapter_path
        if adapter_scale is not None:
            params["adapter_scale"] = float(adapter_scale)
        if extra_options:
            params["extra_options"] = dict(extra_options)
        return self.call("decoder_trace", params, timeout_s=timeout_s or 900.0)

    def internals_probe(
        self,
        operation: str,
        request: Mapping[str, Any],
        *,
        model_id: str | None = None,
        adapter_path: str | None = None,
        adapter_scale: float | None = None,
        extra_options: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Run one white-box internals probe (P3·2) on the worker and return its payload."""

        rpc_name = next(
            (name for name, op in INTERNALS_RPC_METHODS.items() if op == operation), None
        )
        if rpc_name is None:
            raise ProviderProtocolError(f"unknown internals operation: {operation!r}")
        params: dict[str, Any] = {"request": dict(request)}
        if model_id is not None:
            params["model_id"] = model_id
        if adapter_path is not None:
            params["adapter_path"] = adapter_path
        if adapter_scale is not None:
            params["adapter_scale"] = float(adapter_scale)
        if extra_options:
            params["extra_options"] = dict(extra_options)
        return self.call(rpc_name, params, timeout_s=timeout_s or 900.0)

    def pause(self, request_id: str | None = None) -> bool:
        if not self.is_alive:
            return False
        data = self.call("pause", {"request_id": request_id}, timeout_s=5.0)
        return bool(data.get("paused", False))

    def train_lora(
        self,
        params: Mapping[str, Any],
        *,
        cancel: threading.Event | None = None,
        pause: threading.Event | None = None,
        cancel_grace_s: float = 1.2,
    ) -> Iterator[MlxStreamEvent]:
        yield from self.stream_rpc(
            "train_lora",
            dict(params),
            cancel=cancel,
            pause=pause,
            cancel_grace_s=cancel_grace_s,
        )

    def train_dpo(
        self,
        params: Mapping[str, Any],
        *,
        cancel: threading.Event | None = None,
        pause: threading.Event | None = None,
        cancel_grace_s: float = 1.2,
    ) -> Iterator[MlxStreamEvent]:
        """Stream P4·1 DPO preference-training events from the worker."""

        yield from self.stream_rpc(
            "train_dpo",
            dict(params),
            cancel=cancel,
            pause=pause,
            cancel_grace_s=cancel_grace_s,
        )

    def train_grpo(
        self,
        params: Mapping[str, Any],
        *,
        cancel: threading.Event | None = None,
        pause: threading.Event | None = None,
    ) -> Iterator[MlxStreamEvent]:
        # A cancelled verifier must first tear down its isolated container.
        yield from self.stream_rpc(
            "train_grpo", dict(params), cancel=cancel, pause=pause, cancel_grace_s=10.0
        )


# MARK: - CLI entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pip_chat.mlx_worker",
        description="Pip crash-isolated MLX inference/training worker subprocess.",
    )
    parser.add_argument(
        "--backend",
        choices=("mlx", "fake"),
        default="mlx",
        help="Execution backend ('mlx' for real Apple Silicon MLX, 'fake' for tests).",
    )
    parser.add_argument(
        "--search-dir",
        action="append",
        default=None,
        help="Additional local model discovery root (repeatable).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Isolate protocol output from stray stdout writes by third-party libraries.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "wb", buffering=0)
    proto_in = sys.stdin.buffer

    backend: WorkerBackend
    if args.backend == "fake":
        backend = FakeMlxBackend(search_dirs=args.search_dir)
    else:
        backend = RealMlxBackend(search_dirs=args.search_dir)

    server = MlxWorkerServer(
        backend,
        in_stream=proto_in,
        out_stream=proto_out,
        search_dirs=args.search_dir,
    )

    def _handle_signal(signum: int, frame: object) -> None:
        server.stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        return server.serve()
    finally:
        with contextlib.suppress(OSError):
            proto_out.close()


if __name__ == "__main__":
    raise SystemExit(main())
