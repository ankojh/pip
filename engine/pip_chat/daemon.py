"""Authenticated loopback HTTP + SSE daemon for the Pip agentic chat runtime.

The macOS app spawns ``python -m pip_chat.daemon``, reads one readiness line from
stdout, and then talks to it over ``127.0.0.1`` with a per-launch random token:

    PIP_CHAT_READY {"port": 51234, "token": "...", "db_path": "...", ...}

Only loopback addresses can be bound. Every endpoint except ``GET /healthz``
requires ``X-Pip-Token`` or ``Authorization: Bearer <token>``. The server is
threaded so ``POST /runs/{id}/approve``, ``POST /runs/{id}/cancel``, and
``POST /v1/labs/jobs/{id}/cancel`` work while an SSE stream is still open. API
keys arrive per request in ``X-Pip-Api-Key`` and are never stored or logged.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from pip_chat.agent_loop import ChatAgentLoop
from pip_chat.context import (
    ContextWindowCache,
    build_context_preview,
    history_messages,
    mlx_memory_info,
)
from pip_chat.contracts import (
    DEFAULT_BASE_URLS,
    ENGINE_VERSION,
    AgentEvent,
    ApprovalDecision,
    ApprovalRequest,
    CancelledEvent,
    ChatMessage,
    ChatRole,
    ContextWindowInfo,
    ErrorEvent,
    ForkRequest,
    ModelMemoryInfo,
    ProviderConfig,
    ProviderPreset,
    RagCitation,
    RagRetrievedEvent,
    RagTurnMeta,
    ReasoningProvenance,
    RunStartedEvent,
    RuntimeConfig,
    SendMessageRequest,
    ThreadContextPreview,
    ThreadCreateRequest,
    ThreadPatchRequest,
    ThreadRagConfig,
    ToolCall,
    ToolCallRecord,
    ToolCallStartedEvent,
    ToolPolicy,
    ToolPolicyUpdateRequest,
    ToolResultEvent,
    ToolRiskLevel,
    TurnCompletedEvent,
    TurnContextPatchRequest,
    TurnMetrics,
    TurnRecord,
    TurnStatus,
    event_to_json,
    is_loopback_host,
)
from pip_chat.errors import (
    ChatError,
    DaemonError,
    ProviderError,
    ProviderUnavailableError,
    RunCancelled,
    StoreError,
)
from pip_chat.jobs import LabJobContext, LabJobRegistry, LabJobStatus
from pip_chat.memory_lease import (
    DEFAULT_OLLAMA_BASE_URL,
    MemoryLeaseManager,
    MemoryLeaseRecord,
    MemoryPressureError,
    estimate_model_bytes,
    measure_checkpoint_weight_bytes,
    normalize_ollama_root,
)
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    default_model_search_dirs,
    default_pip_models_dir,
    discover_local_mlx_models,
    mlx_runtime_available,
    resolve_local_model_path,
)
from pip_chat.providers import create_chat_provider, discover_models
from pip_chat.rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_RRF_ALPHA,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    ChunkStrategy,
    Embedder,
    EmbedderError,
    EmbedderModelNotFoundError,
    EmbedderUnavailableError,
    HybridRetriever,
    OllamaEmbedder,
    RagError,
    RagNotFoundError,
    RagPathError,
    RagStore,
    validate_local_path,
)
from pip_chat.store import (
    DEFAULT_THREAD_TITLE,
    ChatStore,
    derive_thread_title,
)
from pip_chat.tools import (
    ToolRegistry,
    WorkspaceSandbox,
    default_registry,
    describe_tools,
)
from pip_workbenches.comparison import (
    DEFAULT_PROFILE_NAME,
    ActiveProfileSnapshot,
    CompareRunRequest,
    ComparisonError,
    EvaluationStore,
    LessonRunner,
    LessonRunRequest,
    LiveCompareRunner,
    ProfilePromotionManager,
    PromoteProfileRequest,
    PromotionError,
    RollbackProfileRequest,
)
from pip_workbenches.training.errors import (
    DatasetCurationError,
    DatasetRedactionError,
    HeldOutLeakageError,
    TrainingError,
)
from pip_workbenches.training.firewall import SplitFirewall
from pip_workbenches.training.methods.dpo.mlx_dpo import (
    PREFERENCE_HELD_OUT_FILENAME,
    PREFERENCE_PAIRS_FILENAME,
    MlxDpoConfig,
    PreferenceCapture,
    PreferenceCaptureError,
    append_preference_pairs,
    default_preferences_dir,
    delete_preference_dataset,
    estimate_dpo_training_memory_bytes,
    get_preference_dataset_detail,
    list_preference_datasets,
    load_preference_captures_from_path,
    normalize_preference_capture,
    snapshot_preference_dataset,
)
from pip_workbenches.training.methods.grpo.local_verifiers import (
    VerifierUnavailableError,
)
from pip_workbenches.training.mlx_lora import (
    MlxLoraConfig,
    ThreadSelection,
    default_adapters_dir,
    default_datasets_dir,
    delete_lora_adapter,
    estimate_lora_training_memory_bytes,
    export_threads_to_sft_dataset,
    get_lora_adapter,
    get_sft_dataset,
    import_jsonl_dataset,
    list_eval_suites,
    list_lora_adapters,
    list_sft_datasets,
    register_eval_suite,
    validate_adapter_scale,
)

READY_PREFIX = "PIP_CHAT_READY "
TOKEN_HEADER = "X-Pip-Token"
API_KEY_HEADER = "X-Pip-Api-Key"
APPROVAL_TIMEOUT_S = 600.0
MAX_BODY_BYTES = 8 * 1024 * 1024

_PROVIDER_KIND_BY_PRESET: dict[ProviderPreset, str] = {
    ProviderPreset.MLX_LOCAL: "mlx_local",
    ProviderPreset.LOCAL_OLLAMA: "ollama",
    ProviderPreset.LOCAL_LMSTUDIO: "lmstudio",
    ProviderPreset.LOCAL_CUSTOM: "custom_local",
    ProviderPreset.REMOTE_OPENAI_COMPATIBLE: "remote",
}


class _AdapterConflictError(TrainingError):
    """Raised when an adapter mutation conflicts with active runtime state (HTTP 409)."""

    code = "adapter_active"


class _DecoderUnavailableError(ChatError):
    """The live MLX decoder trace cannot run on this host (HTTP 503)."""

    code = "mlx_unavailable"


_DECODER_CLIENT_ERROR_CODES = frozenset(
    {"unsupported_grammar", "decoder_config_error", "invalid_request"}
)
_DECODER_UNAVAILABLE_CODES = frozenset(
    {"mlx_unavailable", "missing_weights", "missing_adapter", "load_failed"}
)

# P3·2 white-box internals: URL segment -> ``mlx_whitebox`` operation.
_INTERNALS_ROUTES: dict[str, str] = {
    "tokenize": "tokenize",
    "logit-lens": "logit_lens",
    "steer": "steer",
    "saliency": "saliency",
}
_INTERNALS_STATUS_BY_CODE: dict[str, int] = {
    "invalid_request": 400,
    "sequence_too_long": 400,
    "blackbox_provider": 409,
    "unsupported_architecture": 422,
    "gradient_unsupported": 422,
    "mlx_unavailable": 503,
    "missing_weights": 503,
    "missing_adapter": 503,
    "load_failed": 503,
    "provider_unavailable": 503,
    "cancelled": 409,
}
# Saliency keeps the backward graph for every block; budget activations on top of weights.
_SALIENCY_ACTIVATION_BYTES = 2 * 1024**3


class _InternalsProbeError(ChatError):
    """A white-box internals request cannot run as asked (status from the code)."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.details = dict(details or {})


# MARK: - Active runs


class ActiveRun:
    """One in-flight chat turn and its approval / cancellation channels."""

    def __init__(self, *, run_id: str, thread_id: str, turn_id: str) -> None:
        self.run_id = run_id
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.cancel = threading.Event()
        self.finished = threading.Event()
        self.session_approvals: set[str] = set()
        self.approval_timeout_s = APPROVAL_TIMEOUT_S
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._decisions: dict[str, ApprovalDecision] = {}

    def resolve(self, call_id: str, decision: ApprovalDecision) -> None:
        with self._condition:
            self._decisions[call_id] = decision
            self._condition.notify_all()

    def abort(self) -> None:
        with self._condition:
            self.cancel.set()
            self._condition.notify_all()

    def request_approval(
        self, call: ToolCall, risk: ToolRiskLevel, metadata: dict[str, Any]
    ) -> ApprovalDecision:
        deadline = time.monotonic() + self.approval_timeout_s
        with self._condition:
            while True:
                if self.cancel.is_set():
                    return ApprovalDecision.DENY
                decision = self._decisions.pop(call.call_id, None)
                if decision is not None:
                    return decision
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ApprovalDecision.DENY
                self._condition.wait(min(0.1, remaining))

    @property
    def pending_approvals(self) -> int:
        with self._lock:
            return len(self._decisions)


# MARK: - Daemon


@dataclass
class _StreamState:
    """What the SSE writer learns while forwarding events for persistence."""

    content: str = ""
    reasoning: str = ""
    provenance: ReasoningProvenance = ReasoningProvenance.UNAVAILABLE
    metrics: TurnMetrics = field(default_factory=TurnMetrics)
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    risks: dict[str, ToolRiskLevel] = field(default_factory=dict)
    arguments: dict[str, dict[str, Any]] = field(default_factory=dict)
    rag_citations: list[RagCitation] = field(default_factory=list)
    rag_meta: RagTurnMeta | None = None
    completed: TurnCompletedEvent | None = None


class _IPv6ThreadingHTTPServer(ThreadingHTTPServer):
    """The same threaded loopback server, bound to the IPv6 loopback address."""

    address_family = socket.AF_INET6


def _server_class_for(host: str) -> type[ThreadingHTTPServer]:
    return _IPv6ThreadingHTTPServer if ":" in host else ThreadingHTTPServer


class ChatDaemon:
    """The loopback chat + Labs server: store, tools, providers, memory lease and jobs."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        db_path: Path | str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        token: str | None = None,
        store: ChatStore | None = None,
        discovery: Callable[..., list[str]] = discover_models,
        mlx_worker: MlxWorkerClient | None = None,
        memory_lease: MemoryLeaseManager | None = None,
        job_registry: LabJobRegistry | None = None,
        mlx_search_dirs: Sequence[Path | str] | None = None,
        mlx_installed_check: Callable[[], bool] | None = None,
        rag_db_path: Path | str | None = None,
        rag_store: RagStore | None = None,
        rag_embedder: Embedder | None = None,
        datasets_dir: Path | str | None = None,
        adapters_dir: Path | str | None = None,
        models_dir: Path | str | None = None,
        split_firewall: SplitFirewall | None = None,
        evaluations_dir: Path | str | None = None,
        profiles_dir: Path | str | None = None,
    ) -> None:
        if not is_loopback_host(host):
            raise DaemonError(f"refusing to bind a non-loopback address: {host}")
        self.host = host
        self._requested_port = port
        self.token = token or secrets.token_hex(32)
        self.store = store or ChatStore(db_path)
        self.store.recover_stale_streaming_turns()
        storage_path = Path(db_path).expanduser() if db_path is not None else (
            store.path if store is not None else None
        )
        self._started_at = time.monotonic()
        self._runs: dict[str, ActiveRun] = {}
        self._runs_lock = threading.Lock()
        self._models: list[str] = []
        self._discovery = discovery
        self._stopping = threading.Event()
        if models_dir is not None:
            self._models_dir = Path(models_dir).expanduser()
        elif storage_path is not None:
            self._models_dir = storage_path.with_name("models")
        else:
            self._models_dir = default_pip_models_dir()

        self._mlx_search_dirs = (
            list(mlx_search_dirs) if mlx_search_dirs is not None else None
        )
        self._mlx_installed_check = mlx_installed_check or mlx_runtime_available

        config = self.store.load_runtime_config()
        if base_url:
            config = config.model_copy(update={"base_url": base_url})
        if model:
            config = config.model_copy(update={"default_model": model})
        self.store.save_runtime_config(config)
        self._config = config

        self._mlx_worker = (
            mlx_worker
            if mlx_worker is not None
            else MlxWorkerClient(search_dirs=self._effective_mlx_search_dirs())
        )
        ollama_url = DEFAULT_OLLAMA_BASE_URL
        if self._config.provider_preset is ProviderPreset.LOCAL_OLLAMA:
            with contextlib.suppress(ValueError):
                ollama_url = normalize_ollama_root(self._config.resolved_base_url)
        self._memory_lease = (
            memory_lease
            if memory_lease is not None
            else MemoryLeaseManager(
                ollama_base_url=ollama_url,
                mlx_stats_provider=self._mlx_worker.memory_stats,
                on_release_idle_mlx=self._release_idle_mlx,
            )
        )
        self._jobs = job_registry if job_registry is not None else LabJobRegistry()

        resolved_rag_db: Path | str | None = rag_db_path
        if resolved_rag_db is None and rag_store is None and storage_path is not None:
            resolved_rag_db = storage_path.with_name("rag.db")
        self._rag_store = rag_store if rag_store is not None else RagStore(resolved_rag_db)
        self._rag_retriever = HybridRetriever(self._rag_store)
        self._context_windows = ContextWindowCache()
        self._rag_embedder = rag_embedder

        if datasets_dir is not None:
            self._datasets_dir = Path(datasets_dir).expanduser()
        elif storage_path is not None:
            self._datasets_dir = storage_path.with_name("datasets")
        else:
            self._datasets_dir = default_datasets_dir()

        if adapters_dir is not None:
            self._adapters_dir = Path(adapters_dir).expanduser()
        elif storage_path is not None:
            self._adapters_dir = storage_path.with_name("adapters")
        else:
            self._adapters_dir = default_adapters_dir()

        self._split_firewall = split_firewall

        if evaluations_dir is not None:
            self._evaluations_dir = Path(evaluations_dir).expanduser()
        elif storage_path is not None:
            self._evaluations_dir = storage_path.with_name("evaluations")
        else:
            self._evaluations_dir = self._datasets_dir.with_name("evaluations")

        if profiles_dir is not None:
            self._profiles_dir = Path(profiles_dir).expanduser()
        elif storage_path is not None:
            self._profiles_dir = storage_path.with_name("profiles")
        else:
            self._profiles_dir = self._datasets_dir.with_name("profiles")

        self._evaluation_store = EvaluationStore(self._evaluations_dir)
        self._compare_runner = LiveCompareRunner(
            evaluation_store=self._evaluation_store,
            mlx_worker=self._mlx_worker,
            memory_lease=self._memory_lease,
            jobs=self._jobs,
            rag_store=self._rag_store,
            rag_retriever=self._rag_retriever,
            rag_embedder_factory=self.rag_embedder_for,
            adapters_dir=self._adapters_dir,
            mlx_search_dirs_provider=self._effective_mlx_search_dirs,
            mlx_installed_check=self._mlx_installed_check,
        )
        self._lesson_runner = LessonRunner(
            mlx_worker=self._mlx_worker,
            memory_lease=self._memory_lease,
            adapters_dir=self._adapters_dir,
            mlx_search_dirs_provider=self._effective_mlx_search_dirs,
            mlx_installed_check=self._mlx_installed_check,
            default_model_provider=lambda: self._config.default_model,
        )
        self._promotion_manager = ProfilePromotionManager(
            profiles_dir=self._profiles_dir,
            evaluation_store=self._evaluation_store,
            adapters_dir=self._adapters_dir,
        )

        self._server = _server_class_for(host)((host, port), self._make_handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="pip-chat-daemon",
            daemon=True,
        )

    # MARK: - Lifecycle

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        host = "127.0.0.1" if self.host in {"0.0.0.0", ""} else self.host
        if ":" in host:
            return f"http://[{host}]:{self.port}"
        return f"http://{host}:{self.port}"

    @property
    def config(self) -> RuntimeConfig:
        return self._config

    @property
    def mlx_worker(self) -> MlxWorkerClient:
        return self._mlx_worker

    @property
    def memory_lease(self) -> MemoryLeaseManager:
        return self._memory_lease

    @property
    def jobs(self) -> LabJobRegistry:
        return self._jobs

    @property
    def rag_store(self) -> RagStore:
        return self._rag_store

    @property
    def rag_retriever(self) -> HybridRetriever:
        return self._rag_retriever

    @property
    def datasets_dir(self) -> Path:
        return self._datasets_dir

    @property
    def adapters_dir(self) -> Path:
        return self._adapters_dir

    @property
    def preferences_dir(self) -> Path:
        """Private directory holding captured DPO preference-pair datasets (P4·1)."""

        return default_preferences_dir(self._datasets_dir)

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    @property
    def evaluations_dir(self) -> Path:
        return self._evaluations_dir

    @property
    def profiles_dir(self) -> Path:
        return self._profiles_dir

    @property
    def compare_runner(self) -> LiveCompareRunner:
        return self._compare_runner

    @property
    def lesson_runner(self) -> LessonRunner:
        return self._lesson_runner

    @property
    def promotion_manager(self) -> ProfilePromotionManager:
        return self._promotion_manager

    # MARK: - P4·3 Live Paired Compare, MLX Lessons & Human-Gated Promotion

    def baseline_runtime_profile(self) -> dict[str, Any]:
        """Snapshot of the current active daemon runtime config for promotion baselines."""

        active_adapter = self.active_adapter_info()
        return {
            "model_id": self._config.default_model,
            "provider_preset": self._config.provider_preset.value,
            "adapter_id": active_adapter["active_adapter_id"],
            "adapter_path": active_adapter["active_adapter_path"],
            "adapter_scale": float(self._config.adapter_scale),
            "rag_collection_id": None,
            "rag_enabled": False,
            "decoder_preset": None,
            "temperature": float(self._config.temperature),
            "top_p": float(self._config.top_p),
            "max_tokens": int(self._config.max_tokens),
        }

    def apply_active_profile(self, snapshot: ActiveProfileSnapshot) -> dict[str, Any]:
        """Apply a promoted or rolled-back profile snapshot to active Chat runtime config."""

        updates: dict[str, Any] = {
            "default_model": snapshot.model_id or self._config.default_model,
            "adapter_path": snapshot.adapter_path,
            "adapter_scale": float(snapshot.adapter_scale),
            "temperature": float(snapshot.temperature),
            "top_p": float(snapshot.top_p),
            "max_tokens": int(snapshot.max_tokens),
        }
        with contextlib.suppress(ValueError):
            updates["provider_preset"] = ProviderPreset(snapshot.provider_preset)

        updated_config = self._config.model_copy(update=updates)
        self.store.save_runtime_config(updated_config)
        self._config = updated_config

        if self._mlx_worker.is_alive:
            with contextlib.suppress(Exception):
                stats = self._mlx_worker.memory_stats()
                if stats.loaded_model_id:
                    if snapshot.adapter_path:
                        self._mlx_worker.attach_adapter(
                            snapshot.adapter_path, scale=float(snapshot.adapter_scale)
                        )
                    else:
                        self._mlx_worker.detach_adapter()

        return updated_config.model_dump(mode="json")

    def start_compare_run(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate and launch a deterministic paired Arm A vs Arm B comparison."""

        payload = dict(body)
        if not payload.get("model_id") and self._config.default_model:
            payload["model_id"] = self._config.default_model
        request = CompareRunRequest.model_validate(payload)
        return self._compare_runner.start_compare_run(request)

    def list_compare_evaluations(self, *, split: str | None = None) -> dict[str, Any]:
        records = self._evaluation_store.list_records(split=split)
        return {
            "evaluations": [rec.to_summary_dict() for rec in records],
            "count": len(records),
        }

    def get_compare_evaluation(self, evaluation_id: str) -> dict[str, Any]:
        record = self._evaluation_store.load(evaluation_id, verify_integrity=True)
        return record.model_dump(mode="json")

    def list_lessons(self, *, model_id: str | None = None) -> dict[str, Any]:
        lessons = self._lesson_runner.list_lessons(model_id=model_id)
        return {
            "lessons": lessons,
            "default_model_id": self._config.default_model,
        }

    def run_lesson(self, body: dict[str, Any]) -> dict[str, Any]:
        request = LessonRunRequest.model_validate(body)
        result = self._lesson_runner.run_lesson(request)
        return result.model_dump(mode="json")

    def describe_profiles(self, *, profile_name: str = DEFAULT_PROFILE_NAME) -> dict[str, Any]:
        return self._promotion_manager.describe_profiles(
            profile_name=profile_name,
            baseline_runtime=self.baseline_runtime_profile(),
        )

    def promote_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        request = PromoteProfileRequest.model_validate(body)
        result = self._promotion_manager.promote(
            request,
            baseline_runtime=self.baseline_runtime_profile(),
        )
        active_snap = ActiveProfileSnapshot.model_validate(result["active_profile"])
        config_dict = self.apply_active_profile(active_snap)
        return {
            **result,
            "config": config_dict,
        }

    def rollback_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        request = RollbackProfileRequest.model_validate(body)
        result = self._promotion_manager.rollback(request)
        active_snap = ActiveProfileSnapshot.model_validate(result["active_profile"])
        config_dict = self.apply_active_profile(active_snap)
        return {
            **result,
            "config": config_dict,
        }

    def _effective_mlx_search_dirs(self) -> list[Path | str] | None:
        if self._mlx_search_dirs is not None:
            dirs: list[Path | str] = list(self._mlx_search_dirs)
            resolved_models = self._models_dir.expanduser().resolve()
            if not any(Path(d).expanduser().resolve() == resolved_models for d in dirs):
                dirs.append(self._models_dir)
            return dirs
        default_models = default_pip_models_dir().expanduser().resolve()
        if self._models_dir.expanduser().resolve() == default_models:
            return None
        dirs = [p for _src, p in default_model_search_dirs()]
        dirs.append(self._models_dir)
        return dirs

    def _resolve_adapter_dir(self, manifest: dict[str, Any], adapter_id: str) -> Path:
        raw_path = manifest.get("adapter_path") or manifest.get("adapter_dir")
        if isinstance(raw_path, str) and raw_path.strip():
            return Path(raw_path).expanduser().resolve()
        return (self._adapters_dir / adapter_id).expanduser().resolve()

    def active_adapter_info(self) -> dict[str, Any]:
        """Resolve active adapter metadata from runtime config."""

        raw_path = self._config.adapter_path
        scale = float(self._config.adapter_scale)
        if not raw_path:
            return {
                "active_adapter_id": None,
                "active_adapter_name": None,
                "active_adapter_path": None,
                "adapter_scale": scale,
            }
        resolved_active = Path(raw_path).expanduser().resolve()
        for item in list_lora_adapters(self._adapters_dir):
            aid = str(item.get("adapter_id", ""))
            item_dir = self._resolve_adapter_dir(item, aid)
            if item_dir == resolved_active or aid == raw_path:
                return {
                    "active_adapter_id": aid,
                    "active_adapter_name": str(item.get("name") or aid),
                    "active_adapter_path": str(item_dir),
                    "adapter_scale": scale,
                }
        return {
            "active_adapter_id": resolved_active.name,
            "active_adapter_name": resolved_active.name,
            "active_adapter_path": str(resolved_active),
            "adapter_scale": scale,
        }

    def list_adapters_with_status(self) -> dict[str, Any]:
        active = self.active_adapter_info()
        active_id = active["active_adapter_id"]
        active_path = active["active_adapter_path"]
        items = list_lora_adapters(self._adapters_dir)
        enriched: list[dict[str, Any]] = []
        for item in items:
            aid = str(item.get("adapter_id", ""))
            item_dir = str(self._resolve_adapter_dir(item, aid))
            is_active = bool(
                active_path is not None and (aid == active_id or item_dir == active_path)
            )
            enriched.append(
                {
                    **item,
                    "is_active": is_active,
                    "active_scale": active["adapter_scale"] if is_active else None,
                }
            )
        return {
            "adapters": enriched,
            **active,
        }

    def activate_adapter(self, adapter_id: str, *, scale: float = 1.0) -> dict[str, Any]:
        """Attach/hot-swap a LoRA adapter at ``scale`` (0.0...2.0) onto Local MLX."""

        effective_scale = validate_adapter_scale(scale)
        manifest = get_lora_adapter(self._adapters_dir, adapter_id)
        adapter_dir = self._resolve_adapter_dir(manifest, adapter_id)
        if not adapter_dir.is_dir():
            raise DatasetCurationError(f"adapter directory not found: {str(adapter_dir)!r}")

        updated_config = self._config.model_copy(
            update={
                "adapter_path": str(adapter_dir),
                "adapter_scale": effective_scale,
            }
        )
        self.store.save_runtime_config(updated_config)
        self._config = updated_config

        hot_swapped = False
        worker_result: dict[str, Any] | None = None
        if self._mlx_worker.is_alive:
            stats = self._mlx_worker.memory_stats()
            if stats.loaded_model_id:
                worker_result = self._mlx_worker.attach_adapter(
                    str(adapter_dir), scale=effective_scale
                )
                hot_swapped = True

        return {
            "adapter": {**manifest, "is_active": True, "active_scale": effective_scale},
            "active_adapter_id": adapter_id,
            "active_adapter_name": str(manifest.get("name") or adapter_id),
            "active_adapter_path": str(adapter_dir),
            "adapter_scale": effective_scale,
            "hot_swapped": hot_swapped,
            "base_reloaded": False,
            "worker_result": worker_result,
            "config": self._config.model_dump(mode="json"),
        }

    def detach_adapter(self) -> dict[str, Any]:
        """Detach any active LoRA adapter and revert cleanly to Base weights."""

        previous_path = self._config.adapter_path
        updated_config = self._config.model_copy(
            update={"adapter_path": None, "adapter_scale": 1.0}
        )
        self.store.save_runtime_config(updated_config)
        self._config = updated_config

        worker_result: dict[str, Any] | None = None
        if self._mlx_worker.is_alive:
            worker_result = self._mlx_worker.detach_adapter()

        return {
            "detached": True,
            "previous_adapter_path": previous_path,
            "active_adapter_id": None,
            "active_adapter_name": None,
            "active_adapter_path": None,
            "adapter_scale": 1.0,
            "base_reloaded": False,
            "worker_result": worker_result,
            "config": self._config.model_dump(mode="json"),
        }

    def fuse_adapter(
        self,
        adapter_id: str,
        *,
        scale: float | None = None,
        output_name: str | None = None,
        dequantize: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Fuse a LoRA adapter into a new immutable cloned checkpoint under ``models_dir``."""

        manifest = get_lora_adapter(self._adapters_dir, adapter_id)
        adapter_dir = self._resolve_adapter_dir(manifest, adapter_id)
        active = self.active_adapter_info()
        if scale is None:
            effective_scale = (
                float(active["adapter_scale"])
                if active["active_adapter_id"] == adapter_id
                else 1.0
            )
        else:
            effective_scale = validate_adapter_scale(scale)

        base_model = str(manifest.get("base_model") or self._config.default_model).strip()
        if not base_model:
            raise DatasetCurationError("adapter manifest does not specify base_model")

        if output_name is not None and output_name.strip():
            safe_out = output_name.strip()
            if "/" in safe_out or "\\" in safe_out or ".." in safe_out:
                raise DatasetCurationError(f"invalid output_name: {output_name!r}")
        else:
            safe_out = f"fused-{adapter_id}"

        target_dir = self._models_dir / safe_out
        if target_dir.exists() and not overwrite and not (output_name and output_name.strip()):
            target_dir = self._models_dir / f"{safe_out}-{uuid.uuid4().hex[:6]}"

        resolved_base = resolve_local_model_path(
            base_model, search_dirs=self._effective_mlx_search_dirs()
        )
        estimated_bytes = estimate_model_bytes(base_model, checkpoint_path=resolved_base)

        with self._memory_lease.lease(
            owner=f"lora_fuse:{adapter_id}",
            model_id=base_model,
            estimated_bytes=estimated_bytes,
            allow_ollama_eviction=True,
            evict_idle_mlx=True,
            metadata={"adapter_id": adapter_id, "kind": "lora_fuse"},
        ):
            result = self._mlx_worker.fuse_adapter(
                base_model=base_model,
                adapter_path=str(adapter_dir),
                output_dir=str(target_dir),
                scale=effective_scale,
                dequantize=dequantize,
                overwrite=overwrite,
            )

        models = self._refresh_models()
        return {
            **result,
            "adapter_id": adapter_id,
            "fused_model_path": result.get("output_dir", str(target_dir)),
            "models": models,
        }

    def delete_adapter(self, adapter_id: str) -> dict[str, Any]:
        """Delete an inactive LoRA adapter. Fails closed (409) when active."""

        manifest = get_lora_adapter(self._adapters_dir, adapter_id)
        active = self.active_adapter_info()
        adapter_dir = str(self._resolve_adapter_dir(manifest, adapter_id))
        if active["active_adapter_id"] == adapter_id or (
            active["active_adapter_path"] is not None
            and active["active_adapter_path"] == adapter_dir
        ):
            raise _AdapterConflictError(
                f"Cannot delete active LoRA adapter {adapter_id!r}; detach it first."
            )
        return delete_lora_adapter(self._adapters_dir, adapter_id)

    def start_lora_training(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate config, acquire a 48 GB memory lease, and launch MLX LoRA training."""

        wrapper_keys = {
            "dataset_id",
            "dataset_dir",
            "adapter_id",
            "adapter_name",
            "estimated_memory_bytes",
            "extra_options",
            "title",
        }
        config_raw = {k: v for k, v in body.items() if k not in wrapper_keys}
        cfg = MlxLoraConfig.model_validate(config_raw)

        dataset_id_raw = body.get("dataset_id")
        dataset_dir_raw = body.get("dataset_dir")
        dataset_id: str | None = None
        dataset_sha256: str | None = None
        dataset_dir: Path

        if isinstance(dataset_id_raw, str) and dataset_id_raw.strip():
            manifest = get_sft_dataset(self._datasets_dir, dataset_id_raw.strip())
            dataset_id = str(manifest["dataset_id"])
            dataset_sha256 = (
                str(manifest["dataset_sha256"])
                if isinstance(manifest.get("dataset_sha256"), str)
                else None
            )
            dataset_dir = Path(str(manifest["dataset_dir"]))
        elif isinstance(dataset_dir_raw, str) and dataset_dir_raw.strip():
            dataset_dir = Path(dataset_dir_raw).expanduser().resolve()
            if not (dataset_dir / "train.jsonl").is_file():
                raise DatasetCurationError(
                    f"dataset_dir does not contain train.jsonl: {dataset_dir_raw!r}"
                )
            manifest_path = dataset_dir / "manifest.json"
            if manifest_path.is_file():
                with contextlib.suppress(OSError, json.JSONDecodeError):
                    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(meta, dict):
                        dataset_id = (
                            str(meta["dataset_id"])
                            if isinstance(meta.get("dataset_id"), str)
                            else None
                        )
                        dataset_sha256 = (
                            str(meta["dataset_sha256"])
                            if isinstance(meta.get("dataset_sha256"), str)
                            else None
                        )
        else:
            raise DatasetCurationError("either 'dataset_id' or 'dataset_dir' is required")

        adapter_id_raw = body.get("adapter_id")
        if isinstance(adapter_id_raw, str) and adapter_id_raw.strip():
            adapter_id = adapter_id_raw.strip()
            if "/" in adapter_id or "\\" in adapter_id or ".." in adapter_id:
                raise DatasetCurationError(f"invalid adapter_id: {adapter_id!r}")
        else:
            adapter_id = f"lora_{uuid.uuid4().hex[:12]}"

        adapter_name = str(body.get("adapter_name") or "").strip()
        extra_options = (
            dict(body["extra_options"])
            if isinstance(body.get("extra_options"), dict)
            else {}
        )
        raw_est = body.get("estimated_memory_bytes")
        override_bytes: int | None = None
        if raw_est is not None:
            if isinstance(raw_est, bool) or not isinstance(raw_est, int) or raw_est < 0:
                raise DatasetCurationError(
                    "estimated_memory_bytes must be a non-negative integer"
                )
            override_bytes = raw_est

        resolved_model = resolve_local_model_path(
            cfg.base_model, search_dirs=self._effective_mlx_search_dirs()
        )
        estimated_bytes = estimate_lora_training_memory_bytes(
            cfg.base_model,
            config=cfg,
            resolved_model_path=resolved_model,
            override_bytes=override_bytes,
        )

        lease = self._memory_lease.acquire(
            owner=f"lora_training:{adapter_id}",
            model_id=cfg.base_model,
            estimated_bytes=estimated_bytes,
            allow_ollama_eviction=True,
            evict_idle_mlx=True,
            reuse_existing_model=False,
            metadata={
                "adapter_id": adapter_id,
                "dataset_id": dataset_id,
                "kind": "lora_training",
            },
        )

        title = (
            str(body.get("title")).strip()
            if isinstance(body.get("title"), str) and str(body.get("title")).strip()
            else f"LoRA {cfg.base_model}"
        )

        try:
            job = self._jobs.create_job(
                "lora_training",
                title=title,
                model_id=cfg.base_model,
                provenance="live_mlx",
                metadata={
                    "adapter_id": adapter_id,
                    "adapter_name": adapter_name,
                    "dataset_id": dataset_id,
                    "dataset_dir": str(dataset_dir),
                    "dataset_sha256": dataset_sha256,
                    "base_model": cfg.base_model,
                    "hyperparameters": cfg.model_dump(mode="json"),
                    "lease_id": lease.lease_id,
                    "estimated_memory_bytes": estimated_bytes,
                    "evicted_ollama_models": list(lease.evicted_ollama_models),
                },
            )
        except Exception:
            self._memory_lease.release(lease.lease_id)
            raise

        def _make_worker_fn(
            active_lease: MemoryLeaseRecord,
            resume_from_path: str | None,
        ) -> Callable[[LabJobContext], dict[str, Any] | None]:
            def _run(job_ctx: LabJobContext) -> dict[str, Any] | None:
                run_cfg = cfg.model_dump(mode="json")
                if resume_from_path:
                    run_cfg["resume_from"] = resume_from_path
                rpc_params: dict[str, Any] = {
                    "config": run_cfg,
                    "dataset_dir": str(dataset_dir),
                    "dataset_id": dataset_id,
                    "dataset_sha256": dataset_sha256,
                    "adapters_dir": str(self._adapters_dir),
                    "adapter_id": adapter_id,
                    "adapter_name": adapter_name,
                    "extra_options": extra_options,
                }
                final_result: dict[str, Any] | None = None
                try:
                    for ev in self._mlx_worker.train_lora(
                        rpc_params,
                        cancel=job_ctx.cancel_event,
                        pause=job_ctx.pause_event,
                    ):
                        if ev.kind == "step":
                            prog = ev.data.get("progress")
                            job_ctx.emit(
                                "step",
                                ev.data,
                                progress=float(prog)
                                if isinstance(prog, (int, float))
                                else None,
                            )
                        elif ev.kind == "checkpoint":
                            job_ctx.update_metadata(
                                {
                                    "checkpoint_path": ev.data.get("checkpoint_path"),
                                    "last_checkpoint_step": ev.data.get("step"),
                                }
                            )
                            job_ctx.emit("checkpoint", ev.data)
                        elif ev.kind == "paused":
                            job_ctx.update_metadata(
                                {
                                    "checkpoint_path": ev.data.get("checkpoint_path"),
                                    "paused_step": ev.data.get("step"),
                                }
                            )
                            job_ctx.emit("paused", ev.data)
                        elif ev.kind == "done":
                            final_result = dict(ev.data)
                        else:
                            job_ctx.emit(ev.kind, ev.data)
                    return final_result
                except RunCancelled:
                    return None
                finally:
                    self._memory_lease.release(active_lease.lease_id)

            return _run

        def _on_resume() -> None:
            current = self._jobs.get_job(job.id)
            ckpt_path: str | None = None
            if current is not None:
                raw_ckpt = current.metadata.get("checkpoint_path")
                if isinstance(raw_ckpt, str) and raw_ckpt:
                    ckpt_path = raw_ckpt
            if ckpt_path is None:
                fallback = self._adapters_dir / adapter_id / "checkpoint"
                if fallback.is_dir():
                    ckpt_path = str(fallback)
            resumed_lease = self._memory_lease.acquire(
                owner=f"lora_training:{adapter_id}:resume",
                model_id=cfg.base_model,
                estimated_bytes=estimated_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=False,
                metadata={
                    "adapter_id": adapter_id,
                    "dataset_id": dataset_id,
                    "kind": "lora_training_resume",
                },
            )
            self._jobs.update_metadata(
                job.id,
                {
                    "lease_id": resumed_lease.lease_id,
                    "resumed_from": ckpt_path,
                },
            )
            self._jobs.run_in_background(
                job.id, _make_worker_fn(resumed_lease, ckpt_path)
            )

        self._jobs.set_resume_callback(job.id, _on_resume)
        self._jobs.run_in_background(job.id, _make_worker_fn(lease, cfg.resume_from))
        snapshot = self._jobs.get_job(job.id) or job
        return {
            "job": snapshot.to_dict(),
            "job_id": snapshot.id,
            "adapter_id": adapter_id,
            "lease": lease.to_dict(),
        }

    # MARK: - P4·1 preference pairs & MLX DPO

    def _preceding_user_prompt(self, turn: TurnRecord) -> str:
        """The nearest non-empty user turn before ``turn`` in its own thread."""

        detail = self.store.get_thread_detail(turn.thread_id)
        prompt = ""
        for item in detail.turns:
            if item.sequence >= turn.sequence:
                break
            if item.role == ChatRole.USER.value and item.content.strip():
                prompt = item.content.strip()
        return prompt

    def _capture_from_turns(self, item: Mapping[str, Any]) -> PreferenceCapture:
        """Resolve one ``(prompt, chosen, rejected)`` capture from stored turns.

        ``chosen_turn_id`` / ``rejected_turn_id`` name two assistant turns — the
        natural shape of a forked thread or a Compare run. The prompt comes from
        ``prompt`` / ``prompt_turn_id`` or, failing both, is inferred from the
        nearest preceding user turn.

        Inference compares the preceding user text on both sides, including
        across forks. Callers can also supply a shared prompt explicitly.
        """

        chosen_id = item.get("chosen_turn_id")
        rejected_id = item.get("rejected_turn_id")
        if not isinstance(chosen_id, str) or not chosen_id.strip():
            raise PreferenceCaptureError("capture requires a string 'chosen_turn_id'")
        if not isinstance(rejected_id, str) or not rejected_id.strip():
            raise PreferenceCaptureError("capture requires a string 'rejected_turn_id'")
        if chosen_id.strip() == rejected_id.strip():
            raise PreferenceCaptureError(
                "chosen_turn_id and rejected_turn_id must name two different turns"
            )
        chosen_turn = self.store.get_turn(chosen_id.strip())
        rejected_turn = self.store.get_turn(rejected_id.strip())
        for turn in (chosen_turn, rejected_turn):
            if turn.role != ChatRole.ASSISTANT.value:
                raise PreferenceCaptureError(
                    f"turn {turn.id!r} has role {turn.role!r}; preference pairs compare "
                    "two assistant responses"
                )
            if not turn.content.strip():
                raise PreferenceCaptureError(
                    f"turn {turn.id!r} has no stored assistant text to compare"
                )

        prompt_raw = item.get("prompt")
        prompt_turn_id = item.get("prompt_turn_id")
        if isinstance(prompt_raw, str) and prompt_raw.strip():
            prompt = prompt_raw.strip()
        elif isinstance(prompt_turn_id, str) and prompt_turn_id.strip():
            prompt_turn = self.store.get_turn(prompt_turn_id.strip())
            if prompt_turn.role != ChatRole.USER.value:
                raise PreferenceCaptureError(
                    f"prompt_turn_id {prompt_turn.id!r} is not a user turn"
                )
            prompt = prompt_turn.content.strip()
        else:
            prompt = self._preceding_user_prompt(chosen_turn)
            if not prompt:
                raise PreferenceCaptureError(
                    f"no user prompt precedes turn {chosen_turn.id!r}; pass 'prompt' "
                    "or 'prompt_turn_id' explicitly"
                )
            rejected_prompt = self._preceding_user_prompt(rejected_turn)
            if not rejected_prompt:
                raise PreferenceCaptureError(
                    f"no user prompt precedes turn {rejected_turn.id!r}, so the two "
                    "answers cannot be shown to reply to the same question; pass "
                    "'prompt' or 'prompt_turn_id' explicitly"
                )
            if prompt != rejected_prompt:
                raise PreferenceCaptureError(
                    f"turns {chosen_turn.id!r} and {rejected_turn.id!r} have different "
                    "preceding user prompts; pass 'prompt' or 'prompt_turn_id' "
                    "explicitly to use a shared prompt"
                )

        source_kind = str(item.get("source_kind") or "forked_thread")
        source_id = str(
            item.get("source_id")
            or f"{chosen_turn.thread_id}:{chosen_turn.id}:{rejected_turn.id}"
        )
        return normalize_preference_capture(
            {
                "prompt": prompt,
                "chosen": chosen_turn.content.strip(),
                "rejected": rejected_turn.content.strip(),
                "source_kind": source_kind,
                "source_id": source_id,
                "template_family": item.get("template_family") or "",
                "task_id": item.get("task_id"),
                "held_out": bool(item.get("held_out", False)),
                "notes": item.get("notes") or "",
                "pair_id": item.get("pair_id"),
            }
        )

    def capture_preference_pairs(self, body: dict[str, Any]) -> dict[str, Any]:
        """Append validated preference pairs from turns, explicit pairs or JSONL."""

        captures: list[PreferenceCapture] = []

        raw_captures = body.get("captures")
        if raw_captures is not None:
            if not isinstance(raw_captures, list):
                raise PreferenceCaptureError("'captures' must be a list of objects")
            for item in raw_captures:
                if not isinstance(item, dict):
                    raise PreferenceCaptureError("each capture must be a JSON object")
                captures.append(self._capture_from_turns(item))

        raw_pairs = body.get("pairs")
        if raw_pairs is not None:
            if not isinstance(raw_pairs, list):
                raise PreferenceCaptureError("'pairs' must be a list of objects")
            for item in raw_pairs:
                if not isinstance(item, dict):
                    raise PreferenceCaptureError("each pair must be a JSON object")
                captures.append(normalize_preference_capture(item))

        raw_path = body.get("import_path") or body.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            captures.extend(
                load_preference_captures_from_path(
                    raw_path.strip(),
                    held_out=bool(body.get("import_held_out", False)),
                )
            )

        if not captures:
            raise PreferenceCaptureError(
                "provide non-empty 'captures', 'pairs' or 'import_path'"
            )

        eval_suite_ids = body.get("eval_suite_ids")
        if eval_suite_ids is not None and (
            not isinstance(eval_suite_ids, list)
            or not all(isinstance(x, str) for x in eval_suite_ids)
        ):
            raise PreferenceCaptureError("eval_suite_ids must be a list of strings")
        eval_suite_path = body.get("eval_suite_path")

        dataset_id = body.get("dataset_id")
        name = body.get("name")
        return append_preference_pairs(
            preferences_dir=self.preferences_dir,
            datasets_dir=self._datasets_dir,
            captures=captures,
            dataset_id=(
                str(dataset_id)
                if isinstance(dataset_id, str) and dataset_id.strip()
                else None
            ),
            name=str(name) if isinstance(name, str) else None,
            split_firewall=self._split_firewall,
            eval_suite_ids=eval_suite_ids,
            eval_suite_path=(
                str(eval_suite_path)
                if isinstance(eval_suite_path, str) and eval_suite_path.strip()
                else None
            ),
        )

    def preference_dataset_detail(self, dataset_id: str) -> dict[str, Any]:
        """One preference dataset manifest plus its full stored pair records."""

        return get_preference_dataset_detail(self.preferences_dir, dataset_id)

    def delete_preference_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Delete one captured preference dataset."""

        return delete_preference_dataset(self.preferences_dir, dataset_id)

    def start_dpo_training(self, body: dict[str, Any]) -> dict[str, Any]:
        """Validate the DPO config, lease unified memory and launch MLX DPO."""

        wrapper_keys = {
            "dataset_id",
            "pairs_path",
            "adapter_id",
            "adapter_name",
            "estimated_memory_bytes",
            "extra_options",
            "title",
        }
        config_raw = {k: v for k, v in body.items() if k not in wrapper_keys}
        cfg = MlxDpoConfig.model_validate(config_raw)

        dataset_id_raw = body.get("dataset_id")
        if not isinstance(dataset_id_raw, str) or not dataset_id_raw.strip():
            raise PreferenceCaptureError(
                "'dataset_id' of a captured preference dataset is required"
            )
        dataset_id = dataset_id_raw.strip()

        adapter_id_raw = body.get("adapter_id")
        if isinstance(adapter_id_raw, str) and adapter_id_raw.strip():
            adapter_id = adapter_id_raw.strip()
            if "/" in adapter_id or "\\" in adapter_id or ".." in adapter_id:
                raise DatasetCurationError(f"invalid adapter_id: {adapter_id!r}")
        else:
            adapter_id = f"dpo_{uuid.uuid4().hex[:12]}"
        adapter_name = str(body.get("adapter_name") or "").strip()
        extra_options = (
            dict(body["extra_options"])
            if isinstance(body.get("extra_options"), dict)
            else {}
        )

        raw_est = body.get("estimated_memory_bytes")
        if raw_est is not None and (
            isinstance(raw_est, bool) or not isinstance(raw_est, int) or raw_est < 0
        ):
            raise DatasetCurationError(
                "estimated_memory_bytes must be a non-negative integer"
            )
        resolved_model = resolve_local_model_path(
            cfg.base_model, search_dirs=self._effective_mlx_search_dirs()
        )
        model_bytes = estimate_model_bytes(cfg.base_model, checkpoint_path=resolved_model)
        server_estimate = estimate_dpo_training_memory_bytes(
            config=cfg, weight_bytes=model_bytes
        )
        if cfg.verify_reference:
            checkpoint_bytes = (
                measure_checkpoint_weight_bytes(resolved_model) if resolved_model else 0
            )
            server_estimate += checkpoint_bytes or model_bytes
        estimated_bytes = max(server_estimate, raw_est or 0)

        # Job inputs live independently of the editable dataset. The registry
        # keeps this private snapshot through pause and releases it on exit.
        job_inputs = tempfile.TemporaryDirectory(prefix="pip-dpo-inputs-")
        input_dir = Path(job_inputs.name)
        try:
            manifest = snapshot_preference_dataset(self.preferences_dir, dataset_id, input_dir)
            pair_count = int(manifest["pair_count"])
            held_out_count = int(manifest["held_out_count"])
            dataset_sha256 = str(manifest["dataset_sha256"])
            lease = self._memory_lease.acquire(
                owner=f"dpo_training:{adapter_id}",
                model_id=cfg.base_model,
                estimated_bytes=estimated_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=False,
                metadata={
                    "adapter_id": adapter_id,
                    "dataset_id": dataset_id,
                    "kind": "dpo_training",
                },
            )
        except BaseException:
            job_inputs.cleanup()
            raise

        title = (
            str(body.get("title")).strip()
            if isinstance(body.get("title"), str) and str(body.get("title")).strip()
            else f"DPO {cfg.base_model}"
        )
        job_id = f"job_{uuid.uuid4().hex[:12]}"

        def _rpc_params(resume_from_path: str | None) -> dict[str, Any]:
            run_cfg = cfg.model_dump(mode="json")
            if resume_from_path:
                run_cfg["resume_from"] = resume_from_path
            return {
                "config": run_cfg,
                "pairs_path": str(input_dir / PREFERENCE_PAIRS_FILENAME),
                "held_out_path": str(input_dir / PREFERENCE_HELD_OUT_FILENAME),
                "adapters_dir": str(self._adapters_dir),
                "adapter_id": adapter_id,
                "adapter_name": adapter_name,
                "dataset_id": dataset_id,
                "dataset_sha256": dataset_sha256,
                "extra_options": extra_options,
            }

        def _make_worker_fn(
            resume_from_path: str | None = None,
        ) -> Callable[[LabJobContext], dict[str, Any] | None]:
            def _run(job_ctx: LabJobContext) -> dict[str, Any] | None:
                final_result: dict[str, Any] | None = None
                try:
                    for ev in self._mlx_worker.train_dpo(
                        _rpc_params(resume_from_path),
                        cancel=job_ctx.cancel_event,
                        pause=job_ctx.pause_event,
                    ):
                        if ev.kind == "step":
                            prog = ev.data.get("progress")
                            job_ctx.emit(
                                "step",
                                ev.data,
                                progress=float(prog)
                                if isinstance(prog, (int, float))
                                else None,
                            )
                        elif ev.kind == "checkpoint":
                            job_ctx.update_metadata(
                                {
                                    "checkpoint_path": ev.data.get("checkpoint_path"),
                                    "last_checkpoint_step": ev.data.get("step"),
                                }
                            )
                            job_ctx.emit("checkpoint", ev.data)
                        elif ev.kind == "paused":
                            job_ctx.update_metadata(
                                {
                                    "checkpoint_path": ev.data.get("checkpoint_path"),
                                    "paused_step": ev.data.get("step"),
                                }
                            )
                            job_ctx.emit("paused", ev.data)
                        elif ev.kind == "reference_check":
                            job_ctx.update_metadata({"reference_check": dict(ev.data)})
                            job_ctx.emit("reference_check", ev.data)
                        elif ev.kind == "done":
                            final_result = dict(ev.data)
                        else:
                            job_ctx.emit(ev.kind, ev.data)
                    return final_result
                except RunCancelled:
                    return None

            return _run

        def _launch(active_lease: MemoryLeaseRecord, checkpoint: str | None) -> None:
            def _release_lease() -> None:
                self._memory_lease.release(active_lease.lease_id)

            try:
                self._jobs.run_in_background(
                    job_id, _make_worker_fn(checkpoint), on_exit=_release_lease
                )
            except BaseException:
                _release_lease()
                raise

        def _on_resume() -> None:
            current = self._jobs.get_job(job_id)
            ckpt_path: str | None = None
            if current is not None:
                raw_ckpt = current.metadata.get("checkpoint_path")
                if isinstance(raw_ckpt, str) and raw_ckpt:
                    ckpt_path = raw_ckpt
            if ckpt_path is None:
                fallback = self._adapters_dir / adapter_id / "checkpoint"
                if fallback.is_dir():
                    ckpt_path = str(fallback)
            resumed_lease = self._memory_lease.acquire(
                owner=f"dpo_training:{adapter_id}:resume",
                model_id=cfg.base_model,
                estimated_bytes=estimated_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=False,
                metadata={
                    "adapter_id": adapter_id,
                    "dataset_id": dataset_id,
                    "kind": "dpo_training_resume",
                },
            )
            try:
                self._jobs.update_metadata(
                    job_id,
                    {"lease_id": resumed_lease.lease_id, "resumed_from": ckpt_path},
                )
            except BaseException:
                self._memory_lease.release(resumed_lease.lease_id)
                raise
            _launch(resumed_lease, ckpt_path)

        try:
            job = self._jobs.create_job(
                "dpo_training",
                job_id=job_id,
                title=title,
                model_id=cfg.base_model,
                provenance="live_mlx",
                on_resume=_on_resume,
                on_finish=job_inputs.cleanup,
                metadata={
                    "adapter_id": adapter_id,
                    "adapter_name": adapter_name,
                    "dataset_id": dataset_id,
                    "dataset_sha256": dataset_sha256,
                    "pair_count": pair_count,
                    "held_out_count": held_out_count,
                    "base_model": cfg.base_model,
                    "method": "dpo",
                    "beta": cfg.beta,
                    "reference_mode": cfg.reference_mode,
                    "kl_estimator": cfg.kl_estimator,
                    "shared_base_weights": True,
                    "hyperparameters": cfg.model_dump(mode="json"),
                    "lease_id": lease.lease_id,
                    "estimated_memory_bytes": estimated_bytes,
                    "evicted_ollama_models": list(lease.evicted_ollama_models),
                },
            )
        except BaseException:
            self._memory_lease.release(lease.lease_id)
            job_inputs.cleanup()
            raise

        try:
            _launch(lease, cfg.resume_from)
        except BaseException:
            self._jobs.cancel_job(job.id, reason="DPO training could not start")
            raise
        snapshot = self._jobs.get_job(job.id) or job
        return {
            "job": snapshot.to_dict(),
            "job_id": snapshot.id,
            "adapter_id": adapter_id,
            "dataset_id": dataset_id,
            "pair_count": pair_count,
            "estimated_memory_bytes": estimated_bytes,
            "lease": lease.to_dict(),
        }

    def start_grpo_training(self, body: dict[str, Any]) -> dict[str, Any]:
        """Snapshot trusted tasks, reserve memory, and start a private MLX job."""
        from pip_workbenches.training.firewall import SplitFirewall
        from pip_workbenches.training.methods.grpo.mlx_grpo import (
            MlxGrpoConfig,
            estimate_grpo_training_memory_bytes,
            read_task_dataset_file,
            snapshot_task_dataset,
            validate_task_dataset,
        )
        from pip_workbenches.training.mlx_lora import _validate_safe_id

        wrappers = {"task_file", "adapter_id", "estimated_memory_bytes", "verifier", "title"}
        config = MlxGrpoConfig.model_validate({k: v for k, v in body.items() if k not in wrappers})
        if config.resume_from is not None:
            raise DatasetCurationError("new GRPO jobs cannot specify resume_from")
        task_file = body.get("task_file")
        if not isinstance(task_file, str) or not task_file:
            raise DatasetCurationError("task_file is required")
        verifier = body.get("verifier", "math")
        if verifier not in ("math", "json", "python"):
            raise DatasetCurationError("selected verifier is unavailable")
        if verifier == "python":
            from pip_workbenches.training.methods.grpo.docker_verifiers import (
                python_verifier_available,
            )

            available, reason = python_verifier_available()
            if not available:
                raise DatasetCurationError(reason)
        try:
            firewall = SplitFirewall()
            dataset = validate_task_dataset(read_task_dataset_file(task_file), firewall)
            if any(row["verifier"] != verifier for row in dataset["train"]):
                raise ValueError("training tasks must use the selected verifier")
        except Exception as exc:
            # Never put trusted definitions or paths in API or SSE errors.
            raise DatasetCurationError("invalid or disallowed GRPO task dataset") from exc
        raw_id = body.get("adapter_id") or f"grpo_{uuid.uuid4().hex[:12]}"
        adapter_id = _validate_safe_id(str(raw_id), "adapter_id")
        estimate = body.get("estimated_memory_bytes")
        resolved = resolve_local_model_path(
            config.base_model, search_dirs=self._effective_mlx_search_dirs()
        )
        weight_bytes = estimate_model_bytes(config.base_model, checkpoint_path=resolved)
        vocab_size = 262_144
        if resolved is not None:
            try:
                raw_model_config = json.loads(
                    (resolved / "config.json").read_text(encoding="utf-8")
                )
                raw_vocab = raw_model_config.get("vocab_size")
                if isinstance(raw_vocab, int) and not isinstance(raw_vocab, bool) and raw_vocab > 0:
                    vocab_size = raw_vocab
            except (OSError, ValueError, AttributeError):
                raise DatasetCurationError("cannot read checkpoint vocabulary size") from None
        estimated_bytes = estimate_grpo_training_memory_bytes(
            config, weight_bytes=weight_bytes, requested_bytes=estimate, vocab_size=vocab_size
        )
        inputs = tempfile.TemporaryDirectory(prefix="pip-grpo-inputs-")
        try:
            snapshot, digest = snapshot_task_dataset(dataset, Path(inputs.name), firewall)
            lease = self._memory_lease.acquire(
                owner=f"grpo_training:{adapter_id}", model_id=config.base_model,
                estimated_bytes=estimated_bytes, allow_ollama_eviction=True,
                evict_idle_mlx=True, reuse_existing_model=False,
                metadata={"adapter_id": adapter_id, "kind": "grpo_training"},
            )
        except BaseException:
            inputs.cleanup()
            raise
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        dataset_id = f"grpo_{digest[:16]}"
        try:
            self._adapters_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        except BaseException:
            self._memory_lease.release(lease.lease_id)
            inputs.cleanup()
            raise
        elapsed_active = [0.0]

        def launch(active_lease: MemoryLeaseRecord, checkpoint: str | None) -> None:
            def run(ctx: LabJobContext) -> dict[str, Any] | None:
                run_config = config.model_dump(mode="json")
                run_config["resume_from"] = checkpoint
                params = {
                    "config": run_config, "snapshot_path": str(snapshot),
                    "dataset_sha256": digest, "adapters_dir": str(self._adapters_dir),
                    "adapter_id": adapter_id, "job_owner": job_id,
                    "max_peak_bytes": self._memory_lease.available_for_model_bytes,
                }
                rpc_cancel = threading.Event()
                done = threading.Event()
                started = threading.Event()
                timed_out = threading.Event()
                active_at: list[float] = []

                def watchdog() -> None:
                    while not done.wait(0.02):
                        if ctx.cancel_event.is_set():
                            rpc_cancel.set()
                            return
                        if started.is_set() and not active_at:
                            active_at.append(time.monotonic())
                        if active_at and (
                            elapsed_active[0] + time.monotonic() - active_at[0]
                            > config.max_wall_seconds
                        ):
                            timed_out.set()
                            rpc_cancel.set()
                            return

                thread = threading.Thread(target=watchdog, daemon=True, name="pip-grpo-watchdog")
                thread.start()
                result: dict[str, Any] | None = None
                try:
                    for event in self._mlx_worker.train_grpo(
                        params, cancel=rpc_cancel, pause=ctx.pause_event
                    ):
                        if event.kind == "grpo_started":
                            started.set()
                        elif event.kind in ("checkpoint", "paused"):
                            ctx.update_metadata(
                                {"checkpoint_path": event.data.get("checkpoint_path")}
                            )
                            ctx.emit(event.kind, event.data)
                        elif event.kind == "done":
                            result = dict(event.data)
                        else:
                            if event.kind == "step":
                                peak = event.data.get("peak_memory_bytes")
                                if isinstance(peak, int) and not isinstance(peak, bool):
                                    try:
                                        self._memory_lease.check_measured_peak(peak)
                                    except MemoryPressureError:
                                        rpc_cancel.set()
                                        self._mlx_worker.kill()
                                        raise
                                progress = event.data.get("progress")
                                ctx.emit(
                                    event.kind, event.data,
                                    progress=float(progress)
                                    if isinstance(progress, (int, float)) else None,
                                )
                            else:
                                ctx.emit(event.kind, event.data)
                    if timed_out.is_set():
                        raise TimeoutError("GRPO wall-time budget exceeded")
                    if result is not None and result.get("status") != "paused":
                        adapter_path = self._adapters_dir / adapter_id

                        def publish() -> None:
                            (adapter_path / ".manifest.pending").replace(
                                adapter_path / "manifest.json"
                            )

                        self._jobs.complete_with_action(job_id, publish, result)
                    return result
                except RunCancelled:
                    if timed_out.is_set():
                        raise TimeoutError("GRPO wall-time budget exceeded") from None
                    return None
                finally:
                    done.set()
                    thread.join(timeout=0.2)
                    if active_at:
                        elapsed_active[0] += max(0.0, time.monotonic() - active_at[0])

            def release() -> None:
                self._memory_lease.release(active_lease.lease_id)

            try:
                self._jobs.run_in_background(
                    job_id, run, on_exit=release
                )
            except BaseException:
                self._memory_lease.release(active_lease.lease_id)
                raise

        def resume() -> None:
            current = self._jobs.get_job(job_id)
            checkpoint = current.metadata.get("checkpoint_path") if current else None
            if not isinstance(checkpoint, str) or not checkpoint:
                raise DatasetCurationError("no GRPO checkpoint is available")
            next_lease = self._memory_lease.acquire(
                owner=f"grpo_training:{adapter_id}:resume", model_id=config.base_model,
                estimated_bytes=estimated_bytes, allow_ollama_eviction=True,
                evict_idle_mlx=True, reuse_existing_model=False,
                metadata={"adapter_id": adapter_id, "kind": "grpo_training_resume"},
            )
            launch(next_lease, checkpoint)

        def finish() -> None:
            try:
                current = self._jobs.get_job(job_id)
                adapter_path = self._adapters_dir / adapter_id
                if current is not None and current.status in (
                    LabJobStatus.CANCELLED, LabJobStatus.FAILED
                ):
                    try:
                        marker = adapter_path / ".grpo-owner"
                        if (
                            not adapter_path.is_symlink() and not marker.is_symlink()
                            and marker.read_text(encoding="utf-8") == job_id
                        ):
                            shutil.rmtree(adapter_path)
                    except (OSError, UnicodeError):
                        # Never remove a directory whose job ownership cannot be established.
                        pass
            finally:
                inputs.cleanup()

        try:
            job = self._jobs.create_job(
                "grpo_training", job_id=job_id, title=str(body.get("title") or "GRPO"),
                model_id=config.base_model, provenance="live_mlx", on_resume=resume,
                on_finish=finish,
                metadata={
                    "adapter_id": adapter_id, "dataset_id": dataset_id,
                    "dataset_sha256": digest, "method": "grpo", "verifier": verifier,
                    "train_count": len(dataset["train"]),
                    "held_out_count": len(dataset["held_out"]),
                    "held_out_evaluated": False,
                    "held_out_absent_reason": "periodic held-out validation is not implemented",
                    "hyperparameters": config.model_dump(mode="json"),
                    "lease_id": lease.lease_id, "estimated_memory_bytes": estimated_bytes,
                },
            )
        except BaseException:
            self._memory_lease.release(lease.lease_id)
            inputs.cleanup()
            raise
        try:
            launch(lease, None)
        except BaseException:
            self._jobs.cancel_job(job_id, reason="GRPO training could not start")
            raise
        return {"job": job.to_dict(), "job_id": job_id, "adapter_id": adapter_id,
                "dataset_id": dataset_id, "estimated_memory_bytes": estimated_bytes}

    def decoder_trace(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run one live decoder trace (P3·1) inside a unified-memory lease."""

        # Imported lazily so the decoder workbench never slows chat daemon startup.
        from pip_workbenches.decoder.mlx_decoder import DecoderTraceRequest
        from pip_workbenches.decoder.processors import DecoderError

        request = DecoderTraceRequest.model_validate(body)
        request.compile_grammar()  # fail closed before touching the worker
        if not self._mlx_installed_check():
            raise _DecoderUnavailableError(
                "MLX runtime (mlx / mlx-lm) is not installed in this Python environment; "
                "live decoder traces need a local MLX checkpoint."
            )
        model_id = (request.model_id or self._config.default_model or "").strip()
        if not model_id:
            raise DecoderError("model_id is required (no default model is configured)")
        uses_active_model = request.model_id is None or request.model_id == (
            self._config.default_model
        )
        adapter_path = self._config.adapter_path if uses_active_model else None
        adapter_scale = float(self._config.adapter_scale) if adapter_path else None
        resolved = resolve_local_model_path(
            model_id, search_dirs=self._effective_mlx_search_dirs()
        )
        estimated_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
        payload = request.model_dump(mode="json")
        payload["model_id"] = model_id
        with self._memory_lease.lease(
            owner=f"decoder_trace:{uuid.uuid4().hex[:8]}",
            model_id=model_id,
            estimated_bytes=estimated_bytes,
            allow_ollama_eviction=True,
            evict_idle_mlx=True,
            metadata={"kind": "decoder_trace"},
        ) as lease:
            result = self._mlx_worker.decoder_trace(
                payload,
                model_id=model_id,
                adapter_path=adapter_path,
                adapter_scale=adapter_scale,
            )
        result["lease"] = {
            "lease_id": lease.lease_id,
            "estimated_bytes": estimated_bytes,
            "evicted_ollama_models": list(lease.evicted_ollama_models),
        }
        return result

    def internals_probe(self, operation: str, body: dict[str, Any]) -> dict[str, Any]:
        """Run one white-box internals probe (P3·2) inside a unified-memory lease.

        The probe always runs on a local MLX checkpoint in the crash-isolated
        worker. When the active chat provider is a black-box HTTP endpoint
        (Ollama, LM Studio, remote) the request must name an explicit local MLX
        ``model_id``: hidden states, per-layer logits and gradients do not
        exist on the black-box lane.
        """

        # Imported lazily so the internals workbench never slows chat daemon startup.
        from pip_workbenches.session.mlx_whitebox import (
            WhiteboxError,
            parse_internals_request,
        )

        try:
            request = parse_internals_request(operation, body)
        except WhiteboxError as exc:
            raise _InternalsProbeError(exc.message, code=exc.code, details=exc.details) from exc
        if not self._mlx_installed_check():
            raise _InternalsProbeError(
                "MLX runtime (mlx / mlx-lm) is not installed in this Python environment; "
                "white-box internals need a local MLX checkpoint.",
                code="mlx_unavailable",
            )
        preset = self._config.provider_preset
        if request.model_id:
            model_id = request.model_id.strip()
        elif preset is ProviderPreset.MLX_LOCAL and (self._config.default_model or "").strip():
            model_id = self._config.default_model.strip()
        else:
            active = self._config.default_model or "<none>"
            raise _InternalsProbeError(
                f"The active provider '{preset.value}' (model {active!r}) is a black-box "
                "endpoint without hidden states, per-layer logits or gradients. Pass the "
                "model_id of a local MLX checkpoint (Run Probe on Local MLX) or switch the "
                "provider to Local MLX.",
                code="blackbox_provider",
                details={"active_provider": preset.value, "active_model": active},
            )
        uses_active_model = preset is ProviderPreset.MLX_LOCAL and model_id == (
            self._config.default_model
        )
        adapter_path = self._config.adapter_path if uses_active_model else None
        adapter_scale = float(self._config.adapter_scale) if adapter_path else None
        resolved = resolve_local_model_path(
            model_id, search_dirs=self._effective_mlx_search_dirs()
        )
        estimated_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
        if operation == "saliency":
            estimated_bytes += _SALIENCY_ACTIVATION_BYTES
        payload = request.model_dump(mode="json")
        payload["model_id"] = model_id
        with self._memory_lease.lease(
            owner=f"internals_{operation}:{uuid.uuid4().hex[:8]}",
            model_id=model_id,
            estimated_bytes=estimated_bytes,
            allow_ollama_eviction=True,
            evict_idle_mlx=True,
            metadata={"kind": f"internals_{operation}"},
        ) as lease:
            result = self._mlx_worker.internals_probe(
                operation,
                payload,
                model_id=model_id,
                adapter_path=adapter_path,
                adapter_scale=adapter_scale,
            )
        result["lease"] = {
            "lease_id": lease.lease_id,
            "estimated_bytes": estimated_bytes,
            "evicted_ollama_models": list(lease.evicted_ollama_models),
        }
        result["active_provider"] = preset.value
        result["blackbox_active_provider"] = preset is not ProviderPreset.MLX_LOCAL
        return result

    def rag_embedder_for(self, embed_model: str) -> Embedder:
        if self._rag_embedder is not None:
            return self._rag_embedder
        ollama_url = DEFAULT_OLLAMA_BASE_URL
        if self._config.provider_preset is ProviderPreset.LOCAL_OLLAMA:
            with contextlib.suppress(ValueError):
                ollama_url = normalize_ollama_root(self._config.resolved_base_url)
        return OllamaEmbedder(model=embed_model, base_url=ollama_url)

    def _release_idle_mlx(self) -> None:
        if self._mlx_worker.is_alive:
            with contextlib.suppress(Exception):
                self._mlx_worker.unload_model()

    def readiness_payload(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "token": self.token,
            "db_path": str(self.store.path),
            "base_url": self._config.resolved_base_url,
            "model": self._config.default_model,
            "models": list(self._models),
        }

    def start(self) -> None:
        self._refresh_models()
        self._ensure_default_model()
        self._thread.start()

    def refresh_models(self) -> list[str]:
        return self._refresh_models()

    def _pick_default_model(
        self, models: Sequence[str], *, preset: ProviderPreset
    ) -> str:
        candidates = [m for m in models if isinstance(m, str) and m.strip()]
        if not candidates:
            return ""
        if preset is ProviderPreset.MLX_LOCAL:
            local_models = discover_local_mlx_models(
                search_dirs=self._effective_mlx_search_dirs()
            )
            chat_ready = {
                m.model_id for m in local_models if m.has_chat_template and m.model_id
            }
            for candidate in candidates:
                if candidate in chat_ready:
                    return candidate
        return candidates[0]

    def _ensure_default_model(self) -> None:
        """Ensure a working default model is selected and persisted on startup."""

        if self._models:
            needs_default = not self._config.default_model or (
                self._discovery is discover_models
                and self._config.default_model not in self._models
            )
            if needs_default:
                chosen = self._pick_default_model(
                    self._models, preset=self._config.provider_preset
                )
                if chosen:
                    updated = self._config.model_copy(update={"default_model": chosen})
                    self.store.save_runtime_config(updated)
                    self._config = updated
            return

        # When a local HTTP server (Ollama / LM Studio) isn't running at launch
        # in real runtime mode, fall back automatically to a cached Local MLX
        # checkpoint if one is ready on disk so chat works out of the box.
        if (
            self._discovery is discover_models
            and self._config.provider_preset
            in {ProviderPreset.LOCAL_OLLAMA, ProviderPreset.LOCAL_LMSTUDIO}
            and self._mlx_installed_check()
        ):
            local_models = discover_local_mlx_models(
                search_dirs=self._effective_mlx_search_dirs()
            )
            mlx_ids = sorted({m.model_id for m in local_models if m.model_id})
            if mlx_ids:
                chosen = self._pick_default_model(
                    mlx_ids, preset=ProviderPreset.MLX_LOCAL
                )
                updated = self._config.model_copy(
                    update={
                        "provider_preset": ProviderPreset.MLX_LOCAL,
                        "base_url": DEFAULT_BASE_URLS[ProviderPreset.MLX_LOCAL],
                        "allow_remote": False,
                        "default_model": chosen,
                    }
                )
                self.store.save_runtime_config(updated)
                self._config = updated
                self._models = mlx_ids

    def _refresh_models(self) -> list[str]:
        config = self._config.to_provider_config()
        try:
            if self._discovery is discover_models:
                self._models = discover_models(
                    config, search_dirs=self._effective_mlx_search_dirs()
                )
            else:
                self._models = self._discovery(config)
        except ChatError:
            self._models = []
        return list(self._models)

    def shutdown(self) -> None:
        self._stopping.set()
        self._jobs.shutdown()
        with self._runs_lock:
            runs = list(self._runs.values())
        for run in runs:
            run.abort()
        if self._thread.is_alive():
            self._server.shutdown()
        self._server.server_close()
        if self._thread.is_alive():
            self._thread.join(timeout=10)
        # A cancelled stream persists its final turn from the handler thread, so
        # the store must outlive every run that is still winding down.
        for run in runs:
            run.finished.wait(timeout=10)
        with contextlib.suppress(Exception):
            self._mlx_worker.close()
        with contextlib.suppress(Exception):
            self._rag_store.close()
        self.store.close()

    def serve_forever(self) -> None:
        self.start()
        try:
            while not self._stopping.wait(0.2):
                pass
        finally:
            self.shutdown()

    # MARK: - Runs

    def _register_run(self, run: ActiveRun) -> None:
        with self._runs_lock:
            self._runs[run.run_id] = run

    def _unregister_run(self, run_id: str) -> None:
        with self._runs_lock:
            self._runs.pop(run_id, None)

    def get_run(self, run_id: str) -> ActiveRun | None:
        with self._runs_lock:
            return self._runs.get(run_id)

    @property
    def active_run_count(self) -> int:
        with self._runs_lock:
            return len(self._runs)

    def approve(self, run_id: str, call_id: str, decision: ApprovalDecision) -> bool:
        run = self.get_run(run_id)
        if run is None:
            return False
        run.resolve(call_id, decision)
        return True

    def cancel(self, run_id: str) -> bool:
        run = self.get_run(run_id)
        if run is None:
            return False
        run.abort()
        return True

    # MARK: - Labs telemetry

    def labs_capabilities(self) -> dict[str, Any]:
        """Report live provider capabilities, discovered MLX checkpoints, and limits."""

        preset = self._config.provider_preset
        mlx_installed = bool(self._mlx_installed_check())
        is_mlx_active = preset is ProviderPreset.MLX_LOCAL
        local_models = discover_local_mlx_models(search_dirs=self._effective_mlx_search_dirs())
        worker_alive = self._mlx_worker.is_alive
        loaded_mlx_model: str | None = None
        if worker_alive:
            with contextlib.suppress(Exception):
                loaded_mlx_model = self._mlx_worker.memory_stats().loaded_model_id

        provider_kind = _PROVIDER_KIND_BY_PRESET[preset]
        whitebox_supported = mlx_installed and is_mlx_active
        lora_supported = mlx_installed and is_mlx_active
        dpo_supported = mlx_installed and is_mlx_active
        grpo_supported = mlx_installed and is_mlx_active

        unavailable_reasons: dict[str, str] = {}
        if not mlx_installed:
            reason = (
                "MLX runtime (mlx / mlx-lm) is not installed in this Python environment."
            )
            unavailable_reasons = {
                "whitebox": reason,
                "lora": reason,
                "dpo": reason,
                "grpo": reason,
            }
        elif not is_mlx_active:
            unavailable_reasons = {
                "whitebox": (
                    f"Active provider '{preset.value}' is a black-box HTTP endpoint "
                    "without hidden-state, logit-lens, or gradient access. "
                    "Switch Provider to Local MLX in Settings (⌘3)."
                ),
                "lora": (
                    f"Active provider '{preset.value}' does not support live MLX LoRA "
                    "training or adapter hot-swap. "
                    "Switch Provider to Local MLX in Settings (⌘3)."
                ),
                "dpo": (
                    f"Active provider '{preset.value}' does not expose reference/policy "
                    "weight logprobs for DPO. "
                    "Switch Provider to Local MLX in Settings (⌘3)."
                ),
                "grpo": (
                    f"Active provider '{preset.value}' does not expose weight gradients "
                    "for GRPO training. "
                    "Switch Provider to Local MLX in Settings (⌘3)."
                ),
            }

        if is_mlx_active and mlx_installed:
            provenance = "live_mlx"
        elif preset is ProviderPreset.LOCAL_OLLAMA:
            provenance = "live_ollama"
        else:
            provenance = "numpy_reference"

        active_adapter = self.active_adapter_info()
        return {
            "active_provider": preset.value,
            "provider_kind": provider_kind,
            "active_model": self._config.default_model,
            "loaded_mlx_model": loaded_mlx_model,
            **active_adapter,
            "mlx_installed": mlx_installed,
            "mlx_worker_alive": worker_alive,
            "whitebox_supported": whitebox_supported,
            "lora_supported": lora_supported,
            "dpo_supported": dpo_supported,
            "grpo_supported": grpo_supported,
            "provenance": provenance,
            "local_mlx_models": [model.to_dict() for model in local_models],
            "unavailable_reasons": unavailable_reasons,
        }

    def labs_memory(self) -> dict[str, Any]:
        """Report the 48 GB unified-memory budget envelope and live usage."""

        snap = self._memory_lease.snapshot()
        payload = snap.to_dict()
        available = snap.available_for_model_bytes
        payload["usage_fraction"] = (
            round(min(1.0, snap.committed_bytes / available), 4)
            if available > 0
            else 0.0
        )
        return payload

    # MARK: - Tools and config

    def registry_for(self, workspace_path: str) -> ToolRegistry:
        registry = default_registry(WorkspaceSandbox(workspace_path))
        for name, policy in self._config.tool_policies.items():
            if name in registry.names():
                registry.set_policy(name, policy)
        return registry

    def tool_descriptions(self) -> list[dict[str, Any]]:
        return describe_tools(self.registry_for(str(Path.home())))

    def update_config(self, patch: dict[str, Any]) -> RuntimeConfig:
        merged = self._config.model_dump(mode="json")
        if (
            "provider_preset" in patch
            and "base_url" not in patch
            and patch["provider_preset"] != self._config.provider_preset.value
        ):
            merged["base_url"] = ""
        merged.update(patch)
        config = RuntimeConfig.model_validate_json(json.dumps(merged))
        self.store.save_runtime_config(config)
        self._config = config
        return config

    def update_tool_policy(self, request: ToolPolicyUpdateRequest) -> list[dict[str, Any]]:
        registry = self.registry_for(str(Path.home()))
        updates = request.policies if request.policies is not None else {}
        if request.tool_name is not None and request.policy is not None:
            updates = {request.tool_name: request.policy}
        for name in updates:
            if name not in registry.names():
                raise StoreError(f"unknown tool: {name}")
        policies = dict(self._config.tool_policies)
        policies.update(updates)
        self._config = self._config.model_copy(update={"tool_policies": policies})
        self.store.save_runtime_config(self._config)
        return self.tool_descriptions()

    def provider_config(
        self, *, model_id: str | None = None, overrides: dict[str, str] | None = None
    ) -> ProviderConfig:
        preset = self._config.provider_preset
        base_url = self._config.resolved_base_url
        if overrides:
            if "preset" in overrides:
                try:
                    preset = ProviderPreset(overrides["preset"])
                except ValueError:
                    raise DaemonError(f"unknown provider preset: {overrides['preset']}") from None
                if not overrides.get("base_url") and preset != self._config.provider_preset:
                    base_url = DEFAULT_BASE_URLS[preset]
            if overrides.get("base_url"):
                base_url = overrides["base_url"]
            model_id = model_id or overrides.get("model") or self._config.default_model
        return ProviderConfig(
            preset=preset,
            base_url=base_url,
            model_id=model_id if model_id is not None else self._config.default_model,
            allow_remote=self._config.allow_remote,
            adapter_path=self._config.adapter_path,
            adapter_scale=self._config.adapter_scale,
        )

    # MARK: - Turn execution

    def stream_turn(
        self,
        thread_id: str,
        request: SendMessageRequest,
        api_key: str | None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> tuple[ActiveRun, list[AgentEvent]]:
        """Persist the user turn and run one loop turn, returning its events.

        The daemon's HTTP layer forwards these events as SSE frames; tests use the
        returned list directly.
        """

        thread = self.store.get_thread(thread_id)
        workspace = request.workspace_path or thread.workspace_path
        if request.workspace_path and request.workspace_path != thread.workspace_path:
            thread = self.store.update_thread(thread_id, workspace_path=request.workspace_path)
        thread_model = (
            thread.model_id
            if thread.provider_preset == self._config.provider_preset.value
            else ""
        )
        model_id = request.model_id or self._config.default_model or thread_model
        if not model_id:
            self._refresh_models()
            self._ensure_default_model()
            model_id = self._config.default_model
        effort = request.reasoning_effort or self._config.reasoning_effort
        run_config = self._config.to_run_config(
            model_id=model_id, system_prompt=thread.system_prompt or self._config.system_prompt
        ).model_copy(update={"reasoning_effort": effort, "max_steps": self._config.max_steps})
        if request.temperature is not None:
            run_config = run_config.model_copy(update={"temperature": request.temperature})

        if thread.title.strip() in {"", DEFAULT_THREAD_TITLE} and thread.turn_count == 0:
            derived_title = derive_thread_title(request.content)
            if derived_title != thread.title:
                thread = self.store.update_thread(thread_id, title=derived_title)

        self.store.append_turn(thread_id, ChatRole.USER.value, request.content, model_id=model_id)
        assistant_turn = self.store.append_turn(
            thread_id,
            ChatRole.ASSISTANT.value,
            status=TurnStatus.STREAMING,
            model_id=model_id,
            config_snapshot={
                "model_id": model_id,
                "reasoning_effort": effort.value,
                "temperature": run_config.temperature,
                "top_p": run_config.top_p,
                "max_tokens": run_config.max_tokens,
                "max_steps": run_config.max_steps,
                "provider_preset": self._config.provider_preset.value,
                "base_url": self._config.resolved_base_url,
                "adapter_path": self._config.adapter_path,
                "adapter_scale": self._config.adapter_scale,
            },
        )

        run = ActiveRun(
            run_id=uuid.uuid4().hex,
            thread_id=thread_id,
            turn_id=assistant_turn.id,
        )
        self._register_run(run)

        history = self._history(thread_id)
        sandbox = WorkspaceSandbox(workspace)
        registry = self.registry_for(workspace)
        provider = create_chat_provider(
            self.provider_config(model_id=model_id),
            api_key=api_key,
            worker=self._mlx_worker,
            lease_manager=self._memory_lease,
        )
        loop = ChatAgentLoop(
            provider=provider,
            registry=registry,
            sandbox=sandbox,
            run_config=run_config,
            request_approval=run.request_approval,
            cancel=run.cancel,
            session_approvals=run.session_approvals,
            rag_retriever=self._rag_retriever,
            rag_config=thread.rag_config,
            rag_embedder_factory=self.rag_embedder_for,
        )

        events: list[AgentEvent] = [
            RunStartedEvent(
                run_id=run.run_id,
                thread_id=thread_id,
                turn_id=assistant_turn.id,
                model_id=model_id,
            )
        ]
        if on_event is not None:
            on_event(events[0])
        try:
            for event in loop.run(history, run_id=run.run_id, turn_id=assistant_turn.id):
                events.append(event)
                if on_event is not None:
                    on_event(event)
        finally:
            self._unregister_run(run.run_id)
            if on_event is None:
                # Without a streaming sink this call owns the whole run.
                run.finished.set()
        return run, events

    def persist_stream(
        self,
        run: ActiveRun,
        events: Sequence[AgentEvent],
        state: _StreamState,
    ) -> None:
        """Persist the assistant turn from the stream's final state."""

        completed = state.completed
        if completed is not None:
            status = completed.status
            self.store.update_turn(
                run.turn_id,
                content=completed.content,
                reasoning_text=completed.reasoning.text,
                reasoning_provenance=completed.reasoning.provenance,
                thinking_tokens=completed.metrics.thinking_tokens,
                prompt_tokens=completed.metrics.prompt_tokens,
                completion_tokens=completed.metrics.completion_tokens,
                cached_prompt_tokens=completed.metrics.cached_prompt_tokens,
                ttft_ms=completed.metrics.ttft_ms,
                total_ms=completed.metrics.total_ms,
                status=status,
                tool_calls=completed.tool_calls,
                rag_citations=completed.rag_citations or state.rag_citations,
                rag_meta=completed.rag_meta or state.rag_meta,
            )
            return
        cancelled = any(isinstance(event, CancelledEvent) for event in events)
        status = TurnStatus.CANCELLED if cancelled else TurnStatus.ERROR
        self.store.update_turn(
            run.turn_id,
            content=state.content,
            reasoning_text=state.reasoning,
            reasoning_provenance=state.provenance,
            thinking_tokens=state.metrics.thinking_tokens,
            prompt_tokens=state.metrics.prompt_tokens,
            completion_tokens=state.metrics.completion_tokens,
            cached_prompt_tokens=state.metrics.cached_prompt_tokens,
            ttft_ms=state.metrics.ttft_ms,
            total_ms=state.metrics.total_ms,
            status=status,
            rag_citations=state.rag_citations,
            rag_meta=state.rag_meta,
        )

    def context_preview(self, thread_id: str) -> ThreadContextPreview:
        """What the next message in ``thread_id`` would send to the model.

        Mirrors :meth:`stream_turn`'s model, instruction and tool resolution
        without starting a run or touching the store.
        """

        detail = self.store.get_thread_detail(thread_id)
        thread = detail.thread
        thread_model = (
            thread.model_id
            if thread.provider_preset == self._config.provider_preset.value
            else ""
        )
        model_id = self._config.default_model or thread_model
        registry = self.registry_for(thread.workspace_path)
        definitions = [
            registry.get(name).definition
            for name in registry.names()
            if registry.policy(name) is not ToolPolicy.DISABLED
        ]
        collection_name: str | None = None
        if thread.rag_config.is_active and thread.rag_config.collection_id:
            try:
                collection_name = self._rag_store.get_collection(
                    thread.rag_config.collection_id.strip()
                ).name
            except (RagError, StoreError):  # a missing collection only loses the label
                collection_name = None
        try:
            provider = self.provider_config(model_id=model_id)
            window = self._context_windows.get(provider)
            if provider.preset is ProviderPreset.MLX_LOCAL:
                memory = mlx_memory_info(
                    model_id,
                    self._mlx_worker.memory_stats,
                    self._mlx_worker.is_alive,
                )
            else:
                memory = self._context_windows.memory(provider)
        except (ValueError, ValidationError):
            window = ContextWindowInfo(note="The provider settings could not be read.")
            memory = ModelMemoryInfo(note="The provider settings could not be read.")
        if memory.context_tokens is not None and window.runtime_tokens is None:
            # The loaded model's real working window beats the model's maximum.
            window = window.model_copy(update={"runtime_tokens": memory.context_tokens})
        return build_context_preview(
            thread=thread,
            turns=detail.turns,
            model_id=model_id,
            app_system_prompt=self._config.system_prompt,
            tool_definitions=definitions,
            window=window,
            rag_collection_name=collection_name,
            memory=memory,
        )

    def _history(self, thread_id: str) -> list[ChatMessage]:
        # Same function the Context preview uses, so what it shows is what is sent.
        return history_messages(self.store.get_thread_detail(thread_id).turns)

    # MARK: - HTTP

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        daemon = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "PipChat/0.3"

            def log_message(self, format: str, *args: Any) -> None:
                if os.environ.get("PIP_CHAT_DEBUG"):
                    sys.stderr.write("pip-chat-daemon: " + (format % args) + "\n")

            # MARK: - Dispatch

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_PATCH(self) -> None:
                self._dispatch("PATCH")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

            def _dispatch(self, method: str) -> None:
                try:
                    parsed = urllib.parse.urlsplit(self.path)
                    segments = [segment for segment in parsed.path.split("/") if segment]
                    if method == "GET" and segments == ["healthz"]:
                        self._send_json(200, {"status": "ok"})
                        return
                    if not self._authorized():
                        self._send_error(
                            401,
                            "unauthorized",
                            "missing or invalid X-Pip-Token or Bearer token",
                        )
                        return
                    query = urllib.parse.parse_qs(parsed.query)
                    flat_query = {key: values[0] for key, values in query.items() if values}
                    self._route(method, segments, flat_query)
                except RagNotFoundError as exc:
                    self._send_error(404, exc.code, exc.message)
                except RagPathError as exc:
                    self._send_error(400, exc.code, exc.message)
                except EmbedderModelNotFoundError as exc:
                    self._send_error(400, exc.code, exc.message)
                except EmbedderUnavailableError as exc:
                    self._send_error(503, exc.code, exc.message)
                except EmbedderError as exc:
                    self._send_error(502, exc.code, exc.message)
                except RagError as exc:
                    self._send_error(400, exc.code, exc.message)
                except HeldOutLeakageError as exc:
                    self._send_error(409, exc.code, str(exc), details=exc.to_dict())
                except MemoryPressureError as exc:
                    self._send_error(409, exc.code, str(exc), details=exc.to_dict())
                except DatasetRedactionError as exc:
                    self._send_error(422, "dataset_redaction_error", str(exc))
                except PreferenceCaptureError as exc:
                    status = 404 if "not found" in str(exc).lower() else 400
                    self._send_error(status, exc.code, str(exc))
                except DatasetCurationError as exc:
                    status = 404 if "not found" in str(exc).lower() else 400
                    self._send_error(status, "dataset_error", str(exc))
                except _AdapterConflictError as exc:
                    self._send_error(409, exc.code, str(exc))
                except TrainingError as exc:
                    self._send_error(400, "training_error", str(exc))
                except ComparisonError as exc:
                    self._send_error(exc.http_status, exc.code, exc.message)
                except PromotionError as exc:
                    self._send_error(exc.http_status, exc.code, exc.message)
                except VerifierUnavailableError as exc:
                    self._send_error(503, "verifier_unavailable", str(exc))
                except StoreError as exc:
                    status = 404 if "not found" in exc.message else 400
                    self._send_error(status, exc.code, exc.message)
                except ValidationError as exc:
                    self._send_error(422, "validation_error", _validation_message(exc))
                except ChatError as exc:
                    self._send_error(400, exc.code, exc.message)
                except BrokenPipeError:
                    self.close_connection = True
                except Exception as exc:
                    self._send_error(500, "internal_error", f"{type(exc).__name__}: {exc}")

            def _authorized(self) -> bool:
                if not daemon.token:
                    return False
                header_token = self.headers.get(TOKEN_HEADER, "")
                if header_token and secrets.compare_digest(header_token, daemon.token):
                    return True
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    bearer_token = auth[len("Bearer ") :].strip()
                    if bearer_token and secrets.compare_digest(bearer_token, daemon.token):
                        return True
                return False

            def _route(self, method: str, segments: list[str], query: dict[str, str]) -> None:
                if not segments:
                    self._send_json(404, {"error": {"code": "not_found", "message": "no route"}})
                    return
                head, rest = segments[0], segments[1:]
                if head == "health" and method == "GET":
                    self._health()
                elif method == "GET" and (
                    (head == "models" and not rest)
                    or (head == "v1" and rest == ["models"])
                ):
                    self._models(query)
                elif head == "v1" and rest and rest[0] == "labs":
                    self._labs(method, rest[1:], query)
                elif head == "v1" and rest and rest[0] == "rag":
                    self._rag(method, rest[1:], query)
                elif head == "config" and method == "GET":
                    self._send_json(200, daemon.config.model_dump(mode="json"))
                elif head == "config" and method == "PUT":
                    body = self._read_json()
                    config = daemon.update_config(body)
                    self._send_json(200, config.model_dump(mode="json"))
                elif head == "tools" and method == "GET":
                    self._send_json(200, {"tools": daemon.tool_descriptions()})
                elif head == "tools" and rest == ["policy"] and method == "PUT":
                    request = ToolPolicyUpdateRequest.model_validate_json(self._read_body())
                    self._send_json(200, {"tools": daemon.update_tool_policy(request)})
                elif head == "threads":
                    self._threads(method, rest, query)
                elif head == "v1" and rest and rest[0] == "threads":
                    self._threads(method, rest[1:], query)
                elif head == "runs" and len(rest) == 2 and method == "POST":
                    self._run_action(rest[0], rest[1])
                else:
                    self._send_error(404, "not_found", f"no route for {method} {self.path}")

            # MARK: - Endpoints

            def _health(self) -> None:
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine_version": ENGINE_VERSION,
                        "uptime_s": round(time.monotonic() - daemon._started_at, 3),
                        "provider_preset": daemon.config.provider_preset.value,
                        "base_url": daemon.config.resolved_base_url,
                        "model": daemon.config.default_model,
                        "model_count": len(daemon._models),
                        "active_runs": daemon.active_run_count,
                    },
                )

            def _models(self, query: dict[str, str]) -> None:
                allowed = {"preset", "base_url", "model"}
                overrides = {
                    key: value for key, value in query.items() if key in allowed
                }
                config = daemon.provider_config(overrides=overrides or None)
                api_key = self.headers.get(API_KEY_HEADER) or None
                if daemon._discovery is discover_models:
                    models = discover_models(
                        config,
                        api_key=api_key,
                        search_dirs=daemon._effective_mlx_search_dirs(),
                    )
                else:
                    models = daemon._discovery(config, api_key=api_key)
                effective_model = config.model_id
                if not overrides or config.preset == daemon.config.provider_preset:
                    daemon._models = list(models)
                    if models and not daemon.config.default_model:
                        chosen = daemon._pick_default_model(
                            models, preset=daemon.config.provider_preset
                        )
                        if chosen:
                            updated = daemon.config.model_copy(
                                update={"default_model": chosen}
                            )
                            daemon.store.save_runtime_config(updated)
                            daemon._config = updated
                            if not effective_model:
                                effective_model = chosen
                self._send_json(
                    200,
                    {
                        "models": list(models),
                        "preset": config.preset.value,
                        "base_url": config.base_url,
                        "model": effective_model,
                    },
                )

            def _labs(
                self, method: str, segments: list[str], query: dict[str, str]
            ) -> None:
                if segments == ["verifiers"] and method == "GET":
                    from pip_workbenches.training.methods.grpo.docker_verifiers import (
                        python_verifier_available,
                    )

                    python_available, python_reason = python_verifier_available()
                    self._send_json(200, {"verifiers": [
                        {
                            "id": "math", "available": True,
                            "dialect": "exact rational polynomials in x, degree <= 8",
                            "limits": "256 characters, 64 AST nodes, 4096-bit coefficients",
                        },
                        {
                            "id": "json", "available": True,
                            "dialect": "types, properties, required, additionalProperties, "
                                       "items, enum, minimum, maximum, title, description",
                            "limits": "16 KiB input and schema, schema depth <= 20; "
                                      "numbers must round-trip through finite float",
                        },
                        {
                            "id": "python", "available": python_available,
                            "reason": python_reason,
                            "dialect": "black-box typed JSON output for private expected cases",
                            "limits": "one to eight cases, 2 seconds per case; "
                                      "128 MiB, 8 processes, 0.5 CPU, 8 MiB scratch",
                        },
                    ], "grpo_training_available": bool(
                        daemon._mlx_installed_check()
                        and daemon.config.provider_preset is ProviderPreset.MLX_LOCAL
                    )})
                    return
                if segments == ["capabilities"] and method == "GET":
                    self._send_json(200, daemon.labs_capabilities())
                    return
                if segments == ["memory"] and method == "GET":
                    self._send_json(200, daemon.labs_memory())
                    return
                if segments == ["jobs"] and method == "GET":
                    status_filter: LabJobStatus | None = None
                    raw_status = query.get("status")
                    if raw_status:
                        try:
                            status_filter = LabJobStatus(raw_status)
                        except ValueError:
                            self._send_error(
                                400,
                                "invalid_status",
                                f"unknown job status filter: {raw_status}",
                            )
                            return
                    kind_filter = query.get("kind") or None
                    jobs = daemon.jobs.list_jobs(status=status_filter, kind=kind_filter)
                    self._send_json(200, {"jobs": [job.to_dict() for job in jobs]})
                    return
                if len(segments) == 3 and segments[0] == "jobs":
                    job_id = urllib.parse.unquote(segments[1])
                    action = segments[2]
                    if action == "events" and method == "GET":
                        self._stream_lab_job_events(job_id, query)
                        return
                    if action == "cancel" and method == "POST":
                        body = self._read_json()
                        raw_reason = body.get("reason")
                        reason = (
                            raw_reason
                            if isinstance(raw_reason, str) and raw_reason.strip()
                            else "cancelled by user"
                        )
                        cancelled = daemon.jobs.cancel_job(job_id, reason=reason)
                        if cancelled is None:
                            self._send_error(
                                404, "job_not_found", f"lab job not found: {job_id}"
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "job": cancelled.to_dict(),
                                "status": cancelled.status.value,
                            },
                        )
                        return
                    if action == "pause" and method == "POST":
                        body = self._read_json()
                        raw_reason = body.get("reason")
                        reason = (
                            raw_reason
                            if isinstance(raw_reason, str) and raw_reason.strip()
                            else "paused by user"
                        )
                        try:
                            paused = daemon.jobs.pause_job(job_id, reason=reason)
                        except ValueError as exc:
                            self._send_error(409, "invalid_job_state", str(exc))
                            return
                        if paused is None:
                            self._send_error(
                                404, "job_not_found", f"lab job not found: {job_id}"
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "job": paused.to_dict(),
                                "status": paused.status.value,
                            },
                        )
                        return
                    if action == "resume" and method == "POST":
                        try:
                            resumed = daemon.jobs.resume_job(job_id)
                        except ValueError as exc:
                            self._send_error(409, "invalid_job_state", str(exc))
                            return
                        if resumed is None:
                            self._send_error(
                                404, "job_not_found", f"lab job not found: {job_id}"
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "job": resumed.to_dict(),
                                "status": resumed.status.value,
                            },
                        )
                        return
                if segments == ["datasets"] and method == "GET":
                    datasets = list_sft_datasets(daemon.datasets_dir)
                    self._send_json(200, {"datasets": datasets})
                    return
                if segments == ["datasets", "from-threads"] and method == "POST":
                    body = self._read_json()
                    self._labs_datasets_from_threads(body)
                    return
                if segments == ["datasets", "import"] and method == "POST":
                    body = self._read_json()
                    self._labs_datasets_import(body)
                    return
                if segments == ["datasets", "eval-suites"]:
                    if method == "GET":
                        suites = list_eval_suites(daemon.datasets_dir)
                        self._send_json(
                            200,
                            {"eval_suites": [s.to_summary_dict() for s in suites]},
                        )
                        return
                    if method == "POST":
                        body = self._read_json()
                        self._labs_register_eval_suite(body)
                        return
                if len(segments) == 2 and segments[0] == "datasets" and method == "GET":
                    ds_id = urllib.parse.unquote(segments[1])
                    manifest = get_sft_dataset(daemon.datasets_dir, ds_id)
                    self._send_json(200, manifest)
                    return
                if segments == ["decoder", "trace"] and method == "POST":
                    self._labs_decoder_trace(self._read_json())
                    return
                if (
                    len(segments) == 2
                    and segments[0] == "internals"
                    and segments[1] in _INTERNALS_ROUTES
                    and method == "POST"
                ):
                    self._labs_internals(_INTERNALS_ROUTES[segments[1]], self._read_json())
                    return
                if segments == ["preferences"]:
                    if method == "GET":
                        self._send_json(
                            200,
                            {
                                "preference_datasets": list_preference_datasets(
                                    daemon.preferences_dir
                                )
                            },
                        )
                        return
                    if method == "POST":
                        body = self._read_json()
                        self._send_json(201, daemon.capture_preference_pairs(body))
                        return
                if len(segments) == 2 and segments[0] == "preferences":
                    pref_id = urllib.parse.unquote(segments[1])
                    if method == "GET":
                        self._send_json(
                            200, daemon.preference_dataset_detail(pref_id)
                        )
                        return
                    if method == "DELETE":
                        self._send_json(
                            200, daemon.delete_preference_dataset(pref_id)
                        )
                        return
                if segments == ["training", "lora"] and method == "POST":
                    body = self._read_json()
                    result = daemon.start_lora_training(body)
                    self._send_json(202, result)
                    return
                if segments == ["training", "dpo"] and method == "POST":
                    body = self._read_json()
                    self._send_json(202, daemon.start_dpo_training(body))
                    return
                if segments == ["training", "grpo"] and method == "POST":
                    body = self._read_json()
                    self._send_json(202, daemon.start_grpo_training(body))
                    return
                if segments == ["adapters"] and method == "GET":
                    self._send_json(200, daemon.list_adapters_with_status())
                    return
                if segments == ["adapters", "detach"] and method == "POST":
                    self._send_json(200, daemon.detach_adapter())
                    return
                if len(segments) == 2 and segments[0] == "adapters":
                    adapter_id = urllib.parse.unquote(segments[1])
                    if method == "GET":
                        manifest = get_lora_adapter(daemon.adapters_dir, adapter_id)
                        active = daemon.active_adapter_info()
                        is_active = active["active_adapter_id"] == adapter_id
                        self._send_json(
                            200,
                            {
                                **manifest,
                                "is_active": is_active,
                                "active_scale": active["adapter_scale"] if is_active else None,
                            },
                        )
                        return
                    if method == "DELETE":
                        self._send_json(200, daemon.delete_adapter(adapter_id))
                        return
                if len(segments) == 3 and segments[0] == "adapters" and method == "POST":
                    adapter_id = urllib.parse.unquote(segments[1])
                    action = segments[2]
                    if action == "activate":
                        body = self._read_json()
                        raw_scale = body.get("scale", 1.0)
                        self._send_json(
                            200,
                            daemon.activate_adapter(adapter_id, scale=raw_scale),
                        )
                        return
                    if action == "fuse":
                        body = self._read_json()
                        raw_scale = body.get("scale")
                        raw_out = body.get("output_name")
                        dequant = bool(body.get("dequantize", False))
                        overwrite = bool(body.get("overwrite", False))
                        self._send_json(
                            200,
                            daemon.fuse_adapter(
                                adapter_id,
                                scale=raw_scale,
                                output_name=str(raw_out) if isinstance(raw_out, str) else None,
                                dequantize=dequant,
                                overwrite=overwrite,
                            ),
                        )
                        return
                # P4·3 Live Paired Compare, MLX Lessons & Human-Gated Promotion
                if segments == ["compare", "run"] and method == "POST":
                    body = self._read_json()
                    result = daemon.start_compare_run(body)
                    status_code = 200 if bool(body.get("synchronous", False)) else 202
                    self._send_json(status_code, result)
                    return
                if segments == ["compare", "evaluations"] and method == "GET":
                    split_filter = query.get("split") or None
                    self._send_json(200, daemon.list_compare_evaluations(split=split_filter))
                    return
                if (
                    len(segments) == 3
                    and segments[0] == "compare"
                    and segments[1] == "evaluations"
                    and method == "GET"
                ):
                    eval_id = urllib.parse.unquote(segments[2])
                    self._send_json(200, daemon.get_compare_evaluation(eval_id))
                    return
                if segments == ["lessons"] and method == "GET":
                    model_filter = query.get("model_id") or None
                    self._send_json(200, daemon.list_lessons(model_id=model_filter))
                    return
                if segments == ["lessons", "run"] and method == "POST":
                    body = self._read_json()
                    self._send_json(200, daemon.run_lesson(body))
                    return
                if segments == ["profiles"] and method == "GET":
                    prof_name = query.get("profile_name") or DEFAULT_PROFILE_NAME
                    self._send_json(200, daemon.describe_profiles(profile_name=prof_name))
                    return
                if segments == ["promote"] and method == "POST":
                    body = self._read_json()
                    self._send_json(200, daemon.promote_profile(body))
                    return
                if segments == ["rollback"] and method == "POST":
                    body = self._read_json()
                    self._send_json(200, daemon.rollback_profile(body))
                    return
                self._send_error(404, "not_found", f"no route for {method} {self.path}")

            def _labs_decoder_trace(self, body: dict[str, Any]) -> None:
                from pip_workbenches.decoder.processors import (
                    DecoderError,
                    UnsupportedGrammarConstructError,
                )

                try:
                    result = daemon.decoder_trace(body)
                except UnsupportedGrammarConstructError as exc:
                    self._send_error(400, "unsupported_grammar", str(exc))
                    return
                except DecoderError as exc:
                    self._send_error(400, "decoder_config_error", str(exc))
                    return
                except _DecoderUnavailableError as exc:
                    self._send_error(503, exc.code, exc.message)
                    return
                except RunCancelled as exc:
                    self._send_error(409, exc.code, exc.message)
                    return
                except ProviderUnavailableError as exc:
                    self._send_error(503, exc.code, exc.message)
                    return
                except ProviderError as exc:
                    if exc.code in _DECODER_UNAVAILABLE_CODES:
                        self._send_error(503, exc.code, exc.message)
                    elif exc.code in _DECODER_CLIENT_ERROR_CODES:
                        self._send_error(400, exc.code, exc.message)
                    else:
                        self._send_error(502, exc.code, exc.message)
                    return
                self._send_json(200, result)

            def _labs_internals(self, operation: str, body: dict[str, Any]) -> None:
                try:
                    result = daemon.internals_probe(operation, body)
                except _InternalsProbeError as exc:
                    status = _INTERNALS_STATUS_BY_CODE.get(exc.code, 400)
                    self._send_error(status, exc.code, exc.message, details=exc.details)
                    return
                except RunCancelled as exc:
                    self._send_error(409, exc.code, exc.message)
                    return
                except ProviderError as exc:
                    status = _INTERNALS_STATUS_BY_CODE.get(exc.code, 502)
                    self._send_error(status, exc.code, exc.message, details=exc.details)
                    return
                self._send_json(200, result)

            def _labs_register_eval_suite(self, body: dict[str, Any]) -> None:
                name = body.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise DatasetCurationError("eval suite 'name' must be a non-empty string")
                records = body.get("records")
                if not isinstance(records, list) or not all(
                    isinstance(r, dict) for r in records
                ):
                    raise DatasetCurationError("eval suite 'records' must be a list of objects")
                suite_id = body.get("suite_id")
                suite = register_eval_suite(
                    daemon.datasets_dir,
                    name=name,
                    records=records,
                    suite_id=str(suite_id) if isinstance(suite_id, str) and suite_id else None,
                )
                self._send_json(201, suite.to_summary_dict())

            def _labs_datasets_from_threads(self, body: dict[str, Any]) -> None:
                selections: list[ThreadSelection] = []
                raw_selections = body.get("selections")
                raw_thread_ids = body.get("thread_ids")
                raw_ranges = body.get("turn_ranges")
                ranges_map: dict[str, Any] = (
                    dict(raw_ranges) if isinstance(raw_ranges, dict) else {}
                )

                if isinstance(raw_selections, list) and raw_selections:
                    for item in raw_selections:
                        if not isinstance(item, dict) or not isinstance(
                            item.get("thread_id"), str
                        ):
                            raise DatasetCurationError(
                                "each entry in 'selections' must carry a string 'thread_id'"
                            )
                        start_seq = item.get("start_sequence", item.get("start_turn"))
                        end_seq = item.get("end_sequence", item.get("end_turn"))
                        selections.append(
                            ThreadSelection(
                                thread_id=item["thread_id"],
                                start_sequence=int(start_seq)
                                if isinstance(start_seq, int) and not isinstance(start_seq, bool)
                                else None,
                                end_sequence=int(end_seq)
                                if isinstance(end_seq, int) and not isinstance(end_seq, bool)
                                else None,
                            )
                        )
                elif isinstance(raw_thread_ids, list) and raw_thread_ids:
                    for tid in raw_thread_ids:
                        if not isinstance(tid, str) or not tid.strip():
                            raise DatasetCurationError(
                                "thread_ids must contain non-empty strings"
                            )
                        rng = ranges_map.get(tid)
                        start_seq = None
                        end_seq = None
                        if isinstance(rng, dict):
                            s_val = rng.get(
                                "start_sequence",
                                rng.get("start", rng.get("start_turn")),
                            )
                            e_val = rng.get(
                                "end_sequence",
                                rng.get("end", rng.get("end_turn")),
                            )
                            if isinstance(s_val, int) and not isinstance(s_val, bool):
                                start_seq = s_val
                            if isinstance(e_val, int) and not isinstance(e_val, bool):
                                end_seq = e_val
                        selections.append(
                            ThreadSelection(
                                thread_id=tid,
                                start_sequence=start_seq,
                                end_sequence=end_seq,
                            )
                        )
                else:
                    raise DatasetCurationError(
                        "provide non-empty 'thread_ids' or 'selections'"
                    )

                val_ratio = float(body.get("val_ratio", 0.2))
                seed = int(body.get("seed", 42))
                include_system = bool(body.get("include_system_prompt", True))
                granularity = str(body.get("granularity", "thread"))
                if granularity not in {"thread", "turn_pair"}:
                    raise DatasetCurationError(f"invalid granularity: {granularity!r}")

                eval_suite_ids = body.get("eval_suite_ids")
                if eval_suite_ids is not None and (
                    not isinstance(eval_suite_ids, list)
                    or not all(isinstance(x, str) for x in eval_suite_ids)
                ):
                    raise DatasetCurationError("eval_suite_ids must be a list of strings")
                eval_suite_path = body.get("eval_suite_path")
                held_out_records = body.get("held_out_records")
                if held_out_records is not None and (
                    not isinstance(held_out_records, list)
                    or not all(isinstance(x, dict) for x in held_out_records)
                ):
                    raise DatasetCurationError("held_out_records must be a list of objects")
                metadata_by_thread = body.get("metadata_by_thread")
                if metadata_by_thread is not None and not isinstance(metadata_by_thread, dict):
                    raise DatasetCurationError("metadata_by_thread must be an object")

                manifest = export_threads_to_sft_dataset(
                    daemon.store,
                    datasets_dir=daemon.datasets_dir,
                    selections=selections,
                    name=str(body["name"]) if isinstance(body.get("name"), str) else None,
                    dataset_id=(
                        str(body["dataset_id"])
                        if isinstance(body.get("dataset_id"), str) and body["dataset_id"]
                        else None
                    ),
                    val_ratio=val_ratio,
                    seed=seed,
                    include_system_prompt=include_system,
                    granularity="turn_pair" if granularity == "turn_pair" else "thread",
                    split_firewall=daemon._split_firewall,
                    eval_suite_ids=eval_suite_ids,
                    eval_suite_path=(
                        str(eval_suite_path)
                        if isinstance(eval_suite_path, str) and eval_suite_path
                        else None
                    ),
                    held_out_records=held_out_records,
                    metadata_by_thread=metadata_by_thread,
                )
                self._send_json(201, manifest)

            def _labs_datasets_import(self, body: dict[str, Any]) -> None:
                raw_path = body.get("path") or body.get("file_path")
                if not isinstance(raw_path, str) or not raw_path.strip():
                    raise DatasetCurationError("'path' (local JSONL file path) is required")
                raw_valid = body.get("valid_path")
                val_ratio = float(body.get("val_ratio", 0.2))
                seed = int(body.get("seed", 42))
                scrub_secrets = bool(body.get("scrub_secrets", True))
                reject_secrets = bool(body.get("reject_secrets", False))

                eval_suite_ids = body.get("eval_suite_ids")
                if eval_suite_ids is not None and (
                    not isinstance(eval_suite_ids, list)
                    or not all(isinstance(x, str) for x in eval_suite_ids)
                ):
                    raise DatasetCurationError("eval_suite_ids must be a list of strings")
                eval_suite_path = body.get("eval_suite_path")
                held_out_records = body.get("held_out_records")
                if held_out_records is not None and (
                    not isinstance(held_out_records, list)
                    or not all(isinstance(x, dict) for x in held_out_records)
                ):
                    raise DatasetCurationError("held_out_records must be a list of objects")

                manifest = import_jsonl_dataset(
                    datasets_dir=daemon.datasets_dir,
                    file_path=raw_path,
                    valid_path=(
                        str(raw_valid)
                        if isinstance(raw_valid, str) and raw_valid.strip()
                        else None
                    ),
                    name=str(body["name"]) if isinstance(body.get("name"), str) else None,
                    dataset_id=(
                        str(body["dataset_id"])
                        if isinstance(body.get("dataset_id"), str) and body["dataset_id"]
                        else None
                    ),
                    val_ratio=val_ratio,
                    seed=seed,
                    scrub_secrets=scrub_secrets,
                    reject_secrets=reject_secrets,
                    split_firewall=daemon._split_firewall,
                    eval_suite_ids=eval_suite_ids,
                    eval_suite_path=(
                        str(eval_suite_path)
                        if isinstance(eval_suite_path, str) and eval_suite_path
                        else None
                    ),
                    held_out_records=held_out_records,
                )
                self._send_json(201, manifest)

            def _stream_lab_job_events(
                self, job_id: str, query: dict[str, str]
            ) -> None:
                if daemon.jobs.get_job(job_id) is None:
                    self._send_error(404, "job_not_found", f"lab job not found: {job_id}")
                    return

                after_seq = 0
                raw_after = query.get("after_seq") or self.headers.get("Last-Event-ID")
                if raw_after:
                    try:
                        after_seq = max(0, int(raw_after))
                    except ValueError:
                        self._send_error(
                            400, "invalid_after_seq", f"invalid after_seq: {raw_after}"
                        )
                        return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                try:
                    for event in daemon.jobs.iter_events(
                        job_id,
                        after_seq=after_seq,
                        stop_event=daemon._stopping,
                    ):
                        self.wfile.write(event.to_sse_frame().encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, KeyError):
                    return

            def _rag(
                self, method: str, segments: list[str], query: dict[str, str]
            ) -> None:
                if segments == ["collections"]:
                    if method == "GET":
                        cols = daemon.rag_store.list_collections()
                        self._send_json(
                            200, {"collections": [col.to_dict() for col in cols]}
                        )
                        return
                    if method == "POST":
                        body = self._read_json()
                        self._rag_create_collection(body)
                        return
                    self._send_error(
                        405, "method_not_allowed", f"{method} /v1/rag/collections"
                    )
                    return

                if len(segments) == 2 and segments[0] == "collections":
                    col_id = urllib.parse.unquote(segments[1])
                    if method == "GET":
                        col = daemon.rag_store.get_collection(col_id)
                        docs = daemon.rag_store.list_documents(col_id)
                        payload = col.to_dict()
                        payload["documents"] = [doc.to_dict() for doc in docs]
                        self._send_json(200, payload)
                        return
                    if method == "DELETE":
                        deleted = daemon.rag_store.delete_collection(col_id)
                        if not deleted:
                            raise RagNotFoundError(f"RAG collection not found: {col_id}")
                        self._send_json(200, {"deleted": col_id})
                        return
                    self._send_error(
                        405,
                        "method_not_allowed",
                        f"{method} /v1/rag/collections/{col_id}",
                    )
                    return

                if (
                    len(segments) == 3
                    and segments[0] == "collections"
                    and segments[2] == "index"
                ):
                    col_id = urllib.parse.unquote(segments[1])
                    if method == "POST":
                        body = self._read_json()
                        self._rag_index_collection(col_id, body)
                        return
                    self._send_error(
                        405,
                        "method_not_allowed",
                        f"{method} /v1/rag/collections/{col_id}/index",
                    )
                    return

                if segments == ["query"]:
                    if method == "POST":
                        body = self._read_json()
                        self._rag_query(body)
                        return
                    self._send_error(
                        405, "method_not_allowed", f"{method} /v1/rag/query"
                    )
                    return

                self._send_error(404, "not_found", f"no route for {method} {self.path}")

            def _rag_create_collection(self, body: dict[str, Any]) -> None:
                name = body.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise RagError("name must be a non-empty string")
                raw_roots = body.get("root_paths", [])
                if not isinstance(raw_roots, list) or not all(
                    isinstance(item, str) for item in raw_roots
                ):
                    raise RagPathError("root_paths must be a list of path strings")
                strategy = body.get("chunk_strategy", ChunkStrategy.RECURSIVE_TEXT.value)
                if not isinstance(strategy, str):
                    raise RagError("chunk_strategy must be a string")
                chunk_size = body.get("chunk_size", DEFAULT_CHUNK_SIZE)
                chunk_overlap = body.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
                embed_model = body.get("embed_model", DEFAULT_EMBED_MODEL)
                if not isinstance(embed_model, str):
                    raise RagError("embed_model must be a string")
                col = daemon.rag_store.create_collection(
                    name=name,
                    root_paths=raw_roots,
                    chunk_strategy=strategy,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    embed_model=embed_model,
                    validate_roots=True,
                )
                self._send_json(201, col.to_dict())

            def _rag_index_collection(self, col_id: str, body: dict[str, Any]) -> None:
                col = daemon.rag_store.get_collection(col_id)
                raw_paths = body.get("paths")
                paths_arg: list[str] | None = None
                if raw_paths is not None:
                    if not isinstance(raw_paths, list) or not all(
                        isinstance(item, str) for item in raw_paths
                    ):
                        raise RagPathError("paths must be a list of path strings")
                    paths_arg = list(raw_paths)

                max_file_bytes = body.get("max_file_bytes", DEFAULT_MAX_FILE_BYTES)
                if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int):
                    raise RagError("max_file_bytes must be an integer")
                allow_lexical_only = bool(body.get("allow_lexical_only", False))
                background = bool(body.get("background", False))
                embedder = daemon.rag_embedder_for(col.embed_model)

                if background:
                    targets = paths_arg if paths_arg else col.root_paths
                    if not targets:
                        raise RagPathError(
                            "collection has no root_paths configured and no paths were provided"
                        )
                    allowed = (
                        [Path(r) for r in col.root_paths]
                        if (paths_arg and col.root_paths)
                        else None
                    )
                    for item in targets:
                        validate_local_path(item, allowed_roots=allowed)

                    job = daemon.jobs.create_job(
                        "rag_index",
                        title=f"Index {col.name}",
                        model_id=col.embed_model,
                        provenance=f"rag_{embedder.provider_kind}",
                        metadata={"collection_id": col_id},
                    )

                    def _run_index(ctx: LabJobContext) -> dict[str, Any]:
                        summary = daemon.rag_store.index_collection(
                            col_id,
                            embedder=embedder,
                            paths=paths_arg,
                            max_file_bytes=max_file_bytes,
                            allow_lexical_only=allow_lexical_only,
                            on_progress=lambda frac, msg: ctx.set_progress(
                                frac, message=msg
                            ),
                        )
                        return summary.to_dict()

                    daemon.jobs.run_in_background(job.id, _run_index)
                    self._send_json(
                        202,
                        {"job": job.to_dict(), "collection_id": col_id},
                    )
                    return

                summary = daemon.rag_store.index_collection(
                    col_id,
                    embedder=embedder,
                    paths=paths_arg,
                    max_file_bytes=max_file_bytes,
                    allow_lexical_only=allow_lexical_only,
                )
                updated = daemon.rag_store.get_collection(col_id)
                payload = summary.to_dict()
                payload["collection"] = updated.to_dict()
                self._send_json(200, payload)

            def _rag_query(self, body: dict[str, Any]) -> None:
                raw_query = body.get("query")
                if not isinstance(raw_query, str):
                    raise RagError("query must be a string")
                collection_id = body.get("collection_id")
                if collection_id is not None and not isinstance(collection_id, str):
                    raise RagError("collection_id must be a string")
                collection_ids = body.get("collection_ids")
                if collection_ids is not None and (
                    not isinstance(collection_ids, list)
                    or not all(isinstance(item, str) for item in collection_ids)
                ):
                    raise RagError("collection_ids must be a list of strings")

                target_ids: list[str] = []
                if isinstance(collection_id, str) and collection_id.strip():
                    target_ids.append(collection_id.strip())
                if isinstance(collection_ids, list):
                    for item in collection_ids:
                        if item.strip() and item.strip() not in target_ids:
                            target_ids.append(item.strip())
                if not target_ids:
                    raise RagError("must specify collection_id or non-empty collection_ids")

                first_col = daemon.rag_store.get_collection(target_ids[0])
                top_k = body.get("top_k", DEFAULT_TOP_K)
                rrf_alpha = body.get("rrf_alpha", DEFAULT_RRF_ALPHA)
                rrf_k = body.get("rrf_k", DEFAULT_RRF_K)
                min_score = body.get("min_score", 0.0)
                max_context_tokens = body.get("max_context_tokens")
                allow_lexical_only = bool(body.get("allow_lexical_only", False))

                embedder = daemon.rag_embedder_for(first_col.embed_model)
                result = daemon.rag_retriever.query(
                    raw_query,
                    collection_ids=target_ids,
                    embedder=embedder,
                    top_k=top_k,
                    rrf_alpha=rrf_alpha,
                    rrf_k=rrf_k,
                    min_score=min_score,
                    max_context_tokens=max_context_tokens,
                    allow_lexical_only=allow_lexical_only,
                )
                self._send_json(200, result.to_dict())

            def _threads(
                self, method: str, segments: list[str], query: dict[str, str]
            ) -> None:
                if not segments:
                    if method == "GET":
                        threads = daemon.store.list_threads(query.get("q") or None)
                        self._send_json(
                            200, {"threads": [thread.model_dump(mode="json") for thread in threads]}
                        )
                        return
                    if method == "POST":
                        create_request = ThreadCreateRequest.model_validate_json(
                            self._read_body()
                        )
                        if (
                            create_request.rag_config is not None
                            and create_request.rag_config.collection_id
                            and create_request.rag_config.collection_id.strip()
                        ):
                            daemon.rag_store.get_collection(
                                create_request.rag_config.collection_id.strip()
                            )
                        thread = daemon.store.create_thread(
                            title=create_request.title,
                            workspace_path=create_request.workspace_path,
                            model_id=create_request.model_id or daemon.config.default_model,
                            provider_preset=daemon.config.provider_preset.value,
                            system_prompt=create_request.system_prompt or "",
                            reasoning_effort=(
                                create_request.reasoning_effort or daemon.config.reasoning_effort
                            ).value,
                            rag_config=create_request.rag_config,
                        )
                        self._send_json(201, thread.model_dump(mode="json"))
                        return
                    self._send_error(405, "method_not_allowed", f"{method} /threads")
                    return

                thread_id = urllib.parse.unquote(segments[0])
                if len(segments) == 1:
                    if method == "GET":
                        detail = daemon.store.get_thread_detail(thread_id)
                        self._send_json(200, detail.model_dump(mode="json"))
                    elif method == "PATCH":
                        patch_request = ThreadPatchRequest.model_validate_json(
                            self._read_body()
                        )
                        fields = {
                            key: value
                            for key, value in patch_request.model_dump(exclude_none=True).items()
                            if key in {"title", "workspace_path", "model_id", "system_prompt"}
                        }
                        if patch_request.reasoning_effort is not None:
                            fields["reasoning_effort"] = patch_request.reasoning_effort.value
                        if patch_request.rag_config is not None:
                            if (
                                patch_request.rag_config.collection_id
                                and patch_request.rag_config.collection_id.strip()
                            ):
                                daemon.rag_store.get_collection(
                                    patch_request.rag_config.collection_id.strip()
                                )
                            fields["rag_config"] = patch_request.rag_config
                        thread = daemon.store.update_thread(thread_id, **fields)
                        self._send_json(200, thread.model_dump(mode="json"))
                    elif method == "DELETE":
                        deleted = daemon.store.delete_thread(thread_id)
                        if not deleted:
                            raise StoreError(f"thread not found: {thread_id}")
                        self._send_json(200, {"deleted": thread_id})
                    else:
                        self._send_error(
                            405, "method_not_allowed", f"{method} /threads/{thread_id}"
                        )
                    return

                action = segments[1]
                if action == "rag" and method == "PATCH":
                    rag_config = ThreadRagConfig.model_validate_json(self._read_body())
                    if rag_config.collection_id and rag_config.collection_id.strip():
                        daemon.rag_store.get_collection(rag_config.collection_id.strip())
                    thread = daemon.store.update_thread_rag(thread_id, rag_config)
                    self._send_json(200, thread.model_dump(mode="json"))
                    return
                if action == "turns" and len(segments) == 4 and segments[3] == "context":
                    if method != "PATCH":
                        self._send_error(405, "method_not_allowed", f"{method} {self.path}")
                        return
                    patch = TurnContextPatchRequest.model_validate_json(self._read_body())
                    turn = daemon.store.set_turn_context(
                        thread_id,
                        urllib.parse.unquote(segments[2]),
                        excluded=patch.excluded,
                        override_text=patch.override_text,
                        clear_override=patch.clear_override,
                        reset=patch.reset,
                    )
                    self._send_json(200, turn.model_dump(mode="json"))
                    return
                if action == "context" and method == "GET":
                    preview = daemon.context_preview(thread_id)
                    self._send_json(200, preview.model_dump(mode="json"))
                    return
                if action == "fork" and method == "POST":
                    fork_request = ForkRequest.model_validate_json(self._read_body())
                    thread = daemon.store.fork_thread(
                        thread_id,
                        fork_request.from_turn_id,
                        title=fork_request.title,
                        include_target=fork_request.include_target,
                    )
                    self._send_json(201, thread.model_dump(mode="json"))
                    return
                if action == "export" and method == "GET":
                    fmt = query.get("format", "json")
                    body = daemon.store.export_thread(thread_id, fmt)
                    content_type = (
                        "text/markdown" if fmt == "markdown" else "application/json"
                    )
                    self._send_body(200, content_type, body.encode("utf-8"))
                    return
                if action == "messages" and method == "POST":
                    send_request = SendMessageRequest.model_validate_json(self._read_body())
                    api_key = self.headers.get(API_KEY_HEADER) or None
                    self._stream_thread(thread_id, send_request, api_key)
                    return
                self._send_error(404, "not_found", f"no route for {method} {self.path}")

            def _run_action(self, run_id: str, action: str) -> None:
                if action == "approve":
                    approval_request = ApprovalRequest.model_validate_json(self._read_body())
                    if not daemon.approve(
                        run_id, approval_request.tool_call_id, approval_request.decision
                    ):
                        self._send_error(404, "run_not_found", f"run not found: {run_id}")
                        return
                    self._send_json(
                        200,
                        {"status": "accepted", "tool_call_id": approval_request.tool_call_id},
                    )
                    return
                if action == "cancel":
                    self._read_body()
                    if not daemon.cancel(run_id):
                        self._send_error(404, "run_not_found", f"run not found: {run_id}")
                        return
                    self._send_json(200, {"status": "cancelled", "run_id": run_id})
                    return
                self._send_error(404, "not_found", f"unknown run action: {action}")

            # MARK: - SSE

            def _stream_thread(
                self, thread_id: str, request: SendMessageRequest, api_key: str | None
            ) -> None:
                daemon.store.get_thread(thread_id)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                state = _StreamState()

                def forward(event: AgentEvent) -> None:
                    _absorb(state, event)
                    self._write_event(event)

                run: ActiveRun | None = None
                events: list[AgentEvent] = []
                try:
                    run, events = daemon.stream_turn(thread_id, request, api_key, forward)
                except (BrokenPipeError, ConnectionResetError):
                    if run is not None:
                        run.abort()
                    return
                except ChatError as exc:
                    failure = ErrorEvent(
                        run_id=run.run_id if run else "",
                        code=exc.code,
                        message=exc.message,
                    )
                    events.append(failure)
                    self._write_event(failure)
                finally:
                    if run is not None:
                        try:
                            daemon.persist_stream(run, events, state)
                        finally:
                            run.finished.set()

            def _write_event(self, event: AgentEvent) -> None:
                frame = f"event: {event.type}\ndata: {event_to_json(event)}\n\n"
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()

            # MARK: - Plumbing

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                if length > MAX_BODY_BYTES:
                    raise DaemonError("request body is too large")
                return self.rfile.read(length) if length else b"{}"

            def _read_json(self) -> dict[str, Any]:
                raw = self._read_body()
                try:
                    payload = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    raise DaemonError("request body is not valid JSON") from None
                if not isinstance(payload, dict):
                    raise DaemonError("request body must be a JSON object")
                return payload

            def _send_json(self, status: int, payload: Any) -> None:
                self._send_body(
                    status, "application/json", json.dumps(payload).encode("utf-8")
                )

            def _send_error(
                self,
                status: int,
                code: str,
                message: str,
                *,
                details: dict[str, Any] | None = None,
            ) -> None:
                err_obj: dict[str, Any] = {"code": code, "message": message}
                if details is not None:
                    err_obj["details"] = details
                self._send_json(status, {"error": err_obj})

            def _send_body(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    self.wfile.write(body)

        return _Handler


def _absorb(state: _StreamState, event: AgentEvent) -> None:
    """Track the deltas the daemon needs if the turn never completes cleanly."""

    kind = event.type
    if kind == "content_delta":
        state.content += getattr(event, "text", "")
    elif kind == "reasoning_delta":
        state.reasoning += getattr(event, "text", "")
        state.provenance = getattr(event, "provenance", state.provenance)
    elif kind == "metrics":
        state.metrics = getattr(event, "metrics", state.metrics)
    elif kind == "tool_result" and isinstance(event, ToolResultEvent):
        state.tool_calls.append(
            ToolCallRecord(
                call_id=event.call_id,
                tool_name=event.tool_name,
                risk_level=state.risks.get(event.call_id, ToolRiskLevel.READ),
                approval_status=event.approval_status,
                output_text=event.output_text,
                is_error=event.is_error,
                duration_ms=event.duration_ms,
            )
        )
    elif kind == "rag_retrieved" and isinstance(event, RagRetrievedEvent):
        state.rag_citations = list(event.citations)
        state.rag_meta = RagTurnMeta(
            collection_id=event.collection_id,
            query=event.query,
            used_tokens=event.used_tokens,
            max_context_tokens=event.max_context_tokens,
            timing_ms=dict(event.timing_ms),
            lexical_only=event.lexical_only,
        )
    elif kind == "tool_call_started" and isinstance(event, ToolCallStartedEvent):
        state.risks[event.call_id] = event.risk_level
        state.arguments[event.call_id] = dict(event.arguments)
    elif kind == "turn_completed":
        state.completed = event if isinstance(event, TurnCompletedEvent) else None
        if state.completed is not None:
            state.content = state.completed.content
            state.reasoning = state.completed.reasoning.text
            state.provenance = state.completed.reasoning.provenance
            state.metrics = state.completed.metrics
            state.tool_calls = list(state.completed.tool_calls)
            if state.completed.rag_citations:
                state.rag_citations = list(state.completed.rag_citations)
            if state.completed.rag_meta is not None:
                state.rag_meta = state.completed.rag_meta


def _validation_message(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return "invalid request body"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ()))
    return f"{location}: {first.get('msg', 'invalid value')}"


# MARK: - CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pip_chat.daemon",
        description="Pip agentic chat daemon (loopback HTTP + SSE).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="loopback bind address")
    parser.add_argument("--port", type=int, default=0, help="port (0 picks a free one)")
    parser.add_argument(
        "--db",
        default=os.environ.get("PIP_CHAT_DB"),
        help="SQLite database path (default: ~/Library/Application Support/Pip/chat.db)",
    )
    parser.add_argument(
        "--rag-db",
        default=os.environ.get("PIP_RAG_DB"),
        help="RAG SQLite database path (default: ~/Library/Application Support/Pip/rag.db)",
    )
    parser.add_argument("--base-url", default=None, help="override the chat provider base URL")
    parser.add_argument("--model", default=None, help="override the default model id")
    parser.add_argument(
        "--token",
        default=None,
        help="reuse a known token instead of generating one (tests only)",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help=(
            "exit when this process is no longer our parent (the app that launched us "
            "quit, crashed or was force-quit); omit when running by hand"
        ),
    )
    return parser


def parent_is_gone(expected_parent_pid: int | None, current_parent_pid: int) -> bool:
    """True once the launching app has gone and this daemon was orphaned.

    An orphaned process is re-parented (to launchd/init), so its parent pid no
    longer matches the pid the app passed in. ``None`` disables the watch.
    """

    if expected_parent_pid is None:
        return False
    return current_parent_pid != expected_parent_pid


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.parent_pid is not None and args.parent_pid <= 1:
        sys.stderr.write("pip-chat-daemon: --parent-pid must be a real process id\n")
        return 2
    if parent_is_gone(args.parent_pid, os.getppid()):
        # The app vanished before we even started.
        return 0
    try:
        daemon = ChatDaemon(
            host=args.host,
            port=args.port,
            db_path=args.db,
            rag_db_path=args.rag_db,
            base_url=args.base_url,
            model=args.model,
            token=args.token,
        )
    except (DaemonError, StoreError, ValidationError, OSError) as exc:
        sys.stderr.write(f"pip-chat-daemon: {exc}\n")
        return 2

    stop = threading.Event()

    def _stop(signum: int, frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    daemon.start()
    sys.stdout.write(READY_PREFIX + json.dumps(daemon.readiness_payload()) + "\n")
    sys.stdout.flush()

    try:
        while not stop.wait(0.2):
            if parent_is_gone(args.parent_pid, os.getppid()):
                # The app's end of our pipes may already be closed.
                with contextlib.suppress(OSError):
                    sys.stderr.write("pip-chat-daemon: the Pip app is gone; shutting down\n")
                    sys.stderr.flush()
                break
    finally:
        daemon.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
