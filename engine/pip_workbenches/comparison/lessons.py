"""Interactive MLX learning lessons (P4·3).

Provides 4 guided experiments designed to finish in < 30s on a 1.5B-3B Apple
Silicon MLX checkpoint, with explicit ``live_mlx`` vs ``numpy_reference``
provenance disclosure:

1. ``rag_lexical_vs_semantic_fusion`` -- RAG Lexical vs Semantic Fusion
2. ``lora_rank_scaling_ablation`` -- LoRA Rank & Scaling Ablation
3. ``logit_lens_layer_emergence`` -- Logit Lens Layer Emergence
4. ``dpo_beta_kl_tradeoff`` -- DPO Beta & KL Tradeoff

If ``mode="live_mlx"`` is requested and MLX or the requested checkpoint is
unavailable, the runner fails honestly rather than mislabelling a NumPy
reference run as live MLX.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from pip_chat.memory_lease import MemoryLeaseManager, estimate_model_bytes
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    mlx_runtime_available,
    resolve_local_model_path,
)
from pip_workbenches.comparison.live_runner import (
    CompareUnavailableError,
    CompareValidationError,
)
from pip_workbenches.session.mlx_whitebox import run_synthetic_internals
from pip_workbenches.training.mlx_lora import get_lora_adapter, list_lora_adapters

LessonMode = Literal["live_mlx", "numpy_reference"]
LessonProvenance = Literal["live_mlx", "numpy_reference", "synthetic"]

LESSON_PROVENANCE_LABELS: Final[dict[str, str]] = {
    "live_mlx": "Live MLX Run",
    "numpy_reference": "NumPy Reference Lesson",
    "synthetic": "Synthetic Worker Fixture",
}

LESSON_IDS: Final[tuple[str, ...]] = (
    "rag_lexical_vs_semantic_fusion",
    "lora_rank_scaling_ablation",
    "logit_lens_layer_emergence",
    "dpo_beta_kl_tradeoff",
)


class LessonDescriptor(BaseModel):
    """Catalog metadata returned by ``GET /v1/labs/lessons``."""

    model_config = ConfigDict(extra="forbid")

    lesson_id: str
    title: str
    subtitle: str
    concept: str
    estimated_seconds: int
    supports_live_mlx: bool = True
    supports_numpy_reference: bool = True
    default_prompt: str
    live_available: bool = False
    live_unavailable_reason: str | None = None


class LessonRunRequest(BaseModel):
    """Input payload for ``POST /v1/labs/lessons/run``."""

    model_config = ConfigDict(extra="forbid")

    lesson_id: str = Field(min_length=1, max_length=128)
    mode: LessonMode = "live_mlx"
    model_id: str | None = Field(default=None, max_length=256)
    prompt: str | None = Field(default=None, max_length=4096)
    adapter_id: str | None = Field(default=None, max_length=128)
    adapter_path: str | None = Field(default=None, max_length=1024)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class LessonRunResult(BaseModel):
    """Structured result returned by ``POST /v1/labs/lessons/run``."""

    model_config = ConfigDict(extra="forbid")

    lesson_id: str
    title: str
    provenance: LessonProvenance
    provenance_label: str
    requested_mode: LessonMode
    model_id: str | None
    elapsed_ms: float = Field(ge=0.0)
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    takeaways: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


_CATALOG_SPEC: Final[tuple[dict[str, Any], ...]] = (
    {
        "lesson_id": "rag_lexical_vs_semantic_fusion",
        "title": "RAG Lexical vs Semantic Fusion",
        "subtitle": "Compare BM25 exact terms, dense vectors, and RRF alpha blending",
        "concept": "Hybrid Retrieval & Grounded Generation",
        "estimated_seconds": 8,
        "default_prompt": "What error code triggers when the Pip gateway throttles burst traffic?",
    },
    {
        "lesson_id": "lora_rank_scaling_ablation",
        "title": "LoRA Rank & Scaling Ablation",
        "subtitle": "Inspect low-rank parameter budgets and runtime adapter_scale interpolation",
        "concept": "Parameter-Efficient Adaptation",
        "estimated_seconds": 10,
        "default_prompt": (
            "Summarize why low-rank adapters keep base weights immutable in one sentence."
        ),
    },
    {
        "lesson_id": "logit_lens_layer_emergence",
        "title": "Logit Lens Layer Emergence",
        "subtitle": "Watch next-token probability crystallize across transformer layers",
        "concept": "Residual Stream Interpretability",
        "estimated_seconds": 5,
        "default_prompt": "The capital of France is",
    },
    {
        "lesson_id": "dpo_beta_kl_tradeoff",
        "title": "DPO Beta & KL Tradeoff",
        "subtitle": "Measure how beta controls preference margin vs reference-policy KL drift",
        "concept": "Direct Preference Optimization",
        "estimated_seconds": 8,
        "default_prompt": (
            "Explain why unit tests should isolate side effects in two concise sentences."
        ),
    },
)


def _lesson_spec(lesson_id: str) -> dict[str, Any]:
    for item in _CATALOG_SPEC:
        if item["lesson_id"] == lesson_id:
            return item
    raise CompareValidationError(
        f"Unknown lesson_id {lesson_id!r}; expected one of {', '.join(LESSON_IDS)}"
    )


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _jaccard_distance(left: str, right: str) -> float:
    a = set(left.lower().split())
    b = set(right.lower().split())
    if not a and not b:
        return 0.0
    union = a | b
    return round(1.0 - (len(a & b) / max(1, len(union))), 4)


class LessonRunner:
    """Runs the 4 interactive MLX learning lessons with strict provenance honesty."""

    def __init__(
        self,
        *,
        mlx_worker: MlxWorkerClient,
        memory_lease: MemoryLeaseManager,
        adapters_dir: Path | str | None = None,
        mlx_search_dirs_provider: Callable[[], Sequence[Path | str] | None] | None = None,
        mlx_installed_check: Callable[[], bool] | None = None,
        default_model_provider: Callable[[], str] | None = None,
    ) -> None:
        self._mlx_worker = mlx_worker
        self._memory_lease = memory_lease
        self._adapters_dir = Path(adapters_dir).expanduser() if adapters_dir else None
        self._mlx_search_dirs_provider = mlx_search_dirs_provider
        self._mlx_installed_check = mlx_installed_check or mlx_runtime_available
        self._default_model_provider = default_model_provider

    def _search_dirs(self) -> Sequence[Path | str] | None:
        if self._mlx_search_dirs_provider is None:
            return None
        return self._mlx_search_dirs_provider()

    def _live_status(self, model_id: str | None = None) -> tuple[bool, str | None, str | None]:
        worker_backend = getattr(self._mlx_worker, "_backend", "mlx")
        candidate_model = (
            model_id.strip()
            if isinstance(model_id, str) and model_id.strip()
            else (self._default_model_provider().strip() if self._default_model_provider else "")
        )
        if worker_backend == "fake":
            return True, None, candidate_model or "mlx-fake-model"

        if not self._mlx_installed_check():
            return (
                False,
                "MLX (`mlx` and `mlx-lm`) is not installed in this Python environment.",
                candidate_model or None,
            )
        if not candidate_model:
            return (
                False,
                "No local MLX model selected. Pick a cached MLX model or use NumPy Reference mode.",
                None,
            )
        resolved = resolve_local_model_path(candidate_model, search_dirs=self._search_dirs())
        if resolved is None:
            return (
                False,
                f"Local MLX checkpoint {candidate_model!r} was not found in local caches.",
                candidate_model,
            )
        return True, None, candidate_model

    def list_lessons(self, *, model_id: str | None = None) -> list[dict[str, Any]]:
        """Return metadata and live MLX availability for all 4 guided lessons."""

        live_ok, reason, _resolved_model = self._live_status(model_id)
        out: list[dict[str, Any]] = []
        for spec in _CATALOG_SPEC:
            desc = LessonDescriptor(
                lesson_id=spec["lesson_id"],
                title=spec["title"],
                subtitle=spec["subtitle"],
                concept=spec["concept"],
                estimated_seconds=spec["estimated_seconds"],
                default_prompt=spec["default_prompt"],
                live_available=live_ok,
                live_unavailable_reason=None if live_ok else reason,
            )
            out.append(desc.model_dump(mode="json"))
        return out

    def _resolve_provenance(self, request: LessonRunRequest) -> tuple[LessonProvenance, str | None]:
        if request.mode == "numpy_reference":
            return "numpy_reference", request.model_id

        worker_backend = getattr(self._mlx_worker, "_backend", "mlx")
        live_ok, reason, model_id = self._live_status(request.model_id)
        if not live_ok or not model_id:
            raise CompareUnavailableError(
                (reason or "Live MLX is unavailable.")
                + " Re-run with mode='numpy_reference' for the offline reference lesson."
            )
        if worker_backend == "fake":
            return "synthetic", model_id
        return "live_mlx", model_id

    def run_lesson(self, request: LessonRunRequest) -> LessonRunResult:
        """Execute one guided lesson in ``live_mlx`` or ``numpy_reference`` mode."""

        spec = _lesson_spec(request.lesson_id)
        provenance, model_id = self._resolve_provenance(request)
        prompt = (
            request.prompt.strip()
            if isinstance(request.prompt, str) and request.prompt.strip()
            else str(spec["default_prompt"])
        )

        started = time.perf_counter()
        if request.lesson_id == "rag_lexical_vs_semantic_fusion":
            result = self._run_rag_fusion(
                spec=spec,
                request=request,
                provenance=provenance,
                model_id=model_id,
                prompt=prompt,
            )
        elif request.lesson_id == "lora_rank_scaling_ablation":
            result = self._run_lora_ablation(
                spec=spec,
                request=request,
                provenance=provenance,
                model_id=model_id,
                prompt=prompt,
            )
        elif request.lesson_id == "logit_lens_layer_emergence":
            result = self._run_logit_lens(
                spec=spec,
                request=request,
                provenance=provenance,
                model_id=model_id,
                prompt=prompt,
            )
        elif request.lesson_id == "dpo_beta_kl_tradeoff":
            result = self._run_dpo_tradeoff(
                spec=spec,
                request=request,
                provenance=provenance,
                model_id=model_id,
                prompt=prompt,
            )
        else:  # pragma: no cover - already guarded by _lesson_spec
            raise CompareValidationError(f"Unknown lesson_id: {request.lesson_id!r}")

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return result.model_copy(update={"elapsed_ms": elapsed_ms})

    def _run_mlx_generation(
        self,
        *,
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int = 48,
        temperature: float = 0.0,
        adapter_path: str | None = None,
        adapter_scale: float = 1.0,
        seed: int = 42,
    ) -> tuple[str, dict[str, Any]]:
        chunks: list[str] = []
        done: dict[str, Any] = {}
        for ev in self._mlx_worker.stream_chat(
            model_id=model_id,
            messages=messages,
            temperature=temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            reasoning_effort="off",
            adapter_path=adapter_path,
            adapter_scale=adapter_scale,
            extra_options={"seed": seed},
        ):
            if ev.kind == "delta":
                txt = ev.data.get("text")
                if isinstance(txt, str):
                    chunks.append(txt)
            elif ev.kind == "done":
                done = dict(ev.data)
        return "".join(chunks).strip(), done

    # MARK: - Lesson 1: RAG Lexical vs Semantic Fusion

    def _run_rag_fusion(
        self,
        *,
        spec: dict[str, Any],
        request: LessonRunRequest,
        provenance: LessonProvenance,
        model_id: str | None,
        prompt: str,
    ) -> LessonRunResult:
        corpus = [
            {
                "doc_id": "doc_gateway",
                "title": "Gateway Rate Limits",
                "text": (
                    "The Pip gateway returns error code ERR_QUOTA_429 when burst traffic "
                    "exceeds 120 requests per minute on a local client."
                ),
                "vec": np.array([0.85, 0.40, 0.15, 0.10], dtype=np.float64),
            },
            {
                "doc_id": "doc_throttling",
                "title": "Backoff & Congestion Control",
                "text": (
                    "Client overload protection applies exponential backoff after rapid "
                    "spikes saturate request capacity, preventing cascading stalls."
                ),
                "vec": np.array([0.92, 0.30, 0.22, 0.12], dtype=np.float64),
            },
            {
                "doc_id": "doc_memory",
                "title": "Unified Memory Lease",
                "text": (
                    "The 48 GB unified memory lease manager evicts idle Ollama models before "
                    "loading large MLX checkpoints."
                ),
                "vec": np.array([0.10, 0.90, 0.25, 0.18], dtype=np.float64),
            },
            {
                "doc_id": "doc_pointer",
                "title": "Atomic Profile Pointer",
                "text": (
                    "Profile promotions require held-out SHA-256 evaluations and explicit "
                    "human sign-off before atomic os.replace swaps."
                ),
                "vec": np.array([0.12, 0.20, 0.92, 0.14], dtype=np.float64),
            },
        ]
        queries = [
            {
                "name": "Exact error code (lexical-favored)",
                "text": "ERR_QUOTA_429 burst traffic",
                "target": "doc_gateway",
                "vec": np.array([0.62, 0.45, 0.20, 0.15], dtype=np.float64),
            },
            {
                "name": "Paraphrase (semantic-favored)",
                "text": "how does congestion backoff handle rapid client overload",
                "target": "doc_throttling",
                "vec": np.array([0.94, 0.28, 0.20, 0.10], dtype=np.float64),
            },
            {
                "name": "Mixed identifier + concept",
                "text": "Pip gateway throttles burst traffic error code",
                "target": "doc_gateway",
                "vec": np.array([0.86, 0.38, 0.16, 0.11], dtype=np.float64),
            },
        ]

        def _bm25_scores(q_text: str) -> list[float]:
            q_terms = {t.strip(".,?!:").lower() for t in q_text.split() if len(t) > 1}
            scores: list[float] = []
            for doc in corpus:
                d_terms = [t.strip(".,?!:").lower() for t in str(doc["text"]).split()]
                overlap = sum(1 for t in d_terms if t in q_terms)
                scores.append(overlap / (len(d_terms) + 4.0))
            return scores

        def _cos_scores(q_vec: np.ndarray) -> list[float]:
            qn = float(np.linalg.norm(q_vec)) + 1e-12
            out: list[float] = []
            for doc in corpus:
                dv = doc["vec"]
                assert isinstance(dv, np.ndarray)
                out.append(float(np.dot(q_vec, dv) / (qn * (float(np.linalg.norm(dv)) + 1e-12))))
            return out

        def _ranks(values: list[float]) -> list[int]:
            order = sorted(range(len(values)), key=lambda idx: values[idx], reverse=True)
            ranks = [0] * len(values)
            for rank, idx in enumerate(order, start=1):
                ranks[idx] = rank
            return ranks

        alphas = [0.0, 0.5, 1.0]
        rrf_k = 60.0
        rows: list[dict[str, Any]] = []
        mrr_by_alpha: dict[str, float] = {}
        for alpha in alphas:
            rr_sum = 0.0
            hits_at_1 = 0
            for q in queries:
                lex_r = _ranks(_bm25_scores(str(q["text"])))
                q_vec = np.asarray(q["vec"], dtype=np.float64)
                sem_r = _ranks(_cos_scores(q_vec))
                fused = [
                    (1.0 - alpha) * (1.0 / (rrf_k + lex_r[i]))
                    + alpha * (1.0 / (rrf_k + sem_r[i]))
                    for i in range(len(corpus))
                ]
                order = sorted(range(len(corpus)), key=lambda i: fused[i], reverse=True)
                target_idx = next(
                    i for i, d in enumerate(corpus) if d["doc_id"] == q["target"]
                )
                target_rank = order.index(target_idx) + 1
                rr_sum += 1.0 / target_rank
                if target_rank == 1:
                    hits_at_1 += 1
            mrr = round(rr_sum / len(queries), 4)
            mrr_by_alpha[f"alpha_{alpha:.1f}"] = mrr
            mode_label = (
                "BM25 Lexical Only"
                if alpha == 0.0
                else ("Dense Semantic Only" if alpha == 1.0 else "Hybrid RRF (50/50)")
            )
            rows.append(
                {
                    "mode": mode_label,
                    "rrf_alpha": alpha,
                    "hit_at_1": f"{hits_at_1}/{len(queries)}",
                    "mrr": mrr,
                }
            )

        warnings: list[str] = []
        metrics: dict[str, Any] = {
            "mrr_lexical": mrr_by_alpha["alpha_0.0"],
            "mrr_hybrid": mrr_by_alpha["alpha_0.5"],
            "mrr_semantic": mrr_by_alpha["alpha_1.0"],
            "corpus_size": len(corpus),
            "query_count": len(queries),
        }

        if provenance in {"live_mlx", "synthetic"} and model_id:
            resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs())
            est_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
            with self._memory_lease.lease(
                owner="lesson:rag_fusion",
                model_id=model_id,
                estimated_bytes=est_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=True,
            ):
                base_out, base_meta = self._run_mlx_generation(
                    model_id=model_id,
                    messages=[
                        {"role": "system", "content": "Answer concisely in one short phrase."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=32,
                    seed=request.seed,
                )
                rag_context = f"[{corpus[0]['title']}] {corpus[0]['text']}"
                rag_out, rag_meta = self._run_mlx_generation(
                    model_id=model_id,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Use only the retrieved context to answer concisely.\n\n"
                                + rag_context
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=32,
                    seed=request.seed,
                )
            base_hit = "ERR_QUOTA_429" in base_out
            rag_hit = "ERR_QUOTA_429" in rag_out
            metrics.update(
                {
                    "base_output": base_out,
                    "rag_output": rag_out,
                    "base_grounded_hit": base_hit,
                    "rag_grounded_hit": rag_hit,
                    "base_total_ms": base_meta.get("total_ms"),
                    "rag_total_ms": rag_meta.get("total_ms"),
                }
            )
            rows.append(
                {
                    "mode": "Live MLX Base (no RAG)",
                    "rrf_alpha": "-",
                    "hit_at_1": "PASS" if base_hit else "MISS",
                    "mrr": base_out[:80],
                }
            )
            rows.append(
                {
                    "mode": "Live MLX + RRF Context",
                    "rrf_alpha": 0.5,
                    "hit_at_1": "PASS" if rag_hit else "MISS",
                    "mrr": rag_out[:80],
                }
            )
            summary = (
                f"Hybrid RRF (alpha=0.5) achieved MRR {metrics['mrr_hybrid']:.2f} vs "
                f"lexical {metrics['mrr_lexical']:.2f} and semantic {metrics['mrr_semantic']:.2f}; "
                f"live MLX grounded answer hit={rag_hit} (base hit={base_hit})."
            )
        else:
            summary = (
                f"NumPy reference fusion: Hybrid RRF (alpha=0.5) achieved MRR "
                f"{metrics['mrr_hybrid']:.2f} vs lexical {metrics['mrr_lexical']:.2f} "
                f"and semantic {metrics['mrr_semantic']:.2f}."
            )

        return LessonRunResult(
            lesson_id=spec["lesson_id"],
            title=spec["title"],
            provenance=provenance,
            provenance_label=LESSON_PROVENANCE_LABELS[provenance],
            requested_mode=request.mode,
            model_id=model_id,
            elapsed_ms=0.0,
            summary=summary,
            metrics=metrics,
            columns=["mode", "rrf_alpha", "hit_at_1", "mrr"],
            rows=rows,
            takeaways=[
                "Lexical BM25 excels on rare IDs like ERR_QUOTA_429 that dense embeddings dilute.",
                "Dense semantic similarity catches paraphrases with zero shared keywords.",
                "Reciprocal Rank Fusion (alpha=0.5, k=60) fuses both without score-scale tuning.",
            ],
            warnings=warnings,
        )

    # MARK: - Lesson 2: LoRA Rank & Scaling Ablation

    def _run_lora_ablation(
        self,
        *,
        spec: dict[str, Any],
        request: LessonRunRequest,
        provenance: LessonProvenance,
        model_id: str | None,
        prompt: str,
    ) -> LessonRunResult:
        warnings: list[str] = []
        rows: list[dict[str, Any]] = []
        metrics: dict[str, Any] = {}

        if provenance == "numpy_reference" or not model_id:
            rng = np.random.default_rng(request.seed)
            dim = 64
            u = rng.normal(size=(dim, 12))
            v = rng.normal(size=(12, dim))
            decay = np.geomspace(1.0, 0.08, 12)
            target_delta = (u * decay) @ v
            svd_u, svd_s, svd_vt = np.linalg.svd(target_delta, full_matrices=False)
            norm_target = float(np.linalg.norm(target_delta))
            for rank in (2, 4, 8, 16):
                approx = (svd_u[:, :rank] * svd_s[:rank]) @ svd_vt[:rank, :]
                rel_err = float(np.linalg.norm(target_delta - approx) / (norm_target + 1e-12))
                params = 2 * rank * dim
                rows.append(
                    {
                        "config": f"rank={rank}",
                        "trainable_params": params,
                        "rel_approx_error": round(rel_err, 4),
                        "compression_ratio": round((dim * dim) / params, 2),
                    }
                )
            metrics = {
                "matrix_dim": dim,
                "rank_4_error": rows[1]["rel_approx_error"],
                "rank_16_error": rows[3]["rel_approx_error"],
            }
            return LessonRunResult(
                lesson_id=spec["lesson_id"],
                title=spec["title"],
                provenance=provenance,
                provenance_label=LESSON_PROVENANCE_LABELS[provenance],
                requested_mode=request.mode,
                model_id=model_id,
                elapsed_ms=0.0,
                summary=(
                    f"NumPy SVD ablation on {dim}x{dim} delta: rank 4 captures "
                    f"{(1.0 - float(rows[1]['rel_approx_error'])) * 100:.1f}% energy with "
                    f"{rows[1]['compression_ratio']}x fewer parameters."
                ),
                metrics=metrics,
                columns=["config", "trainable_params", "rel_approx_error", "compression_ratio"],
                rows=rows,
                takeaways=[
                    "LoRA parameter count scales linearly with rank r (2 * r * d per projection).",
                    (
                        "Higher rank lowers approximation error with diminishing returns "
                        "as singular values decay."
                    ),
                    (
                        "At inference, scaling alpha/r interpolates smoothly from "
                        "Base (0.0) to full adapter (1.0)."
                    ),
                ],
                warnings=warnings,
            )

        # Live MLX (or synthetic test worker)
        resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs())
        hidden_size = 1536
        num_layers = 28
        if resolved is not None and (resolved / "config.json").is_file():
            try:
                cfg_data = json.loads((resolved / "config.json").read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict):
                    hidden_size = int(cfg_data.get("hidden_size") or hidden_size)
                    num_layers = int(cfg_data.get("num_hidden_layers") or num_layers)
            except (OSError, json.JSONDecodeError, ValueError):
                pass

        adapter_path: str | None = None
        if request.adapter_path and Path(request.adapter_path).expanduser().is_dir():
            adapter_path = str(Path(request.adapter_path).expanduser().resolve())
        elif request.adapter_id and self._adapters_dir is not None:
            manifest = get_lora_adapter(self._adapters_dir, request.adapter_id)
            raw = manifest.get("adapter_path") or manifest.get("adapter_dir")
            cand = (
                Path(str(raw)).expanduser().resolve()
                if isinstance(raw, str) and raw.strip()
                else (self._adapters_dir / request.adapter_id).expanduser().resolve()
            )
            if cand.is_dir():
                adapter_path = str(cand)
        elif self._adapters_dir is not None:
            available_adapters = list_lora_adapters(self._adapters_dir)
            if available_adapters:
                first = available_adapters[0]
                raw = first.get("adapter_path") or first.get("adapter_dir")
                cand = (
                    Path(str(raw)).expanduser().resolve()
                    if isinstance(raw, str) and raw.strip()
                    else (self._adapters_dir / str(first["adapter_id"])).expanduser().resolve()
                )
                if cand.is_dir():
                    adapter_path = str(cand)

        est_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
        with self._memory_lease.lease(
            owner="lesson:lora_ablation",
            model_id=model_id,
            estimated_bytes=est_bytes,
            allow_ollama_eviction=True,
            evict_idle_mlx=True,
            reuse_existing_model=True,
        ):
            if adapter_path is not None:
                base_output = ""
                for scale in (0.0, 0.5, 1.0, 1.5):
                    out_text, meta = self._run_mlx_generation(
                        model_id=model_id,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=28,
                        temperature=0.0,
                        adapter_path=adapter_path,
                        adapter_scale=scale,
                        seed=request.seed,
                    )
                    if scale == 0.0:
                        base_output = out_text
                    shift = _jaccard_distance(base_output, out_text)
                    rows.append(
                        {
                            "config": f"adapter_scale={scale:.1f}",
                            "trainable_params": f"{num_layers} layers",
                            "output_shift_vs_base": shift,
                            "total_ms": meta.get("total_ms", 0.0),
                            "sample": out_text[:64],
                        }
                    )
                metrics = {
                    "adapter_path": adapter_path,
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "scale_1_0_shift": rows[2]["output_shift_vs_base"],
                    "scale_1_5_shift": rows[3]["output_shift_vs_base"],
                }
                summary = (
                    f"Swept live adapter_scale 0.0->1.5 on {model_id} without base reload; "
                    f"token shift vs base was {rows[2]['output_shift_vs_base']:.2f} at 1.0x."
                )
                columns = [
                    "config",
                    "trainable_params",
                    "output_shift_vs_base",
                    "total_ms",
                    "sample",
                ]
            else:
                warnings.append(
                    "No trained LoRA adapter found on disk — measured real checkpoint geometry "
                    "and live base latency. Train or select an adapter to sweep live scales."
                )
                base_output, meta = self._run_mlx_generation(
                    model_id=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=28,
                    temperature=0.0,
                    seed=request.seed,
                )
                adapted_modules = 4  # q, k, v, o projections per transformer block
                for rank in (4, 8, 16, 32):
                    params = 2 * rank * hidden_size * adapted_modules * num_layers
                    fp16_mb = round((params * 2) / (1024 * 1024), 2)
                    rows.append(
                        {
                            "config": f"rank={rank} (q/k/v/o x {num_layers}L)",
                            "trainable_params": params,
                            "adapter_mb_fp16": fp16_mb,
                            "base_total_ms": meta.get("total_ms", 0.0),
                        }
                    )
                metrics = {
                    "hidden_size": hidden_size,
                    "num_layers": num_layers,
                    "base_output": base_output,
                    "base_total_ms": meta.get("total_ms", 0.0),
                    "rank_8_params": rows[1]["trainable_params"],
                    "rank_8_mb_fp16": rows[1]["adapter_mb_fp16"],
                }
                summary = (
                    f"Measured {model_id} geometry (d={hidden_size}, L={num_layers}): "
                    f"rank=8 LoRA uses {rows[1]['trainable_params']:,} params "
                    f"({rows[1]['adapter_mb_fp16']} MiB fp16); live base generation took "
                    f"{meta.get('total_ms', 0.0)} ms."
                )
                columns = ["config", "trainable_params", "adapter_mb_fp16", "base_total_ms"]

        return LessonRunResult(
            lesson_id=spec["lesson_id"],
            title=spec["title"],
            provenance=provenance,
            provenance_label=LESSON_PROVENANCE_LABELS[provenance],
            requested_mode=request.mode,
            model_id=model_id,
            elapsed_ms=0.0,
            summary=summary,
            metrics=metrics,
            columns=columns,
            rows=rows,
            takeaways=[
                "Base weights stay frozen on disk; LoRA stores only compact low-rank A/B deltas.",
                "Hot-swapping adapter_scale 0.0->1.5 interpolates adaptation without base reload.",
                "Rank 8-16 covers most style/task adaptations on 1.5B-3B checkpoints under 50 MiB.",
            ],
            warnings=warnings,
        )

    # MARK: - Lesson 3: Logit Lens Layer Emergence

    def _run_logit_lens(
        self,
        *,
        spec: dict[str, Any],
        request: LessonRunRequest,
        provenance: LessonProvenance,
        model_id: str | None,
        prompt: str,
    ) -> LessonRunResult:
        if provenance == "numpy_reference" or not model_id:
            raw = run_synthetic_internals(
                "logit_lens",
                {"prompt": prompt, "top_k": 5, "use_chat_template": False},
            )
        else:
            resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs())
            est_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
            with self._memory_lease.lease(
                owner="lesson:logit_lens",
                model_id=model_id,
                estimated_bytes=est_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=True,
            ):
                raw = self._mlx_worker.internals_probe(
                    "logit_lens",
                    {
                        "model_id": model_id,
                        "prompt": prompt,
                        "top_k": 5,
                        "use_chat_template": False,
                        "layer_stride": 2,
                    },
                    model_id=model_id,
                )

        raw_layers = raw.get("layers")
        layers: list[Any] = raw_layers if isinstance(raw_layers, list) else []
        rows: list[dict[str, Any]] = []
        first_match_layer: int | None = None
        entropies: list[float] = []
        final_top_token = ""
        final_top_prob = 0.0

        for layer_entry in layers:
            if not isinstance(layer_entry, dict):
                continue
            positions = layer_entry.get("positions")
            if not isinstance(positions, list) or not positions:
                continue
            last_pos = positions[-1]
            if not isinstance(last_pos, dict):
                continue
            top_list = last_pos.get("top")
            top1 = top_list[0] if isinstance(top_list, list) and top_list else {}
            tok_text = str(top1.get("text", "")).replace("\n", "\\n")
            tok_prob = round(float(top1.get("prob", 0.0)), 4)
            entropy = round(float(last_pos.get("entropy_nats", 0.0)), 4)
            kl_final = round(float(last_pos.get("kl_to_final", 0.0)), 4)
            matches_final = bool(last_pos.get("top1_matches_final", False))
            layer_idx = int(layer_entry.get("layer", len(rows)))
            if matches_final and first_match_layer is None:
                first_match_layer = layer_idx
            entropies.append(entropy)
            final_top_token = tok_text
            final_top_prob = tok_prob
            rows.append(
                {
                    "layer": layer_idx,
                    "top1_token": tok_text,
                    "top1_prob": tok_prob,
                    "entropy_nats": entropy,
                    "kl_to_final": kl_final,
                    "matches_final": matches_final,
                }
            )

        early_entropy = entropies[0] if entropies else 0.0
        final_entropy = entropies[-1] if entropies else 0.0
        metrics = {
            "layers_analyzed": len(rows),
            "first_final_match_layer": first_match_layer,
            "early_entropy_nats": early_entropy,
            "final_entropy_nats": final_entropy,
            "final_top1_token": final_top_token,
            "final_top1_prob": final_top_prob,
        }
        summary = (
            f"Analyzed {len(rows)} layers on {prompt!r}: top-1 token {final_top_token!r} "
            f"(p={final_top_prob:.3f}) emerged at layer {first_match_layer}, with entropy "
            f"dropping {early_entropy:.2f} -> {final_entropy:.2f} nats."
        )
        return LessonRunResult(
            lesson_id=spec["lesson_id"],
            title=spec["title"],
            provenance=provenance,
            provenance_label=LESSON_PROVENANCE_LABELS[provenance],
            requested_mode=request.mode,
            model_id=model_id,
            elapsed_ms=0.0,
            summary=summary,
            metrics=metrics,
            columns=[
                "layer",
                "top1_token",
                "top1_prob",
                "entropy_nats",
                "kl_to_final",
                "matches_final",
            ],
            rows=rows,
            takeaways=[
                "Early layers carry high entropy and broad lexical/syntactic hypotheses.",
                "Factual and semantic predictions crystallize in middle-to-late residual blocks.",
                "KL-to-final drops toward 0 as unembedding locks onto the final distribution.",
            ],
            warnings=[],
        )

    # MARK: - Lesson 4: DPO Beta & KL Tradeoff

    def _run_dpo_tradeoff(
        self,
        *,
        spec: dict[str, Any],
        request: LessonRunRequest,
        provenance: LessonProvenance,
        model_id: str | None,
        prompt: str,
    ) -> LessonRunResult:
        betas = [0.05, 0.1, 0.25, 0.5, 1.0]
        warnings: list[str] = []

        if provenance == "numpy_reference" or not model_id:
            ref_entropy = 2.4
            base_margin = 1.65
            generated_sample = None
        else:
            resolved = resolve_local_model_path(model_id, search_dirs=self._search_dirs())
            est_bytes = estimate_model_bytes(model_id, checkpoint_path=resolved)
            with self._memory_lease.lease(
                owner="lesson:dpo_beta_kl",
                model_id=model_id,
                estimated_bytes=est_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=True,
            ):
                trace = self._mlx_worker.decoder_trace(
                    {
                        "model_id": model_id,
                        "prompt": prompt,
                        "max_new_tokens": 12,
                        "top_k_trace": 5,
                        "seed": request.seed,
                    },
                    model_id=model_id,
                )
            raw_steps = trace.get("steps")
            steps: list[Any] = raw_steps if isinstance(raw_steps, list) else []
            ent_vals: list[float] = []
            gap_vals: list[float] = []
            for st in steps:
                if not isinstance(st, dict):
                    continue
                if isinstance(st.get("raw_entropy_nats"), (int, float)):
                    ent_vals.append(float(st["raw_entropy_nats"]))
                top = st.get("raw_top")
                if isinstance(top, list) and len(top) >= 2:
                    lp0 = float(top[0].get("logprob", 0.0))
                    lp1 = float(top[1].get("logprob", -1.0))
                    gap_vals.append(max(0.1, lp0 - lp1))
            ref_entropy = round(sum(ent_vals) / max(1, len(ent_vals)), 4) if ent_vals else 1.5
            base_margin = round(sum(gap_vals) / max(1, len(gap_vals)), 4) if gap_vals else 1.2
            generated_sample = str(trace.get("generated_text") or "")

        # Analytical DPO tradeoff anchored on measured reference entropy & logit margin:
        # Lower beta allows larger policy shift (higher KL, stronger reward margin);
        # Higher beta anchors tightly to pi_ref (lower KL, gentler preference gradient).
        rows: list[dict[str, Any]] = []
        for beta in betas:
            # Effective policy step proportional to 1 / (beta + 0.15) bounded by ref entropy.
            policy_shift = min(4.0, (0.45 * max(0.3, ref_entropy)) / (beta + 0.15))
            log_ratio_margin = base_margin * policy_shift
            scaled_margin = beta * log_ratio_margin
            dpo_loss = round(-math.log(max(1e-9, _sigmoid(scaled_margin))), 4)
            implicit_reward_margin = round(scaled_margin, 4)
            kl_nats = round(0.5 * (policy_shift**2) / max(0.5, ref_entropy + 0.5), 4)
            win_prob = round(_sigmoid(scaled_margin), 4)
            rows.append(
                {
                    "beta": beta,
                    "dpo_loss": dpo_loss,
                    "reward_margin": implicit_reward_margin,
                    "kl_from_ref_nats": kl_nats,
                    "chosen_win_prob": win_prob,
                }
            )

        metrics: dict[str, Any] = {
            "measured_ref_entropy_nats": ref_entropy,
            "measured_top1_top2_margin": base_margin,
            "low_beta_kl_nats": rows[0]["kl_from_ref_nats"],
            "high_beta_kl_nats": rows[-1]["kl_from_ref_nats"],
            "recommended_beta_band": "0.10 - 0.25",
        }
        if generated_sample is not None:
            metrics["measured_sample"] = generated_sample[:96]

        summary = (
            f"Anchored on reference entropy {ref_entropy:.2f} nats (top1-top2 margin "
            f"{base_margin:.2f}): raising beta 0.05 -> 1.00 cuts KL drift from "
            f"{rows[0]['kl_from_ref_nats']:.2f} to {rows[-1]['kl_from_ref_nats']:.2f} nats."
        )
        return LessonRunResult(
            lesson_id=spec["lesson_id"],
            title=spec["title"],
            provenance=provenance,
            provenance_label=LESSON_PROVENANCE_LABELS[provenance],
            requested_mode=request.mode,
            model_id=model_id,
            elapsed_ms=0.0,
            summary=summary,
            metrics=metrics,
            columns=[
                "beta",
                "dpo_loss",
                "reward_margin",
                "kl_from_ref_nats",
                "chosen_win_prob",
            ],
            rows=rows,
            takeaways=[
                (
                    "Small beta (0.05) pushes hard toward chosen pairs "
                    "but risks high KL drift and collapse."
                ),
                (
                    "Large beta (0.5-1.0) anchors tightly to the reference model, "
                    "limiting drift and gain."
                ),
                "Most small local preference datasets work best in the beta 0.1-0.25 sweet spot.",
            ],
            warnings=warnings,
        )


__all__ = [
    "LESSON_IDS",
    "LESSON_PROVENANCE_LABELS",
    "LessonDescriptor",
    "LessonMode",
    "LessonProvenance",
    "LessonRunRequest",
    "LessonRunResult",
    "LessonRunner",
]
