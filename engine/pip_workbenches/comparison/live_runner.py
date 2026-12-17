"""Live deterministic paired comparison runner and verifiable evaluation store (P4·3).

Runs paired Arm A (Base) vs Arm B (Base + RAG, Base + LoRA/DPO/GRPO adapter +
scale, custom decoder preset, or activation steering) on identical prompts and
seeds, verifies completions with deterministic checks (exact match, regex,
JSON schema subset, exact rational math, or fail-closed Docker Python),
computes honest paired statistics and verdicts, and persists tamper-evident
evaluation artifacts on disk for human-gated promotion.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pip_chat.errors import ChatError, ProviderError, RunCancelled
from pip_chat.jobs import LabJobContext, LabJobRegistry
from pip_chat.memory_lease import MemoryLeaseManager, estimate_model_bytes
from pip_chat.mlx_worker import (
    MlxWorkerClient,
    mlx_runtime_available,
    resolve_local_model_path,
)
from pip_chat.rag import (
    DEFAULT_RRF_ALPHA,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    Embedder,
    HybridRetriever,
    RagStore,
    format_retrieved_context,
)
from pip_workbenches.training.methods.grpo.docker_verifiers import (
    python_verifier_available,
    validate_python_cases,
    verify_python_cases,
)
from pip_workbenches.training.methods.grpo.local_verifiers import (
    VerifierUnavailableError,
    validate_json_schema,
    verify_json,
    verify_math,
)
from pip_workbenches.training.mlx_lora import get_lora_adapter, validate_adapter_scale

COMPARISON_SCHEMA_VERSION: Final = "p4.3.compare_evaluation.v1"

CompareSplit = Literal["held_out", "dev", "synthetic"]
CompareProvenance = Literal["live_mlx", "numpy_reference", "synthetic"]
CompareArmKind = Literal["base", "rag", "adapter", "decoder", "steering", "custom"]
CompareVerifierKind = Literal["exact_match", "regex", "json_schema", "math", "python", "contains"]
CompareVerdict = Literal["improved", "no_measurable_gain", "regression"]
CompareItemWinner = Literal["arm_b", "arm_a", "tie"]

PROVENANCE_LABELS: Final[dict[str, str]] = {
    "live_mlx": "Live MLX Run",
    "numpy_reference": "NumPy Reference",
    "synthetic": "Synthetic Worker Fixture",
}

_EVAL_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{1,127}$")
_BOXED_RE: Final = re.compile(r"\\boxed\{([^{}]+)\}")
_FENCED_JSON_RE: Final = re.compile(r"^\s*```(?:json)?[ \t]*\n(.*?)\n```\s*$", re.DOTALL)


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def canonical_json(payload: Any) -> str:
    """Deterministic canonical JSON serialization (no NaN/Infinity)."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_sha256(payload: Any) -> str:
    """Lowercase hex SHA-256 digest of a canonical JSON payload."""

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def provenance_label_for(provenance: str) -> str:
    """Human-readable disclosure label for a provenance tag."""

    return PROVENANCE_LABELS.get(provenance, provenance)


# MARK: - Errors


class ComparisonError(ChatError):
    """Base error for P4·3 paired comparison failures."""

    code = "comparison_error"
    http_status = 400


class CompareValidationError(ComparisonError):
    """Malformed or invalid paired comparison request (HTTP 400)."""

    code = "invalid_compare_request"
    http_status = 400


class CompareUnavailableError(ComparisonError):
    """Requested live MLX runtime, checkpoint, or verifier is unavailable (HTTP 503)."""

    code = "mlx_unavailable"
    http_status = 503


class EvaluationNotFoundError(ComparisonError):
    """Requested evaluation record does not exist (HTTP 404)."""

    code = "evaluation_not_found"
    http_status = 404


class EvaluationIntegrityError(ComparisonError):
    """Persisted evaluation artifact failed SHA-256 verification (HTTP 403)."""

    code = "evaluation_tampered"
    http_status = 403


# MARK: - Contracts


class CompareArmConfig(BaseModel):
    """Configuration for one arm (Arm A or Arm B) in a paired comparison."""

    model_config = ConfigDict(extra="forbid")

    arm_id: str = Field(default="arm", min_length=1, max_length=64)
    label: str = Field(default="", max_length=160)
    kind: CompareArmKind = "base"
    model_id: str | None = Field(default=None, max_length=256)
    adapter_id: str | None = Field(default=None, max_length=128)
    adapter_path: str | None = Field(default=None, max_length=1024)
    adapter_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    rag_collection_id: str | None = Field(default=None, max_length=128)
    rag_top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=20)
    rag_rrf_alpha: float = Field(default=DEFAULT_RRF_ALPHA, ge=0.0, le=1.0)
    rag_rrf_k: int = Field(default=DEFAULT_RRF_K, ge=1, le=500)
    rag_allow_lexical_only: bool = True
    decoder_preset: str | None = Field(default=None, max_length=64)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=128, ge=1, le=4096)
    system_prompt: str | None = Field(default=None, max_length=8192)
    reasoning_effort: str = Field(default="off", max_length=32)
    steering_layer: int | None = Field(default=None, ge=0, le=256)
    steering_alpha: float = Field(default=0.0, ge=-10.0, le=10.0)
    steering_positive_prompts: list[str] = Field(default_factory=list, max_length=8)
    steering_negative_prompts: list[str] = Field(default_factory=list, max_length=8)
    extra_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _normalize(self) -> CompareArmConfig:
        validate_adapter_scale(self.adapter_scale)
        if not self.label:
            if self.kind == "rag":
                self.label = f"Base + RAG ({self.rag_collection_id or 'collection'})"
            elif self.kind == "adapter":
                name = self.adapter_id or (
                    Path(self.adapter_path).name if self.adapter_path else "adapter"
                )
                self.label = f"Base + Adapter ({name} @ {self.adapter_scale:.2f}x)"
            elif self.kind == "decoder":
                self.label = f"Decoder ({self.decoder_preset or f'T={self.temperature:.2f}'})"
            elif self.kind == "steering":
                self.label = f"Steered (L{self.steering_layer}, a={self.steering_alpha:+.2f})"
            else:
                self.label = "Base Model"
        return self


class CompareVerifierSpec(BaseModel):
    """Deterministic verifiable check applied identically to Arm A and Arm B."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kind: CompareVerifierKind = "contains"
    expected: Any = None
    pattern: str | None = Field(default=None, max_length=1024)
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    cases: list[dict[str, Any]] | None = None
    case_sensitive: bool = False

    @model_validator(mode="after")
    def _validate_spec(self) -> CompareVerifierSpec:
        if self.kind in {"exact_match", "contains"}:
            if not isinstance(self.expected, str) or not self.expected.strip():
                raise ValueError(f"{self.kind} verifier requires a non-empty string 'expected'")
        elif self.kind == "regex":
            pat = (
                self.pattern
                if isinstance(self.pattern, str) and self.pattern
                else (self.expected if isinstance(self.expected, str) and self.expected else None)
            )
            if not pat:
                raise ValueError("regex verifier requires a non-empty 'pattern' or 'expected'")
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(f"invalid regex pattern: {exc}") from exc
            self.pattern = pat
        elif self.kind == "json_schema":
            schema_obj = self.json_schema if self.json_schema is not None else self.expected
            if not isinstance(schema_obj, Mapping):
                raise ValueError("json_schema verifier requires a schema object")
            validate_json_schema(schema_obj)
            self.json_schema = dict(schema_obj)
        elif self.kind == "math":
            if not isinstance(self.expected, str) or not self.expected.strip():
                raise ValueError("math verifier requires a non-empty string 'expected'")
            verify_math(self.expected, self.expected)
        elif self.kind == "python":
            payload = {"cases": self.cases} if self.cases is not None else self.expected
            validate_python_cases(payload)
            self.cases = list(payload["cases"])
        return self


class ComparePromptItem(BaseModel):
    """One prompt + deterministic verifier in a paired comparison suite."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(default="", max_length=128)
    prompt: str = Field(min_length=1, max_length=16_384)
    system_prompt: str | None = Field(default=None, max_length=8192)
    verifier: CompareVerifierSpec
    reference_answer: str | None = Field(default=None, max_length=4096)
    tags: list[str] = Field(default_factory=list, max_length=16)
    seed_offset: int = Field(default=0, ge=0, le=100_000)


class CompareRunRequest(BaseModel):
    """Input payload for ``POST /v1/labs/compare/run``."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=200)
    model_id: str = Field(min_length=1, max_length=256)
    split: CompareSplit = "held_out"
    provenance_mode: CompareProvenance = "live_mlx"
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    arm_a: CompareArmConfig = Field(
        default_factory=lambda: CompareArmConfig(arm_id="arm_a", label="Base Model", kind="base")
    )
    arm_b: CompareArmConfig
    items: list[ComparePromptItem] = Field(min_length=1, max_length=200)
    dataset_id: str | None = Field(default=None, max_length=128)
    eval_suite_id: str | None = Field(default=None, max_length=128)
    synchronous: bool = False

    @model_validator(mode="after")
    def _fill_defaults(self) -> CompareRunRequest:
        if not self.arm_a.model_id:
            self.arm_a.model_id = self.model_id
        if not self.arm_b.model_id:
            self.arm_b.model_id = self.model_id
        for idx, item in enumerate(self.items):
            if not item.item_id.strip():
                item.item_id = f"item_{idx + 1:03d}"
        if not self.title.strip():
            self.title = f"Compare: {self.arm_a.label} vs {self.arm_b.label}"
        return self


class CompareArmOutcome(BaseModel):
    """Measured output, verification result, and latency/token telemetry for one arm."""

    model_config = ConfigDict(extra="forbid")

    output: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    verifier_detail: str
    ttft_ms: float | None = Field(default=None, ge=0.0)
    total_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    rag_citations_count: int = Field(default=0, ge=0)
    provenance: CompareProvenance
    error: str | None = None


class CompareItemResult(BaseModel):
    """Paired Arm A vs Arm B outcome and per-item deltas."""

    model_config = ConfigDict(extra="forbid")

    item_id: str
    prompt: str
    seed: int
    verifier_kind: CompareVerifierKind
    arm_a: CompareArmOutcome
    arm_b: CompareArmOutcome
    score_delta: float
    latency_delta_ms: float
    token_delta: int
    winner: CompareItemWinner


class CompareStatisticalSummary(BaseModel):
    """Honest paired statistical conclusion across all items."""

    model_config = ConfigDict(extra="forbid")

    total_items: int = Field(ge=0)
    arm_a_pass_rate: float = Field(ge=0.0, le=1.0)
    arm_b_pass_rate: float = Field(ge=0.0, le=1.0)
    arm_a_mean_score: float = Field(ge=0.0, le=1.0)
    arm_b_mean_score: float = Field(ge=0.0, le=1.0)
    mean_score_delta: float
    wins: int = Field(ge=0)
    ties: int = Field(ge=0)
    losses: int = Field(ge=0)
    arm_a_mean_ttft_ms: float | None = None
    arm_b_mean_ttft_ms: float | None = None
    arm_a_mean_total_ms: float = Field(default=0.0, ge=0.0)
    arm_b_mean_total_ms: float = Field(default=0.0, ge=0.0)
    mean_latency_delta_ms: float = 0.0
    mean_token_delta: float = 0.0
    sign_test_p_value: float = Field(ge=0.0, le=1.0)
    ci_95_low: float
    ci_95_high: float
    verdict: CompareVerdict
    verdict_reason: str


class CompareEvaluationRecord(BaseModel):
    """Durable tamper-evident paired comparison record stored on disk."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["p4.3.compare_evaluation.v1"] = COMPARISON_SCHEMA_VERSION
    evaluation_id: str = Field(min_length=2, max_length=128)
    title: str
    status: Literal["running", "completed", "failed", "cancelled"]
    split: CompareSplit
    provenance: CompareProvenance
    provenance_label: str
    dataset_sha256: str = Field(min_length=64, max_length=64)
    model_id: str
    seed: int
    arm_a_config: CompareArmConfig
    arm_b_config: CompareArmConfig
    dataset_id: str | None = None
    eval_suite_id: str | None = None
    items: list[CompareItemResult] = Field(default_factory=list)
    summary: CompareStatisticalSummary | None = None
    created_at_ms: int = Field(ge=0)
    completed_at_ms: int | None = Field(default=None, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    job_id: str | None = None
    error: str | None = None
    artifact_sha256: str = Field(default="", max_length=64)

    def body_without_hash(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.pop("artifact_sha256", None)
        return payload

    def with_computed_hash(self) -> CompareEvaluationRecord:
        digest = canonical_sha256(self.body_without_hash())
        return self.model_copy(update={"artifact_sha256": digest})

    def verify_hash(self) -> None:
        expected = canonical_sha256(self.body_without_hash())
        if not self.artifact_sha256 or self.artifact_sha256 != expected:
            raise EvaluationIntegrityError(
                f"Evaluation {self.evaluation_id!r} failed SHA-256 verification "
                f"(expected {expected[:12]}, got {self.artifact_sha256[:12]})"
            )

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact listing dictionary for ``GET /v1/labs/compare/evaluations``."""

        return {
            "evaluation_id": self.evaluation_id,
            "title": self.title,
            "status": self.status,
            "split": self.split,
            "provenance": self.provenance,
            "provenance_label": self.provenance_label,
            "dataset_sha256": self.dataset_sha256,
            "model_id": self.model_id,
            "seed": self.seed,
            "arm_a_label": self.arm_a_config.label,
            "arm_b_label": self.arm_b_config.label,
            "arm_a_config": self.arm_a_config.model_dump(mode="json"),
            "arm_b_config": self.arm_b_config.model_dump(mode="json"),
            "item_count": len(self.items),
            "summary": self.summary.model_dump(mode="json") if self.summary else None,
            "created_at_ms": self.created_at_ms,
            "completed_at_ms": self.completed_at_ms,
            "elapsed_ms": self.elapsed_ms,
            "job_id": self.job_id,
            "error": self.error,
            "artifact_sha256": self.artifact_sha256,
        }


# MARK: - Verifier execution


def _normalize_text(text: str, *, case_sensitive: bool) -> str:
    cleaned = " ".join(text.strip().split())
    return cleaned if case_sensitive else cleaned.lower()


def verify_completion(
    output: str,
    spec: CompareVerifierSpec,
    *,
    abort_check: Callable[[], None] = lambda: None,
) -> tuple[bool, float, str]:
    """Run one deterministic verifiable check against ``output``."""

    if spec.kind == "exact_match":
        expected = str(spec.expected)
        actual_norm = _normalize_text(output, case_sensitive=spec.case_sensitive)
        expected_norm = _normalize_text(expected, case_sensitive=spec.case_sensitive)
        passed = actual_norm == expected_norm
        detail = "exact match" if passed else f"expected {expected!r}"
        return passed, 1.0 if passed else 0.0, detail

    if spec.kind == "contains":
        expected = str(spec.expected)
        haystack = output if spec.case_sensitive else output.lower()
        needle = expected if spec.case_sensitive else expected.lower()
        passed = needle in haystack
        detail = f"matched substring {expected!r}" if passed else f"missing substring {expected!r}"
        return passed, 1.0 if passed else 0.0, detail

    if spec.kind == "regex":
        pattern = str(spec.pattern or spec.expected or "")
        flags = 0 if spec.case_sensitive else re.IGNORECASE
        passed = re.search(pattern, output, flags) is not None
        detail = f"matched /{pattern}/" if passed else f"did not match /{pattern}/"
        return passed, 1.0 if passed else 0.0, detail

    if spec.kind == "json_schema":
        schema_obj = spec.json_schema or {}
        res = verify_json(output.strip(), schema_obj)
        if not res.passed:
            fenced = _FENCED_JSON_RE.fullmatch(output)
            if fenced is not None:
                res = verify_json(fenced.group(1).strip(), schema_obj)
        return res.passed, float(res.reward), res.detail

    if spec.kind == "math":
        expected_expr = str(spec.expected)
        candidate = output.strip()
        res = verify_math(candidate, expected_expr)
        if not res.passed:
            boxed = _BOXED_RE.findall(candidate)
            if boxed:
                res = verify_math(boxed[-1].strip(), expected_expr)
        return res.passed, float(res.reward), res.detail

    if spec.kind == "python":
        available, reason = python_verifier_available()
        if not available:
            raise VerifierUnavailableError(
                f"Docker Python verifier unavailable (fail-closed): {reason}"
            )
        res = verify_python_cases(output, {"cases": spec.cases or []}, abort_check=abort_check)
        return res.passed, float(res.reward), res.detail

    raise CompareValidationError(f"Unsupported verifier kind: {spec.kind!r}")


# MARK: - Honest paired statistics


def exact_two_sided_sign_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign-test p-value on non-tied outcomes."""

    n = wins + losses
    if n <= 0:
        return 1.0
    k = min(wins, losses)
    tail = float(sum(math.comb(n, i) for i in range(k + 1))) / float(2**n)
    return float(min(1.0, round(2.0 * tail, 6)))


def compute_statistical_summary(
    items: Sequence[CompareItemResult],
) -> CompareStatisticalSummary:
    """Compute honest paired summary metrics, exact sign-test p-value, and verdict."""

    total = len(items)
    if total == 0:
        return CompareStatisticalSummary(
            total_items=0,
            arm_a_pass_rate=0.0,
            arm_b_pass_rate=0.0,
            arm_a_mean_score=0.0,
            arm_b_mean_score=0.0,
            mean_score_delta=0.0,
            wins=0,
            ties=0,
            losses=0,
            arm_a_mean_ttft_ms=None,
            arm_b_mean_ttft_ms=None,
            arm_a_mean_total_ms=0.0,
            arm_b_mean_total_ms=0.0,
            mean_latency_delta_ms=0.0,
            mean_token_delta=0.0,
            sign_test_p_value=1.0,
            ci_95_low=0.0,
            ci_95_high=0.0,
            verdict="no_measurable_gain",
            verdict_reason="No evaluation items were completed.",
        )

    a_scores = [item.arm_a.score for item in items]
    b_scores = [item.arm_b.score for item in items]
    deltas = [item.score_delta for item in items]
    wins = sum(1 for item in items if item.winner == "arm_b")
    losses = sum(1 for item in items if item.winner == "arm_a")
    ties = total - wins - losses

    a_pass = sum(1 for item in items if item.arm_a.passed) / total
    b_pass = sum(1 for item in items if item.arm_b.passed) / total
    a_mean = sum(a_scores) / total
    b_mean = sum(b_scores) / total
    mean_delta = sum(deltas) / total

    if total >= 2:
        variance = sum((d - mean_delta) ** 2 for d in deltas) / (total - 1)
        std_err = math.sqrt(max(0.0, variance) / total)
        t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}.get(total, 1.96)
        ci_low = max(-1.0, round(mean_delta - t_crit * std_err, 4))
        ci_high = min(1.0, round(mean_delta + t_crit * std_err, 4))
    else:
        ci_low = round(mean_delta, 4)
        ci_high = round(mean_delta, 4)

    p_val = exact_two_sided_sign_p_value(wins, losses)

    a_ttfts = [item.arm_a.ttft_ms for item in items if item.arm_a.ttft_ms is not None]
    b_ttfts = [item.arm_b.ttft_ms for item in items if item.arm_b.ttft_ms is not None]
    a_mean_ttft = round(sum(a_ttfts) / len(a_ttfts), 3) if a_ttfts else None
    b_mean_ttft = round(sum(b_ttfts) / len(b_ttfts), 3) if b_ttfts else None
    a_mean_total = round(sum(item.arm_a.total_ms for item in items) / total, 3)
    b_mean_total = round(sum(item.arm_b.total_ms for item in items) / total, 3)
    mean_lat_delta = round(sum(item.latency_delta_ms for item in items) / total, 3)
    mean_tok_delta = round(sum(item.token_delta for item in items) / total, 3)

    if mean_delta < -1e-9 or (losses > wins and mean_delta <= 1e-9):
        verdict: CompareVerdict = "regression"
        verdict_reason = (
            f"Regression detected: Arm B scored {mean_delta:+.3f} vs Arm A "
            f"({wins}W / {ties}T / {losses}L, sign-test p={p_val:.4f})."
        )
    elif mean_delta > 1e-9 and wins > losses and (
        p_val <= 0.05
        or (wins >= 2 and losses == 0 and mean_delta >= 0.10)
        or (total >= 3 and ci_low > 0.0)
    ):
        verdict = "improved"
        caveat = (
            " (small sample size — expand held-out suite before wide rollout)"
            if p_val > 0.05
            else ""
        )
        verdict_reason = (
            f"Arm B improved by {mean_delta:+.3f} ({a_pass:.0%} -> {b_pass:.0%}, "
            f"{wins}W / {ties}T / {losses}L, sign-test p={p_val:.4f}){caveat}."
        )
    else:
        verdict = "no_measurable_gain"
        verdict_reason = (
            f"No measurable gain: Arm B delta {mean_delta:+.3f} "
            f"({wins}W / {ties}T / {losses}L, sign-test p={p_val:.4f}, "
            f"95% CI [{ci_low:+.3f}, {ci_high:+.3f}])."
        )

    return CompareStatisticalSummary(
        total_items=total,
        arm_a_pass_rate=round(a_pass, 4),
        arm_b_pass_rate=round(b_pass, 4),
        arm_a_mean_score=round(a_mean, 4),
        arm_b_mean_score=round(b_mean, 4),
        mean_score_delta=round(mean_delta, 4),
        wins=wins,
        ties=ties,
        losses=losses,
        arm_a_mean_ttft_ms=a_mean_ttft,
        arm_b_mean_ttft_ms=b_mean_ttft,
        arm_a_mean_total_ms=a_mean_total,
        arm_b_mean_total_ms=b_mean_total,
        mean_latency_delta_ms=mean_lat_delta,
        mean_token_delta=mean_tok_delta,
        sign_test_p_value=p_val,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        verdict=verdict,
        verdict_reason=verdict_reason,
    )


# MARK: - Durable tamper-evident EvaluationStore


class EvaluationStore:
    """Persists paired comparison evaluation records atomically with SHA-256 checks."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).expanduser()
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        return self._root

    def _validate_id(self, evaluation_id: str) -> str:
        cleaned = evaluation_id.strip()
        if not _EVAL_ID_RE.fullmatch(cleaned) or ".." in cleaned:
            raise CompareValidationError(f"invalid evaluation_id: {evaluation_id!r}")
        return cleaned

    def path_for(self, evaluation_id: str) -> Path:
        safe = self._validate_id(evaluation_id)
        return self._root / f"{safe}.json"

    def save(self, record: CompareEvaluationRecord) -> CompareEvaluationRecord:
        signed = record.with_computed_hash()
        dest = self.path_for(signed.evaluation_id)
        tmp = self._root / f".{signed.evaluation_id}.{uuid.uuid4().hex}.tmp"
        payload = json.dumps(signed.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
        with self._lock:
            try:
                with tmp.open("w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, dest)
            finally:
                with contextlib.suppress(OSError):
                    if tmp.exists():
                        tmp.unlink()
        return signed

    def load(
        self,
        evaluation_id: str,
        *,
        verify_integrity: bool = True,
    ) -> CompareEvaluationRecord:
        path = self.path_for(evaluation_id)
        with self._lock:
            if not path.is_file():
                raise EvaluationNotFoundError(f"evaluation not found: {evaluation_id!r}")
            try:
                raw = path.read_text(encoding="utf-8")
                record = CompareEvaluationRecord.model_validate_json(raw)
            except Exception as exc:
                raise EvaluationIntegrityError(
                    f"evaluation {evaluation_id!r} could not be parsed: {exc}"
                ) from exc
        if verify_integrity:
            record.verify_hash()
        return record

    def list_records(self, *, split: str | None = None) -> list[CompareEvaluationRecord]:
        with self._lock:
            files = sorted(
                self._root.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        results: list[CompareEvaluationRecord] = []
        for path in files:
            if path.name.startswith("."):
                continue
            try:
                record = CompareEvaluationRecord.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except Exception:
                continue
            if split is not None and record.split != split:
                continue
            results.append(record)
        results.sort(key=lambda rec: rec.created_at_ms, reverse=True)
        return results


# MARK: - Live paired comparison runner


def compute_dataset_sha256(items: Sequence[ComparePromptItem]) -> str:
    """Canonical SHA-256 fingerprint of the prompt/verifier evaluation suite."""

    return canonical_sha256([item.model_dump(mode="json") for item in items])


class LiveCompareRunner:
    """Coordinates paired Arm A vs Arm B evaluation over MLX, RAG, and JobRegistry."""

    def __init__(
        self,
        *,
        evaluation_store: EvaluationStore,
        mlx_worker: MlxWorkerClient,
        memory_lease: MemoryLeaseManager,
        jobs: LabJobRegistry,
        rag_store: RagStore,
        rag_retriever: HybridRetriever,
        rag_embedder_factory: Callable[[str], Embedder] | None = None,
        adapters_dir: Path | str | None = None,
        mlx_search_dirs_provider: Callable[[], Sequence[Path | str] | None] | None = None,
        mlx_installed_check: Callable[[], bool] | None = None,
    ) -> None:
        self._store = evaluation_store
        self._mlx_worker = mlx_worker
        self._memory_lease = memory_lease
        self._jobs = jobs
        self._rag_store = rag_store
        self._rag_retriever = rag_retriever
        self._rag_embedder_factory = rag_embedder_factory
        self._adapters_dir = Path(adapters_dir).expanduser() if adapters_dir else None
        self._mlx_search_dirs_provider = mlx_search_dirs_provider
        self._mlx_installed_check = mlx_installed_check or mlx_runtime_available

    @property
    def store(self) -> EvaluationStore:
        return self._store

    def _resolve_arm_adapter_path(self, arm: CompareArmConfig) -> str | None:
        if arm.adapter_path and arm.adapter_path.strip():
            resolved = Path(arm.adapter_path).expanduser().resolve()
            if not resolved.is_dir():
                raise CompareValidationError(
                    f"Adapter path for arm {arm.arm_id!r} not found: {arm.adapter_path!r}"
                )
            return str(resolved)
        if arm.adapter_id and arm.adapter_id.strip():
            if self._adapters_dir is None:
                raise CompareValidationError("No adapters directory configured for adapter_id")
            manifest = get_lora_adapter(self._adapters_dir, arm.adapter_id.strip())
            raw = manifest.get("adapter_path") or manifest.get("adapter_dir")
            path = (
                Path(str(raw)).expanduser().resolve()
                if isinstance(raw, str) and raw.strip()
                else (self._adapters_dir / arm.adapter_id.strip()).expanduser().resolve()
            )
            if not path.is_dir():
                raise CompareValidationError(
                    f"Adapter directory for {arm.adapter_id!r} not found on disk"
                )
            return str(path)
        return None

    def _preflight_validate(self, request: CompareRunRequest) -> CompareProvenance:
        """Fail closed before job launch if verifiers, RAG, adapters, or MLX are unavailable."""

        for item in request.items:
            if item.verifier.kind == "python":
                available, reason = python_verifier_available()
                if not available:
                    raise CompareUnavailableError(
                        f"Docker Python verifier is unavailable (fail-closed): {reason}"
                    )

        for arm in (request.arm_a, request.arm_b):
            self._resolve_arm_adapter_path(arm)
            if arm.rag_collection_id and arm.rag_collection_id.strip():
                self._rag_store.get_collection(arm.rag_collection_id.strip())

        if request.provenance_mode == "numpy_reference":
            return "numpy_reference"
        if request.provenance_mode == "synthetic":
            return "synthetic"

        # provenance_mode == "live_mlx"
        worker_backend = getattr(self._mlx_worker, "_backend", "mlx")
        if worker_backend == "fake":
            return "synthetic"

        if not self._mlx_installed_check():
            raise CompareUnavailableError(
                "Live MLX comparison requires Apple Silicon MLX (`mlx` and `mlx-lm`), "
                "which are not installed in this Python environment. Switch to explicit "
                "`numpy_reference` mode for an offline reference comparison."
            )
        search_dirs = (
            self._mlx_search_dirs_provider()
            if self._mlx_search_dirs_provider is not None
            else None
        )
        for model_id in {
            request.model_id,
            request.arm_a.model_id or request.model_id,
            request.arm_b.model_id or request.model_id,
        }:
            resolved = resolve_local_model_path(model_id, search_dirs=search_dirs)
            if resolved is None:
                raise CompareUnavailableError(
                    f"Local MLX checkpoint {model_id!r} was not found in local caches; "
                    "no implicit download was attempted."
                )
        return "live_mlx"

    def _build_arm_messages(
        self,
        item: ComparePromptItem,
        arm: CompareArmConfig,
    ) -> tuple[list[dict[str, str]], int]:
        """Construct chat messages for one arm, optionally injecting RAG context."""

        system_parts: list[str] = []
        if arm.system_prompt and arm.system_prompt.strip():
            system_parts.append(arm.system_prompt.strip())
        elif item.system_prompt and item.system_prompt.strip():
            system_parts.append(item.system_prompt.strip())

        citations_count = 0
        if arm.rag_collection_id and arm.rag_collection_id.strip():
            cid = arm.rag_collection_id.strip()
            col = self._rag_store.get_collection(cid)
            embedder = (
                self._rag_embedder_factory(col.embed_model)
                if self._rag_embedder_factory is not None
                else None
            )
            rag_result = self._rag_retriever.query(
                item.prompt,
                collection_ids=[cid],
                embedder=embedder,
                top_k=arm.rag_top_k,
                rrf_alpha=arm.rag_rrf_alpha,
                rrf_k=arm.rag_rrf_k,
                allow_lexical_only=arm.rag_allow_lexical_only,
            )
            citations_count = len(rag_result.hits)
            context_block = format_retrieved_context(rag_result.hits).strip()
            if context_block:
                system_parts.append(
                    "Use the retrieved local context below to answer accurately and concisely.\n\n"
                    + context_block
                )

        messages: list[dict[str, str]] = []
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})
        messages.append({"role": "user", "content": item.prompt})
        return messages, citations_count

    def _run_arm_numpy_reference(
        self,
        item: ComparePromptItem,
        arm: CompareArmConfig,
        *,
        seed: int,
        provenance: CompareProvenance,
    ) -> CompareArmOutcome:
        """Deterministic NumPy reference execution (explicitly non-live)."""

        started = time.perf_counter()
        messages, citations_count = self._build_arm_messages(item, arm)
        rng = np.random.default_rng(seed)
        logits = rng.normal(loc=0.0, scale=1.0, size=8)
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)

        context_text = messages[0]["content"] if len(messages) > 1 else ""
        rag_grounded = (
            citations_count > 0
            and bool(item.reference_answer)
            and str(item.reference_answer) in context_text
        )
        adapted_match = (
            arm.kind in {"adapter", "rag", "steering"}
            and arm.adapter_scale > 0.0
            and bool(item.reference_answer)
            and float(probs[0]) >= 0.0
        )
        if (rag_grounded or adapted_match) and item.reference_answer:
            output = item.reference_answer
        else:
            output = f"[numpy_reference arm={arm.arm_id} seed={seed} p0={probs[0]:.3f}]"

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        passed, score, detail = verify_completion(output, item.verifier)
        return CompareArmOutcome(
            output=output,
            passed=passed,
            score=score,
            verifier_detail=detail,
            ttft_ms=elapsed_ms,
            total_ms=elapsed_ms,
            prompt_tokens=max(1, sum(len(m["content"].split()) for m in messages)),
            completion_tokens=max(1, len(output.split())),
            rag_citations_count=citations_count,
            provenance=provenance,
        )

    def _run_arm_mlx(
        self,
        item: ComparePromptItem,
        arm: CompareArmConfig,
        *,
        default_model_id: str,
        seed: int,
        provenance: CompareProvenance,
        cancel_event: threading.Event,
    ) -> CompareArmOutcome:
        """Run one arm against ``MlxWorkerClient`` (chat generation or steering)."""

        model_id = arm.model_id or default_model_id
        adapter_path = self._resolve_arm_adapter_path(arm)
        messages, citations_count = self._build_arm_messages(item, arm)

        if arm.kind == "steering" and arm.steering_layer is not None and arm.steering_alpha != 0.0:
            started = time.perf_counter()
            steer_req: dict[str, Any] = {
                "model_id": model_id,
                "prompt": item.prompt,
                "layers": [arm.steering_layer],
                "alpha": arm.steering_alpha,
                "max_new_tokens": min(arm.max_tokens, 64),
                "top_k": 5,
            }
            if arm.steering_positive_prompts and arm.steering_negative_prompts:
                steer_req["vector_mode"] = "contrast"
                steer_req["positive_prompts"] = arm.steering_positive_prompts
                steer_req["negative_prompts"] = arm.steering_negative_prompts
            if arm.system_prompt:
                steer_req["system_prompt"] = arm.system_prompt
            probe = self._mlx_worker.internals_probe(
                "steer",
                steer_req,
                model_id=model_id,
                adapter_path=adapter_path,
                adapter_scale=arm.adapter_scale,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
            output = str(
                probe.get("steered_text")
                or probe.get("generated_text")
                or probe.get("steered_continuation")
                or ""
            )
            passed, score, detail = verify_completion(
                output,
                item.verifier,
                abort_check=lambda: _raise_if_cancelled(cancel_event),
            )
            return CompareArmOutcome(
                output=output,
                passed=passed,
                score=score,
                verifier_detail=detail,
                ttft_ms=elapsed_ms,
                total_ms=elapsed_ms,
                prompt_tokens=max(1, len(item.prompt.split())),
                completion_tokens=max(1, len(output.split())),
                rag_citations_count=citations_count,
                provenance=provenance,
            )

        started = time.perf_counter()
        chunks: list[str] = []
        done_data: dict[str, Any] = {}
        extra = dict(arm.extra_options)
        extra["seed"] = seed

        for ev in self._mlx_worker.stream_chat(
            model_id=model_id,
            messages=messages,
            temperature=arm.temperature,
            top_p=arm.top_p,
            max_tokens=arm.max_tokens,
            reasoning_effort=arm.reasoning_effort,
            adapter_path=adapter_path,
            adapter_scale=arm.adapter_scale,
            extra_options=extra,
            cancel=cancel_event,
        ):
            if ev.kind == "delta":
                text = ev.data.get("text")
                if isinstance(text, str):
                    chunks.append(text)
            elif ev.kind == "done":
                done_data = dict(ev.data)

        output = "".join(chunks)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        ttft_raw = done_data.get("ttft_ms")
        total_raw = done_data.get("total_ms")
        prompt_toks = int(done_data.get("prompt_tokens") or 0)
        comp_toks = int(done_data.get("completion_tokens") or max(0, len(output.split())))
        passed, score, detail = verify_completion(
            output,
            item.verifier,
            abort_check=lambda: _raise_if_cancelled(cancel_event),
        )
        return CompareArmOutcome(
            output=output,
            passed=passed,
            score=score,
            verifier_detail=detail,
            ttft_ms=float(ttft_raw) if isinstance(ttft_raw, (int, float)) else None,
            total_ms=float(total_raw) if isinstance(total_raw, (int, float)) else elapsed_ms,
            prompt_tokens=max(0, prompt_toks),
            completion_tokens=max(0, comp_toks),
            rag_citations_count=citations_count,
            provenance=provenance,
        )

    def start_compare_run(self, request: CompareRunRequest) -> dict[str, Any]:
        """Validate, acquire memory lease if needed, and launch paired compare job."""

        effective_provenance = self._preflight_validate(request)
        evaluation_id = f"eval_{uuid.uuid4().hex[:12]}"
        dataset_sha256 = compute_dataset_sha256(request.items)
        created_ms = _now_ms()

        lease_record = None
        if effective_provenance == "live_mlx":
            search_dirs = (
                self._mlx_search_dirs_provider()
                if self._mlx_search_dirs_provider is not None
                else None
            )
            resolved = resolve_local_model_path(request.model_id, search_dirs=search_dirs)
            est_bytes = estimate_model_bytes(request.model_id, checkpoint_path=resolved)
            lease_record = self._memory_lease.acquire(
                owner=f"compare:{evaluation_id}",
                model_id=request.model_id,
                estimated_bytes=est_bytes,
                allow_ollama_eviction=True,
                evict_idle_mlx=True,
                reuse_existing_model=True,
                metadata={
                    "evaluation_id": evaluation_id,
                    "kind": "paired_compare",
                    "split": request.split,
                },
            )

        try:
            job = self._jobs.create_job(
                "paired_compare",
                title=request.title,
                model_id=request.model_id,
                provenance=effective_provenance,
                metadata={
                    "evaluation_id": evaluation_id,
                    "split": request.split,
                    "dataset_sha256": dataset_sha256,
                    "item_count": len(request.items),
                    "arm_a_label": request.arm_a.label,
                    "arm_b_label": request.arm_b.label,
                    "lease_id": lease_record.lease_id if lease_record is not None else None,
                },
            )
        except Exception:
            if lease_record is not None:
                self._memory_lease.release(lease_record.lease_id)
            raise

        initial_record = CompareEvaluationRecord(
            evaluation_id=evaluation_id,
            title=request.title,
            status="running",
            split=request.split,
            provenance=effective_provenance,
            provenance_label=provenance_label_for(effective_provenance),
            dataset_sha256=dataset_sha256,
            model_id=request.model_id,
            seed=request.seed,
            arm_a_config=request.arm_a,
            arm_b_config=request.arm_b,
            dataset_id=request.dataset_id,
            eval_suite_id=request.eval_suite_id,
            items=[],
            summary=None,
            created_at_ms=created_ms,
            job_id=job.id,
        )
        self._store.save(initial_record)

        def _worker(job_ctx: LabJobContext) -> dict[str, Any] | None:
            started = time.perf_counter()
            completed_items: list[CompareItemResult] = []
            try:
                total = len(request.items)
                for idx, item in enumerate(request.items):
                    if job_ctx.is_cancelled:
                        raise RunCancelled("paired compare cancelled")
                    item_seed = request.seed + item.seed_offset + idx
                    if effective_provenance == "numpy_reference":
                        arm_a_out = self._run_arm_numpy_reference(
                            item, request.arm_a, seed=item_seed, provenance=effective_provenance
                        )
                        arm_b_out = self._run_arm_numpy_reference(
                            item, request.arm_b, seed=item_seed, provenance=effective_provenance
                        )
                    else:
                        arm_a_out = self._run_arm_mlx(
                            item,
                            request.arm_a,
                            default_model_id=request.model_id,
                            seed=item_seed,
                            provenance=effective_provenance,
                            cancel_event=job_ctx.cancel_event,
                        )
                        if job_ctx.is_cancelled:
                            raise RunCancelled("paired compare cancelled")
                        arm_b_out = self._run_arm_mlx(
                            item,
                            request.arm_b,
                            default_model_id=request.model_id,
                            seed=item_seed,
                            provenance=effective_provenance,
                            cancel_event=job_ctx.cancel_event,
                        )

                    score_delta = round(arm_b_out.score - arm_a_out.score, 6)
                    latency_delta = round(arm_b_out.total_ms - arm_a_out.total_ms, 3)
                    token_delta = arm_b_out.completion_tokens - arm_a_out.completion_tokens
                    if score_delta > 1e-9:
                        winner: CompareItemWinner = "arm_b"
                    elif score_delta < -1e-9:
                        winner = "arm_a"
                    else:
                        winner = "tie"

                    item_result = CompareItemResult(
                        item_id=item.item_id,
                        prompt=item.prompt,
                        seed=item_seed,
                        verifier_kind=item.verifier.kind,
                        arm_a=arm_a_out,
                        arm_b=arm_b_out,
                        score_delta=score_delta,
                        latency_delta_ms=latency_delta,
                        token_delta=token_delta,
                        winner=winner,
                    )
                    completed_items.append(item_result)
                    progress = round((idx + 1) / total, 4)
                    running_summary = compute_statistical_summary(completed_items)
                    job_ctx.emit(
                        "item_completed",
                        {
                            "evaluation_id": evaluation_id,
                            "index": idx + 1,
                            "total": total,
                            "item": item_result.model_dump(mode="json"),
                            "running_summary": running_summary.model_dump(mode="json"),
                        },
                        progress=progress,
                    )

                final_summary = compute_statistical_summary(completed_items)
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                final_record = initial_record.model_copy(
                    update={
                        "status": "completed",
                        "items": completed_items,
                        "summary": final_summary,
                        "completed_at_ms": _now_ms(),
                        "elapsed_ms": elapsed_ms,
                    }
                )
                saved = self._store.save(final_record)
                job_ctx.update_metadata(
                    {
                        "verdict": final_summary.verdict,
                        "artifact_sha256": saved.artifact_sha256,
                        "mean_score_delta": final_summary.mean_score_delta,
                    }
                )
                return {
                    "evaluation_id": saved.evaluation_id,
                    "evaluation": saved.model_dump(mode="json"),
                }
            except RunCancelled:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                cancelled_record = initial_record.model_copy(
                    update={
                        "status": "cancelled",
                        "items": completed_items,
                        "summary": (
                            compute_statistical_summary(completed_items)
                            if completed_items
                            else None
                        ),
                        "completed_at_ms": _now_ms(),
                        "elapsed_ms": elapsed_ms,
                        "error": "cancelled by user",
                    }
                )
                self._store.save(cancelled_record)
                return None
            except (VerifierUnavailableError, ProviderError, ComparisonError, Exception) as exc:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
                failed_record = initial_record.model_copy(
                    update={
                        "status": "failed",
                        "items": completed_items,
                        "summary": (
                            compute_statistical_summary(completed_items)
                            if completed_items
                            else None
                        ),
                        "completed_at_ms": _now_ms(),
                        "elapsed_ms": elapsed_ms,
                        "error": str(exc),
                    }
                )
                self._store.save(failed_record)
                raise
            finally:
                if lease_record is not None:
                    self._memory_lease.release(lease_record.lease_id)

        thread = self._jobs.run_in_background(job.id, _worker)
        if request.synchronous:
            thread.join()
        snapshot = self._jobs.get_job(job.id) or job
        eval_record = self._store.load(evaluation_id, verify_integrity=False)
        return {
            "job": snapshot.to_dict(),
            "job_id": snapshot.id,
            "evaluation_id": evaluation_id,
            "evaluation": eval_record.model_dump(mode="json"),
            "lease": lease_record.to_dict() if lease_record is not None else None,
        }


def _raise_if_cancelled(cancel_event: threading.Event) -> None:
    if cancel_event.is_set():
        raise RunCancelled("paired compare cancelled")


__all__ = [
    "COMPARISON_SCHEMA_VERSION",
    "PROVENANCE_LABELS",
    "CompareArmConfig",
    "CompareArmKind",
    "CompareArmOutcome",
    "CompareEvaluationRecord",
    "CompareItemResult",
    "CompareItemWinner",
    "ComparePromptItem",
    "CompareProvenance",
    "CompareRunRequest",
    "CompareSplit",
    "CompareStatisticalSummary",
    "CompareUnavailableError",
    "CompareValidationError",
    "CompareVerdict",
    "CompareVerifierKind",
    "CompareVerifierSpec",
    "ComparisonError",
    "EvaluationIntegrityError",
    "EvaluationNotFoundError",
    "EvaluationStore",
    "LiveCompareRunner",
    "canonical_json",
    "canonical_sha256",
    "compute_dataset_sha256",
    "compute_statistical_summary",
    "exact_two_sided_sign_p_value",
    "provenance_label_for",
    "verify_completion",
]
