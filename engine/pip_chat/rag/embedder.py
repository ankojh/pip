"""Local embedding providers for Pip RAG.

Supports:

* :class:`OllamaEmbedder` — default local loopback ``POST /api/embed`` client
  (default model ``nomic-embed-text``), raising actionable typed errors when
  Ollama is unreachable or the requested embedding model has not been pulled.
* :class:`DeterministicHashEmbedder` — zero-network, deterministic float32
  feature-hashing embedder for offline unit tests and local fallback smoke runs.
* :class:`FunctionEmbedder` — thin callable wrapper for custom/mock test
  embeddings (e.g. exact paraphrase/semantic tests).
* :class:`MlxEmbedder` — clean protocol seam for Apple-Silicon MLX embeddings.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from pip_chat.memory_lease import DEFAULT_OLLAMA_BASE_URL, normalize_ollama_root
from pip_chat.rag.chunker import RagError

DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_TIMEOUT_S = 30.0
DEFAULT_EMBED_BATCH_SIZE = 32
MAX_EMBED_RESPONSE_BYTES = 32 * 1024 * 1024

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class EmbedderError(RagError):
    """Base failure when generating dense embeddings."""

    code = "embedder_error"


class EmbedderModelNotFoundError(EmbedderError):
    """Requested embedding model is not pulled/available on the local runtime."""

    code = "embedder_model_not_found"


class EmbedderUnavailableError(EmbedderError):
    """Local embedding runtime could not be reached or is not configured."""

    code = "embedder_unavailable"


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by all Pip RAG embedding backends."""

    @property
    def model_id(self) -> str: ...

    @property
    def provider_kind(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Encode ``texts`` into a 2D float32 array of shape ``(len(texts), dim)``."""
        ...


def serialize_embedding(vector: NDArray[np.float32]) -> bytes:
    """Serialize a 1D float32 embedding vector into a compact SQLite BLOB."""

    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def deserialize_embedding(blob: bytes) -> NDArray[np.float32]:
    """Deserialize a SQLite float32 BLOB into a 1D float32 NumPy view/copy."""

    if not blob:
        return np.empty((0,), dtype=np.float32)
    return np.frombuffer(blob, dtype=np.float32).copy()


def _extract_ollama_error_detail(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:400]
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, str) and err.strip():
            return err.strip()
    return text[:400]


def _is_missing_model_message(detail: str) -> bool:
    lowered = detail.lower()
    return (
        "not found" in lowered
        or "no such model" in lowered
        or "pull" in lowered
        or "does not exist" in lowered
    )


class OllamaEmbedder:
    """Loopback HTTP client for Ollama's ``POST /api/embed`` endpoint."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_s: float = DEFAULT_EMBED_TIMEOUT_S,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ) -> None:
        if not model or not model.strip():
            raise EmbedderError("embedding model name must be non-empty")
        if batch_size < 1:
            raise EmbedderError("batch_size must be at least 1")
        try:
            self._root_url = normalize_ollama_root(base_url)
        except ValueError as exc:
            raise EmbedderError(str(exc)) from None
        self._model = model.strip()
        self._timeout_s = float(timeout_s)
        self._batch_size = int(batch_size)

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def provider_kind(self) -> str:
        return "ollama"

    @property
    def root_url(self) -> str:
        return self._root_url

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        batches: list[NDArray[np.float32]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            batches.append(self._embed_batch(batch))

        expected_dim = batches[0].shape[1]
        for batch_arr in batches[1:]:
            if batch_arr.shape[1] != expected_dim:
                raise EmbedderError(
                    f"Ollama returned inconsistent embedding dimensions: "
                    f"{expected_dim} vs {batch_arr.shape[1]}"
                )
        return np.vstack(batches).astype(np.float32, copy=False)

    def _embed_batch(self, batch: list[str]) -> NDArray[np.float32]:
        url = f"{self._root_url}/api/embed"
        body = json.dumps(
            {"model": self._model, "input": batch},
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "PipRAG/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:
                raw = response.read(MAX_EMBED_RESPONSE_BYTES)
        except urllib.error.HTTPError as exc:
            raw_err = b""
            try:
                raw_err = exc.read(65_536)
            except OSError:
                raw_err = b""
            detail = _extract_ollama_error_detail(raw_err)
            if exc.code == 404 or _is_missing_model_message(detail):
                raise EmbedderModelNotFoundError(
                    f"Embedding model '{self._model}' is not available in Ollama at "
                    f"{self._root_url} ({detail or f'HTTP {exc.code}'}). "
                    f"Run `ollama pull {self._model}` or select an installed embedding model."
                ) from None
            if exc.code >= 500:
                raise EmbedderUnavailableError(
                    f"Ollama embedding service at {self._root_url} returned HTTP {exc.code}: "
                    f"{detail or exc.reason}"
                ) from None
            raise EmbedderError(
                f"Ollama /api/embed failed with HTTP {exc.code}: {detail or exc.reason}"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbedderUnavailableError(
                f"Could not reach Ollama at {self._root_url} for model '{self._model}': {exc}. "
                "Start Ollama locally (e.g. `ollama serve`) or configure an available embedder."
            ) from None

        try:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise EmbedderError(f"Ollama /api/embed returned invalid JSON: {exc}") from None

        if not isinstance(payload, dict):
            raise EmbedderError("Ollama /api/embed returned a non-object JSON payload")
        if "error" in payload and isinstance(payload["error"], str):
            detail = payload["error"].strip()
            if _is_missing_model_message(detail):
                raise EmbedderModelNotFoundError(
                    f"Embedding model '{self._model}' is not available in Ollama at "
                    f"{self._root_url} ({detail}). Run `ollama pull {self._model}`."
                )
            raise EmbedderError(f"Ollama /api/embed error: {detail}")

        raw_embeddings = payload.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
            raise EmbedderError(
                f"Ollama /api/embed returned unexpected embedding count: "
                f"expected {len(batch)}, got "
                f"{len(raw_embeddings) if isinstance(raw_embeddings, list) else 'non-list'}"
            )
        try:
            matrix: NDArray[np.float32] = np.asarray(raw_embeddings, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbedderError(f"Ollama /api/embed returned non-numeric vectors: {exc}") from None

        if len(matrix.shape) != 2 or matrix.shape[0] != len(batch) or matrix.shape[1] == 0:
            raise EmbedderError(
                f"Ollama /api/embed returned malformed matrix shape: {matrix.shape}"
            )
        return matrix


class DeterministicHashEmbedder:
    """Offline, zero-network deterministic float32 embedder using signed feature hashing.

    Projects word unigrams and character 3-grams into an L2-normalized vector.
    Deterministic across processes, platforms, and Python runs (uses BLAKE2b).
    """

    def __init__(
        self,
        *,
        dim: int = 128,
        model_id: str = "deterministic-hash-128",
    ) -> None:
        if dim < 8:
            raise EmbedderError("embedding dimension must be at least 8")
        self._dim = int(dim)
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_kind(self) -> str:
        return "deterministic"

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        matrix = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            vec = matrix[row_idx]
            tokens = _TOKEN_RE.findall(text.lower())
            if not tokens:
                continue
            for token in tokens:
                self._accumulate(vec, f"w:{token}", weight=2.0)
                if len(token) >= 3:
                    for i in range(len(token) - 2):
                        self._accumulate(vec, f"g:{token[i : i + 3]}", weight=0.5)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
        return matrix

    def _accumulate(self, vec: NDArray[np.float32], feature: str, *, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self._dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += np.float32(sign * weight)


class FunctionEmbedder:
    """Callable-backed embedder seam for deterministic semantic tests or adapters."""

    def __init__(
        self,
        fn: Callable[[Sequence[str]], NDArray[np.float32]],
        *,
        model_id: str = "mock-embedder",
        provider_kind: str = "mock",
    ) -> None:
        self._fn = fn
        self._model_id = model_id
        self._provider_kind = provider_kind

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_kind(self) -> str:
        return self._provider_kind

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        arr = np.asarray(self._fn(texts), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise EmbedderError(
                f"embedder callback returned invalid shape {arr.shape} for {len(texts)} texts"
            )
        return arr


class MlxEmbedder:
    """Seam for Apple-Silicon MLX local embedding models.

    Callers may supply an ``embed_fn`` backed by an MLX worker or local
    checkpoint; without one, calling :meth:`embed` raises an actionable
    :class:`EmbedderUnavailableError` rather than fabricating vectors.
    """

    def __init__(
        self,
        model_id: str,
        *,
        embed_fn: Callable[[Sequence[str]], NDArray[np.float32]] | None = None,
    ) -> None:
        if not model_id or not model_id.strip():
            raise EmbedderError("MLX embedding model_id must be non-empty")
        self._model_id = model_id.strip()
        self._embed_fn = embed_fn

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def provider_kind(self) -> str:
        return "mlx_local"

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._embed_fn is None:
            raise EmbedderUnavailableError(
                f"MLX embedding backend is not loaded for '{self._model_id}'. "
                "Use Ollama (e.g. `nomic-embed-text`) or attach an MLX embedding runner."
            )
        arr = np.asarray(self._embed_fn(texts), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise EmbedderError(
                f"MLX embedder returned invalid shape {arr.shape} for {len(texts)} texts"
            )
        return arr


__all__ = [
    "DEFAULT_EMBED_BATCH_SIZE",
    "DEFAULT_EMBED_MODEL",
    "DEFAULT_EMBED_TIMEOUT_S",
    "DeterministicHashEmbedder",
    "Embedder",
    "EmbedderError",
    "EmbedderModelNotFoundError",
    "EmbedderUnavailableError",
    "FunctionEmbedder",
    "MlxEmbedder",
    "OllamaEmbedder",
    "deserialize_embedding",
    "serialize_embedding",
]
