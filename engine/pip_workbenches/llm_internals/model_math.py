"""Small pure-NumPy math helpers shared by the LLM internals workbench (M7·1).

These helpers mirror the exact forward math of the M5·3 deterministic reference
transformer (layer norm, GELU, SiLU and site-name parsing) so inspection,
baseline logit lens, gradient attribution and isolated surgery agree with the
reference forward pass rather than re-implementing a different convention.
Nothing here touches a session, a cache, a file or a desktop effect.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from pip_workbenches.session.reference_backend import (
    MLPActivation,
    ReferenceTransformerConfig,
)

FloatArray = npt.NDArray[np.floating[Any]]

_GELU_C = math.sqrt(2.0 / math.pi)
_SITE_RE = re.compile(
    r"^blocks\.(?P<layer>\d+)\.(?P<part>resid_pre|ln1_out|attn_pattern|attn_out|"
    r"resid_mid|ln2_out|mlp_out|resid_post)$"
)


def layernorm_forward(
    x: FloatArray,
    weight: FloatArray,
    bias: FloatArray,
    eps: float,
) -> FloatArray:
    """Apply the reference transformer's exact pre-norm layer normalization."""

    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + eps)
    normalized = centered * inv_std
    return cast(FloatArray, normalized * weight + bias)


def gelu_forward(x: FloatArray) -> FloatArray:
    """Tanh-approximate GELU used by the reference transformer's MLP."""

    inner = _GELU_C * (x + 0.044715 * x * x * x)
    return cast(FloatArray, 0.5 * x * (1.0 + np.tanh(inner)))


def silu_forward(x: FloatArray) -> FloatArray:
    """SiLU activation used by SwiGLU reference blocks."""

    sigmoid = 1.0 / (1.0 + np.exp(-x))
    return cast(FloatArray, x * sigmoid)


def mlp_hidden_activation(
    ln2_out: FloatArray,
    weights: dict[str, FloatArray] | Any,
    config: ReferenceTransformerConfig,
    layer: int,
) -> FloatArray:
    """Compute the post-activation hidden vector of one reference MLP block.

    ``ln2_out`` has axes ``(batch, seq, d_model)``; the returned array has axes
    ``(batch, seq, d_mlp)``. For SwiGLU this is ``silu(x @ gate) * (x @ up)``.
    """

    prefix = f"blocks.{layer}"
    if config.mlp_activation is MLPActivation.GELU:
        pre = ln2_out @ weights[f"{prefix}.mlp.fc1"]
        return gelu_forward(cast(FloatArray, pre))
    gate_pre = ln2_out @ weights[f"{prefix}.mlp.gate"]
    up = ln2_out @ weights[f"{prefix}.mlp.up"]
    return silu_forward(cast(FloatArray, gate_pre)) * up


def mlp_down_weight(
    weights: dict[str, FloatArray] | Any,
    config: ReferenceTransformerConfig,
    layer: int,
) -> FloatArray:
    """The output projection matrix of one reference MLP block."""

    prefix = f"blocks.{layer}"
    key = "mlp.fc2" if config.mlp_activation is MLPActivation.GELU else "mlp.down"
    return cast(FloatArray, weights[f"{prefix}.{key}"])


def parse_activation_site(site: str) -> tuple[int, str] | None:
    """Split ``blocks.<layer>.<part>`` into ``(layer, part)`` or ``None``."""

    match = _SITE_RE.match(site)
    if match is None:
        return None
    return int(match.group("layer")), match.group("part")


def axes_for_site(site: str) -> tuple[str, ...]:
    """Declared tensor axes for one named reference activation site."""

    if site == "embedding" or site == "ln_final":
        return ("batch", "seq", "d_model")
    if site.endswith(".attn_pattern"):
        return ("batch", "heads", "query", "key")
    return ("batch", "seq", "d_model")


def softmax_rows(logits: FloatArray) -> FloatArray:
    """Numerically stable softmax over the last axis."""

    max_logits = np.max(logits, axis=-1, keepdims=True)
    shifted = np.exp(logits - max_logits)
    return cast(FloatArray, shifted / np.sum(shifted, axis=-1, keepdims=True))


def normalize_site_positions(
    positions: int | tuple[int, ...] | list[int] | None,
    *,
    seq_len: int,
    default_all: bool = False,
) -> tuple[int, ...]:
    """Normalize a token-position selection into sorted unique absolute positions."""

    if positions is None:
        if default_all:
            return tuple(range(seq_len))
        raise ValueError("positions is required")
    resolved: tuple[int, ...]
    if isinstance(positions, int):
        resolved = (int(positions),)
    else:
        resolved = tuple(int(pos) for pos in positions)
    if not resolved:
        raise ValueError("positions must be non-empty")
    if tuple(sorted(set(resolved))) != resolved:
        raise ValueError("positions must be strictly increasing and unique")
    if any(pos < 0 or pos >= seq_len for pos in resolved):
        raise ValueError(f"positions {list(resolved)} outside sequence [0, {seq_len})")
    return resolved


def resolve_answer_position(position: int | None, seq_len: int) -> int:
    """Resolve an answer-token position (negative indices count from the end)."""

    if seq_len < 1:
        raise ValueError("sequence length must be positive")
    if position is None:
        return seq_len - 1
    resolved = int(position)
    if resolved < 0:
        resolved += seq_len
    if resolved < 0 or resolved >= seq_len:
        raise ValueError(f"position {position} outside sequence of length {seq_len}")
    return resolved


def direction_vector(
    direction: npt.ArrayLike,
    *,
    d_model: int,
    normalize: bool,
    scale: float,
    dtype: npt.DTypeLike,
) -> FloatArray:
    """Build a steering vector of shape ``(1, 1, d_model)``."""

    raw = np.asarray(direction, dtype=np.float64).reshape(-1)
    if raw.shape != (d_model,):
        raise ValueError(
            f"steering direction has {raw.shape[0]} values but d_model is {d_model}"
        )
    if not bool(np.all(np.isfinite(raw))):
        raise ValueError("steering direction must contain finite values")
    if not math.isfinite(scale):
        raise ValueError("steering scale must be finite")
    if normalize:
        norm = float(np.linalg.norm(raw))
        unit = raw / norm if norm > 0.0 else np.zeros_like(raw)
    else:
        unit = raw
    scaled = (unit * float(scale)).astype(dtype, copy=False)
    return cast(FloatArray, scaled.reshape(1, 1, d_model))


def local_dtype_name(dtype: npt.DTypeLike) -> Literal["float64", "float32", "float16"]:
    """Normalize a floating numpy dtype to the pinned research dtype name."""

    name = str(np.dtype(dtype))
    if name == "float64":
        return "float64"
    if name == "float32":
        return "float32"
    return "float16"
