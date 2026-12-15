"""Deterministic golden fixture builder for M5·3 reference parity tests."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Final

import numpy as np

from pip_workbenches.session.reference_backend import (
    CHAT_TEMPLATE_HASH,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)

GOLDEN_SCHEMA_VERSION = "m5.3.reference-parity-golden.v1"
GOLDEN_INPUT_TOKEN_IDS: tuple[int, ...] = (3, 1, 4, 1, 5, 9, 2, 6)
GOLDEN_POSITIONS: tuple[int, ...] = (0, 7)
GOLDEN_TAPS: tuple[str, ...] = (
    "embedding",
    "blocks.0.resid_pre",
    "blocks.0.attn_pattern",
    "blocks.0.mlp_out",
    "blocks.1.resid_post",
    "ln_final",
)

GOLDEN_REFERENCE_PLATFORM: Final = "linux-x86_64"
"""Platform the committed golden's float values were generated on.

The reference forward's matmuls go through whatever BLAS numpy is linked against
(OpenBLAS on linux-x64, Accelerate on Apple Silicon), which fixes only the
summation order, not the last bits. Weight generation is seeded RNG and stays
bit-exact everywhere, so ``checkpoint_hash`` and every structural field match on
any host; the logits agree only to within the declared float64 parity tolerance,
and the byte digests over them are exact only on this platform.
"""

FLOAT_VALUE_FIELDS: Final = ("logits_at_positions",)
"""Golden fields holding raw float results of the forward pass."""

FLOAT_DERIVED_HASH_FIELDS: Final = ("logits_sha256", "tap_sha256")
"""Golden fields digesting float bytes, so architecture-scoped by construction."""


def host_platform_tag() -> str:
    """``system-machine`` tag comparable with :data:`GOLDEN_REFERENCE_PLATFORM`."""

    return f"{platform.system().lower()}-{platform.machine().lower()}"


def on_golden_reference_platform() -> bool:
    """True when this host is bit-comparable with the committed golden."""

    return host_platform_tag() == GOLDEN_REFERENCE_PLATFORM


def array_sha256(array: np.ndarray[Any, Any]) -> str:
    """Stable digest over dtype, shape and exact bytes of a tensor."""

    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.dtype).encode("ascii"))
    hasher.update(b"\0")
    hasher.update(str(tuple(int(dim) for dim in contiguous.shape)).encode("ascii"))
    hasher.update(b"\0")
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def golden_path() -> Path:
    """Committed golden fixture path."""

    return Path(__file__).resolve().parent / "goldens" / "reference_parity_golden.json"


def build_golden_payload() -> dict[str, Any]:
    """Rebuild the deterministic reference forward payload from pinned settings."""

    config = ReferenceTransformerConfig()
    backend = ReferenceTransformer(config)
    forward = backend.forward(GOLDEN_INPUT_TOKEN_IDS, taps=GOLDEN_TAPS)
    positions = list(GOLDEN_POSITIONS)
    logits_at_positions = forward.raw_logits[0, positions, :]
    config_dict = config.model_dump(mode="json")
    return {
        "schema_version": GOLDEN_SCHEMA_VERSION,
        "config": config_dict,
        "weight_seed": config.seed,
        "checkpoint_hash": backend.base_weights_sha256,
        "tokenizer_id": backend.identity.tokenizer_id,
        "chat_template_hash": CHAT_TEMPLATE_HASH,
        "input_token_ids": list(GOLDEN_INPUT_TOKEN_IDS),
        "positions": positions,
        "logits_at_positions": [float(value) for value in logits_at_positions.reshape(-1)],
        "logits_sha256": array_sha256(logits_at_positions),
        "tap_shapes": {
            site: [int(dim) for dim in forward.taps[site].shape] for site in GOLDEN_TAPS
        },
        "tap_sha256": {site: array_sha256(forward.taps[site]) for site in GOLDEN_TAPS},
    }


def golden_payload_sha256(payload: dict[str, Any]) -> str:
    """Canonical SHA-256 of a golden payload."""

    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_golden_file(path: Path | None = None) -> Path:
    """Write the committed golden JSON fixture."""

    destination = path if path is not None else golden_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = build_golden_payload()
    destination.write_text(
        json.dumps(payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


if __name__ == "__main__":
    print(write_golden_file())
