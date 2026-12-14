"""Canonical hashing shared by predictions, forks and profile documents.

A fork is only reproducible when every component that can change the prediction is
hashed into one cache key: the frozen observation, the exact request input, the
model/backend/tokenizer/template/processor revisions, the effective config, and the
intervention (the knob diff the fork applies). Any change produces a different key,
which is what makes cache invalidation provable instead of hopeful.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

CACHE_KEY_FIELDS: tuple[str, ...] = (
    "observation_hash",
    "input_hash",
    "model_rev",
    "backend_rev",
    "tokenizer_rev",
    "chat_template_rev",
    "processor_rev",
    "config_hash",
    "intervention_hash",
)
"""Every component bound into one fork's prediction cache key."""


def canonical_json(payload: object) -> str:
    """Deterministic compact JSON for hashing."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def canonical_hash(payload: object) -> str:
    """Lowercase SHA-256 of canonical JSON."""

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def prediction_cache_key(fields: Mapping[str, str]) -> str:
    """One cache key from every bound component; missing components fail closed."""

    missing = [name for name in CACHE_KEY_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"cache key is missing bound components: {missing}")
    return canonical_hash({name: fields[name] for name in CACHE_KEY_FIELDS})


__all__ = [
    "CACHE_KEY_FIELDS",
    "canonical_hash",
    "canonical_json",
    "prediction_cache_key",
]
