"""Dataset curation bridge for SFT, preference (DPO) and verifiable-reward (GRPO).

Curates explicitly approved, redacted run traces or synthetic trajectories into
versioned, content-hashed private local datasets. Every candidate is checked by
:class:`~pip_workbenches.training.firewall.SplitFirewall` against the M0·2
frozen held-out release split on sample content, task id, provenance lineage and
template/task family before anything is written. Secrets/PII/private paths are
stripped before serialization and the residual payload is scanned fail-closed.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import Field, model_validator

from pip_core.schemas import JsonValue, StrictModel
from pip_core.store import canonical_json
from pip_eval.generator.specs import TaskInstance
from pip_workbenches.compare.redaction import (
    UnsafeExportError,
    assert_no_unsafe_text,
    sanitize_text,
)
from pip_workbenches.training.errors import (
    DatasetCurationError,
    DatasetRedactionError,
    UnapprovedTraceError,
)
from pip_workbenches.training.firewall import (
    FirewallAuditReport,
    LeakCandidate,
    SplitFirewall,
    default_split_firewall,
)

DATASET_SCHEMA_VERSION: Final = "m8.1.dataset.v1"
DATASET_MANIFEST_SCHEMA_VERSION: Final = "m8.1.dataset_manifest.v1"
DATASET_MANIFEST_FILENAME: Final = "dataset_manifest.json"
DATASET_PAYLOAD_FILENAME: Final = "dataset.json"
DATASET_REDACTION_POLICY: Final = "training_dataset_redaction_v1"
HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
_OPAQUE_ID = r"^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}$"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def _coerce_tuple_fields(data: Any, *fields: str) -> Any:
    if not isinstance(data, dict):
        return data
    result = dict(data)
    for field in fields:
        value = result.get(field)
        if isinstance(value, list):
            result[field] = tuple(value)
    return result


class TrainingDatasetKind(StrEnum):
    """Dataset formats curated by the Training Lab."""

    SFT = "sft"
    PREFERENCE_DPO = "preference_dpo"
    VERIFIABLE_REWARD_GRPO = "verifiable_reward_grpo"


class DatasetProvenance(StrictModel):
    """Approved provenance carried by every curated example."""

    source_kind: Literal[
        "redacted_run_trace",
        "synthetic_trajectory",
        "m0_2_validation_split",
    ]
    source_id: str = Field(min_length=1, max_length=200)
    task_id: str | None = Field(default=None, max_length=120)
    template_family: str = Field(min_length=1, max_length=160)
    provenance_lineage: str = Field(pattern=HEX_SHA256_PATTERN)
    approved: bool = True
    redaction_applied: bool = True
    notes: str = Field(default="", max_length=800)


class SFTExample(StrictModel):
    """One supervised prompt/response pair."""

    example_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    response: str = Field(min_length=1, max_length=8_000)
    system_prompt: str | None = Field(default=None, max_length=8_000)
    provenance: DatasetProvenance

    @property
    def content_hash(self) -> str:
        """Canonical exact-sample content hash (prompt + response)."""

        return _canonical_sha256(
            {
                "kind": "sft",
                "system_prompt": self.system_prompt or "",
                "prompt": self.prompt,
                "response": self.response,
            }
        )

    @property
    def sample_hash(self) -> str:
        """Alias for :attr:`content_hash`."""

        return self.content_hash

    def leak_candidate(self) -> LeakCandidate:
        """Firewall keys for this example."""

        return LeakCandidate(
            item_id=self.example_id,
            content_hashes=(self.content_hash,),
            task_id=self.provenance.task_id,
            provenance_lineage=self.provenance.provenance_lineage,
            template_family=self.provenance.template_family,
        )


class PreferencePairExample(StrictModel):
    """One DPO-style preference pair public contract for M8·2."""

    pair_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    chosen: str = Field(min_length=1, max_length=8_000)
    rejected: str = Field(min_length=1, max_length=8_000)
    provenance: DatasetProvenance

    @property
    def content_hash(self) -> str:
        """Canonical exact-sample content hash for the full preference pair."""

        return _canonical_sha256(
            {
                "kind": "preference_dpo",
                "prompt": self.prompt,
                "chosen": self.chosen,
                "rejected": self.rejected,
            }
        )

    @property
    def sample_hash(self) -> str:
        """Alias for :attr:`content_hash`."""

        return self.content_hash

    def leak_candidate(self) -> LeakCandidate:
        """Firewall keys for this preference pair."""

        return LeakCandidate(
            item_id=self.pair_id,
            content_hashes=(self.content_hash,),
            task_id=self.provenance.task_id,
            provenance_lineage=self.provenance.provenance_lineage,
            template_family=self.provenance.template_family,
        )


class VerifiableRewardPrompt(StrictModel):
    """One prompt with a deterministic verifiable reward definition for GRPO."""

    prompt_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    verifier_id: str = Field(min_length=1, max_length=120)
    verifier_config: dict[str, JsonValue] = Field(default_factory=dict)
    provenance: DatasetProvenance

    @property
    def content_hash(self) -> str:
        """Canonical exact-sample content hash."""

        return _canonical_sha256(
            {
                "kind": "verifiable_reward",
                "prompt": self.prompt,
                "verifier_id": self.verifier_id,
                "verifier_config": self.verifier_config,
            }
        )

    @property
    def sample_hash(self) -> str:
        """Alias for :attr:`content_hash`."""

        return self.content_hash

    def leak_candidate(self) -> LeakCandidate:
        """Firewall keys for this reward prompt."""

        return LeakCandidate(
            item_id=self.prompt_id,
            content_hashes=(self.content_hash,),
            task_id=self.provenance.task_id,
            provenance_lineage=self.provenance.provenance_lineage,
            template_family=self.provenance.template_family,
        )


class RolloutContract(StrictModel):
    """Public rollout/reward contract for GRPO (implementation owned by M8·3)."""

    schema_version: str = "m8.1.rollout_contract.v1"
    contract_id: str = Field(pattern=_OPAQUE_ID)
    prompt_id: str = Field(pattern=_OPAQUE_ID)
    group_size: int = Field(ge=2, le=256)
    max_new_tokens: int = Field(ge=1, le=4_096)
    temperature: float = Field(gt=0.0, le=10.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int = Field(ge=0)
    reference_kl_beta: float = Field(default=0.0, ge=0.0)
    reward_verifier_id: str = Field(min_length=1, max_length=120)
    reward_verifier_config: dict[str, JsonValue] = Field(default_factory=dict)
    advantage_normalization: Literal["group_mean_std", "none"] = "group_mean_std"
    sequence_axis: Literal["group,sequence"] = "group,sequence"
    token_axis: Literal["vocab"] = "vocab"
    implementation_owner: Literal["M8·3"] = "M8·3"
    implemented_by_m8_1: Literal[False] = False


class RolloutSample(StrictModel):
    """One sampled completion and its verified reward inside a rollout batch."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        return _coerce_tuple_fields(data, "token_ids")

    sample_id: str = Field(pattern=_OPAQUE_ID)
    prompt_id: str = Field(pattern=_OPAQUE_ID)
    completion_text: str = Field(max_length=16_000)
    token_ids: tuple[int, ...] = Field(default_factory=tuple, max_length=8_192)
    reward: float
    reward_components: dict[str, float] = Field(default_factory=dict)
    verifier_passed: bool
    verifier_detail: str = Field(default="", max_length=1_000)
    logprob_sum: float | None = None


class RolloutBatch(StrictModel):
    """GRPO rollout group contract for one prompt (implementation owned by M8·3)."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        return _coerce_tuple_fields(data, "samples", "advantages")

    schema_version: Literal["m8.1.rollout_batch.v1"] = "m8.1.rollout_batch.v1"
    batch_id: str = Field(pattern=_OPAQUE_ID)
    prompt_id: str = Field(pattern=_OPAQUE_ID)
    contract: RolloutContract
    samples: tuple[RolloutSample, ...] = Field(min_length=2, max_length=256)
    advantages: tuple[float, ...] = Field(default_factory=tuple, max_length=256)
    implemented_by_m8_1: Literal[False] = False

    @model_validator(mode="after")
    def _batch_matches_contract(self) -> RolloutBatch:
        if self.prompt_id != self.contract.prompt_id:
            raise ValueError("rollout batch prompt_id must match contract prompt_id")
        if len(self.samples) != self.contract.group_size:
            raise ValueError("rollout batch sample count must equal group_size")
        if self.advantages and len(self.advantages) != len(self.samples):
            raise ValueError("rollout advantages must match sample count")
        for sample in self.samples:
            if sample.prompt_id != self.prompt_id:
                raise ValueError("rollout sample prompt_id must match batch prompt_id")
        return self


def _dataset_base_dump(dataset: Any) -> dict[str, Any]:
    return dict(dataset.model_dump(mode="json"))


def _sft_candidates(examples: Sequence[SFTExample]) -> tuple[LeakCandidate, ...]:
    return tuple(example.leak_candidate() for example in examples)


class SFTDataset(StrictModel):
    """Versioned, content-hashed supervised fine-tuning dataset."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        return _coerce_tuple_fields(data, "examples")

    schema_version: Literal["m8.1.sft_dataset.v1"] = "m8.1.sft_dataset.v1"
    dataset_id: str = Field(pattern=_OPAQUE_ID)
    version: int = Field(ge=1)
    created_at_ms: int = Field(ge=0)
    examples: tuple[SFTExample, ...] = Field(min_length=1, max_length=100_000)
    firewall_manifest_id: str = Field(min_length=1, max_length=128)
    redaction_policy: str = DATASET_REDACTION_POLICY
    redaction_count: int = Field(default=0, ge=0)
    includes_raw_secrets: Literal[False] = False
    includes_private_paths: Literal[False] = False

    @model_validator(mode="after")
    def _example_ids_unique(self) -> SFTDataset:
        ids = [example.example_id for example in self.examples]
        if len(set(ids)) != len(ids):
            raise ValueError("SFT dataset example ids must be unique")
        return self

    @property
    def kind(self) -> TrainingDatasetKind:
        """Dataset kind discriminator."""

        return TrainingDatasetKind.SFT

    @property
    def example_count(self) -> int:
        """Number of supervised examples."""

        return len(self.examples)

    @property
    def dataset_sha256(self) -> str:
        """Canonical SHA-256 over the full versioned dataset body."""

        return _canonical_sha256(_dataset_base_dump(self))

    @property
    def content_hash(self) -> str:
        """Alias for :attr:`dataset_sha256`."""

        return self.dataset_sha256

    def leak_candidates(self) -> tuple[LeakCandidate, ...]:
        """All firewall candidates for this dataset."""

        return _sft_candidates(self.examples)

    def validate_firewall(self, firewall: SplitFirewall | None = None) -> FirewallAuditReport:
        """Re-check every example against the frozen release split."""

        active = firewall if firewall is not None else default_split_firewall()
        return active.validate_candidates(self.leak_candidates())


class PreferenceDataset(StrictModel):
    """Versioned, content-hashed DPO preference-pair dataset (contract for M8·2)."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        return _coerce_tuple_fields(data, "pairs")

    schema_version: Literal["m8.1.preference_dataset.v1"] = "m8.1.preference_dataset.v1"
    dataset_id: str = Field(pattern=_OPAQUE_ID)
    version: int = Field(ge=1)
    created_at_ms: int = Field(ge=0)
    pairs: tuple[PreferencePairExample, ...] = Field(min_length=1, max_length=100_000)
    firewall_manifest_id: str = Field(min_length=1, max_length=128)
    redaction_policy: str = DATASET_REDACTION_POLICY
    redaction_count: int = Field(default=0, ge=0)
    includes_raw_secrets: Literal[False] = False
    includes_private_paths: Literal[False] = False

    @model_validator(mode="after")
    def _pair_ids_unique(self) -> PreferenceDataset:
        ids = [pair.pair_id for pair in self.pairs]
        if len(set(ids)) != len(ids):
            raise ValueError("preference dataset pair ids must be unique")
        return self

    @property
    def kind(self) -> TrainingDatasetKind:
        """Dataset kind discriminator."""

        return TrainingDatasetKind.PREFERENCE_DPO

    @property
    def example_count(self) -> int:
        """Number of preference pairs."""

        return len(self.pairs)

    @property
    def dataset_sha256(self) -> str:
        """Canonical SHA-256 over the full versioned dataset body."""

        return _canonical_sha256(_dataset_base_dump(self))

    @property
    def content_hash(self) -> str:
        """Alias for :attr:`dataset_sha256`."""

        return self.dataset_sha256

    def leak_candidates(self) -> tuple[LeakCandidate, ...]:
        """All firewall candidates for this dataset."""

        return tuple(pair.leak_candidate() for pair in self.pairs)

    def validate_firewall(self, firewall: SplitFirewall | None = None) -> FirewallAuditReport:
        """Re-check every pair against the frozen release split."""

        active = firewall if firewall is not None else default_split_firewall()
        return active.validate_candidates(self.leak_candidates())


class GRPODataset(StrictModel):
    """Versioned, content-hashed verifiable-reward prompt dataset (contract for M8·3)."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_sequences(cls, data: Any) -> Any:
        return _coerce_tuple_fields(data, "prompts")

    schema_version: Literal["m8.1.grpo_dataset.v1"] = "m8.1.grpo_dataset.v1"
    dataset_id: str = Field(pattern=_OPAQUE_ID)
    version: int = Field(ge=1)
    created_at_ms: int = Field(ge=0)
    prompts: tuple[VerifiableRewardPrompt, ...] = Field(min_length=1, max_length=100_000)
    firewall_manifest_id: str = Field(min_length=1, max_length=128)
    redaction_policy: str = DATASET_REDACTION_POLICY
    redaction_count: int = Field(default=0, ge=0)
    includes_raw_secrets: Literal[False] = False
    includes_private_paths: Literal[False] = False

    @model_validator(mode="after")
    def _prompt_ids_unique(self) -> GRPODataset:
        ids = [prompt.prompt_id for prompt in self.prompts]
        if len(set(ids)) != len(ids):
            raise ValueError("GRPO dataset prompt ids must be unique")
        return self

    @property
    def kind(self) -> TrainingDatasetKind:
        """Dataset kind discriminator."""

        return TrainingDatasetKind.VERIFIABLE_REWARD_GRPO

    @property
    def example_count(self) -> int:
        """Number of verifiable-reward prompts."""

        return len(self.prompts)

    @property
    def dataset_sha256(self) -> str:
        """Canonical SHA-256 over the full versioned dataset body."""

        return _canonical_sha256(_dataset_base_dump(self))

    @property
    def content_hash(self) -> str:
        """Alias for :attr:`dataset_sha256`."""

        return self.dataset_sha256

    def leak_candidates(self) -> tuple[LeakCandidate, ...]:
        """All firewall candidates for this dataset."""

        return tuple(prompt.leak_candidate() for prompt in self.prompts)

    def validate_firewall(self, firewall: SplitFirewall | None = None) -> FirewallAuditReport:
        """Re-check every prompt against the frozen release split."""

        active = firewall if firewall is not None else default_split_firewall()
        return active.validate_candidates(self.leak_candidates())


TrainingDataset = SFTDataset | PreferenceDataset | GRPODataset


class DatasetManifest(StrictModel):
    """Self-verifying manifest written next to a private local dataset artifact."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_kind(cls, data: Any) -> Any:
        if isinstance(data, dict):
            result = dict(data)
            kind = result.get("kind")
            if isinstance(kind, str) and not isinstance(kind, TrainingDatasetKind):
                result["kind"] = TrainingDatasetKind(kind)
            return result
        return data

    schema_version: Literal["m8.1.dataset_manifest.v1"] = (
        DATASET_MANIFEST_SCHEMA_VERSION
    )
    dataset_id: str = Field(pattern=_OPAQUE_ID)
    dataset_version: int = Field(ge=1)
    kind: TrainingDatasetKind
    created_at_ms: int = Field(ge=0)
    example_count: int = Field(ge=1)
    dataset_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    payload_filename: str = DATASET_PAYLOAD_FILENAME
    payload_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    payload_bytes: int = Field(ge=1)
    firewall_manifest_id: str = Field(min_length=1, max_length=128)
    firewall_passed: Literal[True] = True
    firewall_checked_count: int = Field(ge=1)
    redaction_policy: str = DATASET_REDACTION_POLICY
    redaction_count: int = Field(default=0, ge=0)
    includes_raw_secrets: Literal[False] = False
    includes_private_paths: Literal[False] = False
    private_storage: Literal[True] = True
    manifest_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="after")
    def _manifest_digest_matches(self) -> DatasetManifest:
        expected = _canonical_sha256(
            self.model_dump(mode="json", exclude={"manifest_sha256"})
        )
        if self.manifest_sha256 != expected:
            raise ValueError("dataset manifest_sha256 does not match manifest body")
        return self

    @classmethod
    def create(
        cls,
        *,
        dataset: TrainingDataset,
        payload_sha256: str,
        payload_bytes: int,
        firewall_checked_count: int,
    ) -> DatasetManifest:
        """Build a manifest with canonical self-hash computed."""

        body: dict[str, Any] = {
            "schema_version": DATASET_MANIFEST_SCHEMA_VERSION,
            "dataset_id": dataset.dataset_id,
            "dataset_version": dataset.version,
            "kind": dataset.kind,
            "created_at_ms": dataset.created_at_ms,
            "example_count": dataset.example_count,
            "dataset_sha256": dataset.dataset_sha256,
            "payload_filename": DATASET_PAYLOAD_FILENAME,
            "payload_sha256": payload_sha256,
            "payload_bytes": payload_bytes,
            "firewall_manifest_id": dataset.firewall_manifest_id,
            "firewall_passed": True,
            "firewall_checked_count": firewall_checked_count,
            "redaction_policy": dataset.redaction_policy,
            "redaction_count": dataset.redaction_count,
            "includes_raw_secrets": False,
            "includes_private_paths": False,
            "private_storage": True,
        }
        manifest_sha = hashlib.sha256(canonical_json(body)).hexdigest()
        return cls(**body, manifest_sha256=manifest_sha)

    def descriptor(self) -> dict[str, Any]:
        """JSON-safe manifest descriptor."""

        return self.model_dump(mode="json")


class CuratedTraceRecord(StrictModel):
    """Approved raw run trace or synthetic trajectory for SFT curation."""

    record_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    response: str = Field(min_length=1, max_length=8_000)
    system_prompt: str | None = Field(default=None, max_length=8_000)
    source_kind: Literal["redacted_run_trace", "synthetic_trajectory"]
    task_id: str | None = Field(default=None, max_length=120)
    template_family: str = Field(min_length=1, max_length=160)
    provenance_lineage: str = Field(pattern=HEX_SHA256_PATTERN)
    approved: bool
    notes: str = Field(default="", max_length=800)


class CuratedPreferenceRecord(StrictModel):
    """Approved preference pair record for DPO dataset curation."""

    record_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    chosen: str = Field(min_length=1, max_length=8_000)
    rejected: str = Field(min_length=1, max_length=8_000)
    source_kind: Literal["redacted_run_trace", "synthetic_trajectory"]
    task_id: str | None = Field(default=None, max_length=120)
    template_family: str = Field(min_length=1, max_length=160)
    provenance_lineage: str = Field(pattern=HEX_SHA256_PATTERN)
    approved: bool
    notes: str = Field(default="", max_length=800)


class CuratedRewardPromptRecord(StrictModel):
    """Approved verifiable-reward prompt record for GRPO dataset curation."""

    record_id: str = Field(pattern=_OPAQUE_ID)
    prompt: str = Field(min_length=1, max_length=8_000)
    verifier_id: str = Field(min_length=1, max_length=120)
    verifier_config: dict[str, JsonValue] = Field(default_factory=dict)
    source_kind: Literal["redacted_run_trace", "synthetic_trajectory"]
    task_id: str | None = Field(default=None, max_length=120)
    template_family: str = Field(min_length=1, max_length=160)
    provenance_lineage: str = Field(pattern=HEX_SHA256_PATTERN)
    approved: bool
    notes: str = Field(default="", max_length=800)


class _Redactor:
    """Small recursive sanitizer that counts redaction replacements."""

    def __init__(self) -> None:
        self.count = 0

    def text(self, value: str) -> str:
        sanitized, hits = sanitize_text(value)
        self.count += hits
        return sanitized

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {
                str(key): self.value(item) for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.value(item) for item in value]
        return value


def _sanitize_json_value(value: JsonValue, redactor: _Redactor) -> JsonValue:
    result: Any = redactor.value(value)
    return result  # type: ignore[no-any-return]


class DatasetCurator:
    """Firewall + redaction bridge from traces/trajectories to private datasets."""

    def __init__(self, firewall: SplitFirewall | None = None) -> None:
        self._firewall = firewall if firewall is not None else default_split_firewall()

    @property
    def firewall(self) -> SplitFirewall:
        """Split/leak firewall enforced on every candidate."""

        return self._firewall

    # ----------------------------------------------------------------- SFT

    def curate_sft(
        self,
        records: Sequence[CuratedTraceRecord | Mapping[str, Any]],
        *,
        dataset_id: str,
        version: int = 1,
        created_at_ms: int = 0,
    ) -> SFTDataset:
        """Curate approved traces into a firewall-checked SFT dataset."""

        parsed = [
            record
            if isinstance(record, CuratedTraceRecord)
            else CuratedTraceRecord.model_validate(record)
            for record in records
        ]
        if not parsed:
            raise DatasetCurationError("SFT curation requires at least one record")
        redactor = _Redactor()
        raw_candidates: list[LeakCandidate] = []
        for record in parsed:
            if not record.approved:
                raise UnapprovedTraceError(
                    f"trace {record.record_id!r} is not approved for training curation"
                )
            raw_candidates.append(
                LeakCandidate(
                    item_id=record.record_id,
                    content_hashes=(
                        SplitFirewall.content_hash_for(record.prompt, record.response),
                    ),
                    task_id=record.task_id,
                    provenance_lineage=record.provenance_lineage,
                    template_family=record.template_family,
                )
            )
        self._firewall.validate_candidates(raw_candidates)
        examples: list[SFTExample] = []
        for record in parsed:
            prompt = redactor.text(record.prompt)
            response = redactor.text(record.response)
            system_prompt = (
                redactor.text(record.system_prompt)
                if record.system_prompt is not None
                else None
            )
            notes = redactor.text(record.notes)
            if not prompt.strip() or not response.strip():
                raise DatasetRedactionError(
                    f"SFT record {record.record_id!r} became empty after redaction"
                )
            examples.append(
                SFTExample(
                    example_id=record.record_id,
                    prompt=prompt,
                    response=response,
                    system_prompt=system_prompt,
                    provenance=DatasetProvenance(
                        source_kind=record.source_kind,
                        source_id=record.record_id,
                        task_id=record.task_id,
                        template_family=record.template_family,
                        provenance_lineage=record.provenance_lineage,
                        approved=True,
                        redaction_applied=True,
                        notes=notes,
                    ),
                )
            )
        dataset = SFTDataset(
            dataset_id=dataset_id,
            version=version,
            created_at_ms=created_at_ms,
            examples=tuple(examples),
            firewall_manifest_id=self._firewall.frozen_split_manifest_id,
            redaction_count=redactor.count,
        )
        self._firewall.validate_candidates(dataset.leak_candidates())
        return dataset

    # --------------------------------------------------------- Preference

    def curate_preference(
        self,
        records: Sequence[CuratedPreferenceRecord | Mapping[str, Any]],
        *,
        dataset_id: str,
        version: int = 1,
        created_at_ms: int = 0,
    ) -> PreferenceDataset:
        """Curate approved preference pairs into a firewall-checked DPO dataset."""

        parsed = [
            record
            if isinstance(record, CuratedPreferenceRecord)
            else CuratedPreferenceRecord.model_validate(record)
            for record in records
        ]
        if not parsed:
            raise DatasetCurationError(
                "preference curation requires at least one record"
            )
        redactor = _Redactor()
        raw_candidates: list[LeakCandidate] = []
        for record in parsed:
            if not record.approved:
                raise UnapprovedTraceError(
                    f"preference record {record.record_id!r} is not approved for "
                    "training curation"
                )
            raw_candidates.append(
                LeakCandidate(
                    item_id=record.record_id,
                    content_hashes=(
                        _canonical_sha256(
                            {
                                "kind": "preference_dpo",
                                "prompt": record.prompt,
                                "chosen": record.chosen,
                                "rejected": record.rejected,
                            }
                        ),
                    ),
                    task_id=record.task_id,
                    provenance_lineage=record.provenance_lineage,
                    template_family=record.template_family,
                )
            )
        self._firewall.validate_candidates(raw_candidates)
        pairs: list[PreferencePairExample] = []
        for record in parsed:
            prompt = redactor.text(record.prompt)
            chosen = redactor.text(record.chosen)
            rejected = redactor.text(record.rejected)
            notes = redactor.text(record.notes)
            if not prompt.strip() or not chosen.strip() or not rejected.strip():
                raise DatasetRedactionError(
                    f"preference record {record.record_id!r} became empty after redaction"
                )
            pairs.append(
                PreferencePairExample(
                    pair_id=record.record_id,
                    prompt=prompt,
                    chosen=chosen,
                    rejected=rejected,
                    provenance=DatasetProvenance(
                        source_kind=record.source_kind,
                        source_id=record.record_id,
                        task_id=record.task_id,
                        template_family=record.template_family,
                        provenance_lineage=record.provenance_lineage,
                        approved=True,
                        redaction_applied=True,
                        notes=notes,
                    ),
                )
            )
        dataset = PreferenceDataset(
            dataset_id=dataset_id,
            version=version,
            created_at_ms=created_at_ms,
            pairs=tuple(pairs),
            firewall_manifest_id=self._firewall.frozen_split_manifest_id,
            redaction_count=redactor.count,
        )
        self._firewall.validate_candidates(dataset.leak_candidates())
        return dataset

    # ---------------------------------------------------------------- GRPO

    def curate_grpo(
        self,
        records: Sequence[CuratedRewardPromptRecord | Mapping[str, Any]],
        *,
        dataset_id: str,
        version: int = 1,
        created_at_ms: int = 0,
    ) -> GRPODataset:
        """Curate approved verifiable-reward prompts for M8·3 GRPO."""

        parsed = [
            record
            if isinstance(record, CuratedRewardPromptRecord)
            else CuratedRewardPromptRecord.model_validate(record)
            for record in records
        ]
        if not parsed:
            raise DatasetCurationError("GRPO curation requires at least one record")
        redactor = _Redactor()
        raw_candidates: list[LeakCandidate] = []
        for record in parsed:
            if not record.approved:
                raise UnapprovedTraceError(
                    f"reward prompt {record.record_id!r} is not approved for training "
                    "curation"
                )
            raw_candidates.append(
                LeakCandidate(
                    item_id=record.record_id,
                    content_hashes=(
                        _canonical_sha256(
                            {
                                "kind": "verifiable_reward",
                                "prompt": record.prompt,
                                "verifier_id": record.verifier_id,
                                "verifier_config": record.verifier_config,
                            }
                        ),
                    ),
                    task_id=record.task_id,
                    provenance_lineage=record.provenance_lineage,
                    template_family=record.template_family,
                )
            )
        self._firewall.validate_candidates(raw_candidates)
        prompts: list[VerifiableRewardPrompt] = []
        for record in parsed:
            prompt = redactor.text(record.prompt)
            verifier_id = redactor.text(record.verifier_id)
            verifier_config = {
                str(key): _sanitize_json_value(value, redactor)
                for key, value in record.verifier_config.items()
            }
            notes = redactor.text(record.notes)
            if not prompt.strip() or not verifier_id.strip():
                raise DatasetRedactionError(
                    f"reward prompt {record.record_id!r} became empty after redaction"
                )
            prompts.append(
                VerifiableRewardPrompt(
                    prompt_id=record.record_id,
                    prompt=prompt,
                    verifier_id=verifier_id,
                    verifier_config=verifier_config,
                    provenance=DatasetProvenance(
                        source_kind=record.source_kind,
                        source_id=record.record_id,
                        task_id=record.task_id,
                        template_family=record.template_family,
                        provenance_lineage=record.provenance_lineage,
                        approved=True,
                        redaction_applied=True,
                        notes=notes,
                    ),
                )
            )
        dataset = GRPODataset(
            dataset_id=dataset_id,
            version=version,
            created_at_ms=created_at_ms,
            prompts=tuple(prompts),
            firewall_manifest_id=self._firewall.frozen_split_manifest_id,
            redaction_count=redactor.count,
        )
        self._firewall.validate_candidates(dataset.leak_candidates())
        return dataset

    # ------------------------------------------------------- private storage

    def write_private(
        self,
        dataset: TrainingDataset,
        destination: Path | str,
    ) -> DatasetArtifact:
        """Write a dataset + self-verifying manifest to private local storage."""

        dataset.validate_firewall(self._firewall)
        payload = dataset.model_dump(mode="json")
        try:
            assert_no_unsafe_text(payload)
        except UnsafeExportError as exc:
            raise DatasetRedactionError(
                f"dataset {dataset.dataset_id!r} still contains unsafe content: {exc}"
            ) from exc
        payload_text = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        payload_bytes = payload_text.encode("utf-8")
        manifest = DatasetManifest.create(
            dataset=dataset,
            payload_sha256=_sha256_text(payload_text),
            payload_bytes=len(payload_bytes),
            firewall_checked_count=len(dataset.leak_candidates()),
        )
        target = Path(destination)
        if target.exists():
            raise DatasetCurationError(
                f"dataset artifact destination {str(target)!r} already exists"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f".staging-{target.name}-{uuid.uuid4().hex[:8]}"
        staging.mkdir(mode=0o700, parents=True)
        try:
            payload_path = staging / DATASET_PAYLOAD_FILENAME
            manifest_path = staging / DATASET_MANIFEST_FILENAME
            payload_path.write_bytes(payload_bytes)
            os.chmod(payload_path, 0o600)
            manifest_text = (
                json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2)
                + "\n"
            )
            manifest_path.write_text(manifest_text, encoding="utf-8")
            os.chmod(manifest_path, 0o600)
            os.chmod(staging, 0o700)
            staging.rename(target)
            os.chmod(target, 0o700)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return DatasetArtifact(
            root=target,
            manifest=manifest,
            dataset=dataset,
        )

    def load_private(self, root: Path | str) -> DatasetArtifact:
        """Load and verify a private dataset artifact written by this bridge."""

        base = Path(root)
        manifest_path = base / DATASET_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise DatasetCurationError(
                f"dataset artifact {str(base)!r} has no {DATASET_MANIFEST_FILENAME}"
            )
        try:
            manifest = DatasetManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            raise DatasetCurationError(
                f"dataset manifest under {str(base)!r} is invalid: {exc}"
            ) from exc
        payload_path = base / manifest.payload_filename
        if not payload_path.is_file():
            raise DatasetCurationError(
                f"dataset payload {manifest.payload_filename!r} is missing"
            )
        raw = payload_path.read_bytes()
        if len(raw) != manifest.payload_bytes:
            raise DatasetCurationError("dataset payload byte size mismatch")
        if _sha256_text(raw.decode("utf-8")) != manifest.payload_sha256:
            raise DatasetCurationError("dataset payload SHA-256 mismatch")
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetCurationError(f"dataset payload JSON is invalid: {exc}") from exc
        try:
            if manifest.kind is TrainingDatasetKind.SFT:
                dataset: TrainingDataset = SFTDataset.model_validate(decoded)
            elif manifest.kind is TrainingDatasetKind.PREFERENCE_DPO:
                dataset = PreferenceDataset.model_validate(decoded)
            else:
                dataset = GRPODataset.model_validate(decoded)
        except Exception as exc:
            raise DatasetCurationError(f"dataset payload schema invalid: {exc}") from exc
        if dataset.dataset_sha256 != manifest.dataset_sha256:
            raise DatasetCurationError("dataset canonical hash disagrees with manifest")
        if dataset.dataset_id != manifest.dataset_id or dataset.version != manifest.dataset_version:
            raise DatasetCurationError("dataset identity disagrees with manifest")
        try:
            assert_no_unsafe_text(decoded)
        except UnsafeExportError as exc:
            raise DatasetRedactionError(
                f"dataset artifact {str(base)!r} contains unsafe content: {exc}"
            ) from exc
        dataset.validate_firewall(self._firewall)
        return DatasetArtifact(root=base, manifest=manifest, dataset=dataset)


@dataclass(frozen=True)
class DatasetArtifact:
    """Handle to a verified private local dataset artifact."""

    root: Path
    manifest: DatasetManifest
    dataset: TrainingDataset

    @property
    def content_sha256(self) -> str:
        """SHA-256 of the exact on-disk dataset payload."""

        return self.manifest.payload_sha256

    @property
    def dataset_sha256(self) -> str:
        """Canonical SHA-256 of the versioned dataset body."""

        return self.manifest.dataset_sha256


def trace_record_from_task(
    task: TaskInstance,
    *,
    prompt: str | None = None,
    response: str | None = None,
    source_kind: Literal[
        "redacted_run_trace", "synthetic_trajectory", "m0_2_validation_split"
    ] = "synthetic_trajectory",
    approved: bool = True,
    record_id: str | None = None,
) -> CuratedTraceRecord:
    """Build a trace record from a non-frozen M0·2 task for tests/validation."""

    prompt_value = prompt if prompt is not None else task.ground_truth.goal_text
    response_value = (
        response if response is not None else task.ground_truth.success_description
    )
    if source_kind == "m0_2_validation_split":
        source_literal: Literal["redacted_run_trace", "synthetic_trajectory"] = (
            "synthetic_trajectory"
        )
    else:
        source_literal = source_kind
    return CuratedTraceRecord(
        record_id=record_id or f"trace-{task.task_id}",
        prompt=prompt_value,
        response=response_value,
        source_kind=source_literal,
        task_id=task.task_id,
        template_family=task.template_id,
        provenance_lineage=SplitFirewall.lineage_hash_for_task(task),
        approved=approved,
        notes="synthetic M0·2 task trace for training",
    )


__all__ = [
    "DATASET_MANIFEST_FILENAME",
    "DATASET_MANIFEST_SCHEMA_VERSION",
    "DATASET_PAYLOAD_FILENAME",
    "DATASET_REDACTION_POLICY",
    "DATASET_SCHEMA_VERSION",
    "CuratedPreferenceRecord",
    "CuratedRewardPromptRecord",
    "CuratedTraceRecord",
    "DatasetArtifact",
    "DatasetCurator",
    "DatasetManifest",
    "DatasetProvenance",
    "GRPODataset",
    "PreferenceDataset",
    "PreferencePairExample",
    "RolloutBatch",
    "RolloutContract",
    "RolloutSample",
    "SFTDataset",
    "SFTExample",
    "TrainingDataset",
    "TrainingDatasetKind",
    "VerifiableRewardPrompt",
    "trace_record_from_task",
]
