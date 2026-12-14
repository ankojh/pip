"""Validated DPO preference pairs, supervised masks and firewall enforcement (M8·2).

Consumes the M8·1 :class:`PreferenceDataset`, :class:`PreferencePairExample`,
:class:`DPOReferenceContract`, :class:`DPOBatch` and :class:`SplitFirewall`
contracts.  Preference pairs are tokenized with the shared chat template and
byte tokenizer; prompt tokens are masked ``0`` and response/END tokens are
masked ``1``.  Swapped, duplicate, incomplete and token-identical pairs fail
closed.  Every pair is checked against the M0·2 frozen held-out release split on
exact content hashes (full pair and individual prompt/chosen/rejected text),
task id, provenance lineage and template/task family tokens so a
same-template/different-seed leak is blocked even when a pixel hash differs.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Self

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_core.store import canonical_json
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    BYTE_TOKENIZER,
    END_TOKEN_ID,
    ByteTokenizer,
    ChatMessage,
    encode_chat,
)
from pip_workbenches.training.contracts import DPOBatch, DPOReferenceContract
from pip_workbenches.training.datasets import (
    PreferenceDataset,
    PreferencePairExample,
)
from pip_workbenches.training.errors import TrainingError
from pip_workbenches.training.firewall import (
    FirewallAuditReport,
    LeakCandidate,
    SplitFirewall,
    default_split_firewall,
)
from pip_workbenches.training.methods.dpo.constants import (
    DPOReferenceError,
    DPOValidationError,
)

HEX_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"
REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION: Final = "m8.2.dpo_reference_logprob_cache.v1"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload)).hexdigest()


@dataclass(frozen=True)
class TokenizedDPOSequence:
    """One chosen or rejected sequence with an exact response-only mask.

    ``full_token_ids`` includes prompt, assistant marker, response and END.
    ``full_loss_mask`` is aligned 1:1 with ``full_token_ids`` and marks the
    response and END target tokens (``prompt == 0``, ``response/END == 1``).
    ``input_ids``/``target_ids``/``loss_mask`` are the next-token shifted views
    used by the model; ``loss_mask[j] == full_loss_mask[j + 1]`` so prompt
    positions (including the assistant marker context position when it predicts
    a prompt token) contribute no loss.
    """

    full_token_ids: npt.NDArray[np.int64]
    full_loss_mask: npt.NDArray[np.bool_]
    input_ids: npt.NDArray[np.int64]
    target_ids: npt.NDArray[np.int64]
    loss_mask: npt.NDArray[np.bool_]
    prompt_token_count: int
    supervised_token_count: int


@dataclass(frozen=True)
class TokenizedPreferencePair:
    """Chosen/rejected tokenization and masks for one preference pair."""

    pair_id: str
    prompt: str
    chosen_text: str
    rejected_text: str
    prompt_token_count: int
    chosen: TokenizedDPOSequence
    rejected: TokenizedDPOSequence


@dataclass(frozen=True)
class CollatedDPOBatch:
    """Right-padded chosen/rejected batch with explicit supervised masks."""

    batch_id: str
    pair_ids: tuple[str, ...]
    chosen_input_ids: npt.NDArray[np.int64]
    chosen_target_ids: npt.NDArray[np.int64]
    chosen_loss_mask: npt.NDArray[np.bool_]
    rejected_input_ids: npt.NDArray[np.int64]
    rejected_target_ids: npt.NDArray[np.int64]
    rejected_loss_mask: npt.NDArray[np.bool_]
    chosen_lengths: tuple[int, ...]
    rejected_lengths: tuple[int, ...]
    chosen_active_tokens: int
    rejected_active_tokens: int

    @property
    def batch_size(self) -> int:
        """Number of preference pairs in the batch."""

        return len(self.pair_ids)

    @property
    def active_token_count(self) -> int:
        """Total supervised response tokens across chosen and rejected rows."""

        return self.chosen_active_tokens + self.rejected_active_tokens


def _validate_pair_fields(pair: PreferencePairExample) -> None:
    if not isinstance(pair, PreferencePairExample):
        raise DPOValidationError("preference pair must be a PreferencePairExample")
    if not pair.prompt.strip():
        raise DPOValidationError(f"pair {pair.pair_id!r} has a blank prompt")
    if not pair.chosen.strip():
        raise DPOValidationError(f"pair {pair.pair_id!r} is incomplete: blank chosen")
    if not pair.rejected.strip():
        raise DPOValidationError(f"pair {pair.pair_id!r} is incomplete: blank rejected")
    if pair.chosen.strip() == pair.rejected.strip():
        raise DPOValidationError(
            f"pair {pair.pair_id!r} has identical chosen and rejected responses "
            "(swapped/degenerate preference)"
        )
    provenance = pair.provenance
    if not provenance.approved:
        raise DPOValidationError(f"pair {pair.pair_id!r} provenance is not approved")
    if not provenance.redaction_applied:
        raise DPOValidationError(
            f"pair {pair.pair_id!r} provenance is missing redaction"
        )
    if not provenance.template_family.strip():
        raise DPOValidationError(
            f"pair {pair.pair_id!r} is missing its template-family split key"
        )
    if len(provenance.provenance_lineage) != 64:
        raise DPOValidationError(
            f"pair {pair.pair_id!r} is missing a SHA-256 provenance lineage hash"
        )


def _pair_leak_candidate(pair: PreferencePairExample) -> LeakCandidate:
    # The full-pair hash alone is insufficient; individual prompt/response
    # hashes catch a frozen release sample embedded in one side of a fresh pair.
    hashes = (
        pair.content_hash,
        _sha256_text(pair.prompt),
        _sha256_text(pair.chosen),
        _sha256_text(pair.rejected),
        SplitFirewall.content_hash_for(pair.prompt, pair.chosen),
        SplitFirewall.content_hash_for(pair.prompt, pair.rejected),
    )
    return LeakCandidate(
        item_id=pair.pair_id,
        content_hashes=tuple(dict.fromkeys(hashes)),
        task_id=pair.provenance.task_id,
        provenance_lineage=pair.provenance.provenance_lineage,
        template_family=pair.provenance.template_family,
        task_family=pair.provenance.template_family,
    )


def validate_preference_pairs(
    pairs: Sequence[PreferencePairExample],
    *,
    firewall: SplitFirewall | None = None,
) -> FirewallAuditReport:
    """Validate pair completeness/distinctness and enforce the split firewall."""

    active_firewall = firewall if firewall is not None else default_split_firewall()
    if not pairs:
        raise DPOValidationError("preference batch requires at least one pair")
    seen_ids: set[str] = set()
    seen_content: dict[tuple[str, str, str], str] = {}
    for pair in pairs:
        _validate_pair_fields(pair)
        if pair.pair_id in seen_ids:
            raise DPOValidationError(
                f"duplicate preference pair id {pair.pair_id!r}"
            )
        seen_ids.add(pair.pair_id)
        key = (pair.prompt, pair.chosen, pair.rejected)
        if key in seen_content:
            raise DPOValidationError(
                f"duplicate preference pair content between "
                f"{seen_content[key]!r} and {pair.pair_id!r}"
            )
        swapped_key = (pair.prompt, pair.rejected, pair.chosen)
        if swapped_key in seen_content:
            raise DPOValidationError(
                f"swapped preference pair {pair.pair_id!r} reverses "
                f"{seen_content[swapped_key]!r}"
            )
        seen_content[key] = pair.pair_id
    # M8·1 firewall checks exact hash, task_id, provenance lineage and
    # template-family/token overlap (including same-template/different-seed).
    return active_firewall.validate_candidates(
        _pair_leak_candidate(pair) for pair in pairs
    )


def validate_preference_dataset(
    dataset: PreferenceDataset,
    *,
    firewall: SplitFirewall | None = None,
    max_seq_len: int | None = None,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> FirewallAuditReport:
    """Validate a curated preference dataset, optional tokenization and firewall."""

    if not isinstance(dataset, PreferenceDataset):
        raise DPOValidationError(
            "DPO requires an M8·1 PreferenceDataset preference_dpo dataset"
        )
    report = validate_preference_pairs(dataset.pairs, firewall=firewall)
    # Re-use M8·1's own dataset check as a second fail-closed gate.
    dataset.validate_firewall(firewall)
    if max_seq_len is not None:
        tokenize_preference_dataset(
            dataset,
            max_seq_len=max_seq_len,
            firewall=firewall,
            tokenizer=tokenizer,
        )
    return report


def _tokenize_response(
    *,
    prompt_token_count: int,
    prompt_token_ids: tuple[int, ...],
    response: str,
    max_seq_len: int,
    tokenizer: ByteTokenizer,
    pair_id: str,
    side: str,
) -> TokenizedDPOSequence:
    response_ids = tuple(int(token) for token in tokenizer.encode(response))
    if not response_ids:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} response tokenized to zero tokens"
        )
    full_ids = (
        *prompt_token_ids,
        int(ASSISTANT_TOKEN_ID),
        *response_ids,
        int(END_TOKEN_ID),
    )
    if len(full_ids) > max_seq_len:
        raise DPOValidationError(
            f"preference pair {pair_id!r} {side} has {len(full_ids)} tokens which "
            f"exceeds max_seq_len {max_seq_len}; silent truncation is forbidden"
        )
    full_token_ids = np.asarray(full_ids, dtype=np.int64)
    full_loss_mask = np.zeros(len(full_ids), dtype=np.bool_)
    # Prompt tokens and the assistant context marker stay masked 0; response
    # tokens plus the END target token are supervised (mask 1).
    full_loss_mask[prompt_token_count + 1 :] = True
    input_ids = np.asarray(full_ids[:-1], dtype=np.int64)
    target_ids = np.asarray(full_ids[1:], dtype=np.int64)
    loss_mask = np.asarray(full_loss_mask[1:].copy(), dtype=np.bool_)
    supervised_count = int(np.sum(loss_mask))
    if supervised_count != len(response_ids) + 1:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} supervised mask did not align with response"
        )
    if np.any(loss_mask[:prompt_token_count]):
        raise DPOValidationError(
            f"pair {pair_id!r} {side} leaked supervision into prompt positions"
        )
    return TokenizedDPOSequence(
        full_token_ids=full_token_ids,
        full_loss_mask=full_loss_mask,
        input_ids=input_ids,
        target_ids=target_ids,
        loss_mask=loss_mask,
        prompt_token_count=prompt_token_count,
        supervised_token_count=supervised_count,
    )


def tokenize_preference_pair(
    pair: PreferencePairExample,
    *,
    max_seq_len: int,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> TokenizedPreferencePair:
    """Tokenize one validated pair with prompt-masked/response-supervised masks."""

    if max_seq_len < 4:
        raise DPOValidationError("max_seq_len must be at least 4 tokens")
    _validate_pair_fields(pair)
    prompt_encoding = encode_chat(
        (ChatMessage(role="user", content=pair.prompt),),
        tokenizer=tokenizer,
    )
    prompt_token_ids = tuple(int(token) for token in prompt_encoding.token_ids)
    prompt_token_count = len(prompt_token_ids)
    chosen = _tokenize_response(
        prompt_token_count=prompt_token_count,
        prompt_token_ids=prompt_token_ids,
        response=pair.chosen,
        max_seq_len=max_seq_len,
        tokenizer=tokenizer,
        pair_id=pair.pair_id,
        side="chosen",
    )
    rejected = _tokenize_response(
        prompt_token_count=prompt_token_count,
        prompt_token_ids=prompt_token_ids,
        response=pair.rejected,
        max_seq_len=max_seq_len,
        tokenizer=tokenizer,
        pair_id=pair.pair_id,
        side="rejected",
    )
    if np.array_equal(chosen.full_token_ids, rejected.full_token_ids):
        raise DPOValidationError(
            f"pair {pair.pair_id!r} chosen and rejected tokenize to identical "
            "sequences (empty preference signal)"
        )
    return TokenizedPreferencePair(
        pair_id=pair.pair_id,
        prompt=pair.prompt,
        chosen_text=pair.chosen,
        rejected_text=pair.rejected,
        prompt_token_count=prompt_token_count,
        chosen=chosen,
        rejected=rejected,
    )


def tokenize_preference_dataset(
    dataset: PreferenceDataset,
    *,
    max_seq_len: int,
    firewall: SplitFirewall | None = None,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> tuple[TokenizedPreferencePair, ...]:
    """Validate and tokenize every pair in a preference dataset."""

    if not isinstance(dataset, PreferenceDataset):
        raise DPOValidationError(
            "DPO requires an M8·1 PreferenceDataset preference_dpo dataset"
        )
    validate_preference_pairs(dataset.pairs, firewall=firewall)
    dataset.validate_firewall(firewall)
    return tuple(
        tokenize_preference_pair(
            pair,
            max_seq_len=max_seq_len,
            tokenizer=tokenizer,
        )
        for pair in dataset.pairs
    )


def build_dpo_batch(
    dataset: PreferenceDataset | Sequence[PreferencePairExample],
    *,
    batch_id: str,
    reference_contract: DPOReferenceContract,
    max_seq_len: int,
    firewall: SplitFirewall | None = None,
    tokenizer: ByteTokenizer = BYTE_TOKENIZER,
) -> DPOBatch:
    """Build the M8·1 :class:`DPOBatch` contract with exact token ids/masks."""

    if not isinstance(reference_contract, DPOReferenceContract):
        raise DPOReferenceError("reference_contract must be a DPOReferenceContract")
    if reference_contract.reference_frozen is not True:
        raise DPOReferenceError("DPO reference model must be frozen")
    if reference_contract.reference_updated_by_optimizer is not False:
        raise DPOReferenceError("DPO reference model must never be updated by optimizer")
    if isinstance(dataset, PreferenceDataset):
        validate_preference_pairs(dataset.pairs, firewall=firewall)
        dataset.validate_firewall(firewall)
        if reference_contract.dataset_id != dataset.dataset_id or (
            reference_contract.dataset_version != dataset.version
        ):
            raise DPOReferenceError(
                "DPO reference contract dataset identity disagrees with dataset"
            )
        pairs = dataset.pairs
    else:
        pairs = tuple(dataset)
        validate_preference_pairs(pairs, firewall=firewall)
    tokenized = tuple(
        tokenize_preference_pair(pair, max_seq_len=max_seq_len, tokenizer=tokenizer)
        for pair in pairs
    )
    contract_sha256 = _canonical_sha256(reference_contract.model_dump(mode="json"))
    return DPOBatch(
        batch_id=batch_id,
        contract_sha256=contract_sha256,
        pairs=tuple(pairs),
        chosen_token_ids=tuple(
            tuple(int(token) for token in item.chosen.full_token_ids)
            for item in tokenized
        ),
        rejected_token_ids=tuple(
            tuple(int(token) for token in item.rejected.full_token_ids)
            for item in tokenized
        ),
        chosen_loss_masks=tuple(
            tuple(bool(flag) for flag in item.chosen.full_loss_mask)
            for item in tokenized
        ),
        rejected_loss_masks=tuple(
            tuple(bool(flag) for flag in item.rejected.full_loss_mask)
            for item in tokenized
        ),
    )


def _validate_sequence_row(
    *,
    pair_id: str,
    side: str,
    token_ids: Sequence[int],
    loss_mask: Sequence[bool],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    if not token_ids or not loss_mask:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} sequence is incomplete (empty token ids/mask)"
        )
    if len(token_ids) != len(loss_mask):
        raise DPOValidationError(
            f"pair {pair_id!r} {side} token_ids/mask length mismatch"
        )
    if len(token_ids) < 3:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} sequence is too short for prompt+response+END"
        )
    full_ids = np.asarray([int(token) for token in token_ids], dtype=np.int64)
    if np.any(full_ids < 0):
        raise DPOValidationError(
            f"pair {pair_id!r} {side} contains negative token ids"
        )
    mask = np.asarray([bool(flag) for flag in loss_mask], dtype=np.bool_)
    if bool(mask[0]) or not bool(mask[-1]):
        raise DPOValidationError(
            f"pair {pair_id!r} {side} mask must start masked 0 and end masked 1"
        )
    true_indices = np.flatnonzero(mask)
    if true_indices.size == 0:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} has zero supervised response tokens"
        )
    first = int(true_indices[0])
    if first < 1 or not bool(np.all(mask[first:])):
        raise DPOValidationError(
            f"pair {pair_id!r} {side} mask must be a prompt-0/response-1 suffix"
        )
    input_ids = np.asarray(full_ids[:-1], dtype=np.int64)
    target_ids = np.asarray(full_ids[1:], dtype=np.int64)
    input_mask = np.asarray(mask[1:].copy(), dtype=np.bool_)
    if int(np.sum(input_mask)) == 0:
        raise DPOValidationError(
            f"pair {pair_id!r} {side} has zero supervised next-token positions"
        )
    return input_ids, target_ids, input_mask


def collate_dpo_batch(
    batch: DPOBatch,
    *,
    firewall: SplitFirewall | None = None,
    pad_token_id: int = 0,
) -> CollatedDPOBatch:
    """Validate a :class:`DPOBatch` and right-pad it into exact NumPy tensors."""

    if not isinstance(batch, DPOBatch):
        raise DPOValidationError("expected an M8·1 DPOBatch")
    validate_preference_pairs(batch.pairs, firewall=firewall)
    count = len(batch.pairs)
    if (
        len(batch.chosen_token_ids) != count
        or len(batch.rejected_token_ids) != count
        or len(batch.chosen_loss_masks) != count
        or len(batch.rejected_loss_masks) != count
    ):
        raise DPOValidationError(
            "DPOBatch token/mask rows must align 1:1 with preference pairs"
        )
    chosen_rows: list[
        tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]
    ] = []
    rejected_rows: list[
        tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]]
    ] = []
    for pair, chosen_ids, rejected_ids, chosen_mask_row, rejected_mask_row in zip(
        batch.pairs,
        batch.chosen_token_ids,
        batch.rejected_token_ids,
        batch.chosen_loss_masks,
        batch.rejected_loss_masks,
        strict=True,
    ):
        if tuple(int(token) for token in chosen_ids) == tuple(
            int(token) for token in rejected_ids
        ):
            raise DPOValidationError(
                f"pair {pair.pair_id!r} chosen and rejected token sequences are "
                "identical"
            )
        chosen_rows.append(
            _validate_sequence_row(
                pair_id=pair.pair_id,
                side="chosen",
                token_ids=chosen_ids,
                loss_mask=chosen_mask_row,
            )
        )
        rejected_rows.append(
            _validate_sequence_row(
                pair_id=pair.pair_id,
                side="rejected",
                token_ids=rejected_ids,
                loss_mask=rejected_mask_row,
            )
        )
    chosen_width = max(int(row[0].shape[0]) for row in chosen_rows)
    rejected_width = max(int(row[0].shape[0]) for row in rejected_rows)
    chosen_input = np.full((count, chosen_width), pad_token_id, dtype=np.int64)
    chosen_target = np.full((count, chosen_width), pad_token_id, dtype=np.int64)
    chosen_padded_mask = np.zeros((count, chosen_width), dtype=np.bool_)
    rejected_input = np.full((count, rejected_width), pad_token_id, dtype=np.int64)
    rejected_target = np.full((count, rejected_width), pad_token_id, dtype=np.int64)
    rejected_padded_mask = np.zeros((count, rejected_width), dtype=np.bool_)
    chosen_lengths: list[int] = []
    rejected_lengths: list[int] = []
    for index, (ids, targets, mask) in enumerate(chosen_rows):
        length = int(ids.shape[0])
        chosen_input[index, :length] = ids
        chosen_target[index, :length] = targets
        chosen_padded_mask[index, :length] = mask
        chosen_lengths.append(length)
    for index, (ids, targets, mask) in enumerate(rejected_rows):
        length = int(ids.shape[0])
        rejected_input[index, :length] = ids
        rejected_target[index, :length] = targets
        rejected_padded_mask[index, :length] = mask
        rejected_lengths.append(length)
    chosen_active = int(np.sum(chosen_padded_mask))
    rejected_active = int(np.sum(rejected_padded_mask))
    if chosen_active == 0 or rejected_active == 0:
        raise DPOValidationError("DPO batch selects zero supervised tokens")
    return CollatedDPOBatch(
        batch_id=batch.batch_id,
        pair_ids=tuple(pair.pair_id for pair in batch.pairs),
        chosen_input_ids=chosen_input,
        chosen_target_ids=chosen_target,
        chosen_loss_mask=chosen_padded_mask,
        rejected_input_ids=rejected_input,
        rejected_target_ids=rejected_target,
        rejected_loss_mask=rejected_padded_mask,
        chosen_lengths=tuple(chosen_lengths),
        rejected_lengths=tuple(rejected_lengths),
        chosen_active_tokens=chosen_active,
        rejected_active_tokens=rejected_active,
    )


def build_reference_contract(
    *,
    contract_id: str,
    dataset: PreferenceDataset,
    base_weights_sha256: str,
    reference_checkpoint_id: str,
    reference_checkpoint_revision: str,
    beta: float,
) -> DPOReferenceContract:
    """Build an M8·1 frozen-reference contract for a curated dataset."""

    return DPOReferenceContract(
        contract_id=contract_id,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        base_weights_sha256=base_weights_sha256,
        reference_checkpoint_id=reference_checkpoint_id,
        reference_checkpoint_revision=reference_checkpoint_revision,
        beta=float(beta),
    )


def validate_reference_contract(
    contract: DPOReferenceContract,
    *,
    dataset: PreferenceDataset,
    base_weights_sha256: str,
    reference_checkpoint_id: str,
    reference_checkpoint_revision: str,
    beta: float | None = None,
) -> DPOReferenceContract:
    """Fail closed unless a reference contract pins the exact frozen reference."""

    if not isinstance(contract, DPOReferenceContract):
        raise DPOReferenceError("reference contract must be a DPOReferenceContract")
    if contract.reference_frozen is not True:
        raise DPOReferenceError("reference model must remain frozen")
    if contract.reference_updated_by_optimizer is not False:
        raise DPOReferenceError("reference model must never be updated by optimizer")
    if contract.dataset_id != dataset.dataset_id or (
        contract.dataset_version != dataset.version
    ):
        raise DPOReferenceError(
            "reference contract dataset identity disagrees with the training dataset"
        )
    if contract.base_weights_sha256 != base_weights_sha256:
        raise DPOReferenceError(
            "reference contract base_weights_sha256 disagrees with immutable base"
        )
    if contract.reference_checkpoint_id != reference_checkpoint_id or (
        contract.reference_checkpoint_revision != reference_checkpoint_revision
    ):
        raise DPOReferenceError(
            "reference contract checkpoint identity/revision disagrees with base"
        )
    if beta is not None and abs(contract.beta - float(beta)) > 1e-12:
        raise DPOReferenceError(
            f"reference contract beta {contract.beta} disagrees with config beta {beta}"
        )
    return contract


class ReferenceLogProbCacheEntry(StrictModel):
    """Frozen reference log-probabilities for one preference pair."""

    pair_id: str = Field(min_length=1, max_length=200)
    chosen_logprob: float
    rejected_logprob: float
    chosen_supervised_tokens: int = Field(ge=1)
    rejected_supervised_tokens: int = Field(ge=1)

    @model_validator(mode="after")
    def _logprobs_finite(self) -> Self:
        for value in (self.chosen_logprob, self.rejected_logprob):
            if value != value or abs(value) == float("inf"):
                raise ValueError("reference log-probabilities must be finite")
        return self


class ReferenceLogProbCache(StrictModel):
    """Validated reference log-prob cache bound to model, tokenizer and dataset."""

    @model_validator(mode="before")
    @classmethod
    def _coerce_entries(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("entries"), list):
            result = dict(data)
            result["entries"] = tuple(result["entries"])
            return result
        return data

    schema_version: Literal["m8.2.dpo_reference_logprob_cache.v1"] = (
        REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION
    )
    reference_checkpoint_id: str = Field(min_length=1, max_length=200)
    reference_checkpoint_revision: str = Field(min_length=1, max_length=128)
    reference_checkpoint_hash: str = Field(pattern=HEX_SHA256_PATTERN)
    tokenizer_id: str = Field(min_length=1, max_length=128)
    dataset_sha256: str = Field(pattern=HEX_SHA256_PATTERN)
    entries: tuple[ReferenceLogProbCacheEntry, ...] = Field(min_length=1)
    created_at_ms: int = Field(default=0, ge=0)
    reference_frozen: Literal[True] = True
    reference_updated_by_optimizer: Literal[False] = False
    cache_sha256: str = Field(pattern=HEX_SHA256_PATTERN)

    @model_validator(mode="after")
    def _cache_integrity(self) -> Self:
        ids = [entry.pair_id for entry in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("reference log-prob cache entries must have unique pair ids")
        expected = _canonical_sha256(
            self.model_dump(mode="json", exclude={"cache_sha256"})
        )
        if self.cache_sha256 != expected:
            raise ValueError("reference log-prob cache_sha256 does not match body")
        return self

    @classmethod
    def create(
        cls,
        *,
        reference_checkpoint_id: str,
        reference_checkpoint_revision: str,
        reference_checkpoint_hash: str,
        tokenizer_id: str,
        dataset_sha256: str,
        entries: Sequence[ReferenceLogProbCacheEntry],
        created_at_ms: int = 0,
    ) -> ReferenceLogProbCache:
        """Create a content-hashed cache bound to the exact reference identity."""

        body: dict[str, Any] = {
            "schema_version": REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION,
            "reference_checkpoint_id": reference_checkpoint_id,
            "reference_checkpoint_revision": reference_checkpoint_revision,
            "reference_checkpoint_hash": reference_checkpoint_hash,
            "tokenizer_id": tokenizer_id,
            "dataset_sha256": dataset_sha256,
            "entries": [
                entry.model_dump(mode="json") for entry in entries
            ],
            "created_at_ms": int(created_at_ms),
            "reference_frozen": True,
            "reference_updated_by_optimizer": False,
        }
        cache_sha256 = _canonical_sha256(body)
        return cls(**body, cache_sha256=cache_sha256)

    def validate_binding(
        self,
        *,
        reference_checkpoint_hash: str,
        tokenizer_id: str,
        dataset_sha256: str,
    ) -> None:
        """Fail closed unless the cache matches the exact binding triple."""

        if self.reference_checkpoint_hash != reference_checkpoint_hash:
            raise DPOReferenceError(
                "reference log-prob cache checkpoint hash does not match frozen reference"
            )
        if self.tokenizer_id != tokenizer_id:
            raise DPOReferenceError(
                "reference log-prob cache tokenizer_id does not match reference tokenizer"
            )
        if self.dataset_sha256 != dataset_sha256:
            raise DPOReferenceError(
                "reference log-prob cache dataset_sha256 does not match dataset"
            )
        if self.reference_frozen is not True or (
            self.reference_updated_by_optimizer is not False
        ):
            raise DPOReferenceError("reference log-prob cache violates frozen-reference boundary")

    def validate_pair_ids(self, pair_ids: Sequence[str]) -> None:
        """Fail closed unless cache entries cover the dataset pairs exactly."""

        cached = {entry.pair_id for entry in self.entries}
        expected = set(pair_ids)
        if cached != expected:
            missing = sorted(expected - cached)
            extra = sorted(cached - expected)
            raise DPOReferenceError(
                f"reference log-prob cache pair coverage mismatch: missing={missing} "
                f"extra={extra}"
            )

    def logprobs_by_pair_id(self) -> dict[str, tuple[float, float]]:
        """Mapping of pair id to ``(chosen_logprob, rejected_logprob)``."""

        return {
            entry.pair_id: (entry.chosen_logprob, entry.rejected_logprob)
            for entry in self.entries
        }


def require_preference_dataset(dataset: object) -> PreferenceDataset:
    """Validate and narrow to an M8·1 preference dataset."""

    if not isinstance(dataset, PreferenceDataset):
        raise TrainingError(
            "DPO training requires an M8·1 PreferenceDataset (kind preference_dpo)"
        )
    return dataset


__all__ = [
    "REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION",
    "CollatedDPOBatch",
    "ReferenceLogProbCache",
    "ReferenceLogProbCacheEntry",
    "TokenizedDPOSequence",
    "TokenizedPreferencePair",
    "build_dpo_batch",
    "build_reference_contract",
    "collate_dpo_batch",
    "require_preference_dataset",
    "tokenize_preference_dataset",
    "tokenize_preference_pair",
    "validate_preference_dataset",
    "validate_preference_pairs",
    "validate_reference_contract",
]
