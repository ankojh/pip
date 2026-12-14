"""Preference pair validation, masks, firewall and reference cache binding (M8·2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dpo_support import make_curator, make_pair, make_preference_dataset, tiny_config
from pydantic import ValidationError

from pip_eval.splits import SplitManager, SplitName
from pip_workbenches.session.reference_backend import (
    ASSISTANT_TOKEN_ID,
    END_TOKEN_ID,
    ChatMessage,
    ReferenceTransformer,
    encode_chat,
)
from pip_workbenches.training import (
    DPOReferenceContract,
    HeldOutLeakageError,
    LeakCandidate,
    SplitFirewall,
)
from pip_workbenches.training.methods.dpo import (
    DPOReferenceError,
    DPOValidationError,
    ReferenceLogProbCache,
    build_dpo_batch,
    build_reference_contract,
    collate_dpo_batch,
    compute_reference_logprob_cache,
    tokenize_preference_dataset,
    tokenize_preference_pair,
    validate_preference_dataset,
    validate_preference_pairs,
    validate_reference_contract,
)
from pip_workbenches.training.methods.dpo.pairs import ReferenceLogProbCacheEntry


def test_tokenization_masks_prompt_zero_and_response_one() -> None:
    pair = make_pair(prompt="say hi", chosen="hi there", rejected="bye now")
    tokenized = tokenize_preference_pair(pair, max_seq_len=128)
    prompt_encoding = encode_chat((ChatMessage(role="user", content="say hi"),))
    expected_prefix = (*prompt_encoding.token_ids, ASSISTANT_TOKEN_ID)
    for side, text in (("chosen", pair.chosen), ("rejected", pair.rejected)):
        seq = getattr(tokenized, side)
        expected_full = (
            *expected_prefix,
            *bytes(text.encode("utf-8")),
            END_TOKEN_ID,
        )
        assert seq.full_token_ids.tolist() == list(expected_full)
        assert seq.input_ids.tolist() == list(expected_full[:-1])
        assert seq.target_ids.tolist() == list(expected_full[1:])
        assert len(seq.full_loss_mask) == len(expected_full)
        assert len(seq.loss_mask) == len(expected_full) - 1
        prompt_len = len(prompt_encoding.token_ids)
        # Prompt tokens and the assistant context marker are masked 0.
        assert not np.any(seq.full_loss_mask[: prompt_len + 1])
        assert not np.any(seq.loss_mask[:prompt_len])
        # Response + END target tokens are masked 1.
        assert np.all(seq.full_loss_mask[prompt_len + 1 :])
        assert int(np.sum(seq.loss_mask)) == len(text.encode("utf-8")) + 1
        assert seq.supervised_token_count == len(text.encode("utf-8")) + 1
        assert seq.prompt_token_count == prompt_len
        assert seq.loss_mask[prompt_len]
        assert not seq.loss_mask[0]
    assert not np.array_equal(
        tokenized.chosen.full_token_ids, tokenized.rejected.full_token_ids
    )
    assert tokenized.chosen.full_loss_mask.shape == tokenized.chosen.full_token_ids.shape


def test_build_dpo_batch_and_collate_preserve_contract_and_padding() -> None:
    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="batch-ds",
        pairs=(
            ("p1", "say hi", "hi", "no"),
            ("p2", "open it", "clicked open", "claimed done"),
        ),
    )
    contract = build_reference_contract(
        contract_id="dpo-ref-batch",
        dataset=dataset,
        base_weights_sha256="a" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.1,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="dpo-batch-1",
        reference_contract=contract,
        max_seq_len=128,
    )
    assert batch.pair_ids == ("p1", "p2")
    assert batch.sequence_axis == "chosen_rejected,batch,sequence"
    assert batch.token_axis == "vocab"
    assert len(batch.chosen_token_ids) == len(batch.chosen_loss_masks) == 2
    assert all(
        len(ids) == len(mask)
        for ids, mask in zip(
            batch.chosen_token_ids, batch.chosen_loss_masks, strict=True
        )
    )
    assert all(mask[0] is False for mask in batch.chosen_loss_masks)
    assert all(mask[-1] is True for mask in batch.chosen_loss_masks)
    assert batch.chosen_token_ids != batch.rejected_token_ids
    collated = collate_dpo_batch(batch)
    assert collated.batch_size == 2
    assert collated.pair_ids == ("p1", "p2")
    assert collated.chosen_input_ids.shape[0] == 2
    assert collated.rejected_input_ids.shape[0] == 2
    assert collated.chosen_input_ids.shape[1] == max(collated.chosen_lengths)
    assert collated.rejected_input_ids.shape[1] == max(collated.rejected_lengths)
    for row, length in enumerate(collated.chosen_lengths):
        assert np.all(~collated.chosen_loss_mask[row, length:])
        assert np.all(collated.chosen_loss_mask[row, :length][-1:])
    assert collated.chosen_active_tokens > 0
    assert collated.rejected_active_tokens > 0


def test_rejects_incomplete_swapped_duplicate_and_truncated_pairs() -> None:
    good = make_pair(pair_id="good")
    with pytest.raises(DPOValidationError, match="blank chosen"):
        tokenize_preference_pair(
            make_pair(pair_id="blank", chosen="   "), max_seq_len=128
        )
    with pytest.raises(DPOValidationError, match="blank rejected"):
        tokenize_preference_pair(
            make_pair(pair_id="blank-r", rejected=" "), max_seq_len=128
        )
    with pytest.raises(DPOValidationError, match="blank prompt"):
        tokenize_preference_pair(
            make_pair(pair_id="blank-p", prompt="\t"), max_seq_len=128
        )
    with pytest.raises(DPOValidationError, match="identical chosen and rejected"):
        validate_preference_pairs(
            [make_pair(pair_id="same", chosen="ok", rejected="ok")]
        )
    with pytest.raises(DPOValidationError, match="swapped"):
        validate_preference_pairs(
            [
                good,
                make_pair(
                    pair_id="swapped",
                    prompt=good.prompt,
                    chosen=good.rejected,
                    rejected=good.chosen,
                    task_id="task-swapped",
                ),
            ]
        )
    # Duplicate content with a different pair id and different metadata.
    with pytest.raises(DPOValidationError, match="duplicate preference pair content"):
        validate_preference_pairs(
            [good, make_pair(pair_id="copy", task_id="task-copy")]
        )
    with pytest.raises(DPOValidationError, match="duplicate preference pair id"):
        validate_preference_pairs([good, make_pair(pair_id="good", chosen="x", rejected="y")])
    with pytest.raises(DPOValidationError, match="not approved"):
        validate_preference_pairs([make_pair(pair_id="unapproved", approved=False)])
    with pytest.raises(DPOValidationError, match="missing redaction"):
        validate_preference_pairs(
            [make_pair(pair_id="unredacted", redaction_applied=False)]
        )
    with pytest.raises(DPOValidationError, match="exceeds max_seq_len"):
        tokenize_preference_pair(
            make_pair(pair_id="long", prompt="p" * 100, chosen="c" * 100),
            max_seq_len=16,
        )

    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="incomplete-batch",
        pairs=(("p1", "say hi", "hi", "bye"),),
    )
    contract = build_reference_contract(
        contract_id="dpo-ref-incomplete",
        dataset=dataset,
        base_weights_sha256="a" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.1,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="incomplete-batch",
        reference_contract=contract,
        max_seq_len=128,
    )
    broken = batch.model_copy(update={"chosen_token_ids": ()})
    with pytest.raises(DPOValidationError, match="align 1:1"):
        collate_dpo_batch(broken)
    short_mask = batch.model_copy(
        update={"chosen_loss_masks": ((False,) * 3,) * len(batch.pairs)}
    )
    with pytest.raises(DPOValidationError, match=r"length mismatch|mask"):
        collate_dpo_batch(short_mask)


def test_preference_firewall_blocks_exact_task_lineage_and_template_family(
    tmp_path: Path,
) -> None:
    # Curating a preference dataset refuses the frozen split before storage.
    curator = make_curator()
    manager = SplitManager()
    frozen_template = manager.template_ids(SplitName.FROZEN_RELEASE)[0]
    frozen_task = manager.generate(
        SplitName.FROZEN_RELEASE, frozen_template, 0, allow_frozen=True
    )
    firewall = SplitFirewall()
    # 1) exact sample content hash (prompt matches a frozen sample hash).
    exact_pair = make_pair(
        pair_id="exact-leak",
        prompt=frozen_task.ground_truth.goal_text,
        chosen=frozen_task.ground_truth.success_description,
        rejected="unrelated rejected",
        task_id="task-unrelated",
    )
    with pytest.raises(HeldOutLeakageError) as exact_error:
        validate_preference_pairs([exact_pair], firewall=firewall)
    assert exact_error.value.match_type == "exact_sample"
    assert exact_error.value.offending_ids == ("exact-leak",)
    # 2) frozen task id with distinct content/family.
    task_pair = make_pair(
        pair_id="task-leak",
        prompt="completely new prompt 123",
        chosen="completely new chosen 456",
        rejected="completely new rejected 789",
        task_id=frozen_task.task_id,
    )
    with pytest.raises(HeldOutLeakageError) as task_error:
        validate_preference_pairs([task_pair], firewall=firewall)
    assert task_error.value.match_type == "task_id"
    # 3) frozen provenance lineage hash.
    lineage_pair = make_pair(
        pair_id="lineage-leak",
        prompt="new prompt heredoc",
        chosen="new chosen heredoc",
        rejected="new rejected heredoc",
        task_id="task-lineage-new",
        lineage=SplitFirewall.lineage_hash_for_task(frozen_task),
    )
    with pytest.raises(HeldOutLeakageError) as lineage_error:
        validate_preference_pairs([lineage_pair], firewall=firewall)
    assert lineage_error.value.match_type == "provenance_lineage"
    # 4) same-template/different-seed family-only leak (pixel hash/content unseen).
    fresh_seed_task = manager.generate(
        SplitName.FROZEN_RELEASE,
        manager.template_ids(SplitName.FROZEN_RELEASE)[1],
        9_999,
        allow_frozen=True,
    )
    family_pair = make_pair(
        pair_id="family-leak",
        prompt="brand new seed prompt with unique bytes 918273",
        chosen="brand new chosen unique bytes 123123",
        rejected="brand new rejected unique bytes 456456",
        task_id=fresh_seed_task.task_id,
        template_family=fresh_seed_task.template_id,
        lineage=SplitFirewall.lineage_hash_for_task(fresh_seed_task),
    )
    with pytest.raises(HeldOutLeakageError) as family_error:
        validate_preference_pairs([family_pair], firewall=firewall)
    assert family_error.value.match_type == "template_family"
    assert fresh_seed_task.template_id in family_error.value.matched_tokens
    # Dataset-level validation also enforces the firewall and tokenization.
    safe_dataset = make_preference_dataset(curator, dataset_id="safe-pref")
    report = validate_preference_dataset(safe_dataset, max_seq_len=128)
    assert report.passed is True
    assert report.checked_count == 1
    tokens = tokenize_preference_dataset(safe_dataset, max_seq_len=128)
    assert tokens[0].pair_id == "p1"
    private_artifact = curator.write_private(safe_dataset, tmp_path / "pref-artifact")
    assert private_artifact.manifest.kind.value == "preference_dpo"


def test_reference_contract_and_logprob_cache_binding_fail_closed() -> None:
    dataset = make_preference_dataset(make_curator(), dataset_id="cache-ds")
    contract = build_reference_contract(
        contract_id="dpo-ref-cache",
        dataset=dataset,
        base_weights_sha256="b" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.5,
    )
    validate_reference_contract(
        contract,
        dataset=dataset,
        base_weights_sha256="b" * 64,
        reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
        reference_checkpoint_revision="m5.3-v1",
        beta=0.5,
    )
    with pytest.raises(DPOReferenceError, match="base_weights_sha256"):
        validate_reference_contract(
            contract,
            dataset=dataset,
            base_weights_sha256="c" * 64,
            reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
            reference_checkpoint_revision="m5.3-v1",
            beta=0.5,
        )
    with pytest.raises(DPOReferenceError, match="beta"):
        validate_reference_contract(
            contract,
            dataset=dataset,
            base_weights_sha256="b" * 64,
            reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
            reference_checkpoint_revision="m5.3-v1",
            beta=0.9,
        )
    with pytest.raises(DPOReferenceError, match="dataset identity"):
        validate_reference_contract(
            contract,
            dataset=make_preference_dataset(make_curator(), dataset_id="other-ds"),
            base_weights_sha256="b" * 64,
            reference_checkpoint_id="pip/reference-transformer-tiny-numpy",
            reference_checkpoint_revision="m5.3-v1",
            beta=0.5,
        )
    with pytest.raises(DPOReferenceError, match="checkpoint identity"):
        validate_reference_contract(
            contract,
            dataset=dataset,
            base_weights_sha256="b" * 64,
            reference_checkpoint_id="other",
            reference_checkpoint_revision="m5.3-v1",
            beta=0.5,
        )

    backend = ReferenceTransformer(tiny_config())
    real_contract = DPOReferenceContract(
        contract_id="dpo-ref-real",
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        base_weights_sha256=backend.base_weights_sha256,
        reference_checkpoint_id=backend.identity.checkpoint_id,
        reference_checkpoint_revision=backend.identity.checkpoint_revision,
        beta=0.5,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="cache-batch",
        reference_contract=real_contract,
        max_seq_len=128,
    )
    collated = collate_dpo_batch(batch)
    cache = compute_reference_logprob_cache(
        backend,
        collated,
        reference_contract=real_contract,
        dataset_sha256=dataset.dataset_sha256,
    )
    cache.validate_binding(
        reference_checkpoint_hash=real_contract.base_weights_sha256,
        tokenizer_id=backend.identity.tokenizer_id,
        dataset_sha256=dataset.dataset_sha256,
    )
    cache.validate_pair_ids(collated.pair_ids)
    assert cache.reference_frozen is True
    assert cache.reference_updated_by_optimizer is False
    assert cache.logprobs_by_pair_id()["p1"][0] < 0.0
    with pytest.raises(DPOReferenceError, match="checkpoint hash"):
        cache.validate_binding(
            reference_checkpoint_hash="c" * 64,
            tokenizer_id=backend.identity.tokenizer_id,
            dataset_sha256=dataset.dataset_sha256,
        )
    with pytest.raises(DPOReferenceError, match="tokenizer_id"):
        cache.validate_binding(
            reference_checkpoint_hash=real_contract.base_weights_sha256,
            tokenizer_id="other-tokenizer",
            dataset_sha256=dataset.dataset_sha256,
        )
    with pytest.raises(DPOReferenceError, match="dataset_sha256"):
        cache.validate_binding(
            reference_checkpoint_hash=real_contract.base_weights_sha256,
            tokenizer_id=backend.identity.tokenizer_id,
            dataset_sha256="d" * 64,
        )
    with pytest.raises(DPOReferenceError, match="pair coverage"):
        cache.validate_pair_ids(("p1", "missing"))
    # Tampering with the cache body fails its self-hash validation.
    body = cache.model_dump(mode="json")
    body["entries"][0]["chosen_logprob"] = float(body["entries"][0]["chosen_logprob"]) + 1.0
    with pytest.raises(ValidationError, match="cache_sha256"):
        ReferenceLogProbCache.model_validate(body)
    with pytest.raises(ValidationError, match="finite"):
        ReferenceLogProbCacheEntry(
            pair_id="p1",
            chosen_logprob=float("nan"),
            rejected_logprob=-1.0,
            chosen_supervised_tokens=1,
            rejected_supervised_tokens=1,
        )


def test_validate_preference_dataset_rejects_non_preference_dataset() -> None:
    from pip_workbenches.training import CuratedTraceRecord

    curator = make_curator()
    record = CuratedTraceRecord(
        record_id="sft-1",
        prompt="say hi",
        response="hi",
        source_kind="synthetic_trajectory",
        task_id="task-sft-1",
        template_family="tmpl-form-b",
        provenance_lineage=SplitFirewall.lineage_hash_for("task-sft-1", "tmpl-form-b"),
        approved=True,
    )
    sft = curator.curate_sft([record], dataset_id="not-dpo")
    with pytest.raises(DPOValidationError, match="PreferenceDataset"):
        validate_preference_dataset(sft)  # type: ignore[arg-type]
    # Unrelated firewall leak candidate type stays part of the public contract.
    assert isinstance(LeakCandidate(item_id="x"), LeakCandidate)
