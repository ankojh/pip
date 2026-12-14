"""Edited-prefix replay, KV invalidation and uncached parity tests (M6·1)."""

from __future__ import annotations

from pip_workbenches.reasoning import (
    CAUSAL_CLAIM_NOTICE,
    CAUSAL_CLAIM_SCOPE,
    ForcePrefillReplayer,
    TraceProvenance,
)
from pip_workbenches.session.probes import CapabilityProbeSuite, ResearchCapability
from pip_workbenches.session.reference_backend import (
    ReferenceTransformer,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSessionManager


def _session() -> tuple[ModelSessionManager, object]:
    manager = ModelSessionManager(backend=ReferenceTransformer())
    return manager, manager.open_session(session_id="replay-test")


def test_noop_edit_restores_baseline_and_reports_parity() -> None:
    manager, session = _session()
    try:
        replayer = ForcePrefillReplayer(session)  # type: ignore[arg-type]
        baseline = replayer.baseline(
            system_prompt="Research system prompt.",
            user_prompt="Open the report.",
            assistant_prefix="think: check the visible file first.",
            provenance=TraceProvenance.PROMPTED_RATIONALE,
        )
        replay = replayer.replay_edit(
            baseline, "think: check the visible file first."
        )
        assert replay.noop_edit is True
        assert replay.force_prefill_applied is False
        assert replay.edited_provenance is TraceProvenance.HUMAN_EDIT
        assert replay.changed is False
        assert replay.null_result_valid is True
        assert replay.parity_passed is True
        assert replay.max_abs_logit_delta == 0.0
        assert replay.max_abs_probability_delta == 0.0
        assert replay.baseline_top_token_id == replay.edited_top_token_id
        assert replay.invalidation.used_recompute_api == "none_noop_parity"
        assert replay.causal_claim_scope == CAUSAL_CLAIM_SCOPE
        assert replay.causal_claim_notice == CAUSAL_CLAIM_NOTICE
        assert "hidden model reasoning" in replay.causal_claim_notice
    finally:
        manager.close()


def test_targeted_edit_retains_common_prefix_recomputes_suffix_and_matches_uncached() -> None:
    manager, session = _session()
    try:
        replayer = ForcePrefillReplayer(session)  # type: ignore[arg-type]
        baseline_text = "think: check the visible file carefully now."
        edited_text = "think: check the visible folder carefully now."
        baseline = replayer.baseline(
            system_prompt="Research system prompt.",
            user_prompt="Open the report.",
            assistant_prefix=baseline_text,
        )
        replay = replayer.replay_edit(
            baseline,
            edited_text,
            edited_provenance=TraceProvenance.HUMAN_EDIT,
        )
        assert replay.noop_edit is False
        assert replay.force_prefill_applied is True
        assert replay.parity_passed is True
        assert replay.parity.passed is True
        assert replay.parity.max_abs_error <= replay.parity.tolerance.max_abs_error
        expected_prefix = 0
        for left, right in zip(baseline.token_ids, replay.edited_token_ids, strict=False):
            if left != right:
                break
            expected_prefix += 1
        assert replay.common_prefix_length == expected_prefix
        assert replay.edit_position == expected_prefix
        assert replay.common_prefix_length > replay.assistant_prefix_start
        assert replay.retained_prefix_length == expected_prefix
        assert replay.recomputed_token_count == len(replay.edited_token_ids) - expected_prefix
        assert replay.invalidation.used_recompute_api == "recompute_after_token_edit"
        assert replay.invalidation.edit_position == expected_prefix
        assert replay.parity.compared_positions == tuple(
            range(expected_prefix, len(replay.edited_token_ids))
        )
        assert replay.causal_claim_scope == CAUSAL_CLAIM_SCOPE
        assert replay.causal_claim_notice == CAUSAL_CLAIM_NOTICE
        assert replay.top_token_changed == (
            replay.baseline_top_token_id != replay.edited_top_token_id
        )
        assert replay.null_result_valid is True
        assert len(replay.edited_top_k) == 5
        assert replay.session_id == "replay-test"
        # A second edited prefix from the same frozen baseline works independently.
        second = replayer.replay_edit(baseline, "think: check the visible file carefully now!")
        assert second.parity_passed is True
    finally:
        manager.close()


def test_truncation_edit_uses_invalidate_from_position_and_reports_valid_null() -> None:
    manager, session = _session()
    try:
        replayer = ForcePrefillReplayer(session)  # type: ignore[arg-type]
        baseline_text = "think: check the visible file carefully now."
        truncated_text = "think: check the visible file"
        baseline = replayer.baseline(
            system_prompt="Research system prompt.",
            user_prompt="Open the report.",
            assistant_prefix=baseline_text,
        )
        replay = replayer.replay_edit(baseline, truncated_text)
        assert replay.noop_edit is False
        assert replay.recomputed_token_count == 0
        assert replay.invalidation.used_recompute_api == "invalidate_from_position"
        assert replay.parity_passed is True
        assert replay.null_result_valid is True
    finally:
        manager.close()


def test_disabled_assistant_prefix_capability_blocks_replay_with_reason() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("assistant_prefix_continuation",))
    )
    manager = ModelSessionManager(backend=backend)
    try:
        session = manager.open_session(session_id="disabled-prefix")
        replayer = ForcePrefillReplayer(session)  # type: ignore[arg-type]
        availability = replayer.availability()
        assert availability.force_prefill.supported is False
        assert availability.can_replay is False
        assert "assistant_prefix_continuation" in availability.reason
        assert "disabled" in availability.reason
        try:
            replayer.baseline(
                system_prompt="s",
                user_prompt="u",
                assistant_prefix="p",
            )
        except Exception as exc:
            assert "assistant_prefix_continuation" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("force-prefill must be disabled")
        report = CapabilityProbeSuite().run(backend)
        assert (
            report.is_enabled(ResearchCapability.ASSISTANT_PREFIX_CONTINUATION) is False
        )
    finally:
        manager.close()


def test_disabled_raw_logits_blocks_logit_inspection_with_reason() -> None:
    backend = ReferenceTransformer(
        ReferenceTransformerConfig(disabled_capabilities=("raw_logits",))
    )
    manager = ModelSessionManager(backend=backend)
    try:
        session = manager.open_session(session_id="disabled-logits")
        replayer = ForcePrefillReplayer(session)  # type: ignore[arg-type]
        availability = replayer.availability()
        assert availability.logit_inspection.supported is False
        assert "raw_logits" in availability.logit_inspection.reason
        assert availability.can_inspect_logits is False
    finally:
        manager.close()
