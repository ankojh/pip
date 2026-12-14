"""Post-promotion watchdog: small samples, backwards-only lineage and CAS conflicts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from rsi_promotion_support import (
    make_b_candidate,
    make_firewall,
    make_handoff,
    make_lineage_with_nodes,
    make_policy,
    promotion_services,
)

from pip_workbenches.rsi import (
    MutationTier,
    RSIGateEvaluator,
    UserSignOff,
)
from pip_workbenches.rsi_extensions import (
    WatchdogConfig,
    WatchdogConflictError,
    WatchdogDirection,
    WatchdogForwardPromotionForbiddenError,
    WatchdogObservation,
    WatchdogOutcome,
    WatchdogPointerConflict,
    WatchdogService,
    WatchdogSession,
)


def _promoted_lineage(
    tmp_path: Path,
    count: int = 2,
) -> tuple[Any, Any, Any, tuple[Any, ...], list[Any]]:
    candidates = [
        make_b_candidate(
            candidate_id=f"cand-b-{index + 1}",
            after=0.35 + 0.1 * index,
        )
        for index in range(count)
    ]
    lineage, nodes = make_lineage_with_nodes(*candidates)
    root = nodes[0]
    candidate_nodes = nodes[1:]
    policy = make_policy(
        allowed_tiers=(MutationTier.TIER_A, MutationTier.TIER_B),
        max_release_queries_per_split=max(count + 2, 3),
    )
    pointer_service, promotion_service = promotion_services(
        tmp_path / "promotion", lineage=lineage
    )
    pointers: list[Any] = []
    for index, (candidate, node) in enumerate(
        zip(candidates, candidate_nodes, strict=True)
    ):
        firewall = make_firewall(policy=policy)
        result, _ = make_handoff(candidate, policy=policy, firewall=firewall)
        handoff = RSIGateEvaluator().build_promotion_handoff(
            result,
            lineage_node_id=node.node_id,
            rollback_target_node_id=(
                candidate_nodes[index - 1].node_id if index > 0 else root.node_id
            ),
        )
        review = promotion_service.prepare_review(
            handoff, policy, candidate=candidate, firewall=firewall
        )
        signoff = UserSignOff.approve(
            review.signoff_request,
            signer="test-user",
            approval_token=f"watch-token-{index + 1}",
            issued_at_ms=1,
            reason="approved for watchdog fixture",
        )
        signed = promotion_service.sign_off(review, signoff, candidate=candidate)
        record = promotion_service.promote(
            signed,
            profile_name="production",
            expected_current_pointer=pointers[-1] if pointers else None,
            candidate=candidate,
        )
        pointers.append(record.pointer)
    return (
        pointer_service,
        promotion_service,
        lineage,
        candidate_nodes,
        pointers,
    )


def _watchdog_config(**overrides: Any) -> WatchdogConfig:
    fields: dict[str, Any] = {
        "profile_name": "production",
        "metric_name": "verified_completion",
        "baseline_metric": 0.8,
        "failure_threshold": 0.6,
        "trigger_direction": WatchdogDirection.BELOW,
        "measurement_window_ms": 1_000,
        "min_samples": 5,
        "take_over_threshold": 1,
    }
    fields.update(overrides)
    return WatchdogConfig(**fields)


def test_watchdog_small_sample_inconclusive_healthy_and_auto_revert_backwards(
    tmp_path: Path,
) -> None:
    pointer_service, promotion_service, lineage, nodes, pointers = _promoted_lineage(
        tmp_path, count=2
    )
    node1, node2 = nodes
    pointer2 = pointers[1]
    watchdog = WatchdogService(
        tmp_path / "watchdog-root",
        pointer_service=pointer_service,
        promotion_service=promotion_service,
        lineage=lineage,
        clock_ms=lambda: 2_200,
    )
    session = watchdog.attach(
        "production",
        watched_pointer=pointer2,
        config=_watchdog_config(),
        lineage_node_id=node2.node_id,
        rollback_target_lineage_node_id=node1.node_id,
        started_at_ms=2_000,
        lineage=lineage,
    )
    assert isinstance(session, WatchdogSession)
    assert session.window_started_at_ms == 2_000
    assert session.window_ends_at_ms == 3_000

    # Small sample: even a terrible metric must be inconclusive and never revert.
    small = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-small",
                observed_at_ms=2_100,
                sample_count=2,
                metric_value=0.05,
                take_over_count=0,
            ),
        ),
        now_ms=2_200,
    )
    assert small.outcome is WatchdogOutcome.INCONCLUSIVE
    assert small.is_inconclusive is True
    assert small.triggered is False
    assert small.observed_samples == 2
    assert small.min_samples == 5
    assert pointer_service.current_pointer("production") == pointer2
    assert pointer_service.current_pointer("production").version == 2  # type: ignore[union-attr]
    assert watchdog.auto_revert_events() == ()

    # Observations outside the predeclared measurement window do not count.
    outside = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-outside",
                observed_at_ms=3_500,
                sample_count=10,
                metric_value=0.01,
            ),
        ),
        now_ms=3_600,
    )
    assert outside.outcome is WatchdogOutcome.INCONCLUSIVE
    assert outside.observed_samples == 0
    assert pointer_service.current_pointer("production") == pointer2

    # Healthy observations above threshold produce no action.
    healthy = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-healthy",
                observed_at_ms=2_200,
                sample_count=6,
                metric_value=0.9,
                take_over_count=0,
            ),
        ),
        now_ms=2_300,
    )
    assert healthy.outcome is WatchdogOutcome.HEALTHY
    assert healthy.triggered is False
    assert healthy.human_review_required is False
    assert pointer_service.current_pointer("production") == pointer2

    # Sufficient samples with breach triggers atomic backwards revert to node1.
    reverted = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-breach",
                observed_at_ms=2_400,
                sample_count=6,
                metric_value=0.25,
                take_over_count=0,
            ),
        ),
        now_ms=2_500,
    )
    assert reverted.outcome is WatchdogOutcome.AUTO_REVERTED
    assert reverted.triggered is True
    assert reverted.failure_threshold_breached is True
    assert reverted.auto_reverted is True
    assert reverted.observed_samples == 6
    assert reverted.restored_from_lineage_node_id == node1.node_id
    assert reverted.restored_from_version == 1
    assert reverted.restored_pointer_version == 3
    assert reverted.rollback_record is not None
    assert reverted.rollback_record.action == "rollback"
    assert reverted.rollback_record.pointer.version == 3
    pointer3 = pointer_service.current_pointer("production")
    assert pointer3 is not None and pointer3.version == 3
    assert pointer3.artifact_sha256 == pointers[0].artifact_sha256
    assert pointer3.model_checkpoint_hash == pointers[0].model_checkpoint_hash
    assert [item.version for item in pointer_service.history("production")] == [1, 2, 3]
    assert len(promotion_service.load_promotion_entries("production")) == 3
    events = watchdog.auto_revert_events()
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "auto_revert"
    assert event.outcome is WatchdogOutcome.AUTO_REVERTED
    assert event.restored_pointer_version == 3
    assert event.restored_from_lineage_node_id == node1.node_id
    assert event.observed_samples == 6
    assert event.event_sha256
    event.verify_digest()
    assert watchdog.load_audit_events() == (event,)
    # One-click ancestor rollback remains available in the promotion ledger.
    assert promotion_service.load_promotion_entries("production")[-1].record.action == (
        "rollback"
    )


def test_watchdog_take_over_trigger_and_forward_promotion_forbidden(
    tmp_path: Path,
) -> None:
    pointer_service, promotion_service, lineage, nodes, pointers = _promoted_lineage(
        tmp_path, count=3
    )
    _node1, node2, node3 = nodes
    pointer2 = pointers[1]
    pointer3 = pointers[2]
    watchdog = WatchdogService(
        tmp_path / "watchdog-takeover",
        pointer_service=pointer_service,
        promotion_service=promotion_service,
        lineage=lineage,
    )
    # Forward rollback target (descendant) is rejected at attach.
    with pytest.raises(WatchdogForwardPromotionForbiddenError):
        watchdog.attach(
            "production",
            watched_pointer=pointer2,
            config=_watchdog_config(),
            lineage_node_id=node2.node_id,
            rollback_target_lineage_node_id=node3.node_id,
            started_at_ms=2_000,
            lineage=lineage,
        )
    with pytest.raises(WatchdogForwardPromotionForbiddenError):
        watchdog.attach(
            "production",
            watched_pointer=pointer2,
            config=_watchdog_config(),
            lineage_node_id=node2.node_id,
            rollback_target_lineage_node_id=node2.node_id,
            started_at_ms=2_000,
            lineage=lineage,
        )
    with pytest.raises(WatchdogForwardPromotionForbiddenError):
        watchdog.request_forward_promotion("production", node3.node_id)
    with pytest.raises(WatchdogForwardPromotionForbiddenError):
        watchdog.promote_forward()

    session = watchdog.attach(
        "production",
        watched_pointer=pointer3,
        config=_watchdog_config(take_over_threshold=1),
        lineage_node_id=node3.node_id,
        rollback_target_lineage_node_id=node2.node_id,
        started_at_ms=2_000,
        lineage=lineage,
    )
    # Metric looks healthy but one Take-Over event reaches the threshold.
    decision = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-takeover",
                observed_at_ms=2_100,
                sample_count=5,
                metric_value=0.95,
                take_over_count=1,
            ),
        ),
        now_ms=2_200,
    )
    assert decision.outcome is WatchdogOutcome.AUTO_REVERTED
    assert decision.take_over_triggered is True
    assert decision.failure_threshold_breached is False
    assert "take_over" in decision.reason
    assert decision.restored_from_lineage_node_id == node2.node_id
    assert pointer_service.current_pointer("production").version == 4  # type: ignore[union-attr]
    assert pointer_service.current_pointer("production").artifact_sha256 == (  # type: ignore[union-attr]
        pointers[1].artifact_sha256
    )


def test_watchdog_concurrent_update_returns_conflict_review_without_clobbering(
    tmp_path: Path,
) -> None:
    pointer_service, promotion_service, lineage, nodes, pointers = _promoted_lineage(
        tmp_path, count=2
    )
    node1, node2 = nodes
    pointer2 = pointers[1]
    watchdog = WatchdogService(
        tmp_path / "watchdog-conflict",
        pointer_service=pointer_service,
        promotion_service=promotion_service,
        lineage=lineage,
    )
    session = watchdog.attach(
        "production",
        watched_pointer=pointer2,
        config=_watchdog_config(),
        lineage_node_id=node2.node_id,
        rollback_target_lineage_node_id=node1.node_id,
        started_at_ms=2_000,
        lineage=lineage,
    )
    # A newer external profile update creates v3 while the watchdog watches v2.
    external = promotion_service.rollback_to_ancestor(
        "production",
        expected_current_pointer=pointer2,
        target_lineage_node_id=node1.node_id,
    )
    newer_pointer = external.pointer
    assert newer_pointer.version == 3
    entries_before = len(promotion_service.load_promotion_entries("production"))
    decision = watchdog.evaluate(
        session,
        (
            WatchdogObservation(
                observation_id="obs-conflict",
                observed_at_ms=2_200,
                sample_count=8,
                metric_value=0.1,
                take_over_count=1,
            ),
        ),
        now_ms=2_300,
    )
    assert decision.outcome is WatchdogOutcome.CONFLICT_REVIEW_REQUIRED
    assert decision.conflict_review_required is True
    assert decision.human_review_required is True
    assert decision.triggered is True
    assert decision.current_pointer_version == 3
    assert decision.watched_pointer_version == 2
    conflict = decision.conflict
    assert isinstance(conflict, WatchdogPointerConflict)
    assert conflict.code == "watchdog_pointer_conflict"
    assert conflict.human_review_required is True
    assert conflict.current_pointer_version == 3
    assert conflict.watched_pointer_version == 2
    assert decision.restored_pointer_sha256 is None
    with pytest.raises(WatchdogConflictError):
        decision.raise_if_conflict()
    # The newer external update was never clobbered.
    assert pointer_service.current_pointer("production") == newer_pointer
    assert len(promotion_service.load_promotion_entries("production")) == entries_before
    events = watchdog.load_audit_events()
    assert len(events) == 1
    assert events[0].event_type == "conflict_review_required"
    assert events[0].outcome is WatchdogOutcome.CONFLICT_REVIEW_REQUIRED
    assert events[0].conflict is not None
    assert watchdog.auto_revert_events() == ()


def test_watchdog_predeclared_config_validation_and_observation_domains() -> None:
    config = _watchdog_config()
    assert config.config_sha256 == _watchdog_config().config_sha256
    assert config.min_samples == 5
    assert config.measurement_window_ms == 1_000
    with pytest.raises(ValidationError):
        WatchdogConfig(
            profile_name="production",
            baseline_metric=float("nan"),
            failure_threshold=0.5,
            measurement_window_ms=100,
            min_samples=1,
        )
    with pytest.raises(ValidationError):
        WatchdogObservation(
            observation_id="bad",
            observed_at_ms=1,
            sample_count=1,
            metric_value=float("inf"),
        )
    with pytest.raises(ValidationError):
        WatchdogConfig(
            profile_name="production",
            baseline_metric=0.8,
            failure_threshold=0.5,
            measurement_window_ms=0,
            min_samples=1,
        )
