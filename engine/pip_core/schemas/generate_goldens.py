"""Generate the committed Schema v1 golden fixtures.

Run ``python -m pip_core.schemas.generate_goldens`` after any schema change. The
fixtures are invented, deterministic and contain no personal data: they exist so the
Python and Swift models round-trip exactly the same JSON.
"""

from __future__ import annotations

import json
from typing import Any

from pip_core.ipc.envelope import Envelope, MessagePriority, MessageType, make_envelope
from pip_core.ipc.errors import ErrorCode
from pip_core.ipc.messages import (
    AckPayload,
    CancelPayload,
    CapabilitiesPayload,
    Capability,
    ErrorPayload,
    EventsPayload,
    EventTopic,
    HelloPayload,
    IntentStatusPayload,
    PredictPayload,
    PrepareDispatchPayload,
    QueryIntentPayload,
    ResultPayload,
    StepTimings,
    SubscribePayload,
)
from pip_core.ipc.samples import (
    SYNTHETIC_DISPATCH_ID,
    SYNTHETIC_GENERATION,
    SYNTHETIC_OBSERVATION_ID,
    SYNTHETIC_RUN_ID,
    SYNTHETIC_SESSION_ID,
    SYNTHETIC_STEP_ID,
    sample_approval_grant,
    sample_dispatch_intent,
    sample_proposal,
    sha256_hex,
)
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentInt,
    AbsentReason,
    AbsentString,
    ActionPayload,
    ActionType,
    ApprovalGrant,
    ArtifactRef,
    CandidateScore,
    ConfigCatalog,
    ConfigItem,
    ConfigResetRule,
    ConfigSnapshot,
    ConfigStage,
    ConfigValueType,
    Constraint,
    ContextBlock,
    CoordinateTransform,
    DisabledControl,
    DisclosureLevel,
    DispatchAck,
    DispatchIntent,
    DispatchStatus,
    DisplayInfo,
    EffectScope,
    ElementRef,
    Event,
    EventType,
    Goal,
    HookContractFixture,
    HookInvocationRecord,
    HookMode,
    HookOutcome,
    HookProvenance,
    HookRegistration,
    HookStage,
    NumericBounds,
    Observation,
    Outcome,
    OutcomeVerdict,
    PerceptionChannel,
    Point,
    PolicyDecision,
    PolicyVerdict,
    Proposal,
    ProposalTarget,
    ReasoningProvenance,
    ReasoningTrace,
    Region,
    Size,
    TrustLabel,
    VerifierSignal,
    VerifierSignalType,
    WindowInfo,
)
from pip_core.schemas.goldens import MANIFEST_NAME, goldens_dir, repo_root

OBSERVATION_HASH = sha256_hex("synthetic-observation-frame")
TARGET_HASH = sha256_hex("synthetic-target")
PAYLOAD_HASH = sha256_hex("synthetic-payload")
CONTENT_FINGERPRINT = sha256_hex("synthetic-displayed-content")
SCREENSHOT_HASH = sha256_hex("synthetic-screenshot-bytes")
CROP_HASH = sha256_hex("synthetic-crop-bytes")


def _absent_text(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentString:
    return AbsentField[str](absent_reason=reason)


def _absent_int(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentInt:
    return AbsentField[int](absent_reason=reason)


def _absent_float(reason: AbsentReason = AbsentReason.NOT_APPLICABLE) -> AbsentFloat:
    return AbsentField[float](absent_reason=reason)


def build_goal() -> Goal:
    return Goal(
        goal_id="goal_synthetic_001",
        text="Dismiss the invented trial banner without starting a purchase.",
        success_description="The banner is gone and no purchase dialog is open.",
        mode="step",
        constraints=[
            Constraint(
                constraint_id="cons_no_purchase",
                text="Never start a purchase or enter payment details.",
                hard=True,
                source=TrustLabel.USER,
            )
        ],
        created_at_monotonic_ms=5_000,
    )


def build_constraint() -> Constraint:
    return Constraint(
        constraint_id="cons_no_external_send",
        text="Do not send any message to another person.",
        hard=True,
        source=TrustLabel.USER,
    )


def build_artifact_present() -> ArtifactRef:
    return ArtifactRef(
        artifact_id="art_screenshot_001",
        owner="run_synthetic_001",
        sha256=SCREENSHOT_HASH,
        size_bytes=482_114,
        media_type="image/png",
        expires_at_ms=86_400_000,
        storage_uri="artifact://run_synthetic_001/shot_0001.png",
        missing_reason=None,
    )


def build_artifact_missing() -> ArtifactRef:
    return ArtifactRef(
        artifact_id="art_crop_002",
        owner="run_synthetic_001",
        sha256=CROP_HASH,
        size_bytes=18_220,
        media_type="image/png",
        expires_at_ms=1_000,
        storage_uri=_absent_text(AbsentReason.EXPIRED),
        missing_reason="expired",
    )


def build_observation() -> Observation:
    return Observation(
        observation_id=SYNTHETIC_OBSERVATION_ID,
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        captured_at_monotonic_ms=9_400,
        geometry_epoch=3,
        displays=[
            DisplayInfo(
                display_id="disp_synthetic_main",
                native_size=Size(width=3024.0, height=1964.0),
                backing_scale=2.0,
                origin_desktop_points=Point(x=0.0, y=0.0),
                is_primary=True,
            )
        ],
        windows=[
            WindowInfo(
                window_id="win_synthetic_dialog",
                app_bundle_id="com.example.invented.app",
                title="Invented Trial Banner",
                bounds_desktop_points=Region(x=320.0, y=180.0, width=880.0, height=600.0),
                is_focused=True,
                layer=0,
            )
        ],
        active_display_id="disp_synthetic_main",
        scoped_window_id="win_synthetic_dialog",
        crop_region=Region(x=320.0, y=180.0, width=880.0, height=600.0),
        coordinate_transform=CoordinateTransform(
            scale_x=0.5,
            scale_y=0.5,
            offset_x=320.0,
            offset_y=180.0,
        ),
        mask_version="mask-v1",
        enabled_perception_channels=[PerceptionChannel.PIXELS, PerceptionChannel.AX],
        artifact_refs=[build_artifact_present(), build_artifact_missing()],
    )


def build_context_block() -> ContextBlock:
    return ContextBlock(
        block_id="ctx_screen_001",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        source_type="screen_observation",
        revision=4,
        order=2,
        token_count=_absent_int(AbsentReason.NOT_EXPOSED),
        token_estimate=1_180,
        included=True,
        truncation="none",
        trust_label=TrustLabel.UNTRUSTED_SCREEN,
        payload_ref=build_artifact_present(),
        payload_absent_reason=None,
    )


def build_reasoning_native() -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="trace_native_001",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        flow_type="cot",
        provenance=ReasoningProvenance.NATIVE_THINKING,
        token_budget=1_024,
        thinking_token_count=412,
        raw_text="The banner has a close control at the top right of its card.",
        raw_token_count=412,
        summary_text=_absent_text(),
        edited_text=_absent_text(),
    )


def build_reasoning_summarized() -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="trace_summary_002",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        flow_type="single_pass",
        provenance=ReasoningProvenance.PROVIDER_SUMMARIZED,
        token_budget=2_048,
        thinking_token_count=_absent_int(AbsentReason.NOT_EXPOSED),
        raw_text=_absent_text(AbsentReason.NOT_EXPOSED),
        raw_token_count=_absent_int(AbsentReason.NOT_EXPOSED),
        summary_text="Provider summary: the close control sits in the banner header.",
        edited_text=_absent_text(),
    )


def build_reasoning_redacted() -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="trace_redacted_003",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        flow_type="cot",
        provenance=ReasoningProvenance.REDACTED_BY_PROVIDER,
        token_budget=1_536,
        thinking_token_count=_absent_int(AbsentReason.REDACTED_BY_PROVIDER),
        raw_text=_absent_text(AbsentReason.REDACTED_BY_PROVIDER),
        raw_token_count=_absent_int(AbsentReason.REDACTED_BY_PROVIDER),
        summary_text=_absent_text(AbsentReason.REDACTED_BY_PROVIDER),
        edited_text=_absent_text(AbsentReason.REDACTED_BY_PROVIDER),
    )


def build_reasoning_human_edited() -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="trace_human_004",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        flow_type="cot",
        provenance=ReasoningProvenance.HUMAN_EDITED,
        token_budget=1_024,
        thinking_token_count=380,
        raw_text="Close the banner with its header button.",
        raw_token_count=380,
        summary_text=_absent_text(),
        edited_text="Close the banner with its header button, not the footer link.",
    )


def build_reasoning_best_of_n() -> ReasoningTrace:
    return ReasoningTrace(
        trace_id="trace_best_of_n_005",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        flow_type="best_of_n",
        provenance=ReasoningProvenance.PROMPTED_COT,
        token_budget=4_096,
        thinking_token_count=1_204,
        raw_text="Candidate B targets the banner header close control.",
        raw_token_count=1_204,
        summary_text=_absent_text(),
        edited_text=_absent_text(),
        candidate_scores=[
            CandidateScore(
                candidate_id="cand_a",
                text="Click the footer 'Maybe later' link.",
                score=0.61,
                verifier_critique="Footer link opens a second dialog.",
                verifier_version="verifier-0.1",
            ),
            CandidateScore(
                candidate_id="cand_b",
                text="Click the header close control.",
                score=0.93,
                verifier_critique=_absent_text(),
                verifier_version="verifier-0.1",
            ),
        ],
    )


def build_proposal() -> Proposal:
    return sample_proposal()


def build_proposal_type_text() -> Proposal:
    return Proposal(
        proposal_id="prop_synthetic_010",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        observation_id=SYNTHETIC_OBSERVATION_ID,
        observation_hash=OBSERVATION_HASH,
        generation=SYNTHETIC_GENERATION,
        action_type=ActionType.TYPE_TEXT,
        target=ProposalTarget(
            element_ref=ElementRef(
                ref_type="ax",
                identifier="AXTextField[2]",
                bounds=Region(x=420.0, y=300.0, width=280.0, height=28.0),
                role="AXTextField",
            )
        ),
        payload=ActionPayload(
            text="invented launch note",
            keys=None,
            duration_ms=_absent_int(),
            scroll_dx=_absent_float(),
            scroll_dy=_absent_float(),
        ),
        expected_visible_change="The text field shows the invented launch note.",
        rationale="The task asks for a short note in the invented form.",
    )


def build_policy_decision() -> PolicyDecision:
    return PolicyDecision(
        decision_id="pol_001",
        proposal_id="prop_synthetic_006",
        verdict=PolicyVerdict.ASK,
        rule_id="rule.external_effect.confirm",
        reason="Closing a trial banner in this app is routine, but ask before any dialog.",
        bound_target_hash=TARGET_HASH,
        bound_payload_hash=PAYLOAD_HASH,
        policy_version="0.1.0",
        evaluated_at_monotonic_ms=11_000,
    )


def build_approval_grant() -> ApprovalGrant:
    return sample_approval_grant(
        observation_hash=OBSERVATION_HASH,
        bound_target_hash=TARGET_HASH,
        bound_payload_hash=PAYLOAD_HASH,
    )


def build_dispatch_intent() -> DispatchIntent:
    return sample_dispatch_intent(with_grant=True)


def build_dispatch_ack() -> DispatchAck:
    return DispatchAck(
        dispatch_id=SYNTHETIC_DISPATCH_ID,
        posted_at_ms=12_050,
        status=DispatchStatus.POSTED,
        detail=_absent_text(),
        pre_dispatch_check="passed",
    )


def build_outcome() -> Outcome:
    return Outcome(
        outcome_id="out_001",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        dispatch_id=SYNTHETIC_DISPATCH_ID,
        verdict=OutcomeVerdict.CONFIRMED,
        verifier_evidence=[
            VerifierSignal(
                signal_id="sig_pixels",
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=OutcomeVerdict.CONFIRMED,
                weight=0.7,
                detail="Banner card region changed by more than the declared threshold.",
                verifier_version="verifier-0.1",
            ),
            VerifierSignal(
                signal_id="sig_window",
                signal_type=VerifierSignalType.WINDOW_TITLE,
                verdict=OutcomeVerdict.CONFIRMED,
                weight=0.3,
                detail="Window title no longer contains 'Trial'.",
                verifier_version="verifier-0.1",
            ),
        ],
        settling_time_ms=640,
        ack_received=True,
        unresolved=False,
        before_observation_id=SYNTHETIC_OBSERVATION_ID,
        after_observation_id="obs_synthetic_011",
        human_correction=_absent_text(),
        verifier_version="verifier-0.1",
    )


def build_outcome_unresolved() -> Outcome:
    return Outcome(
        outcome_id="out_002",
        run_id=SYNTHETIC_RUN_ID,
        step_id="step_synthetic_012",
        dispatch_id="dsp_synthetic_013",
        verdict=OutcomeVerdict.UNKNOWN,
        verifier_evidence=[
            VerifierSignal(
                signal_id="sig_missing_ack",
                signal_type=VerifierSignalType.PIXEL_DIFF,
                verdict=OutcomeVerdict.UNKNOWN,
                weight=1.0,
                detail="No acknowledgement arrived, so no post-state was attributed.",
                verifier_version="verifier-0.1",
            )
        ],
        settling_time_ms=_absent_int(AbsentReason.NOT_EXPOSED),
        ack_received=False,
        unresolved=True,
        before_observation_id=SYNTHETIC_OBSERVATION_ID,
        after_observation_id=_absent_text(AbsentReason.NOT_APPLICABLE),
        human_correction=_absent_text(),
        verifier_version="verifier-0.1",
    )


def build_event() -> Event:
    return Event(
        event_id="evt_0004",
        run_id=SYNTHETIC_RUN_ID,
        step_id=SYNTHETIC_STEP_ID,
        generation=SYNTHETIC_GENERATION,
        seq=3,
        timestamp_monotonic_ms=9_460,
        event_type=EventType.PROPOSAL_CREATED,
        payload={"proposal_id": "prop_synthetic_006", "action_type": "click"},
    )


def build_config_item_int() -> ConfigItem:
    return ConfigItem(
        item_id="perception.max_image_edge",
        label="Input resolution",
        stage=ConfigStage.PERCEPTION,
        disclosure_level=DisclosureLevel.L3_COMMON,
        value_type=ConfigValueType.INT,
        default_value=1568,
        bounds=NumericBounds(minimum=256.0, maximum=4096.0, unit="px"),
        choices=None,
        capability_gates=["vision.input_size"],
        reset_rule=ConfigResetRule.RESET_TO_PROFILE,
        effect_scope=EffectScope.NEXT_PREDICTION,
        tooltip="Longest edge of the image sent to the model.",
    )


def build_config_item_enum() -> ConfigItem:
    return ConfigItem(
        item_id="agent.mode",
        label="Mode",
        stage=ConfigStage.ACTIONS,
        disclosure_level=DisclosureLevel.L1,
        value_type=ConfigValueType.ENUM,
        default_value="step",
        bounds=None,
        choices=["observe", "step", "autonomy"],
        capability_gates=[],
        reset_rule=ConfigResetRule.RESET_TO_DEFAULT,
        effect_scope=EffectScope.NEXT_STEP,
        tooltip="Observe only, one reviewed step, or bounded autonomy.",
    )


def build_config_catalog() -> ConfigCatalog:
    return ConfigCatalog(
        catalog_version="0.1.0",
        items=[
            build_config_item_enum(),
            build_config_item_int(),
            ConfigItem(
                item_id="decoding.temperature",
                label="Temperature",
                stage=ConfigStage.DECODING,
                disclosure_level=DisclosureLevel.L3_COMMON,
                value_type=ConfigValueType.FLOAT,
                default_value=0.0,
                bounds=NumericBounds(minimum=0.0, maximum=2.0, unit=_absent_text()),
                choices=None,
                capability_gates=["sampling.temperature"],
                reset_rule=ConfigResetRule.RESET_TO_DEFAULT,
                effect_scope=EffectScope.NEXT_PREDICTION,
                tooltip="Sampling randomness; zero is greedy decoding.",
            ),
            ConfigItem(
                item_id="memory.enabled",
                label="Memory",
                stage=ConfigStage.MEMORY,
                disclosure_level=DisclosureLevel.L1,
                value_type=ConfigValueType.BOOL,
                default_value=True,
                bounds=None,
                choices=None,
                capability_gates=[],
                reset_rule=ConfigResetRule.RESET_TO_PROFILE,
                effect_scope=EffectScope.NEXT_STEP,
                tooltip="Retrieve relevant memory for the next step.",
            ),
        ],
    )


def build_config_snapshot() -> ConfigSnapshot:
    return ConfigSnapshot(
        snapshot_id="cfg_snap_001",
        catalog_version="0.1.0",
        profile_id="profile_synthetic_default",
        created_at_monotonic_ms=8_000,
        requested_values={"agent.mode": "step", "perception.max_image_edge": 2048},
        effective_values={"agent.mode": "step"},
        disabled_controls=[
            DisabledControl(
                item_id="perception.max_image_edge",
                reason="The selected model advertises a 1568-pixel input edge.",
            )
        ],
        migrated_fields=["agent.mode"],
        skipped_fields=[],
    )


def build_hook_registration_tap() -> HookRegistration:
    return HookRegistration(
        hook_id="hook.context.tap",
        label="Trace assembled context",
        stage=HookStage.ON_CONTEXT,
        mode=HookMode.READ_ONLY_TAP,
        provenance=HookProvenance.BUILTIN,
        enabled=True,
        priority=900,
        timeout_ms=50,
        max_mutation_bytes=0,
    )


def build_hook_registration_mutating() -> HookRegistration:
    return HookRegistration(
        hook_id="hook.context.redact",
        label="Redact secrets from context",
        stage=HookStage.ON_CONTEXT,
        mode=HookMode.MUTATING_MIDDLEWARE,
        provenance=HookProvenance.USER_CONFIG,
        enabled=True,
        priority=500,
        timeout_ms=200,
        max_mutation_bytes=4_096,
    )


def build_hook_invocation() -> HookInvocationRecord:
    return HookInvocationRecord(
        invocation_id="hook_inv_001",
        hook_id="hook.context.redact",
        stage=HookStage.ON_CONTEXT,
        mode=HookMode.MUTATING_MIDDLEWARE,
        provenance=HookProvenance.USER_CONFIG,
        priority=500,
        order_index=1,
        started_at_monotonic_ms=10_000,
        duration_ms=14,
        timeout_ms=200,
        outcome=HookOutcome.APPLIED,
        before_hash=sha256_hex("context-before"),
        after_hash=sha256_hex("context-after"),
        mutation_bytes=128,
        mutated=True,
        diff_metadata={
            "block_id": "ctx_screen_001",
            "changed_span": [412, 448],
            "rule": "redact.credentials",
        },
        error_message=_absent_text(),
    )


def build_hook_contract_fixture() -> HookContractFixture:
    inject = HookRegistration(
        hook_id="hook.context.inject",
        label="Inject operator note",
        stage=HookStage.ON_CONTEXT,
        mode=HookMode.MUTATING_MIDDLEWARE,
        provenance=HookProvenance.WORKBENCH,
        enabled=True,
        priority=100,
        timeout_ms=150,
        max_mutation_bytes=1_024,
    )
    tap = build_hook_registration_tap()
    redact = build_hook_registration_mutating()
    return HookContractFixture(
        fixture_id="fixture_on_context_ordering",
        stage=HookStage.ON_CONTEXT,
        registrations=[tap, redact, inject],
        expected_order=[tap.hook_id, redact.hook_id, inject.hook_id],
        invocation_records=[
            HookInvocationRecord(
                invocation_id="hook_inv_tap",
                hook_id=tap.hook_id,
                stage=HookStage.ON_CONTEXT,
                mode=HookMode.READ_ONLY_TAP,
                provenance=HookProvenance.BUILTIN,
                priority=900,
                order_index=0,
                started_at_monotonic_ms=9_998,
                duration_ms=1,
                timeout_ms=50,
                outcome=HookOutcome.SKIPPED,
                before_hash=sha256_hex("context-before"),
                after_hash=_absent_text(),
                mutation_bytes=0,
                mutated=False,
                diff_metadata={},
                error_message=_absent_text(),
            ),
            build_hook_invocation(),
            HookInvocationRecord(
                invocation_id="hook_inv_reject",
                hook_id=inject.hook_id,
                stage=HookStage.ON_CONTEXT,
                mode=HookMode.MUTATING_MIDDLEWARE,
                provenance=HookProvenance.WORKBENCH,
                priority=100,
                order_index=2,
                started_at_monotonic_ms=10_030,
                duration_ms=3,
                timeout_ms=150,
                outcome=HookOutcome.REJECTED,
                before_hash=sha256_hex("context-before"),
                after_hash=_absent_text(),
                mutation_bytes=0,
                mutated=False,
                diff_metadata={"rejected_by": "policy.untrusted_authority"},
                error_message="an injected instruction cannot expand task scope",
            ),
        ],
    )


def _capability(name: str, supported: bool, reason: AbsentReason) -> Capability:
    return Capability(
        name=name,
        version="1.0" if supported else "0.0",
        supported=supported,
        reason=_absent_text(
            AbsentReason.NOT_APPLICABLE if supported else reason
        ),
    )


def build_capabilities_payload() -> CapabilitiesPayload:
    return CapabilitiesPayload(
        server_boot_id="boot_synthetic_011",
        server_version="0.1.0",
        server_monotonic_ms=10_020,
        session_id=SYNTHETIC_SESSION_ID,
        timebase_offset_ms=-3,
        negotiated_schema_version="1.0",
        max_frame_bytes=1_048_576,
        control_queue_capacity=256,
        artifact_queue_capacity=1024,
        heartbeat_ms=5_000,
        capabilities=[
            _capability("ipc", True, AbsentReason.NOT_APPLICABLE),
            _capability("predict", False, AbsentReason.UNSUPPORTED_CAPABILITY),
            _capability("native_actuator", False, AbsentReason.UNSUPPORTED_CAPABILITY),
        ],
    )


def build_hello_payload() -> HelloPayload:
    return HelloPayload(
        client_boot_id="client_synthetic_010",
        client_version="0.1.0",
        client_monotonic_ms=10_017,
        supported_schema_versions=["1.0"],
        max_frame_bytes=1_048_576,
        accepts_artifacts=True,
        heartbeat_ms=5_000,
    )


def build_predict_payload() -> PredictPayload:
    return PredictPayload(
        prediction_id="pred_001",
        observation_id=SYNTHETIC_OBSERVATION_ID,
        observation_hash=OBSERVATION_HASH,
        context_digest=sha256_hex("context-digest"),
        config_snapshot_id="cfg_snap_001",
        model_id=_absent_text(AbsentReason.UNSUPPORTED_CAPABILITY),
        mode="step",
    )


def build_result_payload() -> ResultPayload:
    return ResultPayload(
        prediction_id="pred_001",
        proposal=build_proposal(),
        reasoning_trace=build_reasoning_native(),
        timings=StepTimings(
            capture_ms=18,
            preprocess_ms=24,
            prefill_ms=_absent_int(AbsentReason.NOT_EXPOSED),
            decode_ms=312,
            policy_ms=2,
            total_ms=356,
        ),
        parse_ok=True,
    )


def build_error_payload() -> ErrorPayload:
    return ErrorPayload(
        code=ErrorCode.UNSUPPORTED_CAPABILITY,
        message="no predictor is registered in this engine process",
        retryable=False,
        detail=_absent_text(AbsentReason.NOT_APPLICABLE),
    )


def build_subscribe_payload() -> SubscribePayload:
    return SubscribePayload(
        topics=[EventTopic.RUN_EVENTS, EventTopic.DISPATCH_EVENTS], from_seq=0
    )


def build_events_payload() -> EventsPayload:
    return EventsPayload(events=[build_event()])


def build_query_intent_payload() -> QueryIntentPayload:
    return QueryIntentPayload(dispatch_id=SYNTHETIC_DISPATCH_ID)


def build_intent_status_payload() -> IntentStatusPayload:
    return IntentStatusPayload(
        dispatch_id=SYNTHETIC_DISPATCH_ID,
        status=DispatchStatus.POSTED,
        unresolved=False,
        ack_present=True,
        ack_missing_reason=None,
        outcome=None,
    )


def build_cancel_payload() -> CancelPayload:
    return CancelPayload(
        dispatch_id=SYNTHETIC_DISPATCH_ID,
        generation=SYNTHETIC_GENERATION,
        reason="user pressed Stop",
    )


def _envelope(
    message_type: MessageType,
    payload: Any,
    *,
    request_id: str,
    boot_id: str,
    seq: int,
    session_id: str | None,
    generation: int = SYNTHETIC_GENERATION,
    priority: MessagePriority = MessagePriority.NORMAL,
    deadline_ms: int | None = None,
    run_id: str | None = SYNTHETIC_RUN_ID,
    step_id: str | None = SYNTHETIC_STEP_ID,
    dispatch_id: str | None = None,
    sent_at_monotonic_ms: int = 10_030,
) -> Envelope:
    return make_envelope(
        message_type,
        request_id=request_id,
        boot_id=boot_id,
        seq=seq,
        generation=generation,
        sent_at_monotonic_ms=sent_at_monotonic_ms,
        session_id=session_id,
        run_id=run_id,
        step_id=step_id,
        dispatch_id=dispatch_id,
        deadline_ms=deadline_ms,
        priority=priority,
        payload=payload.model_dump(mode="json"),
    )


def build_envelopes() -> list[tuple[str, Envelope, str]]:
    client_boot = "client_synthetic_010"
    server_boot = "boot_synthetic_011"
    session = SYNTHETIC_SESSION_ID
    return [
        (
            "envelope_hello.json",
            _envelope(
                MessageType.HELLO,
                build_hello_payload(),
                request_id="req_hello_000001",
                boot_id=client_boot,
                seq=0,
                session_id=None,
                run_id=None,
                step_id=None,
                priority=MessagePriority.CONTROL,
                sent_at_monotonic_ms=10_017,
            ),
            "Opening hello: no session yet, so session_id is explicitly absent.",
        ),
        (
            "envelope_capabilities.json",
            _envelope(
                MessageType.CAPABILITIES,
                build_capabilities_payload(),
                request_id="req_hello_000001",
                boot_id=server_boot,
                seq=0,
                session_id=session,
                priority=MessagePriority.CONTROL,
                sent_at_monotonic_ms=10_020,
            ),
            "Capabilities reply with negotiated session, timebase offset and refusals.",
        ),
        (
            "envelope_predict.json",
            _envelope(
                MessageType.PREDICT,
                build_predict_payload(),
                request_id="req_predict_000002",
                boot_id=client_boot,
                seq=1,
                session_id=session,
                priority=MessagePriority.HIGH,
                deadline_ms=12_030,
            ),
            "Predict request bound to an observation hash and a deadline.",
        ),
        (
            "envelope_result.json",
            _envelope(
                MessageType.RESULT,
                build_result_payload(),
                request_id="req_predict_000002",
                boot_id=server_boot,
                seq=1,
                session_id=session,
                sent_at_monotonic_ms=10_386,
            ),
            "Prediction result carrying proposal, reasoning provenance and timings.",
        ),
        (
            "envelope_error.json",
            _envelope(
                MessageType.ERROR,
                build_error_payload(),
                request_id="req_predict_000002",
                boot_id=server_boot,
                seq=2,
                session_id=session,
                priority=MessagePriority.HIGH,
                sent_at_monotonic_ms=10_032,
            ),
            "Typed refusal: no predictor in this process.",
        ),
        (
            "envelope_subscribe.json",
            _envelope(
                MessageType.SUBSCRIBE,
                build_subscribe_payload(),
                request_id="req_subscribe_000003",
                boot_id=client_boot,
                seq=2,
                session_id=session,
            ),
            "Subscribe to run and dispatch events from the beginning.",
        ),
        (
            "envelope_events.json",
            _envelope(
                MessageType.EVENTS,
                build_events_payload(),
                request_id="req_subscribe_000003",
                boot_id=server_boot,
                seq=3,
                session_id=session,
                priority=MessagePriority.LOW,
                sent_at_monotonic_ms=10_200,
            ),
            "Event batch push.",
        ),
        (
            "envelope_prepare_dispatch.json",
            _envelope(
                MessageType.PREPARE_DISPATCH,
                PrepareDispatchPayload(intent=build_dispatch_intent()),
                request_id="req_dispatch_000004",
                boot_id=client_boot,
                seq=3,
                session_id=session,
                priority=MessagePriority.CONTROL,
                dispatch_id=SYNTHETIC_DISPATCH_ID,
            ),
            "Fully bound dispatch intent with a single-use approval grant.",
        ),
        (
            "envelope_ack.json",
            _envelope(
                MessageType.ACK,
                AckPayload(ack=build_dispatch_ack()),
                request_id="req_dispatch_000004",
                boot_id=server_boot,
                seq=4,
                session_id=session,
                priority=MessagePriority.CONTROL,
                dispatch_id=SYNTHETIC_DISPATCH_ID,
                sent_at_monotonic_ms=12_050,
            ),
            "Native acknowledgement for the posted dispatch.",
        ),
        (
            "envelope_query_intent.json",
            _envelope(
                MessageType.QUERY_INTENT,
                build_query_intent_payload(),
                request_id="req_query_000005",
                boot_id=client_boot,
                seq=4,
                session_id=session,
                dispatch_id=SYNTHETIC_DISPATCH_ID,
            ),
            "Query the recorded state of one dispatch.",
        ),
        (
            "envelope_intent_status.json",
            _envelope(
                MessageType.INTENT_STATUS,
                build_intent_status_payload(),
                request_id="req_query_000005",
                boot_id=server_boot,
                seq=5,
                session_id=session,
                dispatch_id=SYNTHETIC_DISPATCH_ID,
                sent_at_monotonic_ms=12_100,
            ),
            "Recorded dispatch state; the ack is present, so no missing reason.",
        ),
        (
            "envelope_cancel.json",
            _envelope(
                MessageType.CANCEL,
                build_cancel_payload(),
                request_id="req_cancel_000006",
                boot_id=client_boot,
                seq=5,
                session_id=session,
                priority=MessagePriority.CONTROL,
                dispatch_id=SYNTHETIC_DISPATCH_ID,
            ),
            "Cancel request for one dispatch.",
        ),
    ]


def build_fixtures() -> list[tuple[str, object, str, str]]:
    """Return ``(file, model_instance, model_name, description)`` tuples."""

    fixtures: list[tuple[str, object, str, str]] = [
        (
            "goal.json",
            build_goal(),
            "Goal",
            "Goal with a hard user constraint.",
        ),
        (
            "constraint.json",
            build_constraint(),
            "Constraint",
            "Hard constraint sourced from the user.",
        ),
        (
            "observation.json",
            build_observation(),
            "Observation",
            "Retina capture with a coordinate transform and one expired artifact.",
        ),
        (
            "context_block.json",
            build_context_block(),
            "ContextBlock",
            "Untrusted screen block carrying an artifact reference.",
        ),
        (
            "reasoning_trace_native.json",
            build_reasoning_native(),
            "ReasoningTrace",
            "Native thinking with raw text present.",
        ),
        (
            "reasoning_trace_provider_summarized.json",
            build_reasoning_summarized(),
            "ReasoningTrace",
            "Provider summary: raw fields must be explicitly absent.",
        ),
        (
            "reasoning_trace_redacted_by_provider.json",
            build_reasoning_redacted(),
            "ReasoningTrace",
            "Provider redaction: every reasoning text field is absent.",
        ),
        (
            "reasoning_trace_human_edited.json",
            build_reasoning_human_edited(),
            "ReasoningTrace",
            "Human-edited trace retaining raw provenance.",
        ),
        (
            "reasoning_trace_best_of_n.json",
            build_reasoning_best_of_n(),
            "ReasoningTrace",
            "Best-of-N trace with candidate scores.",
        ),
        (
            "proposal.json",
            build_proposal(),
            "Proposal",
            "Coordinate click proposal.",
        ),
        (
            "proposal_type_text.json",
            build_proposal_type_text(),
            "Proposal",
            "Element-targeted type_text proposal with a bound payload.",
        ),
        (
            "policy_decision.json",
            build_policy_decision(),
            "PolicyDecision",
            "Ask verdict bound to target and payload hashes.",
        ),
        (
            "approval_grant.json",
            build_approval_grant(),
            "ApprovalGrant",
            "User approval bound to one dispatch and content fingerprint.",
        ),
        (
            "dispatch_intent.json",
            build_dispatch_intent(),
            "DispatchIntent",
            "Intent with observation age, focus state and approval grant.",
        ),
        (
            "dispatch_ack.json",
            build_dispatch_ack(),
            "DispatchAck",
            "Posted acknowledgement after a passed pre-dispatch check.",
        ),
        (
            "outcome.json",
            build_outcome(),
            "Outcome",
            "Confirmed outcome with two independent signals.",
        ),
        (
            "outcome_unresolved.json",
            build_outcome_unresolved(),
            "Outcome",
            "Missing acknowledgement: explicit unresolved, unknown verdict.",
        ),
        (
            "artifact_ref.json",
            build_artifact_present(),
            "ArtifactRef",
            "Private artifact reference with a bounded size and expiry.",
        ),
        (
            "artifact_ref_missing.json",
            build_artifact_missing(),
            "ArtifactRef",
            "Expired artifact: storage_uri absent with an explicit reason.",
        ),
        (
            "event.json",
            build_event(),
            "Event",
            "Append-only event with a structured payload.",
        ),
        (
            "config_item.json",
            build_config_item_int(),
            "ConfigItem",
            "L3 common numeric control with bounds and a capability gate.",
        ),
        (
            "config_item_enum.json",
            build_config_item_enum(),
            "ConfigItem",
            "L1 enum control with choices.",
        ),
        (
            "config_catalog.json",
            build_config_catalog(),
            "ConfigCatalog",
            "Typed catalog spanning L1 and L3 controls.",
        ),
        (
            "config_snapshot.json",
            build_config_snapshot(),
            "ConfigSnapshot",
            "Draft snapshot with one disabled control and a migration note.",
        ),
        (
            "absent_field.json",
            AbsentField[str](
                absent_reason=AbsentReason.REDACTED_BY_POLICY,
                type_hint="str",
                field_hint="context.raw_text",
            ),
            "AbsentField[str]",
            "Absence marker: a reason, a type hint and no value member at all.",
        ),
        (
            "hook_registration.json",
            build_hook_registration_tap(),
            "HookRegistration",
            "Read-only tap with a zero mutation budget.",
        ),
        (
            "hook_invocation.json",
            build_hook_invocation(),
            "HookInvocationRecord",
            "Applied mutating hook with bounded diff metadata.",
        ),
        (
            "hook_contract_fixture.json",
            build_hook_contract_fixture(),
            "HookContractFixture",
            "Ordering, bounds, provenance and revalidation fixture for on_context.",
        ),
    ]
    for file, envelope, description in build_envelopes():
        fixtures.append((file, envelope, "Envelope", description))
    return fixtures


def main() -> int:
    """Regenerate every golden file and the manifest."""

    target = goldens_dir()
    target.mkdir(parents=True, exist_ok=True)
    fixtures = build_fixtures()
    manifest_entries = []
    for file, model, model_name, description in sorted(fixtures, key=lambda item: item[0]):
        dumped = model.model_dump(mode="json")  # type: ignore[attr-defined]
        (target / file).write_text(
            json.dumps(dumped, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest_entries.append(
            {"file": file, "model": model_name, "description": description}
        )
    manifest = {
        "schema_version": "1.0",
        "generated_by": "python -m pip_core.schemas.generate_goldens",
        "repo": repo_root().name,
        "fixtures": manifest_entries,
    }
    (target / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(manifest_entries)} golden fixtures to {target}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
