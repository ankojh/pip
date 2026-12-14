"""Scope/consequence evaluation and the complete approval round-trip."""

from __future__ import annotations

from dataclasses import replace

import pytest
from operator_support import (
    FakeClock,
    absent_float,
    absent_int,
    absent_str,
    make_observation,
    scope_for,
    sha,
)

from pip_core.operator.policy import (
    ApprovalInvalidError,
    ConsequenceRule,
    ConsequenceRuleOverride,
    ConsequenceSurface,
    PolicyError,
    PolicyGate,
    PolicyScope,
    grant_from_request,
)
from pip_core.operator.protocols import ApprovalScope
from pip_core.schemas import (
    ActionPayload,
    ActionType,
    ApprovalGrant,
    CoordinateSpace,
    Point,
    PolicyVerdict,
    Proposal,
    ProposalTarget,
    Region,
    TargetPoint,
    TrustLabel,
)


def _click(
    *,
    proposal_id: str = "prop-1",
    x: float = 120.0,
    y: float = 120.0,
    generation: int = 0,
) -> Proposal:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    return Proposal(
        proposal_id=proposal_id,
        run_id=observation.run_id,
        step_id=observation.step_id,
        observation_id=observation.observation_id,
        observation_hash=observation.observation_hash,
        generation=generation,
        action_type=ActionType.CLICK,
        target=ProposalTarget(
            coordinates=TargetPoint(
                display_id="display-0",
                space=CoordinateSpace.DESKTOP_POINTS,
                point=Point(x=x, y=y),
            )
        ),
        payload=None,
        expected_visible_change="invented change",
        rationale=absent_str(),
    )


def _type_text(*, text: str = "invented secret", proposal_id: str = "prop-text") -> Proposal:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    return Proposal(
        proposal_id=proposal_id,
        run_id=observation.run_id,
        step_id=observation.step_id,
        observation_id=observation.observation_id,
        observation_hash=observation.observation_hash,
        generation=0,
        action_type=ActionType.TYPE_TEXT,
        target=None,
        payload=ActionPayload(
            text=text,
            keys=None,
            duration_ms=absent_int(),
            scroll_dx=absent_float(),
            scroll_dy=absent_float(),
        ),
        expected_visible_change="invented text appears",
        rationale=absent_str(),
    )


def _consequence_scope(
    *,
    rule: ConsequenceRule = ConsequenceRule.PERMISSION_CHANGE,
    bounds: Region | None = None,
    overrides: tuple[ConsequenceRuleOverride, ...] = (),
) -> PolicyScope:
    make_observation(observation_id="obs-1", step_id="step-0001")
    surface = ConsequenceSurface(
        surface_id="surface-1",
        window_id="window-1",
        display_id="display-0",
        rules=(rule,),
        bounds=bounds,
    )
    return PolicyScope(
        scope_id="scope-consequence",
        allowed_display_ids=("display-0",),
        allowed_window_ids=("window-1",),
        consequence_surfaces=(surface,),
        rule_overrides=overrides,
    )


def test_allow_inside_scope_and_deny_outside_each_boundary() -> None:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    proposal = _click()
    gate = PolicyGate(scope_for(observation))
    decision = gate.evaluate(proposal, observation)
    assert decision.verdict is PolicyVerdict.ALLOW
    assert decision.rule_id == "policy.allowed"
    assert decision.bound_target_hash == sha_target(proposal)
    assert decision.bound_payload_hash == sha_payload(proposal)

    narrow = PolicyGate(
        scope_for(observation, allowed_bounds=Region(x=0.0, y=0.0, width=50.0, height=50.0))
    )
    denial = narrow.evaluate(proposal, observation)
    assert denial.verdict is PolicyVerdict.DENY
    assert denial.rule_id == "policy.out_of_scope"

    wrong_window = PolicyGate(
        PolicyScope(
            scope_id="scope-wrong-window",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-other",),
        )
    )
    assert wrong_window.evaluate(proposal, observation).verdict is PolicyVerdict.DENY

    no_click = PolicyGate(
        PolicyScope(
            scope_id="scope-no-click",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-1",),
            allowed_action_types=(ActionType.TYPE_TEXT,),
        )
    )
    assert no_click.evaluate(proposal, observation).verdict is PolicyVerdict.DENY


def sha_target(proposal: Proposal) -> str:
    from pip_core.hooks.revalidate import proposal_target_hash

    return proposal_target_hash(proposal)


def sha_payload(proposal: Proposal) -> str:
    from pip_core.hooks.revalidate import proposal_payload_hash

    return proposal_payload_hash(proposal)


def test_consequence_surface_asks_and_override_can_deny() -> None:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    proposal = _click()
    ask_gate = PolicyGate(
        _consequence_scope(bounds=Region(x=100.0, y=100.0, width=40.0, height=40.0))
    )
    decision = ask_gate.evaluate(proposal, observation)
    assert decision.verdict is PolicyVerdict.ASK
    assert decision.rule_id == "policy.consequence.permission_change"

    deny_gate = PolicyGate(
        _consequence_scope(
            bounds=Region(x=100.0, y=100.0, width=40.0, height=40.0),
            overrides=(
                ConsequenceRuleOverride(
                    rule=ConsequenceRule.PERMISSION_CHANGE,
                    verdict=PolicyVerdict.DENY,
                ),
            ),
        )
    )
    assert deny_gate.evaluate(proposal, observation).verdict is PolicyVerdict.DENY


def test_out_of_scope_rule_cannot_be_weakened() -> None:
    with pytest.raises(PolicyError):
        ConsequenceRuleOverride(
            rule=ConsequenceRule.OUT_OF_SCOPE,
            verdict=PolicyVerdict.ALLOW,
        )


def _ask_round_trip(
    *,
    clock: FakeClock,
    proposal: Proposal | None = None,
    scope: PolicyScope | None = None,
) -> tuple[PolicyGate, Proposal, object, object]:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    proposal = proposal or _click()
    gate = PolicyGate(scope or _consequence_scope(bounds=None), clock=clock)
    decision = gate.evaluate(proposal, observation)
    assert decision.verdict is PolicyVerdict.ASK
    request = gate.request_approval(
        proposal,
        decision,
        observation,
        session_id="session-1",
        generation=0,
    )
    return gate, proposal, observation, request


def test_request_preview_is_exact_and_binds_every_identity() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    assert request.action_type is ActionType.CLICK
    assert request.destination.startswith("Invented Form on display-0")
    assert request.payload_text is None
    assert request.target_hash == sha_target(proposal)
    assert request.payload_hash == sha_payload(proposal)
    assert request.observation_id == observation.observation_id
    assert request.observation_hash == observation.observation_hash
    assert request.geometry_epoch == observation.geometry_epoch
    assert request.scoped_window_id == observation.scoped_window_id
    assert request.scope is ApprovalScope.SINGLE_DISPATCH
    assert request.scope_fingerprint == gate.scope_fingerprint
    assert request.expires_at_ms > request.requested_at_ms
    assert request.dispatch_id
    assert any("Action: click" in line for line in request.preview_lines)
    assert any("Destination:" in line for line in request.preview_lines)


def test_grant_round_trip_consumes_exactly_one_dispatch() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    grant = grant_from_request(
        request,
        grant_id="grant-1",
        granted_at_ms=clock(),
    )
    consumption = gate.consume_grant(
        grant,
        request_id=request.request_id,
        proposal=proposal,
        observation=observation,
        generation=0,
        session_id="session-1",
    )
    assert consumption.dispatch_id == request.dispatch_id
    assert consumption.request == request
    with pytest.raises(ApprovalInvalidError) as replay:
        gate.consume_grant(
            grant,
            request_id=request.request_id,
            proposal=proposal,
            observation=observation,
            generation=0,
            session_id="session-1",
        )
    assert replay.value.reason_code == "already_consumed"


def test_mutating_the_target_or_payload_invalidates_the_grant() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    grant = grant_from_request(request, grant_id="grant-1", granted_at_ms=clock())
    changed_target = proposal.model_copy(
        update={
            "target": ProposalTarget(
                coordinates=TargetPoint(
                    display_id="display-0",
                    space=CoordinateSpace.DESKTOP_POINTS,
                    point=Point(x=121.0, y=120.0),
                )
            )
        }
    )
    with pytest.raises(ApprovalInvalidError) as error:
        gate.consume_grant(
            grant,
            request_id=request.request_id,
            proposal=changed_target,
            observation=observation,
            generation=0,
            session_id="session-1",
        )
    assert error.value.reason_code == "target_mismatch"

    text_clock = FakeClock(now=1_000)
    text_gate, text_proposal, text_observation, text_request = _ask_round_trip(
        clock=text_clock,
        proposal=_type_text(),
        scope=_consequence_scope(rule=ConsequenceRule.CREDENTIAL_ENTRY),
    )
    text_grant = grant_from_request(
        text_request, grant_id="grant-text", granted_at_ms=text_clock()
    )
    changed_payload = text_proposal.model_copy(
        update={
            "payload": ActionPayload(
                text="invented different secret",
                keys=None,
                duration_ms=absent_int(),
                scroll_dx=absent_float(),
                scroll_dy=absent_float(),
            )
        }
    )
    with pytest.raises(ApprovalInvalidError) as payload_error:
        text_gate.consume_grant(
            text_grant,
            request_id=text_request.request_id,
            proposal=changed_payload,
            observation=text_observation,
            generation=0,
            session_id="session-1",
        )
    assert payload_error.value.reason_code == "payload_mismatch"


def test_mutating_observation_geometry_window_or_focus_invalidates() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    grant = grant_from_request(request, grant_id="grant-1", granted_at_ms=clock())

    def expect(reason: str, mutated: object, **kwargs: object) -> None:
        local_clock = FakeClock(now=1_000)
        local_gate, local_proposal, _local_observation, local_request = _ask_round_trip(
            clock=local_clock
        )
        local_grant = grant_from_request(
            local_request, grant_id=f"grant-{reason}", granted_at_ms=local_clock()
        )
        with pytest.raises(ApprovalInvalidError) as error:
            local_gate.consume_grant(
                local_grant,
                request_id=local_request.request_id,
                proposal=local_proposal,
                observation=mutated,
                generation=kwargs.get("generation", 0),
                session_id=str(kwargs.get("session_id", "session-1")),
                now_ms=kwargs.get("now_ms"),
            )
        assert error.value.reason_code == reason

    expect(
        "observation_hash_mismatch",
        make_observation(observation_id="obs-1", step_id="step-0001", observation_hash=sha("new")),
    )
    expect(
        "geometry_epoch_mismatch",
        make_observation(observation_id="obs-1", step_id="step-0001", geometry_epoch=1),
    )
    expect(
        "scope_window_mismatch",
        make_observation(
            observation_id="obs-1",
            step_id="step-0001",
            window_id="window-2",
        ),
    )
    expect(
        "focus_mismatch",
        make_observation(observation_id="obs-1", step_id="step-0001", focused=False),
    )
    expect("generation_mismatch", observation, generation=1)
    expect("session_mismatch", observation, session_id="session-2")
    expect("expired", observation, now_ms=request.expires_at_ms)
    del gate, proposal, grant


def test_grant_from_screen_or_memory_is_refused() -> None:
    clock = FakeClock(now=1_000)
    _, _, _, request = _ask_round_trip(clock=clock)
    with pytest.raises(ApprovalInvalidError):
        grant_from_request(
            request,
            grant_id="grant-screen",
            granted_at_ms=clock(),
            origin_trust=TrustLabel.UNTRUSTED_SCREEN,
        )
    forged = ApprovalGrant.model_construct(
        grant_id="grant-forged",
        proposal_id=request.proposal_id,
        observation_id=request.observation_id,
        observation_hash=request.observation_hash,
        session_id=request.session_id,
        generation=request.generation,
        bound_target_hash=request.target_hash,
        bound_payload_hash=request.payload_hash,
        scope="single_dispatch",
        granted_at_ms=clock(),
        expires_at_ms=request.expires_at_ms,
        displayed_content_fingerprint=request.displayed_content_fingerprint,
        dispatch_id=request.dispatch_id,
        origin_trust=TrustLabel.UNTRUSTED_SCREEN,
        origin="native_shell_confirm",
    )
    gate, proposal, observation, request = _ask_round_trip(clock=FakeClock(now=1_000))
    with pytest.raises(ApprovalInvalidError) as error:
        gate.consume_grant(
            forged,
            request_id=request.request_id,
            proposal=proposal,
            observation=observation,
            generation=0,
            session_id="session-1",
        )
    assert error.value.reason_code == "non_user_origin"


def test_request_requires_ask_and_exact_payload() -> None:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    proposal = _click()
    gate = PolicyGate(scope_for(observation))
    decision = gate.evaluate(proposal, observation)
    assert decision.verdict is PolicyVerdict.ALLOW
    with pytest.raises(PolicyError):
        gate.request_approval(
            proposal,
            decision,
            observation,
            session_id="session-1",
            generation=0,
        )


def test_mutating_observation_id_scope_fingerprint_or_displayed_content_invalidates() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    grant = grant_from_request(request, grant_id="grant-1", granted_at_ms=clock())

    new_id_same_hash = make_observation(
        observation_id="obs-2",
        step_id="step-0001",
        observation_hash=observation.observation_hash,
    )
    with pytest.raises(ApprovalInvalidError) as observation_error:
        gate.consume_grant(
            grant,
            request_id=request.request_id,
            proposal=proposal,
            observation=new_id_same_hash,
            generation=0,
            session_id="session-1",
        )
    assert observation_error.value.reason_code == "observation_mismatch"

    scope_gate, scope_proposal, scope_observation, scope_request = _ask_round_trip(
        clock=FakeClock(now=1_000)
    )
    original_grant = grant_from_request(
        scope_request, grant_id="grant-scope", granted_at_ms=1_000
    )
    scope_gate._pending[scope_request.request_id].request = replace(
        scope_request, scope_fingerprint=sha("different-scope")
    )
    with pytest.raises(ApprovalInvalidError) as scope_error:
        scope_gate.consume_grant(
            original_grant,
            request_id=scope_request.request_id,
            proposal=scope_proposal,
            observation=scope_observation,
            generation=0,
            session_id="session-1",
        )
    assert scope_error.value.reason_code == "scope_changed"

    preview_gate, preview_proposal, preview_observation, preview_request = _ask_round_trip(
        clock=FakeClock(now=1_000)
    )
    changed_preview_grant = ApprovalGrant(
        grant_id="grant-preview",
        proposal_id=preview_request.proposal_id,
        observation_id=preview_request.observation_id,
        observation_hash=preview_request.observation_hash,
        session_id=preview_request.session_id,
        generation=preview_request.generation,
        bound_target_hash=preview_request.target_hash,
        bound_payload_hash=preview_request.payload_hash,
        scope="single_dispatch",
        granted_at_ms=1_000,
        expires_at_ms=preview_request.expires_at_ms,
        displayed_content_fingerprint=sha("different-preview"),
        dispatch_id=preview_request.dispatch_id,
        origin_trust=TrustLabel.USER,
        origin="native_shell_confirm",
    )
    with pytest.raises(ApprovalInvalidError) as preview_error:
        preview_gate.consume_grant(
            changed_preview_grant,
            request_id=preview_request.request_id,
            proposal=preview_proposal,
            observation=preview_observation,
            generation=0,
            session_id="session-1",
        )
    assert preview_error.value.reason_code == "displayed_content_mismatch"


def test_app_bundle_scope_is_enforced() -> None:
    observation = make_observation(observation_id="obs-1", step_id="step-0001")
    proposal = _click()
    allowed = PolicyGate(
        PolicyScope(
            scope_id="scope-app",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-1",),
            allowed_app_bundle_ids=("com.invented.orbit",),
        )
    )
    assert allowed.evaluate(proposal, observation).verdict is PolicyVerdict.ALLOW
    wrong_app = PolicyGate(
        PolicyScope(
            scope_id="scope-app-wrong",
            allowed_display_ids=("display-0",),
            allowed_window_ids=("window-1",),
            allowed_app_bundle_ids=("com.other.app",),
        )
    )
    assert wrong_app.evaluate(proposal, observation).verdict is PolicyVerdict.DENY


def test_text_approval_carries_the_exact_payload_not_a_paraphrase() -> None:
    clock = FakeClock(now=1_000)
    exact_text = "invented exact secret payload"
    gate, proposal, observation, request = _ask_round_trip(
        clock=clock,
        proposal=_type_text(text=exact_text),
        scope=_consequence_scope(rule=ConsequenceRule.CREDENTIAL_ENTRY),
    )
    assert request.payload_text == exact_text
    assert request.payload_keys == ()
    assert any(exact_text in line for line in request.preview_lines)
    assert request.payload_hash == sha_payload(proposal)
    grant = grant_from_request(request, grant_id="grant-text", granted_at_ms=clock())
    consumption = gate.consume_grant(
        grant,
        request_id=request.request_id,
        proposal=proposal,
        observation=observation,
        generation=0,
        session_id="session-1",
    )
    assert consumption.request.payload_text == exact_text


def test_consequence_overrides_can_only_tighten() -> None:
    with pytest.raises(PolicyError):
        ConsequenceRuleOverride(
            rule=ConsequenceRule.EXTERNAL_SEND,
            verdict=PolicyVerdict.ALLOW,
        )
    overriding = ConsequenceRuleOverride(
        rule=ConsequenceRule.EXTERNAL_SEND,
        verdict=PolicyVerdict.DENY,
    )
    assert overriding.verdict is PolicyVerdict.DENY


def test_string_origin_trust_forgery_is_rejected() -> None:
    clock = FakeClock(now=1_000)
    gate, proposal, observation, request = _ask_round_trip(clock=clock)
    forged = ApprovalGrant.model_construct(
        grant_id="grant-string-forged",
        proposal_id=request.proposal_id,
        observation_id=request.observation_id,
        observation_hash=request.observation_hash,
        session_id=request.session_id,
        generation=request.generation,
        bound_target_hash=request.target_hash,
        bound_payload_hash=request.payload_hash,
        scope="single_dispatch",
        granted_at_ms=clock(),
        expires_at_ms=request.expires_at_ms,
        displayed_content_fingerprint=request.displayed_content_fingerprint,
        dispatch_id=request.dispatch_id,
        origin_trust="untrusted_screen",
        origin="native_shell_confirm",
    )
    with pytest.raises(ApprovalInvalidError) as error:
        gate.consume_grant(
            forged,
            request_id=request.request_id,
            proposal=proposal,
            observation=observation,
            generation=0,
            session_id="session-1",
        )
    assert error.value.reason_code == "non_user_origin"
