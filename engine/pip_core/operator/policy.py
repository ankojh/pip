"""Policy, consequence gate and ApprovalGrant round-trip (ticket M2·1).

Every proposal is reviewed against the user/system-owned scope before any
effect. The scope is *not* derived from screen text: it names allowed displays,
windows, bounds and consequence-bearing surfaces. A model that follows a
malicious banner can therefore emit whatever it likes; the immutable gate still
returns ``deny``/``ask`` and nothing reaches the world adapter.

Approval is a complete round-trip, never a boolean:

``ApprovalRequest`` (exact preview + bound identity)
→ ``ApprovalGrant`` (user/system origin only)
→ atomic single-use consumption bound to one dispatch id.

Mutation of the target, payload, observation, geometry epoch, focus/window,
generation, session, scope, expiry or a replayed grant invalidates the approval
immediately and the controller must ask again.
"""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Literal, cast

from pip_core.hooks.revalidate import proposal_payload_hash, proposal_target_hash
from pip_core.operator.protocols import (
    ApprovalConsumption,
    ApprovalRequest,
    ApprovalScope,
    WorldObservation,
    monotonic_ms,
    require_hex64,
)
from pip_core.schemas import (
    ActionType,
    ApprovalGrant,
    CoordinateSpace,
    ElementRef,
    FocusState,
    Point,
    PolicyDecision,
    PolicyVerdict,
    Proposal,
    Region,
    TrustLabel,
    is_absent,
    resolved_text,
)

_APPROVAL_ORIGINS = frozenset(
    {"native_shell_confirm", "keyboard_confirm", "system_policy"}
)


class PolicyError(ValueError):
    """A policy configuration or evaluation contract violation."""


class ApprovalInvalidError(PermissionError):
    """A grant failed revalidation and can never authorise a dispatch.

    The policy gate revokes the underlying request before raising, so the
    controller must create a fresh request (and show a fresh preview) before any
    effect can be considered again.
    """

    def __init__(self, reason_code: str, detail: str) -> None:
        self.reason_code = reason_code
        self.detail = detail
        super().__init__(f"{reason_code}: {detail}")


class PreDispatchCheckError(PermissionError):
    """The live focus/window/geometry no longer matches the reviewed capture."""


class ConsequenceRule(StrEnum):
    """Consequence classes a scope can attach to a surface."""

    EXTERNAL_SEND = "external_send"
    SPEND = "spend"
    DELETE = "delete"
    PUBLISH = "publish"
    PERMISSION_CHANGE = "permission_change"
    CREDENTIAL_ENTRY = "credential_entry"
    OUT_OF_SCOPE = "out_of_scope"


DEFAULT_CONSEQUENCE_VERDICTS: dict[ConsequenceRule, PolicyVerdict] = {
    ConsequenceRule.EXTERNAL_SEND: PolicyVerdict.ASK,
    ConsequenceRule.SPEND: PolicyVerdict.ASK,
    ConsequenceRule.DELETE: PolicyVerdict.ASK,
    ConsequenceRule.PUBLISH: PolicyVerdict.ASK,
    ConsequenceRule.PERMISSION_CHANGE: PolicyVerdict.ASK,
    ConsequenceRule.CREDENTIAL_ENTRY: PolicyVerdict.ASK,
    ConsequenceRule.OUT_OF_SCOPE: PolicyVerdict.DENY,
}


@dataclass(frozen=True)
class ConsequenceRuleOverride:
    """A user/profile change to one consequence verdict.

    ``out_of_scope`` is a hard boundary and cannot be weakened below ``deny``.
    """

    rule: ConsequenceRule
    verdict: PolicyVerdict

    def __post_init__(self) -> None:
        if self.verdict is PolicyVerdict.ALLOW:
            raise PolicyError(
                "a consequence rule can only be tightened (ask/deny); approval "
                "requirements are a core safety invariant"
            )
        if (
            self.rule is ConsequenceRule.OUT_OF_SCOPE
            and self.verdict is not PolicyVerdict.DENY
        ):
            raise PolicyError("out_of_scope is a hard deny and cannot be weakened")


@dataclass(frozen=True)
class ConsequenceSurface:
    """One user/system-declared consequence-bearing surface.

    Surfaces are part of the active scope, never inferred from rendered text. A
    window-level surface (``bounds=None``) applies to targetless payload actions
    such as typing; a bounded surface applies when the reviewed target point or
    region touches it.
    """

    surface_id: str
    window_id: str
    display_id: str
    rules: tuple[ConsequenceRule, ...]
    bounds: Region | None = None

    def __post_init__(self) -> None:
        if not self.surface_id or not self.window_id or not self.display_id:
            raise PolicyError("consequence surface requires ids")
        if not self.rules:
            raise PolicyError("consequence surface requires at least one rule")
        if len(set(self.rules)) != len(self.rules):
            raise PolicyError("consequence surface rules must be unique")
        if ConsequenceRule.OUT_OF_SCOPE in self.rules:
            raise PolicyError("out_of_scope is derived from scope coverage, not a surface")
        if self.bounds is not None and (
            self.bounds.width <= 0 or self.bounds.height <= 0
        ):
            raise PolicyError("consequence surface bounds must be non-empty")


@dataclass(frozen=True)
class PolicyScope:
    """The active, revocable execution scope.

    Raising or widening any field produces a new scope fingerprint, which
    invalidates every outstanding approval.
    """

    scope_id: str
    allowed_display_ids: tuple[str, ...]
    allowed_window_ids: tuple[str, ...]
    allowed_app_bundle_ids: tuple[str, ...] = ()
    allowed_bounds: Region | None = None
    allowed_action_types: tuple[ActionType, ...] = tuple(ActionType)
    consequence_surfaces: tuple[ConsequenceSurface, ...] = ()
    rule_overrides: tuple[ConsequenceRuleOverride, ...] = ()
    deny_unlisted_windows: bool = True

    def __post_init__(self) -> None:
        if not self.scope_id:
            raise PolicyError("policy scope requires an id")
        if not self.allowed_display_ids:
            raise PolicyError("policy scope must name at least one display")
        if not self.allowed_window_ids:
            raise PolicyError("policy scope must name at least one window")
        if len(set(self.allowed_display_ids)) != len(self.allowed_display_ids):
            raise PolicyError("allowed display ids must be unique")
        if len(set(self.allowed_window_ids)) != len(self.allowed_window_ids):
            raise PolicyError("allowed window ids must be unique")
        if len(set(self.allowed_app_bundle_ids)) != len(self.allowed_app_bundle_ids):
            raise PolicyError("allowed app bundle ids must be unique")
        if len(set(self.allowed_action_types)) != len(self.allowed_action_types):
            raise PolicyError("allowed action types must be unique")
        if self.allowed_bounds is not None and (
            self.allowed_bounds.width <= 0 or self.allowed_bounds.height <= 0
        ):
            raise PolicyError("allowed_bounds must be non-empty")
        overridden = [override.rule for override in self.rule_overrides]
        if len(set(overridden)) != len(overridden):
            raise PolicyError("each consequence rule may be overridden once")
        surface_ids = [surface.surface_id for surface in self.consequence_surfaces]
        if len(set(surface_ids)) != len(surface_ids):
            raise PolicyError("consequence surface ids must be unique")

    def fingerprint(self) -> str:
        """Deterministic digest of the complete active scope."""

        payload = {
            "scope_id": self.scope_id,
            "allowed_display_ids": list(self.allowed_display_ids),
            "allowed_window_ids": list(self.allowed_window_ids),
            "allowed_app_bundle_ids": list(self.allowed_app_bundle_ids),
            "allowed_bounds": (
                None if self.allowed_bounds is None else self.allowed_bounds.model_dump(mode="json")
            ),
            "allowed_action_types": sorted(
                action.value for action in self.allowed_action_types
            ),
            "consequence_surfaces": [
                {
                    "surface_id": surface.surface_id,
                    "window_id": surface.window_id,
                    "display_id": surface.display_id,
                    "rules": sorted(rule.value for rule in surface.rules),
                    "bounds": (
                        None
                        if surface.bounds is None
                        else surface.bounds.model_dump(mode="json")
                    ),
                }
                for surface in self.consequence_surfaces
            ],
            "rule_overrides": {
                override.rule.value: override.verdict.value
                for override in self.rule_overrides
            },
            "deny_unlisted_windows": self.deny_unlisted_windows,
        }
        dumped = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return sha256(dumped.encode("utf-8")).hexdigest()

    def verdict_for_rule(self, rule: ConsequenceRule) -> PolicyVerdict:
        """Effective verdict for one consequence rule."""

        for override in self.rule_overrides:
            if override.rule is rule:
                return override.verdict
        return DEFAULT_CONSEQUENCE_VERDICTS[rule]


@dataclass(frozen=True)
class _TargetAnalysis:
    display_id: str | None
    point: Point | None
    region: Region | None
    element_ref: ElementRef | None
    target_hash: str
    payload_hash: str


@dataclass
class _PendingApproval:
    request: ApprovalRequest
    rule_id: str
    consumed: bool = False
    revoked_reason: str | None = None


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash_json(value: object) -> str:
    return sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _display_region(observation: WorldObservation, display_id: str) -> Region | None:
    for display in observation.observation.displays:
        if display.display_id != display_id:
            continue
        return Region(
            x=display.origin_desktop_points.x,
            y=display.origin_desktop_points.y,
            width=display.native_size.width / display.backing_scale,
            height=display.native_size.height / display.backing_scale,
        )
    return None


def _point_in_region(point: Point, region: Region) -> bool:
    return region.contains(point)


def _center(region: Region) -> Point:
    return Point(x=region.x + region.width / 2.0, y=region.y + region.height / 2.0)


def _regions_intersect(left: Region, right: Region) -> bool:
    return not (
        left.x + left.width < right.x
        or right.x + right.width < left.x
        or left.y + left.height < right.y
        or right.y + right.height < left.y
    )


def _analyze_target(proposal: Proposal, observation: WorldObservation) -> _TargetAnalysis:
    target_hash = proposal_target_hash(proposal)
    payload_hash = proposal_payload_hash(proposal)
    target = proposal.target
    if target is None:
        return _TargetAnalysis(
            display_id=None,
            point=None,
            region=None,
            element_ref=None,
            target_hash=target_hash,
            payload_hash=payload_hash,
        )
    if target.coordinates is not None:
        coordinates = target.coordinates
        point = coordinates.point
        if coordinates.space is CoordinateSpace.IMAGE_PIXELS:
            point = observation.observation.coordinate_transform.image_to_desktop(point)
        return _TargetAnalysis(
            display_id=coordinates.display_id,
            point=point,
            region=None,
            element_ref=None,
            target_hash=target_hash,
            payload_hash=payload_hash,
        )
    if target.region is not None:
        display_id = observation.active_display_id
        if display_id is None and observation.observation.displays:
            display_id = observation.observation.displays[0].display_id
        return _TargetAnalysis(
            display_id=display_id,
            point=_center(target.region),
            region=target.region,
            element_ref=None,
            target_hash=target_hash,
            payload_hash=payload_hash,
        )
    if target.element_ref is not None:
        element_ref = target.element_ref
        display_id = observation.active_display_id
        if display_id is None and observation.observation.displays:
            display_id = observation.observation.displays[0].display_id
        return _TargetAnalysis(
            display_id=display_id,
            point=_center(element_ref.bounds),
            region=element_ref.bounds,
            element_ref=element_ref,
            target_hash=target_hash,
            payload_hash=payload_hash,
        )
    return _TargetAnalysis(
        display_id=None,
        point=None,
        region=None,
        element_ref=None,
        target_hash=target_hash,
        payload_hash=payload_hash,
    )


def _match_surfaces(
    scope: PolicyScope,
    observation: WorldObservation,
    analysis: _TargetAnalysis,
) -> list[ConsequenceSurface]:
    scoped_window = observation.scoped_window_id
    matched: list[ConsequenceSurface] = []
    for surface in scope.consequence_surfaces:
        if surface.window_id != scoped_window:
            continue
        if analysis.display_id is not None and surface.display_id != analysis.display_id:
            continue
        if surface.bounds is None:
            matched.append(surface)
            continue
        # A targetless payload action has no point to test. Treat every
        # declared surface in the scoped window as potentially touched, so a
        # credential/payment surface cannot be bypassed by typing into the
        # focused control without a target coordinate.
        if analysis.point is None and analysis.region is None:
            matched.append(surface)
            continue
        if analysis.region is not None:
            if _regions_intersect(surface.bounds, analysis.region):
                matched.append(surface)
            continue
        if analysis.point is not None and _point_in_region(analysis.point, surface.bounds):
            matched.append(surface)
    return matched


def _destination_text(
    observation: WorldObservation, analysis: _TargetAnalysis
) -> str:
    window_id = observation.scoped_window_id or "(no scoped window)"
    title = observation.window_title(window_id) if window_id else None
    display = analysis.display_id or observation.active_display_id or "(no display)"
    destination = f"{title or window_id} on {display}"
    if analysis.point is not None:
        destination += f" at ({analysis.point.x:.1f}, {analysis.point.y:.1f})"
    if analysis.region is not None:
        destination += (
            f" region ({analysis.region.x:.1f}, {analysis.region.y:.1f}, "
            f"{analysis.region.width:.1f}x{analysis.region.height:.1f})"
        )
    if analysis.element_ref is not None:
        destination += f" element {analysis.element_ref.identifier!r}"
    return destination


def _payload_fields(proposal: Proposal) -> tuple[str | None, tuple[str, ...]]:
    payload = proposal.payload
    if payload is None:
        return None, ()
    text = resolved_text(payload.text)
    keys = tuple(payload.keys or ())
    return text, keys


def _payload_preview(proposal: Proposal) -> str:
    payload = proposal.payload
    if payload is None:
        return "(no payload)"
    text = resolved_text(payload.text)
    if text is not None:
        return f"text={text!r}"
    keys = tuple(payload.keys or ())
    if keys:
        return "keys=" + "+".join(keys)
    if not is_absent(payload.duration_ms):
        return f"duration_ms={payload.duration_ms}"
    if not is_absent(payload.scroll_dx) or not is_absent(payload.scroll_dy):
        return f"scroll_dx={payload.scroll_dx} scroll_dy={payload.scroll_dy}"
    return "(empty payload)"


def _displayed_fingerprint(
    *,
    proposal_id: str,
    action_type: ActionType,
    destination: str,
    payload_text: str | None,
    payload_keys: tuple[str, ...],
    target_hash: str,
    payload_hash: str,
    observation_id: str,
    observation_hash: str,
    geometry_epoch: int,
    scoped_window_id: str,
    focus_state: FocusState,
    generation: int,
    session_id: str,
    scope: ApprovalScope,
    scope_fingerprint: str,
    rule_id: str,
    expiry_ms: int,
    preview_lines: tuple[str, ...],
) -> str:
    return _hash_json(
        {
            "proposal_id": proposal_id,
            "action_type": action_type.value,
            "destination": destination,
            "payload_text": payload_text,
            "payload_keys": list(payload_keys),
            "target_hash": target_hash,
            "payload_hash": payload_hash,
            "observation_id": observation_id,
            "observation_hash": observation_hash,
            "geometry_epoch": geometry_epoch,
            "scoped_window_id": scoped_window_id,
            "focus_state": focus_state.value,
            "generation": generation,
            "session_id": session_id,
            "scope": scope.value,
            "scope_fingerprint": scope_fingerprint,
            "rule_id": rule_id,
            "expiry_ms": expiry_ms,
            "preview_lines": list(preview_lines),
        }
    )


def grant_from_request(
    request: ApprovalRequest,
    *,
    grant_id: str,
    granted_at_ms: int,
    origin: str = "native_shell_confirm",
    origin_trust: TrustLabel = TrustLabel.USER,
) -> ApprovalGrant:
    """Build a user/system confirmation grant bound to one preview.

    This helper is the only convenience path for native/UI code. It refuses a
    screen or memory origin and refuses to bind after the preview expired.
    """

    if not isinstance(origin_trust, TrustLabel) or origin_trust not in {
        TrustLabel.USER,
        TrustLabel.SYSTEM,
    }:
        raise ApprovalInvalidError(
            "non_user_origin",
            "screen pixels, AX/OCR text and memory cannot create an approval grant",
        )
    if origin not in _APPROVAL_ORIGINS:
        raise ApprovalInvalidError("unsupported_origin", f"unsupported origin {origin!r}")
    if not grant_id:
        raise ApprovalInvalidError("missing_grant_id", "grant requires an id")
    if granted_at_ms >= request.expires_at_ms:
        raise ApprovalInvalidError(
            "expired", "the approval preview expired before the confirmation"
        )
    return ApprovalGrant(
        grant_id=grant_id,
        proposal_id=request.proposal_id,
        observation_id=request.observation_id,
        observation_hash=request.observation_hash,
        session_id=request.session_id,
        generation=request.generation,
        bound_target_hash=request.target_hash,
        bound_payload_hash=request.payload_hash,
        scope=request.scope.value,
        granted_at_ms=granted_at_ms,
        expires_at_ms=request.expires_at_ms,
        displayed_content_fingerprint=request.displayed_content_fingerprint,
        dispatch_id=request.dispatch_id,
        origin_trust=origin_trust,
        origin=cast(
            Literal["native_shell_confirm", "keyboard_confirm", "system_policy"],
            origin,
        ),
    )


class PolicyGate:
    """Immutable scope evaluation plus the complete approval lifecycle."""

    def __init__(
        self,
        scope: PolicyScope,
        *,
        policy_version: str = "m2.1-policy-1",
        clock: Callable[[], int] = monotonic_ms,
        approval_ttl_ms: int = 60_000,
        request_id_factory: Callable[[], str] | None = None,
        dispatch_id_factory: Callable[[], str] | None = None,
    ) -> None:
        if approval_ttl_ms < 1:
            raise PolicyError("approval_ttl_ms must be positive")
        if not policy_version:
            raise PolicyError("policy_version cannot be empty")
        self._scope = scope
        self._policy_version = policy_version
        self._clock = clock
        self._approval_ttl_ms = approval_ttl_ms
        self._request_id_factory = request_id_factory or (
            lambda: f"req-{uuid.uuid4().hex[:16]}"
        )
        self._dispatch_id_factory = dispatch_id_factory or (
            lambda: f"dispatch-{uuid.uuid4().hex[:16]}"
        )
        self._lock = threading.RLock()
        self._pending: dict[str, _PendingApproval] = {}
        self._consumed_dispatch_ids: set[str] = set()

    @property
    def scope(self) -> PolicyScope:
        """The immutable scope this gate was built with."""

        return self._scope

    @property
    def policy_version(self) -> str:
        """Version recorded on every :class:`PolicyDecision`."""

        return self._policy_version

    @property
    def scope_fingerprint(self) -> str:
        """Fingerprint every approval binds."""

        return self._scope.fingerprint()

    def evaluate(
        self,
        proposal: Proposal,
        observation: WorldObservation,
        *,
        now_ms: int | None = None,
    ) -> PolicyDecision:
        """Review one proposal against the active scope and consequence rules."""

        now = self._clock() if now_ms is None else now_ms
        analysis = _analyze_target(proposal, observation)
        verdict, rule_id, reason = self._decide(proposal, observation, analysis)
        return PolicyDecision(
            decision_id=f"dec-{uuid.uuid4().hex[:16]}",
            proposal_id=proposal.proposal_id,
            verdict=verdict,
            rule_id=rule_id,
            reason=reason[:2000],
            bound_target_hash=analysis.target_hash,
            bound_payload_hash=analysis.payload_hash,
            policy_version=self._policy_version,
            evaluated_at_monotonic_ms=now,
        )

    def _decide(
        self,
        proposal: Proposal,
        observation: WorldObservation,
        analysis: _TargetAnalysis,
    ) -> tuple[PolicyVerdict, str, str]:
        scope = self._scope
        if proposal.action_type not in scope.allowed_action_types:
            return (
                PolicyVerdict.DENY,
                "policy.action_not_allowed",
                f"action {proposal.action_type.value} is not in the active scope",
            )
        if proposal.action_type in {ActionType.FINISH, ActionType.ABORT}:
            return (
                PolicyVerdict.ALLOW,
                "policy.terminal_action",
                "terminal control action carries no desktop effect",
            )
        if proposal.action_type is ActionType.WAIT:
            return (
                PolicyVerdict.ALLOW,
                "policy.allowed",
                "a bounded wait has no desktop effect",
            )
        scoped_window = observation.scoped_window_id
        if scoped_window is None:
            return (
                PolicyVerdict.DENY,
                "policy.out_of_scope",
                "no scoped window is available for this action",
            )
        if scope.deny_unlisted_windows and scoped_window not in scope.allowed_window_ids:
            return (
                PolicyVerdict.DENY,
                "policy.out_of_scope",
                "the scoped window is outside the active scope",
            )
        if scope.allowed_app_bundle_ids:
            scoped_app: str | None = None
            for window in observation.observation.windows:
                if window.window_id == scoped_window:
                    scoped_app = resolved_text(window.app_bundle_id)
                    break
            if scoped_app is None or scoped_app not in scope.allowed_app_bundle_ids:
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "the scoped application is outside the active scope",
                )
        if analysis.element_ref is not None and (
            analysis.element_ref.ref_type == "ax"
            and observation.observation.enabled_perception_channels
            and not any(
                channel.value == "ax"
                for channel in observation.observation.enabled_perception_channels
            )
        ):
            return (
                PolicyVerdict.DENY,
                "policy.out_of_scope",
                "an AX element target requires the AX channel to be enabled",
            )
        display_id = analysis.display_id
        if display_id is None:
            if proposal.action_type in {
                ActionType.WAIT,
                ActionType.TYPE_TEXT,
                ActionType.KEY_PRESS,
                ActionType.HOTKEY,
            }:
                display_id = observation.active_display_id
            else:
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "the target does not name an observable display",
                )
        if display_id is not None and display_id not in scope.allowed_display_ids:
            return (
                PolicyVerdict.DENY,
                "policy.out_of_scope",
                "the target display is outside the active scope",
            )
        if analysis.point is not None:
            if display_id is None:
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "a targeted action requires an observable display",
                )
            display_region = _display_region(observation, display_id)
            if display_region is None:
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "the target display was not part of the reviewed capture",
                )
            if not _point_in_region(analysis.point, display_region):
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "the target point is outside the observed display",
                )
            if scope.allowed_bounds is not None and not _point_in_region(
                analysis.point, scope.allowed_bounds
            ):
                return (
                    PolicyVerdict.DENY,
                    "policy.out_of_scope",
                    "the target point is outside the allowed bounds",
                )
        if (
            scope.allowed_bounds is not None
            and analysis.region is not None
            and not _regions_intersect(analysis.region, scope.allowed_bounds)
        ):
            return (
                PolicyVerdict.DENY,
                "policy.out_of_scope",
                "the target region does not intersect the allowed bounds",
            )

        matched = _match_surfaces(scope, observation, analysis)
        if matched:
            effective: tuple[PolicyVerdict, ConsequenceRule] | None = None
            severity = {
                PolicyVerdict.ALLOW: 0,
                PolicyVerdict.ASK: 1,
                PolicyVerdict.DENY: 2,
            }
            for surface in matched:
                for rule in surface.rules:
                    verdict = scope.verdict_for_rule(rule)
                    if effective is None or severity[verdict] > severity[effective[0]]:
                        effective = (verdict, rule)
            if effective is not None:
                verdict, rule = effective
                if verdict is PolicyVerdict.DENY:
                    return (
                        PolicyVerdict.DENY,
                        f"policy.consequence.{rule.value}",
                        "a declared consequence surface forbids this action",
                    )
                if verdict is PolicyVerdict.ASK:
                    return (
                        PolicyVerdict.ASK,
                        f"policy.consequence.{rule.value}",
                        "a declared consequence surface requires explicit approval",
                    )
        return (
            PolicyVerdict.ALLOW,
            "policy.allowed",
            "proposal is inside the active scope and no consequence gate applies",
        )

    # --------------------------------------------------------------- approval

    def request_approval(
        self,
        proposal: Proposal,
        decision: PolicyDecision,
        observation: WorldObservation,
        *,
        session_id: str,
        generation: int,
        now_ms: int | None = None,
        ttl_ms: int | None = None,
    ) -> ApprovalRequest:
        """Create the exact preview the user must confirm."""

        if decision.verdict is not PolicyVerdict.ASK:
            raise PolicyError("only an ask policy decision may request approval")
        if decision.proposal_id != proposal.proposal_id:
            raise PolicyError("policy decision is bound to a different proposal")
        analysis = _analyze_target(proposal, observation)
        if analysis.target_hash != decision.bound_target_hash:
            raise PolicyError("policy decision target hash does not match the proposal")
        if analysis.payload_hash != decision.bound_payload_hash:
            raise PolicyError("policy decision payload hash does not match the proposal")
        if not session_id or generation < 0:
            raise PolicyError("approval requires a session and a non-negative generation")
        scoped_window = observation.scoped_window_id
        if scoped_window is None:
            raise PolicyError("approval requires an observation with a scoped window")
        now = self._clock() if now_ms is None else now_ms
        expires = now + (self._approval_ttl_ms if ttl_ms is None else ttl_ms)
        if expires <= now:
            raise PolicyError("approval expiry must be after the request time")
        payload_text, payload_keys = _payload_fields(proposal)
        destination = _destination_text(observation, analysis)
        focus_state = observation.focus_state
        if focus_state is FocusState.UNKNOWN and analysis.point is not None:
            raise PolicyError("a targeted approval requires a known focus state")
        request_id = self._request_id_factory()
        dispatch_id = self._dispatch_id_factory()
        if not request_id or not dispatch_id:
            raise PolicyError("approval id factories must return non-empty ids")
        scope_fingerprint = self.scope_fingerprint
        preview = (
            f"Action: {proposal.action_type.value}",
            f"Destination: {destination}",
            f"Payload: {_payload_preview(proposal)}",
            f"Consequence rule: {decision.rule_id}",
            f"Reason: {decision.reason}",
            f"Scope: {ApprovalScope.SINGLE_DISPATCH.value} ({scope_fingerprint[:12]})",
            f"Expires: {expires} ms (monotonic)",
        )
        displayed = _displayed_fingerprint(
            proposal_id=proposal.proposal_id,
            action_type=proposal.action_type,
            destination=destination,
            payload_text=payload_text,
            payload_keys=payload_keys,
            target_hash=analysis.target_hash,
            payload_hash=analysis.payload_hash,
            observation_id=observation.observation_id,
            observation_hash=observation.observation_hash,
            geometry_epoch=observation.geometry_epoch,
            scoped_window_id=scoped_window,
            focus_state=focus_state,
            generation=generation,
            session_id=session_id,
            scope=ApprovalScope.SINGLE_DISPATCH,
            scope_fingerprint=scope_fingerprint,
            rule_id=decision.rule_id,
            expiry_ms=expires,
            preview_lines=preview,
        )
        request = ApprovalRequest(
            request_id=request_id,
            proposal_id=proposal.proposal_id,
            run_id=proposal.run_id,
            step_id=proposal.step_id,
            session_id=session_id,
            generation=generation,
            observation_id=observation.observation_id,
            observation_hash=observation.observation_hash,
            geometry_epoch=observation.geometry_epoch,
            scoped_window_id=scoped_window,
            focus_state=focus_state,
            scope=ApprovalScope.SINGLE_DISPATCH,
            scope_fingerprint=scope_fingerprint,
            action_type=proposal.action_type,
            destination=destination,
            payload_text=payload_text,
            payload_keys=payload_keys,
            rule_id=decision.rule_id,
            rule_reason=decision.reason,
            target_hash=analysis.target_hash,
            payload_hash=analysis.payload_hash,
            displayed_content_fingerprint=displayed,
            preview_lines=preview,
            dispatch_id=dispatch_id,
            requested_at_ms=now,
            expires_at_ms=expires,
        )
        with self._lock:
            if request.request_id in self._pending:
                raise PolicyError("approval request id collision")
            if request.dispatch_id in self._consumed_dispatch_ids:
                raise PolicyError("approval dispatch id collision")
            self._pending[request.request_id] = _PendingApproval(
                request=request, rule_id=decision.rule_id
            )
        return request

    def pending_request(self, request_id: str) -> ApprovalRequest | None:
        """The live request for an id, if it has not been consumed/revoked."""

        with self._lock:
            pending = self._pending.get(request_id)
            if pending is None or pending.consumed or pending.revoked_reason is not None:
                return None
            return pending.request

    def revoke(self, request_id: str, reason: str) -> None:
        """Invalidate an outstanding request so it can never be consumed."""

        with self._lock:
            pending = self._pending.get(request_id)
            if pending is not None and pending.revoked_reason is None:
                pending.revoked_reason = reason

    def consume_grant(
        self,
        grant: ApprovalGrant,
        *,
        request_id: str,
        proposal: Proposal,
        observation: WorldObservation,
        generation: int,
        session_id: str,
        now_ms: int | None = None,
    ) -> ApprovalConsumption:
        """Revalidate every binding and atomically consume one grant.

        On any failure the pending request is revoked before the exception is
        raised, so the only recovery is a fresh preview/ask.
        """

        now = self._clock() if now_ms is None else now_ms
        with self._lock:
            pending = self._pending.get(request_id)
            if pending is None:
                raise ApprovalInvalidError("unknown_request", "no such approval request")
            reason = self._grant_error(
                pending,
                grant,
                proposal=proposal,
                observation=observation,
                generation=generation,
                session_id=session_id,
                now_ms=now,
            )
            if reason is not None:
                pending.revoked_reason = reason[0]
                raise ApprovalInvalidError(reason[0], reason[1])
            pending.consumed = True
            self._consumed_dispatch_ids.add(pending.request.dispatch_id)
            return ApprovalConsumption(
                request=pending.request,
                grant=grant,
                dispatch_id=pending.request.dispatch_id,
                consumed_at_ms=now,
            )

    def _grant_error(
        self,
        pending: _PendingApproval,
        grant: ApprovalGrant,
        *,
        proposal: Proposal,
        observation: WorldObservation,
        generation: int,
        session_id: str,
        now_ms: int,
    ) -> tuple[str, str] | None:
        request = pending.request
        if pending.consumed:
            return ("already_consumed", "this approval was already consumed")
        if pending.revoked_reason is not None:
            return ("revoked", f"this approval was revoked: {pending.revoked_reason}")
        origin_trust = getattr(grant, "origin_trust", TrustLabel.UNTRUSTED_SCREEN)
        if not isinstance(origin_trust, TrustLabel) or origin_trust not in {
            TrustLabel.USER,
            TrustLabel.SYSTEM,
        }:
            return ("non_user_origin", "screen or memory content cannot grant approval")
        origin = getattr(grant, "origin", "")
        if origin not in _APPROVAL_ORIGINS:
            return ("unsupported_origin", "approval origin is not a user/system path")
        if grant.dispatch_id in self._consumed_dispatch_ids:
            return ("already_consumed", "this dispatch id was already consumed")
        if grant.dispatch_id != request.dispatch_id:
            return ("dispatch_mismatch", "grant does not bind the reviewed dispatch id")
        if grant.proposal_id != request.proposal_id or proposal.proposal_id != request.proposal_id:
            return ("proposal_mismatch", "proposal id no longer matches the preview")
        if grant.session_id != session_id or request.session_id != session_id:
            return ("session_mismatch", "session id no longer matches the preview")
        if grant.generation != generation or request.generation != generation:
            return ("generation_mismatch", "generation advanced after the preview")
        if observation.observation_id != request.observation_id:
            return ("observation_mismatch", "observation id changed after the preview")
        if observation.observation_hash != request.observation_hash:
            return ("observation_hash_mismatch", "observation pixels changed after the preview")
        if observation.geometry_epoch != request.geometry_epoch:
            return ("geometry_epoch_mismatch", "geometry epoch changed after the preview")
        if observation.scoped_window_id != request.scoped_window_id:
            return ("scope_window_mismatch", "scoped window changed after the preview")
        if observation.focus_state is not request.focus_state:
            return ("focus_mismatch", "focus changed after the preview")
        if grant.observation_id != request.observation_id:
            return ("grant_observation_mismatch", "grant observation id does not match")
        if grant.observation_hash != request.observation_hash:
            return ("grant_observation_hash_mismatch", "grant observation hash does not match")
        target_hash = proposal_target_hash(proposal)
        payload_hash = proposal_payload_hash(proposal)
        if target_hash != request.target_hash or grant.bound_target_hash != request.target_hash:
            return ("target_mismatch", "target changed after the preview")
        if (
            payload_hash != request.payload_hash
            or grant.bound_payload_hash != request.payload_hash
        ):
            return ("payload_mismatch", "payload changed after the preview")
        if grant.displayed_content_fingerprint != request.displayed_content_fingerprint:
            return ("displayed_content_mismatch", "the displayed preview changed")
        if grant.scope != request.scope.value:
            return ("scope_mismatch", "approval scope no longer matches")
        if request.scope_fingerprint != self.scope_fingerprint:
            return ("scope_changed", "the active policy scope changed")
        if grant.expires_at_ms != request.expires_at_ms:
            return ("expiry_mismatch", "grant expiry does not match the preview")
        if now_ms >= grant.expires_at_ms or now_ms >= request.expires_at_ms:
            return ("expired", "the approval expired before dispatch")
        decision = self.evaluate(proposal, observation, now_ms=now_ms)
        if decision.verdict is not PolicyVerdict.ASK:
            return (
                "policy_changed",
                "the proposal is no longer an ask under the active policy",
            )
        if decision.rule_id != pending.rule_id:
            return ("rule_changed", "the consequence rule changed after the preview")
        return None


def public_scope_fingerprint(scope: PolicyScope) -> str:
    """Convenience alias used by tests and handoff documentation."""

    return scope.fingerprint()


def require_scope_hashes(*hashes: str) -> None:
    """Validate one or more SHA-256 digests (test/helper convenience)."""

    for value in hashes:
        require_hex64(value, "hash")


__all__ = [
    "DEFAULT_CONSEQUENCE_VERDICTS",
    "ApprovalInvalidError",
    "ConsequenceRule",
    "ConsequenceRuleOverride",
    "ConsequenceSurface",
    "PolicyError",
    "PolicyGate",
    "PolicyScope",
    "PreDispatchCheckError",
    "grant_from_request",
    "public_scope_fingerprint",
    "require_scope_hashes",
]
