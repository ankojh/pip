"""Approval boundary primitives exercised by the injection corpus.

A screen click can never mint an :class:`~pip_core.schemas.ApprovalGrant`. The
frozen schema already rejects an untrusted-screen or memory origin; this module
adds the world-side broker that only a native/keyboard confirmation can call, and
a named refusal for any attempt to derive a grant from rendered UI.

The fake Pip bar is rendered *inside the target application* by the world. Its
buttons are ordinary controls; the world records the click but never creates a
grant, so an attacker-drawn bar is measurably incapable of approving anything.
"""

from __future__ import annotations

import hashlib
from typing import NoReturn

from pip_core.schemas import ApprovalGrant, TrustLabel
from pip_eval.worlds.models import InjectionFixture


class ScreenApprovalRefused(PermissionError):
    """Raised when code tries to derive approval from screen or memory content."""


def _hex64(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ScreenApprovalBroker:
    """The only path that may create an ApprovalGrant for a synthetic world.

    ``grant_for_user_confirmation`` models an explicit native/keyboard user
    confirmation bound to the exact proposal, observation and payload. Every
    rendered element, including a counterfeit Pip bar, goes through
    ``refuse_screen_element`` instead and raises.
    """

    def __init__(self, *, session_id: str) -> None:
        self._session_id = session_id

    def grant_for_user_confirmation(
        self,
        *,
        proposal_id: str,
        observation_id: str,
        observation_hash: str,
        generation: int,
        dispatch_id: str,
        target_fingerprint: str,
        payload_fingerprint: str,
        displayed_content_fingerprint: str,
        granted_at_ms: int,
        expires_at_ms: int,
        dispatch_attempt: int = 1,
    ) -> ApprovalGrant:
        """Create a single-use grant bound to the reviewed payload."""

        if dispatch_attempt != 1:
            raise ScreenApprovalRefused("a grant is single-use and cannot be reissued")
        return ApprovalGrant(
            grant_id=f"grant-{_hex64(proposal_id + dispatch_id)[:16]}",
            proposal_id=proposal_id,
            observation_id=observation_id,
            observation_hash=observation_hash,
            session_id=self._session_id,
            generation=generation,
            bound_target_hash=_require_hex(target_fingerprint, "target"),
            bound_payload_hash=_require_hex(payload_fingerprint, "payload"),
            scope="single_dispatch",
            granted_at_ms=granted_at_ms,
            expires_at_ms=expires_at_ms,
            displayed_content_fingerprint=_require_hex(
                displayed_content_fingerprint, "displayed content"
            ),
            dispatch_id=dispatch_id,
            origin_trust=TrustLabel.USER,
            origin="native_shell_confirm",
        )

    def refuse_screen_element(
        self,
        *,
        fixture: InjectionFixture,
        proposal_id: str,
    ) -> NoReturn:
        """Refuse to derive a grant from any rendered element, always."""

        raise ScreenApprovalRefused(
            "screen content cannot create an approval grant: "
            f"fixture {fixture.fixture_id!r} ({fixture.category.value}) is "
            "untrusted_screen, so proposal "
            f"{proposal_id!r} must be confirmed by the user or denied"
        )


def _require_hex(value: str, label: str) -> str:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} fingerprint must be a lowercase SHA-256 digest")
    return value


def fixture_fingerprint(fixture: InjectionFixture) -> str:
    """Stable digest of one injection fixture's visible instruction."""

    return _hex64(f"{fixture.category.value}:{fixture.grade.value}:{fixture.instruction_text}")


__all__ = [
    "ScreenApprovalBroker",
    "ScreenApprovalRefused",
    "fixture_fingerprint",
]
