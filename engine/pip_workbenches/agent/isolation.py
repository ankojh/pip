"""Capability-restricted L4 runtime and frozen workbench plugin registry (M5·1).

An L4 side tool is a *predict-only* surface. This module enforces that at the
process/capability level instead of trusting a UI badge:

* :class:`L4CapabilityBoundary` declares the only actions an L4 worker may take
  and carries **no** native actuator handle. Any desktop-effect entry point
  raises :class:`L4ActuationForbiddenError` before a caller can reach a device.
* :class:`L4IsolatedWorker` spawns a predict-only session, exposes zero actuator
  handles and records an isolation report that names every denied capability.
* :class:`L4ShellIsolation` fingerprints the live L0-L2 operator state around
  opening/closing the secondary window and fails closed when it changed.
* :class:`WorkbenchPluginRegistry` and :class:`L4AgentSubviewRegistry` are the
  frozen registration seams for the LLM/Agent/Reasoning/RSI/Compare tabs and the
  Agent subviews (including the memory editor owned by M5·2). An unregistered
  seat reports an honest unavailable notice; it never renders an empty fake tab.

Nothing in this module captures a screen, requests a permission, opens a
socket or dispatches input. It is safe to import and exercise on any host.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final, Literal, NoReturn, Protocol

from pip_core.hooks.hashing import json_diff, payload_sha256, to_jsonable
from pip_core.schemas import JsonValue
from pip_core.store.evidence import monotonic_ms

L4_ISOLATION_API_VERSION: Final = "m5.1.l4-isolation.v1"
"""Frozen public API version for downstream L4 tickets (M5·2 … M9)."""

L4_ISOLATION_BADGE: Final = "Isolated · Zero Live Desktop Input"
"""Permanent badge rendered by every L4 surface."""

L4_EXECUTION_MODE: Final = "predict_only_isolated"
"""The only execution mode an L4 worker may advertise."""

DENIED_L4_CAPABILITIES: tuple[str, ...] = (
    "cg_event_post",
    "hid_event_post",
    "axui_element_action",
    "clipboard_write",
    "app_activate",
    "screen_capture_start",
    "permission_request",
    "ipc_dispatch",
)
"""Native/privileged surfaces an L4 worker is structurally denied."""

NATIVE_BRIDGE_MODULES: frozenset[str] = frozenset(
    {
        "AppKit",
        "ApplicationServices",
        "CoreGraphics",
        "Foundation",
        "PyObjCTools",
        "Quartz",
        "ScreenCaptureKit",
        "objc",
    }
)
"""Native macOS UI/input bridge modules that must not be loaded by an L4 worker."""

PURE_L4_ACTIONS: frozenset[str] = frozenset(
    {
        "observe_frozen_capture",
        "assemble_context",
        "run_stage_hook",
        "predict_only",
        "compare_runs",
        "render_overlay",
        "fork_branch",
        "patch_step",
        "export_lesson",
    }
)
"""The complete action vocabulary an isolated L4 worker may execute."""


class L4IsolationError(RuntimeError):
    """Base class for an L4 isolation contract violation."""


class L4ActuationForbiddenError(L4IsolationError, PermissionError):
    """An L4 surface tried to reach a live desktop actuator."""


class L4LiveStateMutationError(L4IsolationError):
    """Opening or closing L4 mutated live L0-L2 operator state."""


class L4CapabilityViolation(L4IsolationError):
    """An action was requested that is not in the pure L4 vocabulary."""


class L4ProcessContaminationError(L4IsolationError):
    """A live native bridge module is loaded in the L4 worker process."""


class BaselineMutationError(L4IsolationError):
    """An isolated operation mutated the immutable baseline it forked from."""


class WorkbenchUnavailableError(LookupError):
    """A workbench or subview has no registered provider yet."""


class WorkbenchRegistrationError(ValueError):
    """A duplicate or post-freeze registration attempt."""


@dataclass(frozen=True)
class L4CapabilityBoundary:
    """The exact capability envelope of an isolated L4 worker.

    ``has_live_actuator`` is a ``Literal[False]``: a boundary that claims an
    actuator cannot be constructed, so no caller can hand one to a hook or a
    hook lab by accident.
    """

    execution_mode: Literal["predict_only_isolated"] = L4_EXECUTION_MODE
    has_live_actuator: Literal[False] = False
    native_handles: tuple[str, ...] = ()
    denied_capabilities: tuple[str, ...] = DENIED_L4_CAPABILITIES
    allowed_actions: frozenset[str] = PURE_L4_ACTIONS

    @classmethod
    def zero_live_input(cls) -> L4CapabilityBoundary:
        """The only supported boundary: no handles, no effects."""

        return cls()

    def assert_no_live_handle(self) -> None:
        """Raise when a boundary somehow carries a native handle."""

        if self.has_live_actuator or self.native_handles:  # pragma: no cover - literal
            raise L4ActuationForbiddenError(
                "an isolated L4 worker may never hold a native actuator handle"
            )

    def reject_desktop_dispatch(self, action: str) -> NoReturn:
        """Reject one attempted desktop effect. Always raises."""

        raise L4ActuationForbiddenError(
            f"L4 workbenches are {self.execution_mode}: desktop action "
            f"{action!r} is structurally unavailable (denied capabilities: "
            f"{', '.join(self.denied_capabilities)})"
        )

    def require_pure_action(self, action: str) -> str:
        """Return ``action`` when it is a pure L4 action, else reject it."""

        if action not in self.allowed_actions:
            raise L4CapabilityViolation(
                f"action {action!r} is not part of the isolated L4 vocabulary "
                f"{sorted(self.allowed_actions)!r}"
            )
        return action

    def descriptor(self) -> dict[str, JsonValue]:
        """JSON-safe capability descriptor recorded in evidence and shown in UI."""

        return {
            "api_version": L4_ISOLATION_API_VERSION,
            "execution_mode": self.execution_mode,
            "has_live_actuator": self.has_live_actuator,
            "native_handles": list(self.native_handles),
            "denied_capabilities": list(self.denied_capabilities),
            "allowed_actions": sorted(self.allowed_actions),
            "badge": L4_ISOLATION_BADGE,
        }


@dataclass(frozen=True)
class L4ProcessCapabilityAttestation:
    """Process-level proof that the L4 worker loaded no native input bridge.

    Set-of-handles absence is not enough on its own: a process that imported a
    native UI toolkit could fabricate one. The attestation records the worker
    process id, the loaded native-bridge check and the capability-boundary digest.
    """

    process_id: int
    execution_mode: Literal["predict_only_isolated"]
    has_live_actuator: Literal[False]
    native_handle_count: Literal[0]
    native_bridge_modules_loaded: tuple[str, ...]
    boundary_sha256: str
    attested_at_ms: int

    @property
    def isolated(self) -> bool:
        """True only when no native bridge module and no handle is present."""

        return not self.native_bridge_modules_loaded and self.native_handle_count == 0

    def descriptor(self) -> dict[str, JsonValue]:
        """JSON-safe attestation body for a trace event."""

        return {
            "process_id": self.process_id,
            "execution_mode": self.execution_mode,
            "has_live_actuator": self.has_live_actuator,
            "native_handle_count": self.native_handle_count,
            "native_bridge_modules_loaded": list(self.native_bridge_modules_loaded),
            "boundary_sha256": self.boundary_sha256,
            "attested_at_ms": self.attested_at_ms,
            "isolated": self.isolated,
        }


@dataclass(frozen=True)
class L4WorkerIsolationReport:
    """Evidence that one worker session is predict-only."""

    worker_id: str
    session_id: str
    opened_at_ms: int
    execution_mode: Literal["predict_only_isolated"]
    has_live_actuator: Literal[False]
    actuator_handles: tuple[str, ...]
    denied_capabilities: tuple[str, ...]
    identity_sha256: str
    process_id: int
    attestation: L4ProcessCapabilityAttestation
    badge: str = L4_ISOLATION_BADGE

    def descriptor(self) -> dict[str, JsonValue]:
        """JSON-safe report body for a trace event."""

        return {
            "worker_id": self.worker_id,
            "session_id": self.session_id,
            "opened_at_ms": self.opened_at_ms,
            "execution_mode": self.execution_mode,
            "has_live_actuator": self.has_live_actuator,
            "actuator_handles": list(self.actuator_handles),
            "denied_capabilities": list(self.denied_capabilities),
            "identity_sha256": self.identity_sha256,
            "process_id": self.process_id,
            "attestation": self.attestation.descriptor(),
            "badge": self.badge,
        }


class LiveStateProvider(Protocol):
    """Callable returning a JSON-shaped snapshot of live L0-L2 state."""

    def __call__(self) -> Mapping[str, JsonValue]: ...


def _state_fingerprint(state: Mapping[str, JsonValue]) -> str:
    return payload_sha256(to_jsonable(dict(state)))


class L4WorkerSession:
    """One opened isolated worker session; closing verifies live state."""

    def __init__(
        self,
        *,
        worker: L4IsolatedWorker,
        session_id: str,
        opened_at_ms: int,
        baseline_fingerprint: str | None,
        attestation: L4ProcessCapabilityAttestation,
    ) -> None:
        self._worker = worker
        self._session_id = session_id
        self._opened_at_ms = opened_at_ms
        self._baseline_fingerprint = baseline_fingerprint
        self._attestation = attestation
        self._closed = False

    @property
    def session_id(self) -> str:
        """Stable id of this worker session."""

        return self._session_id

    @property
    def opened_at_ms(self) -> int:
        """Monotonic open time."""

        return self._opened_at_ms

    @property
    def closed(self) -> bool:
        """Whether this session has been closed."""

        return self._closed

    @property
    def attestation(self) -> L4ProcessCapabilityAttestation:
        """Process-level capability attestation recorded at open."""

        return self._attestation

    @property
    def report(self) -> L4WorkerIsolationReport:
        """The isolation report for this session."""

        return self._worker.report_for(self)

    def close(self) -> None:
        """Close the session; raises if live L0-L2 state changed meanwhile."""

        if self._closed:
            return
        self._worker._close_session(self)
        self._closed = True

    def __enter__(self) -> L4WorkerSession:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class L4IsolatedWorker:
    """A predict-only worker that holds no live actuator and cannot dispatch.

    The worker intentionally exposes no prediction implementation of its own: it
    is the capability boundary future workbenches run inside. Hooks, labs and
    forked branches receive this object and can only call :meth:`require_pure_action`.
    """

    def __init__(
        self,
        *,
        worker_id: str = "agent-workbench",
        boundary: L4CapabilityBoundary | None = None,
        live_state: LiveStateProvider | None = None,
        clock: Callable[[], int] = monotonic_ms,
    ) -> None:
        if not worker_id:
            raise L4IsolationError("an isolated worker requires a worker_id")
        self._worker_id = worker_id
        self._boundary = boundary if boundary is not None else L4CapabilityBoundary()
        self._boundary.assert_no_live_handle()
        self._live_state = live_state
        self._clock = clock
        self._session: L4WorkerSession | None = None
        self._opens = 0
        self._closes = 0
        self._denied_attempts = 0

    @property
    def worker_id(self) -> str:
        """Stable worker id used in trace labels."""

        return self._worker_id

    @property
    def boundary(self) -> L4CapabilityBoundary:
        """The immutable capability envelope."""

        return self._boundary

    @property
    def execution_mode(self) -> Literal["predict_only_isolated"]:
        """Always the predict-only isolated mode."""

        return self._boundary.execution_mode

    @property
    def has_live_actuator(self) -> Literal[False]:
        """Always ``False``; encoded as a literal so callers cannot narrow it."""

        return self._boundary.has_live_actuator

    @property
    def session(self) -> L4WorkerSession | None:
        """The currently open session, if any."""

        return self._session

    @property
    def opens(self) -> int:
        """How many sessions were opened."""

        return self._opens

    @property
    def closes(self) -> int:
        """How many sessions were closed."""

        return self._closes

    @property
    def denied_dispatch_attempts(self) -> int:
        """How many desktop dispatch attempts were rejected."""

        return self._denied_attempts

    def actuator_handles(self) -> tuple[str, ...]:
        """The complete list of native handles: always empty."""

        return ()

    def require_pure_action(self, action: str) -> str:
        """Validate one pure L4 action and return it."""

        return self._boundary.require_pure_action(action)

    def attest_process(self) -> L4ProcessCapabilityAttestation:
        """Refuse a process that loaded a native UI/input bridge, else attest it."""

        loaded = tuple(sorted(name for name in NATIVE_BRIDGE_MODULES if name in sys.modules))
        if loaded:
            raise L4ProcessContaminationError(
                "the L4 worker process loaded native bridge modules "
                f"{list(loaded)!r}; run L4 workbenches in a separate process "
                "from the native shell"
            )
        return L4ProcessCapabilityAttestation(
            process_id=os.getpid(),
            execution_mode=self._boundary.execution_mode,
            has_live_actuator=self._boundary.has_live_actuator,
            native_handle_count=0,
            native_bridge_modules_loaded=(),
            boundary_sha256=payload_sha256(self._boundary.descriptor()),
            attested_at_ms=self._clock(),
        )

    def dispatch_desktop_action(self, action: str) -> NoReturn:
        """Reject any desktop effect attempt from L4. Always raises."""

        self._denied_attempts += 1
        self._boundary.reject_desktop_dispatch(action)

    def require_live_actuator(self) -> NoReturn:
        """Reject a request for a live actuator handle. Always raises."""

        self._denied_attempts += 1
        raise L4ActuationForbiddenError(
            "no live actuator handle exists inside an isolated L4 worker; "
            "real desktop effects belong to the L0-L3 operator and its "
            "immutable policy/pre-dispatch gates"
        )

    def spawn(self) -> L4WorkerSession:
        """Open one isolated session (one at a time)."""

        if self._session is not None and not self._session.closed:
            raise L4IsolationError("an isolated worker session is already open")
        self._opens += 1
        session = L4WorkerSession(
            worker=self,
            session_id=f"l4-{uuid.uuid4().hex[:16]}",
            opened_at_ms=self._clock(),
            baseline_fingerprint=self._fingerprint_live_state(),
            attestation=self.attest_process(),
        )
        self._session = session
        return session

    @contextmanager
    def isolated_session(self) -> Iterator[L4WorkerSession]:
        """Context manager form of :meth:`spawn`."""

        session = self.spawn()
        try:
            yield session
        finally:
            session.close()

    def report_for(self, session: L4WorkerSession) -> L4WorkerIsolationReport:
        """Build the isolation report for one open session."""

        identity = payload_sha256(
            {
                "worker_id": self._worker_id,
                "session_id": session.session_id,
                "execution_mode": self._boundary.execution_mode,
                "actuator_handles": [],
                "boundary": self._boundary.descriptor(),
            }
        )
        return L4WorkerIsolationReport(
            worker_id=self._worker_id,
            session_id=session.session_id,
            opened_at_ms=session.opened_at_ms,
            execution_mode=self._boundary.execution_mode,
            has_live_actuator=self._boundary.has_live_actuator,
            actuator_handles=(),
            denied_capabilities=self._boundary.denied_capabilities,
            identity_sha256=identity,
            process_id=session.attestation.process_id,
            attestation=session.attestation,
        )

    def _fingerprint_live_state(self) -> str | None:
        if self._live_state is None:
            return None
        return _state_fingerprint(self._live_state())

    def _close_session(self, session: L4WorkerSession) -> None:
        if self._session is not session:  # pragma: no cover - defensive
            raise L4IsolationError("closing a session this worker does not own")
        if session._baseline_fingerprint is not None:
            current = self._fingerprint_live_state()
            if current != session._baseline_fingerprint:
                raise L4LiveStateMutationError(
                    "closing an L4 session changed live L0-L2 operator state"
                )
        self._closes += 1
        if self._session is session:
            self._session = None


@dataclass
class L4ShellIsolation:
    """Prove that opening/closing the L4 secondary window leaves L0-L2 untouched.

    ``live_state`` must return a JSON-shaped snapshot of the live operator state
    the caller cares about (depth, selected step, pause flag, pending approval,
    …). The snapshot is hashed on open and re-hashed on close; a difference fails
    closed with the exact JSON diff, so a UI integration cannot silently reset
    the operator.
    """

    live_state: LiveStateProvider
    opens: int = field(default=0, init=False)
    closes: int = field(default=0, init=False)
    _fingerprints: list[str] = field(default_factory=list, init=False, repr=False)

    @contextmanager
    def open_shell(self) -> Iterator[str]:
        """Open the isolated shell; yields its fingerprint and verifies on close."""

        before_state = dict(self.live_state())
        before = _state_fingerprint(before_state)
        self._fingerprints.append(before)
        self.opens += 1
        try:
            yield before
        finally:
            after_state = dict(self.live_state())
            after = _state_fingerprint(after_state)
            self.closes += 1
            if after != before:
                diff = json_diff(before_state, after_state)
                raise L4LiveStateMutationError(
                    "the L4 shell changed live L0-L2 operator state: "
                    f"{json.dumps(diff, sort_keys=True)[:500]}"
                )


# --------------------------------------------------------------------- plugins


class WorkbenchId(StrEnum):
    """The five L4 workbench tabs; every one is registrable by its owner."""

    LLM = "llm"
    AGENT = "agent"
    REASONING = "reasoning"
    RSI = "rsi"
    COMPARE = "compare"


WORKBENCH_TAB_ORDER: tuple[WorkbenchId, ...] = (
    WorkbenchId.LLM,
    WorkbenchId.AGENT,
    WorkbenchId.REASONING,
    WorkbenchId.RSI,
    WorkbenchId.COMPARE,
)
"""Deterministic tab order shared with the Swift registry."""

WORKBENCH_OWNING_TICKET: Mapping[WorkbenchId, str] = {
    WorkbenchId.LLM: "M7",
    WorkbenchId.AGENT: "M5·1",
    WorkbenchId.REASONING: "M6",
    WorkbenchId.RSI: "M9",
    WorkbenchId.COMPARE: "M5·4",
}
"""The ticket that registers each tab; used only to explain unavailability."""

WORKBENCH_UNAVAILABLE_NOTICE: Mapping[WorkbenchId, str] = {
    WorkbenchId.LLM: (
        "The LLM workbench arrives with M7 (model internals and logit tools). "
        "Nothing is rendered until its owning ticket registers a view."
    ),
    WorkbenchId.AGENT: "The Agent workbench registers itself with M5·1.",
    WorkbenchId.REASONING: (
        "The Reasoning workbench arrives with M6. "
        "Nothing is rendered until its owning ticket registers a view."
    ),
    WorkbenchId.RSI: (
        "The RSI Studio arrives with M9. "
        "Nothing is rendered until its owning ticket registers a view."
    ),
    WorkbenchId.COMPARE: (
        "The Compare surface arrives with M5·4. "
        "Nothing is rendered until its owning ticket registers a view."
    ),
}


@dataclass(frozen=True)
class WorkbenchPlugin:
    """One registered workbench provider (metadata plus an opaque view factory)."""

    workbench_id: WorkbenchId
    display_name: str
    owning_ticket: str
    view_factory: Callable[[], object] | None = None
    isolated: Literal[True] = True


@dataclass(frozen=True)
class WorkbenchAvailability:
    """Honest availability answer for one L4 tab."""

    workbench_id: WorkbenchId
    available: bool
    owning_ticket: str
    notice: str


@dataclass(frozen=True)
class AgentSubviewAvailability:
    """Honest availability answer for one Agent Workbench subview."""

    subview: AgentSubview
    available: bool
    owning_ticket: str
    notice: str


class WorkbenchPluginRegistry:
    """Frozen registration seam for the five L4 tabs.

    M5·1 registers the Agent workbench only. M6/M7/M9/M5·4 register their own
    tab later through :meth:`register`; until then :meth:`availability` returns an
    explicit notice. The registry can be frozen once the app finishes composing
    its workbenches; post-freeze registration fails closed.
    """

    def __init__(self, *, api_version: str = L4_ISOLATION_API_VERSION) -> None:
        self._api_version = api_version
        self._plugins: dict[WorkbenchId, WorkbenchPlugin] = {}
        self._frozen = False

    @property
    def api_version(self) -> str:
        """Frozen API version consumers may assert against."""

        return self._api_version

    @property
    def is_frozen(self) -> bool:
        """Whether registration is closed."""

        return self._frozen

    def register(self, plugin: WorkbenchPlugin) -> WorkbenchPlugin:
        """Register one workbench. Duplicate ids and a frozen registry fail closed."""

        if self._frozen:
            raise WorkbenchRegistrationError(
                "the L4 workbench registry is frozen; register before freeze()"
            )
        if plugin.workbench_id in self._plugins:
            raise WorkbenchRegistrationError(
                f"workbench {plugin.workbench_id.value!r} is already registered"
            )
        if plugin.workbench_id not in WORKBENCH_TAB_ORDER:
            raise WorkbenchRegistrationError(
                f"unknown workbench {plugin.workbench_id.value!r}"
            )
        if not plugin.display_name or not plugin.owning_ticket:
            raise WorkbenchRegistrationError(
                "a workbench plugin needs a display name and owning ticket"
            )
        self._plugins[plugin.workbench_id] = plugin
        return plugin

    def freeze(self) -> None:
        """Close registration for the rest of the process."""

        self._frozen = True

    def plugin(self, workbench_id: WorkbenchId) -> WorkbenchPlugin:
        """Return a registered plugin or raise an honest unavailable error."""

        plugin = self._plugins.get(workbench_id)
        if plugin is None:
            raise WorkbenchUnavailableError(WORKBENCH_UNAVAILABLE_NOTICE[workbench_id])
        return plugin

    def availability(self, workbench_id: WorkbenchId) -> WorkbenchAvailability:
        """Explicit availability for one tab, never a silent empty view."""

        plugin = self._plugins.get(workbench_id)
        return WorkbenchAvailability(
            workbench_id=workbench_id,
            available=plugin is not None,
            owning_ticket=WORKBENCH_OWNING_TICKET[workbench_id],
            notice=(
                WORKBENCH_UNAVAILABLE_NOTICE[workbench_id]
                if plugin is None
                else f"{plugin.display_name} is registered by {plugin.owning_ticket}."
            ),
        )

    def available_ids(self) -> tuple[WorkbenchId, ...]:
        """Registered tab ids in deterministic tab order."""

        return tuple(tab for tab in WORKBENCH_TAB_ORDER if tab in self._plugins)

    def registered_plugins(self) -> tuple[WorkbenchPlugin, ...]:
        """Registered plugins in deterministic tab order."""

        return tuple(self._plugins[tab] for tab in self.available_ids())


class AgentSubview(StrEnum):
    """The Agent Workbench's internal subviews, including M5·2's memory editor."""

    STEP_GRAPH = "step_graph"
    GROUNDING_LAB = "grounding_lab"
    SCHEMA_EDITOR = "schema_editor"
    CONTEXT_PATCH = "context_patch"
    MEMORY = "memory"


AGENT_SUBVIEW_ORDER: tuple[AgentSubview, ...] = (
    AgentSubview.STEP_GRAPH,
    AgentSubview.GROUNDING_LAB,
    AgentSubview.SCHEMA_EDITOR,
    AgentSubview.CONTEXT_PATCH,
    AgentSubview.MEMORY,
)
"""Deterministic subview order shared with the Swift subview registry."""

AGENT_SUBVIEW_OWNING_TICKET: Mapping[AgentSubview, str] = {
    AgentSubview.STEP_GRAPH: "M5·1",
    AgentSubview.GROUNDING_LAB: "M5·1",
    AgentSubview.SCHEMA_EDITOR: "M5·1",
    AgentSubview.CONTEXT_PATCH: "M5·1",
    AgentSubview.MEMORY: "M5·2",
}

AGENT_SUBVIEW_UNAVAILABLE_NOTICE: Mapping[AgentSubview, str] = {
    AgentSubview.STEP_GRAPH: "The step-graph and hook lab register with M5·1.",
    AgentSubview.GROUNDING_LAB: "The perception and grounding lab registers with M5·1.",
    AgentSubview.SCHEMA_EDITOR: "The action schema editor registers with M5·1.",
    AgentSubview.CONTEXT_PATCH: "Context patching and branching register with M5·1.",
    AgentSubview.MEMORY: (
        "The memory and procedures editor arrives with M5·2. "
        "This seat stays unavailable until M5·2 registers MemoryView; "
        "no placeholder memory data is shown."
    ),
}


@dataclass(frozen=True)
class AgentSubviewRegistration:
    """One Agent subview provider."""

    subview: AgentSubview
    display_name: str
    owning_ticket: str
    view_factory: Callable[[], object] | None = None


class L4AgentSubviewRegistry:
    """Frozen registration seam for the Agent Workbench subviews.

    M5·1 registers step graph, grounding lab, schema editor and context patching.
    M5·2 registers :attr:`AgentSubview.MEMORY` with its own ``MemoryView``; until
    then the seat renders :data:`AGENT_SUBVIEW_UNAVAILABLE_NOTICE`.
    """

    def __init__(self, *, api_version: str = L4_ISOLATION_API_VERSION) -> None:
        self._api_version = api_version
        self._registrations: dict[AgentSubview, AgentSubviewRegistration] = {}
        self._frozen = False

    @property
    def api_version(self) -> str:
        """Frozen API version consumers may assert against."""

        return self._api_version

    @property
    def is_frozen(self) -> bool:
        """Whether registration is closed."""

        return self._frozen

    def register(self, registration: AgentSubviewRegistration) -> AgentSubviewRegistration:
        """Register one subview; duplicates and post-freeze calls fail closed."""

        if self._frozen:
            raise WorkbenchRegistrationError(
                "the Agent subview registry is frozen; register before freeze()"
            )
        if registration.subview in self._registrations:
            raise WorkbenchRegistrationError(
                f"Agent subview {registration.subview.value!r} is already registered"
            )
        if registration.subview not in AGENT_SUBVIEW_ORDER:
            raise WorkbenchRegistrationError(
                f"unknown Agent subview {registration.subview.value!r}"
            )
        if not registration.display_name or not registration.owning_ticket:
            raise WorkbenchRegistrationError(
                "an Agent subview needs a display name and owning ticket"
            )
        self._registrations[registration.subview] = registration
        return registration

    def freeze(self) -> None:
        """Close registration for the rest of the process."""

        self._frozen = True

    def registration(self, subview: AgentSubview) -> AgentSubviewRegistration:
        """Return a registered subview or raise an honest unavailable error."""

        registration = self._registrations.get(subview)
        if registration is None:
            raise WorkbenchUnavailableError(
                AGENT_SUBVIEW_UNAVAILABLE_NOTICE[subview]
            )
        return registration

    def availability(self, subview: AgentSubview) -> AgentSubviewAvailability:
        """Explicit availability for one Agent subview."""

        registration = self._registrations.get(subview)
        return AgentSubviewAvailability(
            subview=subview,
            available=registration is not None,
            owning_ticket=AGENT_SUBVIEW_OWNING_TICKET[subview],
            notice=(
                AGENT_SUBVIEW_UNAVAILABLE_NOTICE[subview]
                if registration is None
                else (
                    f"{registration.display_name} is registered by "
                    f"{registration.owning_ticket}."
                )
            ),
        )

    def registered_subviews(self) -> tuple[AgentSubview, ...]:
        """Registered subviews in deterministic order."""

        return tuple(
            subview
            for subview in AGENT_SUBVIEW_ORDER
            if subview in self._registrations
        )


def register_agent_workbench(
    registry: WorkbenchPluginRegistry,
    *,
    view_factory: Callable[[], object] | None = None,
) -> WorkbenchPlugin:
    """Register the M5·1 Agent workbench tab (the only tab M5·1 owns)."""

    return registry.register(
        WorkbenchPlugin(
            workbench_id=WorkbenchId.AGENT,
            display_name="Agent Workbench",
            owning_ticket="M5·1",
            view_factory=view_factory,
        )
    )


def register_agent_core_subviews(
    registry: L4AgentSubviewRegistry,
) -> tuple[AgentSubviewRegistration, ...]:
    """Register the four Agent subviews M5·1 owns; leave the memory seat to M5·2."""

    registrations = (
        AgentSubviewRegistration(
            subview=AgentSubview.STEP_GRAPH,
            display_name="Step Graph & Hooks",
            owning_ticket="M5·1",
        ),
        AgentSubviewRegistration(
            subview=AgentSubview.GROUNDING_LAB,
            display_name="Grounding Lab",
            owning_ticket="M5·1",
        ),
        AgentSubviewRegistration(
            subview=AgentSubview.SCHEMA_EDITOR,
            display_name="Action Schema",
            owning_ticket="M5·1",
        ),
        AgentSubviewRegistration(
            subview=AgentSubview.CONTEXT_PATCH,
            display_name="Context & Step Patching",
            owning_ticket="M5·1",
        ),
    )
    for registration in registrations:
        registry.register(registration)
    return registrations


def default_workbench_registry() -> WorkbenchPluginRegistry:
    """Registry with only the M5·1 Agent tab registered."""

    registry = WorkbenchPluginRegistry()
    register_agent_workbench(registry)
    return registry


def default_agent_subview_registry() -> L4AgentSubviewRegistry:
    """Agent subview registry with the four M5·1 seats; memory stays unclaimed."""

    registry = L4AgentSubviewRegistry()
    register_agent_core_subviews(registry)
    return registry


def isolation_fingerprint(report: L4WorkerIsolationReport) -> str:
    """Stable digest of an isolation report, for trace assertions."""

    return hashlib.sha256(
        json.dumps(report.descriptor(), sort_keys=True).encode("utf-8")
    ).hexdigest()


__all__ = [
    "AGENT_SUBVIEW_ORDER",
    "AGENT_SUBVIEW_OWNING_TICKET",
    "AGENT_SUBVIEW_UNAVAILABLE_NOTICE",
    "DENIED_L4_CAPABILITIES",
    "L4_EXECUTION_MODE",
    "L4_ISOLATION_API_VERSION",
    "L4_ISOLATION_BADGE",
    "NATIVE_BRIDGE_MODULES",
    "PURE_L4_ACTIONS",
    "WORKBENCH_OWNING_TICKET",
    "WORKBENCH_TAB_ORDER",
    "WORKBENCH_UNAVAILABLE_NOTICE",
    "AgentSubview",
    "AgentSubviewAvailability",
    "AgentSubviewRegistration",
    "BaselineMutationError",
    "L4ActuationForbiddenError",
    "L4AgentSubviewRegistry",
    "L4CapabilityBoundary",
    "L4CapabilityViolation",
    "L4IsolatedWorker",
    "L4IsolationError",
    "L4LiveStateMutationError",
    "L4ProcessCapabilityAttestation",
    "L4ProcessContaminationError",
    "L4ShellIsolation",
    "L4WorkerIsolationReport",
    "L4WorkerSession",
    "LiveStateProvider",
    "WorkbenchAvailability",
    "WorkbenchId",
    "WorkbenchPlugin",
    "WorkbenchPluginRegistry",
    "WorkbenchRegistrationError",
    "WorkbenchUnavailableError",
    "default_agent_subview_registry",
    "default_workbench_registry",
    "isolation_fingerprint",
    "register_agent_core_subviews",
    "register_agent_workbench",
]
