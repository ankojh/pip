"""Capability-restricted L4 runtime and frozen plugin registry (M5·1)."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest

from pip_workbenches.agent.isolation import (
    AGENT_SUBVIEW_ORDER,
    DENIED_L4_CAPABILITIES,
    L4_EXECUTION_MODE,
    L4_ISOLATION_BADGE,
    WORKBENCH_TAB_ORDER,
    AgentSubview,
    AgentSubviewRegistration,
    L4ActuationForbiddenError,
    L4AgentSubviewRegistry,
    L4CapabilityBoundary,
    L4CapabilityViolation,
    L4IsolatedWorker,
    L4IsolationError,
    L4LiveStateMutationError,
    L4ProcessContaminationError,
    L4ShellIsolation,
    WorkbenchId,
    WorkbenchPlugin,
    WorkbenchPluginRegistry,
    WorkbenchRegistrationError,
    WorkbenchUnavailableError,
    default_agent_subview_registry,
    default_workbench_registry,
    register_agent_workbench,
)


def test_capability_boundary_holds_no_actuator_and_rejects_dispatch() -> None:
    boundary = L4CapabilityBoundary.zero_live_input()
    assert boundary.execution_mode == L4_EXECUTION_MODE == "predict_only_isolated"
    assert boundary.has_live_actuator is False
    assert boundary.native_handles == ()
    assert "cg_event_post" in DENIED_L4_CAPABILITIES
    assert "observe_frozen_capture" in boundary.allowed_actions
    descriptor = boundary.descriptor()
    assert descriptor["badge"] == L4_ISOLATION_BADGE == "Isolated · Zero Live Desktop Input"
    assert descriptor["has_live_actuator"] is False
    assert descriptor["denied_capabilities"] == list(DENIED_L4_CAPABILITIES)
    boundary.assert_no_live_handle()
    with pytest.raises(L4ActuationForbiddenError):
        boundary.reject_desktop_dispatch("click")
    with pytest.raises(L4CapabilityViolation):
        boundary.require_pure_action("click_desktop")
    assert boundary.require_pure_action("predict_only") == "predict_only"


def test_isolated_worker_exposes_zero_handles_and_denies_every_dispatch() -> None:
    worker = L4IsolatedWorker(worker_id="agent-workbench")
    assert worker.has_live_actuator is False
    assert worker.execution_mode == "predict_only_isolated"
    assert worker.actuator_handles() == ()
    with pytest.raises(L4ActuationForbiddenError):
        worker.dispatch_desktop_action("click")
    with pytest.raises(L4ActuationForbiddenError):
        worker.require_live_actuator()
    assert worker.denied_dispatch_attempts == 2
    with worker.isolated_session() as session:
        report = session.report
        assert report.worker_id == "agent-workbench"
        assert report.execution_mode == "predict_only_isolated"
        assert report.has_live_actuator is False
        assert report.actuator_handles == ()
        assert report.badge == L4_ISOLATION_BADGE
        assert report.process_id == os.getpid()
        assert report.attestation.isolated is True
        assert report.attestation.native_handle_count == 0
        assert report.attestation.native_bridge_modules_loaded == ()
        payload = report.descriptor()
        assert payload["has_live_actuator"] is False
        assert payload["denied_capabilities"] == list(DENIED_L4_CAPABILITIES)
        assert payload["process_id"] == os.getpid()
        attestation = payload["attestation"]
        assert isinstance(attestation, dict)
        assert attestation["isolated"] is True
    assert worker.opens == 1
    assert worker.closes == 1
    assert worker.session is None
    # A closing report is a fresh deterministic identity for the session.
    with worker.isolated_session() as second:
        assert second.report.identity_sha256 != report.identity_sha256


def test_worker_refuses_to_open_twice_and_detects_live_state_mutation() -> None:
    live_state: dict[str, Any] = {"depth": "L2", "selected_step": "step-0001", "paused": True}
    worker = L4IsolatedWorker(live_state=lambda: dict(live_state))
    session = worker.spawn()
    with pytest.raises(L4IsolationError):
        worker.spawn()
    session.close()
    assert worker.closes == 1

    mutated_worker = L4IsolatedWorker(live_state=lambda: dict(live_state))
    mutated_session = mutated_worker.spawn()
    live_state["paused"] = False
    with pytest.raises(L4LiveStateMutationError):
        mutated_session.close()
    # The failed close leaves the session open rather than claiming a clean exit.
    assert mutated_session.closed is False


def test_process_attestation_refuses_loaded_native_bridge_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = L4IsolatedWorker(worker_id="agent-workbench")
    assert worker.attest_process().isolated is True
    monkeypatch.setitem(sys.modules, "AppKit", types.ModuleType("AppKit"))
    with pytest.raises(L4ProcessContaminationError):
        worker.attest_process()
    with pytest.raises(L4ProcessContaminationError):
        worker.spawn()


def test_worker_spawn_raises_when_live_state_changed_during_close() -> None:
    state = {"depth": "L2", "selected_step": "step-0001", "paused": True}
    worker = L4IsolatedWorker(live_state=lambda: dict(state))
    session = worker.spawn()
    state["depth"] = "L0"
    with pytest.raises(L4LiveStateMutationError):
        session.close()
    assert session.closed is False


def test_shell_isolation_asserts_l0_l2_untouched_on_open_and_close() -> None:
    live: dict[str, Any] = {
        "depth": "L2",
        "selected_step": "step-0004",
        "is_paused": True,
        "approval": None,
    }
    isolation = L4ShellIsolation(live_state=lambda: dict(live))
    with isolation.open_shell() as fingerprint:
        assert len(fingerprint) == 64
        assert live["depth"] == "L2"
    assert isolation.opens == 1
    assert isolation.closes == 1

    with pytest.raises(L4LiveStateMutationError), isolation.open_shell():
        live["depth"] = "L0"
    assert isolation.opens == 2
    assert isolation.closes == 2


def test_workbench_registry_registers_agent_only_until_owner_registers() -> None:
    registry = default_workbench_registry()
    assert WORKBENCH_TAB_ORDER == (
        WorkbenchId.LLM,
        WorkbenchId.AGENT,
        WorkbenchId.REASONING,
        WorkbenchId.RSI,
        WorkbenchId.COMPARE,
    )
    assert registry.available_ids() == (WorkbenchId.AGENT,)
    agent = registry.plugin(WorkbenchId.AGENT)
    assert agent.display_name == "Agent Workbench"
    assert agent.owning_ticket == "M5·1"
    assert agent.isolated is True

    for tab, owner in (
        (WorkbenchId.LLM, "M7"),
        (WorkbenchId.REASONING, "M6"),
        (WorkbenchId.RSI, "M9"),
        (WorkbenchId.COMPARE, "M5·4"),
    ):
        availability = registry.availability(tab)
        assert availability.available is False
        assert availability.owning_ticket == owner
        assert "Nothing is rendered until its owning ticket registers a view" in (
            availability.notice
        )
        with pytest.raises(WorkbenchUnavailableError):
            registry.plugin(tab)

    with pytest.raises(WorkbenchRegistrationError):
        register_agent_workbench(registry)

    plugin = registry.register(
        WorkbenchPlugin(
            workbench_id=WorkbenchId.REASONING,
            display_name="Reasoning Workbench",
            owning_ticket="M6",
        )
    )
    assert registry.available_ids() == (WorkbenchId.AGENT, WorkbenchId.REASONING)
    assert registry.availability(WorkbenchId.REASONING).available is True
    assert plugin.workbench_id is WorkbenchId.REASONING

    registry.freeze()
    assert registry.is_frozen is True
    with pytest.raises(WorkbenchRegistrationError):
        registry.register(
            WorkbenchPlugin(
                workbench_id=WorkbenchId.LLM,
                display_name="LLM Workbench",
                owning_ticket="M7",
            )
        )


def test_agent_subview_registry_leaves_memory_seat_for_m52() -> None:
    registry = default_agent_subview_registry()
    assert AGENT_SUBVIEW_ORDER == (
        AgentSubview.STEP_GRAPH,
        AgentSubview.GROUNDING_LAB,
        AgentSubview.SCHEMA_EDITOR,
        AgentSubview.CONTEXT_PATCH,
        AgentSubview.MEMORY,
    )
    assert registry.registered_subviews() == (
        AgentSubview.STEP_GRAPH,
        AgentSubview.GROUNDING_LAB,
        AgentSubview.SCHEMA_EDITOR,
        AgentSubview.CONTEXT_PATCH,
    )
    memory = registry.availability(AgentSubview.MEMORY)
    assert memory.available is False
    assert memory.owning_ticket == "M5·2"
    assert "M5·2 registers MemoryView" in memory.notice
    with pytest.raises(WorkbenchUnavailableError) as excinfo:
        registry.registration(AgentSubview.MEMORY)
    assert "no placeholder memory data" in str(excinfo.value)

    # M5·2 plugs its own MemoryView in through the same frozen API.
    memory_view_calls: list[str] = []
    registry.register(
        AgentSubviewRegistration(
            subview=AgentSubview.MEMORY,
            display_name="Memory & Procedures",
            owning_ticket="M5·2",
            view_factory=lambda: memory_view_calls.append("view") or "MemoryView",
        )
    )
    assert registry.availability(AgentSubview.MEMORY).available is True
    assert registry.registration(AgentSubview.MEMORY).owning_ticket == "M5·2"
    provider = registry.registration(AgentSubview.MEMORY).view_factory
    assert provider is not None
    assert provider() == "MemoryView"
    assert memory_view_calls == ["view"]
    with pytest.raises(WorkbenchRegistrationError):
        registry.register(
            AgentSubviewRegistration(
                subview=AgentSubview.MEMORY,
                display_name="Duplicate memory",
                owning_ticket="M5·2",
            )
        )


def test_registries_freeze_closed() -> None:
    registry = L4AgentSubviewRegistry()
    registry.freeze()
    with pytest.raises(WorkbenchRegistrationError):
        registry.register(
            AgentSubviewRegistration(
                subview=AgentSubview.STEP_GRAPH,
                display_name="Late",
                owning_ticket="M5·1",
            )
        )
    empty = WorkbenchPluginRegistry()
    assert empty.available_ids() == ()
    assert empty.api_version
