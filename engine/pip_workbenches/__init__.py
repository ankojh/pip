"""Opt-in L4 side-tool workbenches.

M5·1 lands the isolated Agent Workbench runtime in :mod:`pip_workbenches.agent`.
Later tickets register their own workbench modules against the frozen plugin
registries (`WorkbenchPluginRegistry`, `L4AgentSubviewRegistry`) rather than
editing an existing consumer.

Import the concrete workbench package directly, e.g. ``pip_workbenches.agent``;
keeping this namespace light means a UI that only composes registries never pays
for Pillow or a store import.
"""

from __future__ import annotations

__all__: list[str] = ["agent"]
