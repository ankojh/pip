"""Public versioned lesson plugin registry (M5·4).

Family workbench tickets (M6 reasoning, M7 LLM internals/weights/decoder, M8
training) register executable lessons through :func:`register_lesson` or an
injected :class:`LessonRegistry` at runtime/import time without editing any
M5·4 file. Built-in M5·4 lessons register in the shared registry lazily.
"""

from __future__ import annotations

import threading
from typing import Any, Final

from pip_workbenches.compare.lesson_plugin import (
    LessonExecution,
    LessonFamily,
    LessonNotRegisteredError,
    LessonPlugin,
    LessonPluginSpec,
    LessonRegistrationError,
    LessonRunContext,
)

REGISTRY_API_VERSION: Final = "m5.4.lesson-registry.v1"


class LessonRegistry:
    """Thread-safe registry of executable :class:`LessonPlugin` instances."""

    def __init__(self, *, api_version: str = REGISTRY_API_VERSION) -> None:
        self._api_version = api_version
        self._plugins: dict[str, LessonPlugin] = {}
        self._lock = threading.RLock()

    @property
    def api_version(self) -> str:
        """Frozen registration API version."""

        return self._api_version

    def register(self, plugin: LessonPlugin) -> LessonPlugin:
        """Register one executable lesson plugin; duplicate ids fail closed."""

        spec = getattr(plugin, "spec", None)
        if not isinstance(spec, LessonPluginSpec):
            raise LessonRegistrationError(
                "a lesson plugin must expose a versioned LessonPluginSpec as .spec"
            )
        run = getattr(plugin, "run", None)
        if not callable(run):
            raise LessonRegistrationError("a lesson plugin must implement run(context)")
        with self._lock:
            if spec.lesson_id in self._plugins:
                raise LessonRegistrationError(
                    f"lesson {spec.lesson_id!r} is already registered"
                )
            self._plugins[spec.lesson_id] = plugin
        return plugin

    def list_lessons(
        self, family: LessonFamily | str | None = None
    ) -> tuple[LessonPluginSpec, ...]:
        """List registered lesson specs, optionally filtered by family."""

        resolved_family: LessonFamily | None = None
        if family is not None:
            if isinstance(family, LessonFamily):
                resolved_family = family
            else:
                try:
                    resolved_family = LessonFamily(str(family))
                except ValueError as exc:
                    raise LessonRegistrationError(
                        f"unknown lesson family {family!r}"
                    ) from exc
        with self._lock:
            specs = [
                plugin.spec
                for plugin in self._plugins.values()
                if resolved_family is None or plugin.spec.family is resolved_family
            ]
        return tuple(sorted(specs, key=lambda spec: spec.lesson_id))

    def get(self, lesson_id: str) -> LessonPlugin:
        """Return a registered plugin by id or raise an honest error."""

        with self._lock:
            plugin = self._plugins.get(lesson_id)
        if plugin is None:
            available = ", ".join(sorted(self._plugins)) or "none"
            raise LessonNotRegisteredError(
                f"lesson {lesson_id!r} is not registered; available: {available}"
            )
        return plugin

    def get_spec(self, lesson_id: str) -> LessonPluginSpec:
        """Return the registered plugin's spec by id."""

        return self.get(lesson_id).spec

    def run_lesson(
        self,
        lesson_id: str,
        context: LessonRunContext | None = None,
    ) -> LessonExecution:
        """Execute a registered lesson plugin and return its immutable result."""

        plugin = self.get(lesson_id)
        execution = plugin.run(context)
        if execution.lesson_id != lesson_id:
            raise LessonRegistrationError(
                f"lesson plugin {lesson_id!r} returned mismatched execution "
                f"for {execution.lesson_id!r}"
            )
        return execution

    def unregister(self, lesson_id: str) -> None:
        """Remove a lesson registration (mainly for isolated tests/composition)."""

        with self._lock:
            if lesson_id not in self._plugins:
                raise LessonNotRegisteredError(f"lesson {lesson_id!r} is not registered")
            del self._plugins[lesson_id]

    def __contains__(self, lesson_id: object) -> bool:
        if not isinstance(lesson_id, str):
            return False
        with self._lock:
            return lesson_id in self._plugins

    def __len__(self) -> int:
        with self._lock:
            return len(self._plugins)


def register_builtin_lessons(registry: LessonRegistry) -> tuple[LessonPluginSpec, ...]:
    """Register M5·4's built-in agent and memory lessons in ``registry``."""

    from pip_workbenches.compare.builtins import build_builtin_lessons

    registered: list[LessonPluginSpec] = []
    for plugin in build_builtin_lessons():
        registered.append(registry.register(plugin).spec)
    return tuple(registered)


def default_lesson_registry() -> LessonRegistry:
    """A fresh registry preloaded with the M5·4 built-in lessons."""

    registry = LessonRegistry()
    register_builtin_lessons(registry)
    return registry


_SHARED_REGISTRY: LessonRegistry | None = None
_SHARED_LOCK = threading.Lock()


def shared_lesson_registry() -> LessonRegistry:
    """Process-wide registry that M6/M7/M8 can add family lessons to."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        if _SHARED_REGISTRY is None:
            _SHARED_REGISTRY = default_lesson_registry()
        return _SHARED_REGISTRY


def register_lesson(plugin: LessonPlugin) -> LessonPlugin:
    """Public module-level registration API for family workbench tickets."""

    return shared_lesson_registry().register(plugin)


def list_lessons(
    family: LessonFamily | str | None = None,
) -> tuple[LessonPluginSpec, ...]:
    """List built-in and family-registered lesson specs."""

    return shared_lesson_registry().list_lessons(family=family)


def get_lesson(lesson_id: str) -> LessonPlugin:
    """Get one lesson plugin from the shared registry."""

    return shared_lesson_registry().get(lesson_id)


def run_lesson(
    lesson_id: str, context: LessonRunContext | None = None
) -> LessonExecution:
    """Run one registered lesson from the shared registry."""

    return shared_lesson_registry().run_lesson(lesson_id, context)


def register_compare_workbench(
    registry: Any,
    *,
    view_factory: Any = None,
) -> Any:
    """Register the M5·4 Compare tab through the frozen M5·1 workbench registry.

    M5·1 owns the shell/composition; this helper lets the composition root add
    the Compare seat without editing M5·1 or M5·4 files.
    """

    from pip_workbenches.agent.isolation import WorkbenchId, WorkbenchPlugin

    return registry.register(
        WorkbenchPlugin(
            workbench_id=WorkbenchId.COMPARE,
            display_name="Compare & Lessons",
            owning_ticket="M5·4",
            view_factory=view_factory,
        )
    )


def reset_shared_registry_for_tests() -> None:
    """Reset the process-wide registry (test isolation only)."""

    global _SHARED_REGISTRY
    with _SHARED_LOCK:
        _SHARED_REGISTRY = None


# For static type checkers that do not need dynamic builtins.
__all__: list[str] = [
    "REGISTRY_API_VERSION",
    "LessonRegistry",
    "default_lesson_registry",
    "get_lesson",
    "list_lessons",
    "register_builtin_lessons",
    "register_compare_workbench",
    "register_lesson",
    "reset_shared_registry_for_tests",
    "run_lesson",
    "shared_lesson_registry",
]


def _typing_guard(value: Any) -> Any:  # pragma: no cover - typing helper only
    return value
