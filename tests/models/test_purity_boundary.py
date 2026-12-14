"""Static proof that the model contract holds no desktop actuator.

PLAN §04 requires predictors/reasoners to accept frozen inputs and return typed
proposals *without* references to desktop input devices. This test parses the model
package, inspects its import graph in a fresh interpreter, and asserts the adapter
surface contains no effect-performing operation.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from pip_core.models.contracts import ModelAdapter

FORBIDDEN_MODULE_PREFIXES = (
    "pip_core.ipc",
    "subprocess",
    "ctypes",
    "pyautogui",
    "pynput",
    "AppKit",
    "Quartz",
    "CoreGraphics",
    "objc",
    "pynput.keyboard",
    "pynput.mouse",
)

EXPECTED_ADAPTER_METHODS = {
    "identity",
    "capabilities_claim",
    "preflight",
    "generate",
    "kv_cache_stats",
    "list_activation_layers",
    "close",
}

EXPECTED_ABSTRACT_METHODS = {
    "identity",
    "capabilities_claim",
    "preflight",
    "generate",
}


def model_sources() -> list[Path]:
    engine_root = Path(__file__).resolve().parents[2] / "engine" / "pip_core" / "models"
    return sorted(path for path in engine_root.rglob("*.py"))


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_no_model_module_imports_a_desktop_actuator() -> None:
    sources = model_sources()
    assert sources, "the models package must contain modules"
    violations: list[str] = []
    for path in sources:
        for module in imported_modules(path):
            if any(
                module == prefix or module.startswith(prefix + ".")
                for prefix in FORBIDDEN_MODULE_PREFIXES
            ):
                violations.append(f"{path.name}: {module}")
    assert violations == [], f"model modules import actuator code: {violations}"


def test_model_sources_never_construct_a_dispatch_intent() -> None:
    for path in model_sources():
        text = path.read_text(encoding="utf-8")
        assert "DispatchIntent" not in text, (
            f"{path.name} references a dispatch intent; prediction must not own effects"
        )
        assert "post_event" not in text
        assert "CGEvent" not in text


def test_fresh_import_graph_excludes_ipc_and_evaluator(
    repository_root: Path,
) -> None:
    engine = repository_root / "engine"
    script = (
        "import sys\n"
        "import pip_core.models\n"
        "import pip_core.perception\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.startswith('pip_core.ipc')\n"
        "    or name == 'pip_eval'\n"
        "    or name.startswith('pip_eval.')\n"
        ")\n"
        "print(','.join(forbidden))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env={"PYTHONPATH": str(engine)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "", (
        "the model/perception import graph pulled in IPC or the evaluator: "
        f"{completed.stdout.strip()}"
    )


def test_adapter_surface_has_no_effect_operation() -> None:
    assert ModelAdapter.__abstractmethods__ == EXPECTED_ABSTRACT_METHODS
    public = {
        name
        for name in dir(ModelAdapter)
        if not name.startswith("_")
    }
    forbidden = {
        "dispatch",
        "actuate",
        "click",
        "type_text",
        "press_key",
        "move_mouse",
        "post_event",
        "perform",
    }
    assert public & forbidden == set()
    assert public == EXPECTED_ADAPTER_METHODS
