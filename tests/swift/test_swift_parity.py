"""Python↔Swift schema parity checks.

Swift is unavailable on this Linux host, so `swift build && swift test` cannot run
here. Instead this suite parses the SwiftPM scaffold and proves that it mirrors the
Python contracts: identical wire keys for every record, identical enum raw values,
identical shared constants, and a golden decoder that names every manifest model.
The Swift target itself is exercised by `swift test` on macOS; see AGENTS.md.
"""

from __future__ import annotations

import json
import re
import types
from pathlib import Path
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel

import pip_core.schemas as schemas_module
from pip_core.ipc import envelope as envelope_module
from pip_core.ipc import messages as messages_module
from pip_core.ipc.control import MAX_EVENT_LOG
from pip_core.ipc.envelope import MessagePriority, MessageType
from pip_core.ipc.errors import ErrorCode
from pip_core.ipc.framing import MAX_FRAME_BYTES
from pip_core.ipc.messages import EventTopic
from pip_core.ipc.session import DEFAULT_HEARTBEAT_MS, MAX_TRACKED_REQUESTS
from pip_core.schemas import (
    MAX_COORDINATE,
    MAX_TEXT_PAYLOAD_CHARS,
    SCHEMA_VERSION,
    AbsentReason,
    ActionType,
    ConfigResetRule,
    ConfigStage,
    ConfigValueType,
    CoordinateSpace,
    DisclosureLevel,
    DispatchStatus,
    EffectScope,
    EventType,
    FocusState,
    HookMode,
    HookOutcome,
    HookProvenance,
    HookStage,
    OutcomeVerdict,
    PerceptionChannel,
    PolicyVerdict,
    ReasoningProvenance,
    TrustLabel,
    VerifierSignalType,
)
from pip_core.schemas.goldens import load_manifest, repo_root
from pip_core.schemas.hooks import (
    MAX_HOOK_MUTATION_BYTES,
    MAX_HOOK_PRIORITY,
    MAX_HOOK_TIMEOUT_MS,
    MIN_HOOK_PRIORITY,
)

SWIFT_SCHEMA_DIR = repo_root() / "app" / "PipApp" / "Schemas"
SWIFT_TEST_FILE = repo_root() / "app" / "Tests" / "PipSchemaTests" / "SchemaGoldenTests.swift"
GOLDEN_CATALOG_FILE = SWIFT_SCHEMA_DIR / "GoldenCatalog.swift"

PYTHON_ENUMS: dict[str, type] = {
    "AbsentReason": AbsentReason,
    "TrustLabel": TrustLabel,
    "ReasoningProvenance": ReasoningProvenance,
    "ActionType": ActionType,
    "PolicyVerdict": PolicyVerdict,
    "DispatchStatus": DispatchStatus,
    "OutcomeVerdict": OutcomeVerdict,
    "PerceptionChannel": PerceptionChannel,
    "CoordinateSpace": CoordinateSpace,
    "FocusState": FocusState,
    "VerifierSignalType": VerifierSignalType,
    "ConfigStage": ConfigStage,
    "DisclosureLevel": DisclosureLevel,
    "ConfigValueType": ConfigValueType,
    "ConfigResetRule": ConfigResetRule,
    "EffectScope": EffectScope,
    "EventType": EventType,
    "HookStage": HookStage,
    "HookMode": HookMode,
    "HookProvenance": HookProvenance,
    "HookOutcome": HookOutcome,
    "MessageType": MessageType,
    "MessagePriority": MessagePriority,
    "EventTopic": EventTopic,
    "ErrorCode": ErrorCode,
}

EXPECTED_CONSTANTS: dict[str, Any] = {
    "version": SCHEMA_VERSION,
    "maxCoordinate": MAX_COORDINATE,
    "maxTextPayloadChars": MAX_TEXT_PAYLOAD_CHARS,
    "maxHookTimeoutMS": MAX_HOOK_TIMEOUT_MS,
    "maxHookMutationBytes": MAX_HOOK_MUTATION_BYTES,
    "minHookPriority": MIN_HOOK_PRIORITY,
    "maxHookPriority": MAX_HOOK_PRIORITY,
    "maxFrameBytes": MAX_FRAME_BYTES,
    "defaultHeartbeatMS": DEFAULT_HEARTBEAT_MS,
    "maxTrackedRequests": MAX_TRACKED_REQUESTS,
    "maxEventLog": MAX_EVENT_LOG,
}


def _read_schema_source() -> str:
    assert SWIFT_SCHEMA_DIR.is_dir(), f"missing Swift schema directory {SWIFT_SCHEMA_DIR}"
    chunks = []
    for path in sorted(SWIFT_SCHEMA_DIR.rglob("*.swift")):
        chunks.append(path.read_text(encoding="utf-8"))
    assert chunks, "no Swift schema sources found"
    return "\n".join(chunks)


def _extract_block(source: str, open_brace: int) -> str:
    depth = 0
    for index in range(open_brace, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : index]
    raise AssertionError("unbalanced braces in Swift source")


def _parse_swift_structs(source: str) -> dict[str, dict[str, Any]]:
    structs: dict[str, dict[str, Any]] = {}
    pattern = re.compile(r"public struct (\w+): ([^\n{]+)\{")
    for match in pattern.finditer(source):
        header = match.group(2)
        if "StrictRecord" not in header:
            continue
        name = match.group(1)
        body = _extract_block(source, match.end() - 1)
        coding_index = body.find("enum CodingKeys")
        assert coding_index > 0, f"struct {name} must declare explicit CodingKeys"
        coding_declaration = body[coding_index : body.find("\n", coding_index)]
        assert "CaseIterable" in coding_declaration, (
            f"struct {name} CodingKeys must be CaseIterable for strict decoding"
        )
        properties: dict[str, str] = {}
        for line in body[:coding_index].splitlines():
            property_match = re.match(r"\s*public let (\w+): (.+?)\s*$", line)
            if property_match:
                properties[property_match.group(1)] = property_match.group(2)
        assert properties, f"struct {name} declares no public stored properties"

        coding_block = _extract_block(body, body.find("{", coding_index))
        swift_to_wire: dict[str, str] = {}
        for line in coding_block.splitlines():
            case_match = re.match(r"\s*case (.+?)\s*$", line)
            if case_match is None:
                continue
            declaration = case_match.group(1)
            if ' = "' in declaration:
                case_name, _, raw_value = declaration.partition(' = "')
                swift_to_wire[case_name.strip()] = raw_value.rstrip('"')
            else:
                # Swift allows `case minimum, maximum, unit` for rawless keys.
                for case_name in declaration.split(","):
                    swift_to_wire[case_name.strip()] = case_name.strip()
        assert set(properties) == set(swift_to_wire), (
            f"struct {name} properties and CodingKeys disagree: "
            f"{sorted(set(properties) ^ set(swift_to_wire))}"
        )
        wire_keys = list(swift_to_wire.values())
        assert len(wire_keys) == len(set(wire_keys)), f"struct {name} reuses a wire key"
        structs[name] = {
            "properties": properties,
            "wire": swift_to_wire,
        }
    assert structs, "no StrictRecord structs parsed from the Swift scaffold"
    return structs


def _parse_swift_enums(source: str) -> dict[str, set[str]]:
    enums: dict[str, set[str]] = {}
    pattern = re.compile(
        r"public enum (\w+): String, Codable, CaseIterable \{(.*?)\n\}", re.DOTALL
    )
    for match in pattern.finditer(source):
        name, body = match.group(1), match.group(2)
        raw_values = {
            raw_value or case_name
            for case_name, raw_value in re.findall(
                r'case (\w+)(?: = "([^"]+)")?', body
            )
        }
        assert raw_values, f"Swift enum {name} declares no cases"
        enums[name] = raw_values
    assert enums, "no Swift enums parsed"
    return enums


def _parse_swift_constants(source: str) -> dict[str, Any]:
    match = re.search(r"public enum SchemaV1 \{(.*?)\n\}", source, re.DOTALL)
    assert match is not None, "missing SchemaV1 constants enum"
    body = match.group(1)
    constants: dict[str, Any] = {}
    for name, raw_value in re.findall(
        r"public static let (\w+) = (\"[^\"]*\"|-?[\d_]+(?:\.\d+)?)", body
    ):
        if raw_value.startswith('"'):
            constants[name] = raw_value.strip('"')
        else:
            numeric = raw_value.replace("_", "")
            constants[name] = float(numeric) if "." in numeric else int(numeric)
    return constants


def _mentions_absent(annotation: Any) -> bool:
    from pip_core.schemas.common import AbsentField

    if annotation is AbsentField:
        return True
    # Pydantic materializes `AbsentField[str]` as a concrete subclass rather than a
    # parameterized alias, so inspect the class as well as a generic origin.
    if isinstance(annotation, type) and issubclass(annotation, AbsentField):
        return True
    return get_origin(annotation) is AbsentField


def _python_field_category(annotation: Any) -> str:
    origin = get_origin(annotation)
    if origin is Annotated:
        return _python_field_category(get_args(annotation)[0])
    if origin in (Union, types.UnionType):
        arguments = get_args(annotation)
        if any(_mentions_absent(argument) for argument in arguments):
            return "absent"
        non_none = [argument for argument in arguments if argument is not type(None)]
        if type(None) in arguments and len(non_none) == 1:
            return "optional"
        return "plain"
    if _mentions_absent(annotation):
        return "absent"
    return "plain"


def _swift_field_category(type_name: str) -> str:
    stripped = type_name.strip()
    if stripped.startswith("MaybeAbsent<") or stripped in {
        "AbsentString",
        "AbsentInt",
        "AbsentFloat",
        "AbsentBool",
    }:
        return "absent"
    if stripped.endswith("?"):
        return "optional"
    return "plain"


def _python_models() -> dict[str, type[BaseModel]]:
    models: dict[str, type[BaseModel]] = {}
    for module in (schemas_module, envelope_module, messages_module):
        for name in getattr(module, "__all__", ()):
            candidate = getattr(module, name, None)
            if (
                isinstance(candidate, type)
                and issubclass(candidate, BaseModel)
                and candidate is not schemas_module.StrictModel
            ):
                models[name] = candidate
    assert models, "no Python models discovered"
    return models


def test_every_python_model_has_a_swift_record_with_identical_wire_keys() -> None:
    structs = _parse_swift_structs(_read_schema_source())
    python_models = _python_models()

    missing = sorted(set(python_models) - set(structs))
    unexpected = sorted(set(structs) - set(python_models))
    assert not missing, f"Swift scaffold is missing records: {missing}"
    assert not unexpected, f"Swift scaffold declares unknown records: {unexpected}"

    for name, model in sorted(python_models.items()):
        swift = structs[name]
        python_keys = set(model.model_fields)
        swift_keys = set(swift["wire"].values())
        assert python_keys == swift_keys, (
            f"{name} wire keys differ: python-only={sorted(python_keys - swift_keys)} "
            f"swift-only={sorted(swift_keys - python_keys)}"
        )
        for field_name, field in model.model_fields.items():
            swift_property = next(
                swift_name
                for swift_name, wire in swift["wire"].items()
                if wire == field_name
            )
            python_category = _python_field_category(field.annotation)
            swift_category = _swift_field_category(swift["properties"][swift_property])
            assert python_category == swift_category, (
                f"{name}.{field_name}: python models it as {python_category!r} but Swift "
                f"declares {swift['properties'][swift_property]!r} ({swift_category!r})"
            )


def test_swift_enums_match_python_raw_values() -> None:
    swift_enums = _parse_swift_enums(_read_schema_source())
    missing = sorted(set(PYTHON_ENUMS) - set(swift_enums))
    unexpected = sorted(set(swift_enums) - set(PYTHON_ENUMS))
    assert not missing, f"Swift scaffold is missing enums: {missing}"
    assert not unexpected, f"Swift scaffold declares unknown enums: {unexpected}"

    for name, python_enum in sorted(PYTHON_ENUMS.items()):
        expected = {member.value for member in python_enum}
        assert swift_enums[name] == expected, (
            f"enum {name} raw values differ: "
            f"python-only={sorted(expected - swift_enums[name])} "
            f"swift-only={sorted(swift_enums[name] - expected)}"
        )


def test_swift_constants_match_python_constants() -> None:
    constants = _parse_swift_constants(_read_schema_source())
    for name, expected in EXPECTED_CONSTANTS.items():
        assert name in constants, f"Swift SchemaV1 is missing constant {name}"
        assert constants[name] == expected, (
            f"constant {name}: Swift={constants[name]!r} Python={expected!r}"
        )


def test_swift_golden_decoder_covers_every_manifest_model() -> None:
    source = GOLDEN_CATALOG_FILE.read_text(encoding="utf-8")
    decoded_models = set(re.findall(r'case "([^"]+)":', source))
    manifest_models = {fixture.model for fixture in load_manifest()}
    assert decoded_models == manifest_models, (
        "Swift golden decoder model coverage differs: "
        f"unhandled={sorted(manifest_models - decoded_models)} "
        f"unknown={sorted(decoded_models - manifest_models)}"
    )


def test_swift_test_target_reads_the_shared_goldens() -> None:
    source = SWIFT_TEST_FILE.read_text(encoding="utf-8")
    assert "#filePath" in source, "Swift tests must resolve goldens relative to #filePath"
    assert "manifest.json" in source
    assert "GoldenCatalog.verify" in source
    test_count = len(re.findall(r"func test\w+\(", source))
    assert test_count >= 12, f"expected at least 12 Swift golden tests, found {test_count}"


def test_swift_golden_manifest_is_valid_json() -> None:
    manifest_path = repo_root() / "schemas" / "v1" / "goldens" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["fixtures"], "golden manifest lists no fixtures"
    for fixture in manifest["fixtures"]:
        path: Path = manifest_path.parent / fixture["file"]
        assert path.is_file(), f"manifest names a missing fixture {fixture['file']}"
