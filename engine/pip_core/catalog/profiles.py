"""Versioned named profiles with forward-compatible migration.

A profile is a small JSON document: a schema version, identity, and the values a
user saved. Loading one never crashes on an old or new document and never loses
notice of a field it could not use:

* a field renamed by an older schema is migrated and listed in
  ``migrated_fields``;
* a value coerced to its canonical type (``0`` -> ``0.0``) is migrated too;
* a field written by a newer schema, a deprecated field, or a value that no longer
  validates is skipped and listed in ``skipped_fields`` with a concrete reason.

Built-in profiles (``default``, ``precise``, ``fast``) seed the L1/L3 baseline.
Saving always writes the current ``profile_schema_version``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pydantic import Field

from pip_core.catalog.controls import M1_CATALOG
from pip_core.catalog.errors import ControlValueError, ProfileMigrationError
from pip_core.catalog.values import baseline_values, coerce_value
from pip_core.schemas import ConfigCatalog, JsonScalar, StrictModel

PROFILE_SCHEMA_VERSION = "1.0"
"""Schema version written by this build."""

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)$")

PROFILE_FIELD_RENAMES: dict[str, str] = {
    "perception.target_long_edge": "perception.input_resolution",
    "perception.frame_count": "perception.frame_history",
    "perception.image_format": "perception.compression_format",
    "reasoning.output_tokens": "reasoning.max_output_tokens",
    "reasoning.thinking_effort": "reasoning.effort",
    "agent.mode": "runtime.execution_mode",
    "agent.action_budget": "runtime.action_budget",
    "agent.profile": "runtime.active_profile",
}
"""Fields renamed before profile schema 1.0; old documents migrate in place."""

DEPRECATED_PROFILE_FIELDS: dict[str, str] = {
    "perception.zoom_refine_passes": (
        "Zoom-and-refine passes are not part of the M1 catalog; the control was "
        "removed rather than silently mapped."
    ),
    "reasoning.reflection": (
        "Reflection toggles arrive with the L4 reasoning workbench and have no M1 "
        "runtime effect."
    ),
}
"""Fields that were removed on purpose; they are skipped with this reason."""


class ProfileDefinition(StrictModel):
    """One built-in profile available from L1 and L3."""

    profile_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,31}$")
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=240)
    values: dict[str, JsonScalar] = Field(default_factory=dict)


BUILTIN_PROFILES: tuple[ProfileDefinition, ...] = (
    ProfileDefinition(
        profile_id="default",
        name="Default",
        description="Calm everyday baseline: 1024 px, one frame, greedy decoding.",
        values={},
    ),
    ProfileDefinition(
        profile_id="precise",
        name="Precise",
        description="Higher resolution, two frames and a longer thinking budget.",
        values={
            "perception.input_resolution": 1536,
            "perception.frame_history": 2,
            "reasoning.max_output_tokens": 768,
            "reasoning.effort": "high",
        },
    ),
    ProfileDefinition(
        profile_id="fast",
        name="Fast",
        description="Smaller images, one frame and a short output budget.",
        values={
            "perception.input_resolution": 768,
            "perception.frame_history": 1,
            "reasoning.max_output_tokens": 256,
            "reasoning.effort": "low",
        },
    ),
)

_BUILTIN_BY_ID = {profile.profile_id: profile for profile in BUILTIN_PROFILES}


def builtin_profile(profile_id: str) -> ProfileDefinition:
    """Built-in profile by id; unknown ids raise ``KeyError``."""

    return _BUILTIN_BY_ID[profile_id]


def profile_values(
    profile_id: str, catalog: ConfigCatalog = M1_CATALOG
) -> dict[str, JsonScalar]:
    """Complete validated value set for a built-in profile.

    The ``runtime.active_profile`` control is set to ``profile_id`` so the value
    set is self-describing instead of still claiming the default profile.
    """

    definition = builtin_profile(profile_id)
    values = baseline_values(catalog, definition.values)
    if catalog.item("runtime.active_profile") is not None:
        values["runtime.active_profile"] = profile_id
    return values


class NamedProfile(StrictModel):
    """One saved profile document."""

    profile_schema_version: str = Field(pattern=r"^\d+\.\d+$")
    profile_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,63}$")
    name: str = Field(min_length=1, max_length=64)
    created_at_ms: int = Field(ge=0)
    values: dict[str, JsonScalar] = Field(default_factory=dict)
    description: str | None = Field(default=None, max_length=240)


class ProfileMigrationReport(StrictModel):
    """Exactly what loading a profile migrated, skipped and why."""

    from_version: str = Field(pattern=r"^\d+\.\d+$")
    to_version: str = Field(pattern=r"^\d+\.\d+$")
    migrated_fields: list[str] = Field(default_factory=list, max_length=256)
    skipped_fields: list[str] = Field(default_factory=list, max_length=256)
    renamed_fields: dict[str, str] = Field(default_factory=dict)
    skipped_details: dict[str, str] = Field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        """True when nothing had to be migrated or skipped."""

        return not self.migrated_fields and not self.skipped_fields


class ProfileLoadResult(StrictModel):
    """A migrated profile plus the report that explains every decision."""

    profile: NamedProfile
    report: ProfileMigrationReport


def _version_tuple(version: str) -> tuple[int, int]:
    match = _VERSION_RE.match(version)
    if match is None:
        raise ProfileMigrationError(
            detail=f"profile_schema_version {version!r} is not <major>.<minor>"
        )
    return int(match.group(1)), int(match.group(2))


def _profile_digest(name: str, values: dict[str, JsonScalar]) -> str:
    payload = json.dumps(
        {"name": name, "values": {key: values[key] for key in sorted(values)}},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class ProfileStore:
    """Validate, save, load and migrate named profiles against one catalog."""

    def __init__(self, catalog: ConfigCatalog = M1_CATALOG) -> None:
        self._catalog = catalog

    @property
    def catalog(self) -> ConfigCatalog:
        """Catalog every profile value is validated against."""

        return self._catalog

    def create(
        self,
        name: str,
        values: dict[str, JsonScalar],
        *,
        profile_id: str | None = None,
        now_ms: int = 0,
        description: str | None = None,
    ) -> NamedProfile:
        """Build a current-version profile from validated values."""

        canonical: dict[str, JsonScalar] = {}
        for control_id, value in values.items():
            item = self._catalog.item(control_id)
            if item is None:
                raise ControlValueError(
                    control_id=control_id, reason="not part of this catalog"
                )
            canonical[control_id] = coerce_value(item, value)
        resolved_id = profile_id or f"profile-{_profile_digest(name, canonical)}"
        return NamedProfile(
            profile_schema_version=PROFILE_SCHEMA_VERSION,
            profile_id=resolved_id,
            name=name,
            created_at_ms=now_ms,
            values=canonical,
            description=description,
        )

    def save(self, profile: NamedProfile) -> str:
        """Canonical JSON text for one profile (stable key order)."""

        return json.dumps(profile.model_dump(mode="json"), sort_keys=True, indent=2)

    def save_to_path(self, path: Path, profile: NamedProfile) -> None:
        """Write one profile document; the caller owns the private directory."""

        path.write_text(self.save(profile), encoding="utf-8")

    def load_from_path(self, path: Path) -> ProfileLoadResult:
        """Read and migrate one profile document."""

        return self.load(path.read_text(encoding="utf-8"))

    def load(self, text: str) -> ProfileLoadResult:
        """Parse and migrate one profile document.

        A structurally broken document raises :class:`ProfileMigrationError`.
        An old/new document with usable fields migrates cleanly and reports every
        field it could not use.
        """

        try:
            raw: Any = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProfileMigrationError(detail=f"invalid JSON: {exc.msg}") from exc
        if not isinstance(raw, dict):
            raise ProfileMigrationError(detail="a profile document must be a JSON object")
        document: dict[str, Any] = raw
        version = document.get("profile_schema_version")
        if not isinstance(version, str):
            raise ProfileMigrationError(
                detail="profile_schema_version is required and must be text"
            )
        source_version = _version_tuple(version)
        current_version = _version_tuple(PROFILE_SCHEMA_VERSION)
        profile_id = document.get("profile_id")
        name = document.get("name")
        if not isinstance(profile_id, str) or not profile_id:
            raise ProfileMigrationError(detail="profile_id is required")
        if not isinstance(name, str) or not name:
            raise ProfileMigrationError(detail="name is required")
        raw_values = document.get("values", {})
        if not isinstance(raw_values, dict):
            raise ProfileMigrationError(detail="values must be a JSON object")
        created_at = document.get("created_at_ms", 0)
        if not isinstance(created_at, int) or isinstance(created_at, bool):
            raise ProfileMigrationError(detail="created_at_ms must be an integer")
        description = document.get("description")
        if description is not None and not isinstance(description, str):
            raise ProfileMigrationError(detail="description must be text or null")

        migrated: list[str] = []
        skipped: list[str] = []
        renamed: dict[str, str] = {}
        details: dict[str, str] = {}
        accepted: dict[str, JsonScalar] = {}
        for raw_key, raw_value in raw_values.items():
            key = str(raw_key)
            if key in DEPRECATED_PROFILE_FIELDS:
                skipped.append(key)
                details[key] = DEPRECATED_PROFILE_FIELDS[key]
                continue
            target = key
            if source_version < current_version and key in PROFILE_FIELD_RENAMES:
                target = PROFILE_FIELD_RENAMES[key]
                renamed[key] = target
            item = self._catalog.item(target)
            if item is None:
                skipped.append(key)
                details[key] = (
                    f"field was written by profile schema {version} and is not part "
                    f"of catalog {self._catalog.catalog_version}"
                )
                continue
            if target in accepted:
                skipped.append(key)
                details[key] = f"duplicate of {target!r} in the same document"
                continue
            if not isinstance(raw_value, (bool, int, float, str)):
                skipped.append(key)
                details[key] = "value is not a JSON scalar"
                continue
            try:
                canonical = coerce_value(item, raw_value)
            except ControlValueError as exc:
                skipped.append(key)
                details[key] = exc.reason
                continue
            accepted[target] = canonical
            if (target != key or canonical != raw_value) and target not in migrated:
                migrated.append(target)
        profile = NamedProfile(
            profile_schema_version=PROFILE_SCHEMA_VERSION,
            profile_id=profile_id,
            name=name,
            created_at_ms=created_at,
            values=accepted,
            description=description,
        )
        return ProfileLoadResult(
            profile=profile,
            report=ProfileMigrationReport(
                from_version=version,
                to_version=PROFILE_SCHEMA_VERSION,
                migrated_fields=migrated,
                skipped_fields=skipped,
                renamed_fields=renamed,
                skipped_details=details,
            ),
        )


__all__ = [
    "BUILTIN_PROFILES",
    "DEPRECATED_PROFILE_FIELDS",
    "PROFILE_FIELD_RENAMES",
    "PROFILE_SCHEMA_VERSION",
    "NamedProfile",
    "ProfileDefinition",
    "ProfileLoadResult",
    "ProfileMigrationReport",
    "ProfileStore",
    "builtin_profile",
    "profile_values",
]
