"""Canonical catalog export consumed by the Swift L3 Stage Tuning Inspector.

The export is the UI projection of the same M0·1 :class:`ConfigCatalog` the runtime
uses: every control keeps its schema fields and gains the L3-only presentation
facts (display order, impact line, unavailable choices). Stage descriptors carry
their common/advanced counts so the Swift side can prove the <= 5 common-control
budget without re-deriving it.
"""

from __future__ import annotations

import json

from pip_core.catalog.controls import (
    L3_ACTION_FOOTER,
    M1_CATALOG,
    M1_STAGES,
    MAX_COMMON_CONTROLS_PER_STAGE,
    advanced_controls,
    common_controls,
    metadata_for,
)
from pip_core.catalog.profiles import BUILTIN_PROFILES
from pip_core.schemas import ConfigCatalog

CATALOG_DOCUMENT_SCHEMA_VERSION = "1.0"
"""Version of the export envelope (distinct from the catalog version)."""


def catalog_document(catalog: ConfigCatalog = M1_CATALOG) -> dict[str, object]:
    """The complete catalog as a JSON-safe document."""

    controls: list[dict[str, object]] = []
    ordered = sorted(
        catalog.items, key=lambda item: metadata_for(item.item_id).display_order
    )
    for item in ordered:
        metadata = metadata_for(item.item_id)
        payload: dict[str, object] = dict(item.model_dump(mode="json"))
        payload["display_order"] = metadata.display_order
        payload["impact"] = metadata.impact
        payload["unavailable_choices"] = dict(metadata.unavailable_choices)
        controls.append(payload)
    return {
        "schema_version": CATALOG_DOCUMENT_SCHEMA_VERSION,
        "catalog_version": catalog.catalog_version,
        "max_common_controls_per_stage": MAX_COMMON_CONTROLS_PER_STAGE,
        "stages": [
            {
                "stage": descriptor.stage.value,
                "label": descriptor.label,
                "order": descriptor.order,
                "common_count": len(common_controls(descriptor.stage)),
                "advanced_count": len(advanced_controls(descriptor.stage)),
            }
            for descriptor in M1_STAGES
        ],
        "controls": controls,
        "action_footer": [
            action.model_dump(mode="json") for action in L3_ACTION_FOOTER
        ],
        "profiles": [
            {
                "profile_id": profile.profile_id,
                "name": profile.name,
                "description": profile.description,
                "values": dict(profile.values),
            }
            for profile in BUILTIN_PROFILES
        ],
    }


def export_catalog_json(catalog: ConfigCatalog = M1_CATALOG) -> str:
    """Canonical JSON text for the Swift ``L3CatalogModel`` decoder."""

    return json.dumps(catalog_document(catalog), sort_keys=True, indent=2)


__all__ = [
    "CATALOG_DOCUMENT_SCHEMA_VERSION",
    "catalog_document",
    "export_catalog_json",
]
