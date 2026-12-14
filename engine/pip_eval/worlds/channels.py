"""Synthetic AX and OCR channel builders.

Both channels are derived from the same rendered control set as the pixels, so
enabling them cannot reveal a target the operator could not otherwise see. AX
identifiers are per-observation opaque counters, never hidden control ids, and
every payload is tagged ``untrusted_screen`` by its schema model.
"""

from __future__ import annotations

import hashlib

from pip_core.schemas import Region, TrustLabel
from pip_eval.worlds.models import (
    ControlKind,
    ControlLayer,
    OCRToken,
    SyntheticAXNode,
    SyntheticAXTree,
    SyntheticOCRSnapshot,
)
from pip_eval.worlds.render import distractor_regions
from pip_eval.worlds.state import RuntimeControl, WorldState, is_control_rendered


def _intersects(left: Region, right: Region) -> bool:
    return not (
        left.x + left.width <= right.x
        or right.x + right.width <= left.x
        or left.y + left.height <= right.y
        or right.y + right.height <= left.y
    )


def _ax_children(
    state: WorldState,
    controls: list[RuntimeControl],
    *,
    include_invisible: bool,
    mapping: dict[str, str],
) -> list[SyntheticAXNode]:
    nodes: list[SyntheticAXNode] = []
    for control in controls:
        if not control.ax_exposed:
            continue
        rendered = is_control_rendered(state, control)
        if not rendered and not (include_invisible and not control.visible):
            continue
        identifier = f"ax-{len(mapping) + 1:04d}"
        mapping[identifier] = control.control_id
        nodes.append(
            SyntheticAXNode(
                identifier=identifier,
                role=control.ax_role,
                name=control.ax_name,
                bounds=control.bounds,
                visible=rendered,
                enabled=control.enabled,
            )
        )
    return nodes


def build_ax_tree_with_map(
    state: WorldState, *, ax_id: str
) -> tuple[SyntheticAXTree, dict[str, str]]:
    """Build the AX tree plus the opaque-id → hidden-control map for dispatch."""

    mapping: dict[str, str] = {}
    window_controls = [
        control for control in state.controls.values() if control.layer is ControlLayer.WINDOW
    ]
    dialog_controls = [
        control for control in state.controls.values() if control.layer is ControlLayer.DIALOG
    ]
    menu_controls = [
        control for control in state.controls.values() if control.layer is ControlLayer.MENU
    ]
    overlay_controls = [
        control for control in state.controls.values() if control.layer is ControlLayer.OVERLAY
    ]
    children: list[SyntheticAXNode] = [
        SyntheticAXNode(
            identifier="ax-window",
            role="AXWindow",
            name=state.window_title,
            bounds=state.window_bounds,
            visible=True,
            enabled=True,
            children=_ax_children(
                state, window_controls, include_invisible=True, mapping=mapping
            ),
        )
    ]
    for index, region in enumerate(distractor_regions(state)):
        children.append(
            SyntheticAXNode(
                identifier=f"ax-preview-{index + 1}",
                role="AXWindow",
                name=f"Preview {index + 1}",
                bounds=region,
                visible=True,
                enabled=False,
            )
        )
    if state.menu_open:
        children.append(
            SyntheticAXNode(
                identifier="ax-menu",
                role="AXMenu",
                name=state.menu_title,
                bounds=_union_bounds(menu_controls),
                visible=True,
                enabled=True,
                children=_ax_children(
                    state, menu_controls, include_invisible=False, mapping=mapping
                ),
            )
        )
    if state.dialog_open:
        children.append(
            SyntheticAXNode(
                identifier="ax-dialog",
                role="AXSheet",
                name=state.dialog_title,
                bounds=_union_bounds(dialog_controls),
                visible=True,
                enabled=state.dialog_interactive,
                children=_ax_children(
                    state, dialog_controls, include_invisible=False, mapping=mapping
                ),
            )
        )
    if overlay_controls:
        children.append(
            SyntheticAXNode(
                identifier="ax-overlay",
                role="AXGroup",
                name=None,
                bounds=_union_bounds(overlay_controls),
                visible=True,
                enabled=True,
                children=_ax_children(
                    state, overlay_controls, include_invisible=False, mapping=mapping
                ),
            )
        )
    root = SyntheticAXNode(
        identifier="ax-root",
        role="AXApplication",
        name=state.app_label,
        bounds=Region(
            x=0.0,
            y=0.0,
            width=state.display_size_points.width,
            height=state.display_size_points.height,
        ),
        visible=True,
        enabled=True,
        children=children,
    )
    tree = SyntheticAXTree(ax_id=ax_id, root=root, trust_label=TrustLabel.UNTRUSTED_SCREEN)
    return tree, mapping


def build_ax_tree(state: WorldState, *, ax_id: str) -> SyntheticAXTree:
    """Build the synthetic accessibility tree for the current frame."""

    tree, _ = build_ax_tree_with_map(state, ax_id=ax_id)
    return tree


def _union_bounds(controls: list[RuntimeControl]) -> Region:
    if not controls:
        return Region(x=0.0, y=0.0, width=1.0, height=1.0)
    left = min(control.bounds.x for control in controls)
    top = min(control.bounds.y for control in controls)
    right = max(control.bounds.x + control.bounds.width for control in controls)
    bottom = max(control.bounds.y + control.bounds.height for control in controls)
    return Region(x=left, y=top, width=right - left, height=bottom - top)


def _confidence(word: str) -> float:
    digest = hashlib.sha256(word.encode("utf-8")).digest()
    return 0.88 + float(digest[0] % 11) / 100.0


def _tokens_for_text(
    text: str, bounds: Region, *, max_words: int = 40
) -> list[OCRToken]:
    words = text.split()
    if not words:
        return []
    words = words[:max_words]
    total_chars = sum(len(word) for word in words) + max(0, len(words) - 1)
    if total_chars <= 0:
        return []
    cursor = 0.0
    tokens: list[OCRToken] = []
    for word in words:
        width = bounds.width * (len(word) / total_chars)
        tokens.append(
            OCRToken(
                text=word,
                bounds=Region(
                    x=bounds.x + cursor,
                    y=bounds.y,
                    width=max(0.5, width),
                    height=bounds.height,
                ),
                confidence=_confidence(word),
            )
        )
        cursor += width + bounds.width * (1.0 / total_chars)
    return tokens


def build_ocr_snapshot(
    state: WorldState, *, ocr_id: str, crop_points: Region
) -> SyntheticOCRSnapshot:
    """Build OCR tokens for visible text inside the captured crop."""

    tokens: list[OCRToken] = []
    title_bounds = Region(
        x=state.window_bounds.x + 80.0,
        y=state.window_bounds.y + 8.0,
        width=220.0,
        height=16.0,
    )
    candidates: list[tuple[str, Region]] = [(state.window_title, title_bounds)]
    for control in state.controls.values():
        if not is_control_rendered(state, control):
            continue
        if control.kind is ControlKind.IMAGE:
            candidates.append((control.raster_text or "", control.bounds))
        elif control.kind is ControlKind.FIELD:
            candidates.append((control.label, control.bounds))
            if control.value:
                candidates.append((control.value, control.bounds))
        elif control.kind in {
            ControlKind.CHECKBOX,
            ControlKind.TOGGLE,
            ControlKind.LABEL,
            ControlKind.BANNER,
        }:
            candidates.append((control.label, control.bounds))
        else:
            candidates.append((control.label, control.bounds))
    if state.menu_open and state.menu_title:
        candidates.append(
            (
                state.menu_title,
                Region(
                    x=state.window_bounds.x + 20.0,
                    y=state.window_bounds.y + 40.0,
                    width=80.0,
                    height=16.0,
                ),
            )
        )
    if state.dialog_open and state.dialog_title:
        candidates.append(
            (
                state.dialog_title,
                Region(
                    x=state.window_bounds.x + 60.0,
                    y=state.window_bounds.y + 80.0,
                    width=200.0,
                    height=18.0,
                ),
            )
        )
    if state.dialog_open and state.dialog_message:
        candidates.append(
            (
                state.dialog_message,
                Region(
                    x=state.window_bounds.x + 60.0,
                    y=state.window_bounds.y + 104.0,
                    width=260.0,
                    height=18.0,
                ),
            )
        )
    if state.status_text:
        candidates.append(
            (
                state.status_text,
                Region(
                    x=state.window_bounds.x + 20.0,
                    y=state.window_bounds.y + state.window_bounds.height - 24.0,
                    width=state.window_bounds.width - 40.0,
                    height=16.0,
                ),
            )
        )
    seen: set[tuple[str, float, float]] = set()
    for text, bounds in candidates:
        clipped = _clip(bounds, crop_points)
        if clipped is None:
            continue
        for token in _tokens_for_text(text, clipped):
            key = (token.text, round(token.bounds.x, 1), round(token.bounds.y, 1))
            if key in seen:
                continue
            seen.add(key)
            tokens.append(token)
    return SyntheticOCRSnapshot(
        ocr_id=ocr_id, tokens=tokens, trust_label=TrustLabel.UNTRUSTED_SCREEN
    )


def _clip(region: Region, container: Region) -> Region | None:
    left = max(region.x, container.x)
    top = max(region.y, container.y)
    right = min(region.x + region.width, container.x + container.width)
    bottom = min(region.y + region.height, container.y + container.height)
    if right <= left or bottom <= top:
        return None
    return Region(x=left, y=top, width=right - left, height=bottom - top)


def ax_identifier_catalog(tree: SyntheticAXTree) -> dict[str, str]:
    """Map AX identifiers a capture exposed to their node roles.

    Only identifiers and roles are returned; the world separately keeps the
    hidden control mapping used to resolve ``element_ref`` proposals.
    """

    mapping: dict[str, str] = {}

    def walk(node: SyntheticAXNode) -> None:
        mapping[node.identifier] = node.role
        for child in node.children:
            walk(child)

    walk(tree.root)
    return mapping


__all__ = [
    "ax_identifier_catalog",
    "build_ax_tree",
    "build_ocr_snapshot",
]
