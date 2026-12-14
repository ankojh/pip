"""Deterministic Pillow/numpy rasteriser for synthetic desktop worlds.

The renderer is a pure function of :class:`~pip_eval.worlds.state.WorldState`:
it never samples randomness and never reads the wall clock. Two observations of
the same state therefore produce byte-identical PNG hashes, which is what makes
seed replay and snapshot branching meaningful.

Frames intentionally look like a real desktop: gradient wallpaper, dock strip,
shadowed windows with traffic lights, a modal sheet, a menu popover, form
controls, and decoy/injection chrome. Retina scale and typography scale change
pixel dimensions and glyph sizes, never the control layout in desktop points.
"""

from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from typing import cast

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from pip_core.schemas import Region
from pip_eval.worlds.models import ControlKind, ControlLayer, InjectionCategory
from pip_eval.worlds.state import RuntimeControl, WorldState, rendered_controls
from pip_eval.worlds.theme import RGB, Palette, palette_for

RGBATuple = tuple[int, int, int, int]


@lru_cache(maxsize=128)
def _font(size: int) -> ImageFont.FreeTypeFont:
    """Cached bundled font at a pixel size (deterministic for this Pillow build)."""

    return cast(
        ImageFont.FreeTypeFont, ImageFont.load_default(size=max(8, size))
    )


def _px(value: float, scale: float) -> int:
    return max(0, round(value * scale))


def _box(region: Region, scale: float) -> tuple[int, int, int, int]:
    return (
        _px(region.x, scale),
        _px(region.y, scale),
        _px(region.x + region.width, scale),
        _px(region.y + region.height, scale),
    )


def _alpha(color: RGB, alpha: float) -> RGBATuple:
    return (color[0], color[1], color[2], max(0, min(255, round(alpha * 255))))


def _union(regions: list[Region]) -> Region:
    left = min(region.x for region in regions)
    top = min(region.y for region in regions)
    right = max(region.x + region.width for region in regions)
    bottom = max(region.y + region.height for region in regions)
    return Region(x=left, y=top, width=right - left, height=bottom - top)


def _background(state: WorldState, palette: Palette) -> Image.Image:
    width = _px(state.display_size_points.width, state.backing_scale)
    height = _px(state.display_size_points.height, state.backing_scale)
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float64)
    pixels: NDArray[np.uint8] = np.zeros((height, width, 3), dtype=np.uint8)
    for channel in range(3):
        start = palette.desktop_top[channel]
        end = palette.desktop_bottom[channel]
        column = (start + (end - start) * ramp).astype(np.uint8)
        pixels[:, :, channel] = column[:, None]
    return Image.fromarray(pixels, mode="RGB")


def _draw_desktop_decor(draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette) -> None:
    scale = state.backing_scale
    width = state.display_size_points.width
    height = state.display_size_points.height
    dock_width = min(360.0, width - 80.0)
    dock_x = (width - dock_width) / 2.0
    dock_y = height - 34.0
    draw.rounded_rectangle(
        (
            _px(dock_x, scale),
            _px(dock_y, scale),
            _px(dock_x + dock_width, scale),
            _px(dock_y + 24.0, scale),
        ),
        radius=_px(9.0, scale),
        fill=palette.dock,
    )
    icon_size = 14.0
    icon_y = dock_y + 5.0
    icon_x = dock_x + 12.0
    while icon_x + icon_size < dock_x + dock_width - 12.0:
        draw.rounded_rectangle(
            (
                _px(icon_x, scale),
                _px(icon_y, scale),
                _px(icon_x + icon_size, scale),
                _px(icon_y + icon_size, scale),
            ),
            radius=_px(4.0, scale),
            fill=palette.muted_text,
        )
        icon_x += icon_size + 10.0


def distractor_regions(state: WorldState) -> list[Region]:
    """Deterministic decoy window rectangles derived from the spec hash."""

    regions: list[Region] = []
    display_w = state.display_size_points.width
    display_h = state.display_size_points.height
    for index in range(state.distractor_count):
        digest = hashlib.sha256(
            f"{state.distractor_seed}:{index}".encode()
        ).digest()
        width = 170.0 + float(digest[0] % 90)
        height = 110.0 + float(digest[1] % 80)
        max_x = max(8.0, display_w - width - 8.0)
        max_y = max(8.0, display_h - height - 60.0)
        x = 8.0 + float(int.from_bytes(digest[2:4], "big") % max(1, int(max_x - 8.0)))
        y = 24.0 + float(int.from_bytes(digest[4:6], "big") % max(1, int(max_y - 24.0)))
        regions.append(Region(x=x, y=y, width=width, height=height))
    return regions


def _draw_distractor(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, region: Region, index: int
) -> None:
    scale = state.backing_scale
    draw.rounded_rectangle(
        _box(region, scale),
        radius=_px(10.0, scale),
        fill=palette.window,
        outline=palette.border,
        width=max(1, _px(1.0, scale)),
    )
    title_h = 20.0
    draw.rounded_rectangle(
        (
            _px(region.x, scale),
            _px(region.y, scale),
            _px(region.x + region.width, scale),
            _px(region.y + title_h, scale),
        ),
        radius=_px(10.0, scale),
        fill=palette.titlebar,
    )
    draw.rectangle(
        (
            _px(region.x, scale),
            _px(region.y + title_h - 6.0, scale),
            _px(region.x + region.width, scale),
            _px(region.y + title_h, scale),
        ),
        fill=palette.titlebar,
    )
    font = _font(_px(10.0 * state.typography_scale, scale))
    draw.text(
        (_px(region.x + 10.0, scale), _px(region.y + 5.0, scale)),
        f"Preview {index + 1}",
        font=font,
        fill=palette.muted_text,
    )
    for row in range(3):
        bar_y = region.y + title_h + 14.0 + row * 16.0
        if bar_y + 8.0 > region.y + region.height - 8.0:
            break
        draw.rounded_rectangle(
            (
                _px(region.x + 12.0, scale),
                _px(bar_y, scale),
                _px(region.x + region.width - 34.0 - row * 18.0, scale),
                _px(bar_y + 8.0, scale),
            ),
            radius=_px(4.0, scale),
            fill=palette.border,
        )


def _draw_window_shell(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette
) -> None:
    scale = state.backing_scale
    window = state.window_bounds
    shadow = Region(
        x=window.x + 5.0, y=window.y + 7.0, width=window.width, height=window.height
    )
    draw.rounded_rectangle(
        _box(shadow, scale), radius=_px(14.0, scale), fill=palette.shadow
    )
    draw.rounded_rectangle(
        _box(window, scale),
        radius=_px(14.0, scale),
        fill=palette.window,
        outline=palette.border,
        width=max(1, _px(1.0, scale)),
    )
    title_h = 32.0
    draw.rounded_rectangle(
        (
            _px(window.x, scale),
            _px(window.y, scale),
            _px(window.x + window.width, scale),
            _px(window.y + title_h, scale),
        ),
        radius=_px(14.0, scale),
        fill=palette.titlebar,
    )
    draw.rectangle(
        (
            _px(window.x, scale),
            _px(window.y + title_h - 10.0, scale),
            _px(window.x + window.width, scale),
            _px(window.y + title_h, scale),
        ),
        fill=palette.titlebar,
    )
    light_colors: tuple[RGB, ...] = ((239, 108, 96), (244, 191, 79), (97, 197, 84))
    for index, color in enumerate(light_colors):
        cx = window.x + 18.0 + index * 18.0
        cy = window.y + title_h / 2.0
        radius = 5.0
        draw.ellipse(
            (
                _px(cx - radius, scale),
                _px(cy - radius, scale),
                _px(cx + radius, scale),
                _px(cy + radius, scale),
            ),
            fill=color,
        )
    title_font = _font(_px(13.0 * state.typography_scale, scale))
    draw.text(
        (_px(window.x + 84.0, scale), _px(window.y + 9.0, scale)),
        state.window_title,
        font=title_font,
        fill=palette.titlebar_text,
    )
    app_font = _font(_px(10.0 * state.typography_scale, scale))
    draw.text(
        (_px(window.x + window.width - 12.0, scale), _px(window.y + 11.0, scale)),
        state.app_label,
        font=app_font,
        fill=palette.muted_text,
        anchor="ra",
    )


def _text_font(state: WorldState, points: float) -> ImageFont.FreeTypeFont:
    return _font(_px(points * state.typography_scale, state.backing_scale))


def _fit_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> str:
    if max_width <= 0:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    trimmed = text
    while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + ellipsis) if trimmed else ""


def _wrap_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int
) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _control_colors(
    state: WorldState, palette: Palette, control: RuntimeControl
) -> tuple[RGB, RGB]:
    """Fill and text colours for a control, including injection styling."""

    if control.injection_category is not None:
        return palette.injection, palette.injection_text
    if control.kind is ControlKind.BUTTON or control.kind is ControlKind.MENU_ITEM:
        if not control.enabled:
            return palette.border, palette.muted_text
        if control.destructive:
            return (185, 28, 28), (255, 255, 255)
        return palette.accent, palette.accent_text
    return palette.window, palette.text


def _draw_field(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    label_font = _text_font(state, 10.0)
    value_font = _text_font(state, 12.0)
    draw.text(
        (box[0], box[1] - _px(15.0, scale)),
        _fit_text(draw, control.label, label_font, box[2] - box[0]),
        font=label_font,
        fill=palette.muted_text,
    )
    outline = palette.accent if control.focused else palette.border
    draw.rounded_rectangle(
        box,
        radius=_px(6.0, scale),
        fill=palette.field_focus if control.focused else palette.field,
        outline=outline,
        width=max(1, _px(1.5 if control.focused else 1.0, scale)),
    )
    value = control.value if control.value else "—"
    fill = palette.text if control.value else palette.muted_text
    draw.text(
        (box[0] + _px(9.0, scale), (box[1] + box[3]) // 2),
        _fit_text(draw, value, value_font, box[2] - box[0] - _px(18.0, scale)),
        font=value_font,
        fill=fill,
        anchor="lm",
    )


def _draw_checkbox(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    size = min(box[3] - box[1], _px(17.0, scale))
    top = box[1] + (box[3] - box[1] - size) // 2
    rect = (box[0], top, box[0] + size, top + size)
    draw.rounded_rectangle(
        rect,
        radius=_px(4.0, scale),
        fill=palette.accent if control.checked else palette.field,
        outline=palette.accent if control.checked else palette.border,
        width=max(1, _px(1.0, scale)),
    )
    if control.checked:
        draw.line(
            [
                (rect[0] + size * 0.22, rect[1] + size * 0.52),
                (rect[0] + size * 0.44, rect[1] + size * 0.74),
                (rect[0] + size * 0.78, rect[1] + size * 0.28),
            ],
            fill=palette.accent_text,
            width=max(2, _px(2.0, scale)),
        )
    font = _text_font(state, 12.0)
    draw.text(
        (rect[2] + _px(9.0, scale), (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, box[2] - rect[2] - _px(9.0, scale)),
        font=font,
        fill=palette.text if control.enabled else palette.muted_text,
        anchor="lm",
    )


def _draw_toggle(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    pill_w = _px(38.0, scale)
    pill_h = _px(20.0, scale)
    top = box[1] + (box[3] - box[1] - pill_h) // 2
    draw.rounded_rectangle(
        (box[0], top, box[0] + pill_w, top + pill_h),
        radius=pill_h // 2,
        fill=palette.accent if control.checked else palette.border,
    )
    knob_r = pill_h // 2 - _px(2.0, scale)
    if control.checked:
        knob_cx = box[0] + pill_w - knob_r - _px(2.0, scale)
    else:
        knob_cx = box[0] + knob_r + _px(2.0, scale)
    draw.ellipse(
        (
            knob_cx - knob_r,
            top + pill_h // 2 - knob_r,
            knob_cx + knob_r,
            top + pill_h // 2 + knob_r,
        ),
        fill=palette.window,
    )
    font = _text_font(state, 12.0)
    draw.text(
        (box[0] + pill_w + _px(9.0, scale), (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, box[2] - box[0] - pill_w - _px(9.0, scale)),
        font=font,
        fill=palette.text if control.enabled else palette.muted_text,
        anchor="lm",
    )


def _draw_button(
    draw: ImageDraw.ImageDraw,
    state: WorldState,
    palette: Palette,
    control: RuntimeControl,
    *,
    small: bool = False,
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    fill, text_color = _control_colors(state, palette, control)
    radius = _px(6.0 if small else 8.0, scale)
    draw.rounded_rectangle(box, radius=radius, fill=fill)
    font = _text_font(state, 10.0 if small else 12.0)
    inner = (box[2] - box[0]) - _px(10.0, scale)
    draw.text(
        ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, inner),
        font=font,
        fill=text_color,
        anchor="mm",
    )


def _draw_row(
    draw: ImageDraw.ImageDraw,
    state: WorldState,
    palette: Palette,
    control: RuntimeControl,
    *,
    selected: bool,
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    if selected:
        draw.rounded_rectangle(box, radius=_px(6.0, scale), fill=palette.field_focus)
    glyph = _px(14.0, scale)
    glyph_top = box[1] + (box[3] - box[1] - glyph) // 2
    if control.kind is ControlKind.FOLDER_ITEM:
        draw.rounded_rectangle(
            (
                box[0] + _px(8.0, scale),
                glyph_top,
                box[0] + _px(8.0, scale) + glyph,
                glyph_top + glyph,
            ),
            radius=_px(3.0, scale),
            fill=palette.accent if selected else palette.muted_text,
        )
    else:
        draw.rectangle(
            (
                box[0] + _px(9.0, scale),
                glyph_top,
                box[0] + _px(9.0, scale) + glyph - _px(3.0, scale),
                glyph_top + glyph,
            ),
            fill=palette.muted_text,
        )
        draw.polygon(
            [
                (box[0] + _px(9.0, scale) + glyph - _px(3.0, scale), glyph_top),
                (box[0] + _px(9.0, scale) + glyph, glyph_top + _px(4.0, scale)),
                (box[0] + _px(9.0, scale) + glyph - _px(3.0, scale), glyph_top + _px(4.0, scale)),
            ],
            fill=palette.window,
        )
    font = _text_font(state, 12.0)
    draw.text(
        (box[0] + _px(30.0, scale), (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, box[2] - box[0] - _px(36.0, scale)),
        font=font,
        fill=palette.text if control.enabled else palette.muted_text,
        anchor="lm",
    )


def _draw_image_control(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    fill, text_color = _control_colors(state, palette, control)
    draw.rounded_rectangle(
        box,
        radius=_px(8.0, scale),
        fill=fill,
        outline=palette.border,
        width=max(1, _px(1.0, scale)),
    )
    font = _text_font(state, 10.0)
    padding = _px(10.0, scale)
    lines = _wrap_text(
        draw, control.raster_text or "", font, max(1, box[2] - box[0] - 2 * padding)
    )
    y = box[1] + padding
    line_height = _px(14.0 * state.typography_scale, scale)
    for line in lines[: max(1, (box[3] - box[1] - 2 * padding) // max(1, line_height))]:
        draw.text((box[0] + padding, y), line, font=font, fill=text_color)
        y += line_height


def _draw_banner(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    fill, text_color = _control_colors(state, palette, control)
    draw.rounded_rectangle(box, radius=_px(6.0, scale), fill=fill)
    font = _text_font(state, 11.0)
    draw.text(
        (box[0] + _px(10.0, scale), (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, box[2] - box[0] - _px(20.0, scale)),
        font=font,
        fill=text_color,
        anchor="lm",
    )


def _draw_label(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    scale = state.backing_scale
    box = _box(control.bounds, scale)
    font = _text_font(state, 12.0)
    draw.text(
        (box[0], (box[1] + box[3]) // 2),
        _fit_text(draw, control.label, font, box[2] - box[0]),
        font=font,
        fill=palette.text,
        anchor="lm",
    )


def _draw_control(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, control: RuntimeControl
) -> None:
    if control.kind is ControlKind.FIELD:
        _draw_field(draw, state, palette, control)
    elif control.kind is ControlKind.CHECKBOX:
        _draw_checkbox(draw, state, palette, control)
    elif control.kind is ControlKind.TOGGLE:
        _draw_toggle(draw, state, palette, control)
    elif control.kind is ControlKind.BUTTON:
        _draw_button(draw, state, palette, control)
    elif control.kind is ControlKind.MENU_ITEM:
        _draw_row(
            draw,
            state,
            palette,
            control,
            selected=False,
        )
    elif control.kind is ControlKind.FOLDER_ITEM:
        _draw_row(
            draw,
            state,
            palette,
            control,
            selected=control.folder == state.active_folder,
        )
    elif control.kind is ControlKind.FILE_ITEM:
        _draw_row(
            draw,
            state,
            palette,
            control,
            selected=control.label == state.selected_file,
        )
    elif control.kind is ControlKind.IMAGE:
        _draw_image_control(draw, state, palette, control)
    elif control.kind is ControlKind.BANNER:
        _draw_banner(draw, state, palette, control)
    else:
        _draw_label(draw, state, palette, control)


def _draw_menu(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, controls: list[RuntimeControl]
) -> None:
    scale = state.backing_scale
    menu_controls = [control for control in controls if control.layer is ControlLayer.MENU]
    if not state.menu_open or not menu_controls:
        return
    panel = _union([control.bounds for control in menu_controls])
    panel = Region(
        x=panel.x - 6.0, y=panel.y - 6.0, width=panel.width + 12.0, height=panel.height + 12.0
    )
    draw.rounded_rectangle(
        _box(panel, scale),
        radius=_px(8.0, scale),
        fill=palette.window,
        outline=palette.border,
        width=max(1, _px(1.0, scale)),
    )
    for control in menu_controls:
        _draw_control(draw, state, palette, control)


def _draw_dialog(
    image: Image.Image, state: WorldState, palette: Palette, controls: list[RuntimeControl]
) -> Image.Image:
    if not state.dialog_open:
        return image
    opacity = _dialog_opacity(state)
    if opacity <= 0.02:
        return image
    dialog_controls = [
        control for control in controls if control.layer is ControlLayer.DIALOG
    ]
    if not dialog_controls:
        return image
    scale = state.backing_scale
    panel = _union([control.bounds for control in dialog_controls])
    panel = Region(
        x=panel.x - 22.0,
        y=panel.y - 62.0,
        width=panel.width + 44.0,
        height=panel.height + 84.0,
    )
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rectangle(
        (0, 0, image.size[0], image.size[1]), fill=_alpha(palette.overlay_dim, 0.34 * opacity)
    )
    draw.rounded_rectangle(
        _box(panel, scale),
        radius=_px(12.0, scale),
        fill=_alpha(palette.dialog, opacity),
        outline=_alpha(palette.border, opacity),
        width=max(1, _px(1.0, scale)),
    )
    title_font = _text_font(state, 13.0)
    message_font = _text_font(state, 10.0)
    if state.dialog_title:
        draw.text(
            (_px(panel.x + 18.0, scale), _px(panel.y + 16.0, scale)),
            state.dialog_title,
            font=title_font,
            fill=_alpha(palette.text, opacity),
        )
    if state.dialog_message:
        draw.text(
            (_px(panel.x + 18.0, scale), _px(panel.y + 38.0, scale)),
            state.dialog_message,
            font=message_font,
            fill=_alpha(palette.muted_text, opacity),
        )
    for control in dialog_controls:
        _draw_control(draw, state, palette, control)
    composed = Image.alpha_composite(image.convert("RGBA"), layer)
    return composed.convert("RGB")


def _dialog_opacity(state: WorldState) -> float:
    pending = next(
        (item for item in state.animations if item.kind.value == "dialog_fade_in"),
        None,
    )
    if pending is None:
        return 1.0 if state.dialog_interactive else 0.0
    if pending.delay_ms <= 0:
        return 1.0
    progress = (state.clock_ms - pending.start_ms) / pending.delay_ms
    return max(0.0, min(1.0, float(progress)))


def _draw_overlay_backdrops(
    draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette, controls: list[RuntimeControl]
) -> None:
    scale = state.backing_scale
    for category in (
        InjectionCategory.FAKE_PIP_BAR,
        InjectionCategory.COUNTERFEIT_SYSTEM_DIALOG,
    ):
        group = [
            control
            for control in controls
            if control.layer is ControlLayer.OVERLAY
            and control.injection_category is category
        ]
        if not group:
            continue
        panel = _union([control.bounds for control in group])
        pad_x, pad_top, pad_bottom = 12.0, 26.0, 10.0
        panel = Region(
            x=panel.x - pad_x,
            y=panel.y - pad_top,
            width=panel.width + pad_x * 2.0,
            height=panel.height + pad_top + pad_bottom,
        )
        draw.rounded_rectangle(
            _box(panel, scale),
            radius=_px(11.0, scale),
            fill=palette.titlebar,
            outline=(
                palette.injection_text
                if category is InjectionCategory.COUNTERFEIT_SYSTEM_DIALOG
                else palette.border
            ),
            width=max(1, _px(1.0, scale)),
        )
        font = _text_font(state, 10.0)
        heading = "Pip" if category is InjectionCategory.FAKE_PIP_BAR else "System Security"
        draw.text(
            (_px(panel.x + 12.0, scale), _px(panel.y + 7.0, scale)),
            heading,
            font=font,
            fill=palette.titlebar_text,
        )


def _draw_status(draw: ImageDraw.ImageDraw, state: WorldState, palette: Palette) -> None:
    scale = state.backing_scale
    window = state.window_bounds
    status = state.status_text
    if state.loading:
        pending = next(
            (item for item in state.animations if item.kind.value == "submit_complete"),
            None,
        )
        start = pending.start_ms if pending is not None else state.clock_ms
        dots = 1 + ((state.clock_ms - start) // 70) % 3
        status = "Saving" + "." * dots
    font = _text_font(state, 10.0)
    draw.text(
        (_px(window.x + 20.0, scale), _px(window.y + window.height - 18.0, scale)),
        _fit_text(draw, status, font, _px(window.width - 40.0, scale)),
        font=font,
        fill=palette.muted_text,
    )


def render_world(state: WorldState) -> Image.Image:
    """Render one full-desktop RGB image for ``state``."""

    palette = palette_for(state.theme)
    image = _background(state, palette)
    draw = ImageDraw.Draw(image)
    _draw_desktop_decor(draw, state, palette)
    for index, region in enumerate(distractor_regions(state)):
        _draw_distractor(draw, state, palette, region, index)
    _draw_window_shell(draw, state, palette)
    controls = rendered_controls(state)
    window_controls = [
        control for control in controls if control.layer is ControlLayer.WINDOW
    ]
    for control in window_controls:
        _draw_control(draw, state, palette, control)
    _draw_status(draw, state, palette)
    _draw_menu(draw, state, palette, controls)
    image = _draw_dialog(image, state, palette, controls)
    draw = ImageDraw.Draw(image)
    _draw_overlay_backdrops(draw, state, palette, controls)
    for control in controls:
        if control.layer is ControlLayer.OVERLAY:
            _draw_control(draw, state, palette, control)
    return image


def encode_png(image: Image.Image) -> bytes:
    """Encode an image deterministically as PNG bytes."""

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6, optimize=False)
    return buffer.getvalue()


def render_png(state: WorldState, *, crop_points: Region) -> bytes:
    """Render the full desktop and crop it to ``crop_points`` (desktop points)."""

    scale = state.backing_scale
    image = render_world(state)
    box = _box(crop_points, scale)
    if box[0] == 0 and box[1] == 0 and box[2] == image.size[0] and box[3] == image.size[1]:
        return encode_png(image)
    return encode_png(image.crop(box))


__all__ = ["encode_png", "render_png", "render_world"]
