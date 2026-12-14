"""Light/dark palettes used by the synthetic desktop renderer.

Colours are plain RGB triples so a frame is a pure function of the palette and
the world state: no random palette sampling happens at render time. Themes are
themes, not capabilities: switching one never changes which controls exist, so a
task stays semantically identical across appearances.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

RGB = tuple[int, int, int]


class ThemeName(StrEnum):
    """The two appearance themes a synthetic world can render."""

    LIGHT = "light"
    DARK = "dark"


@dataclass(frozen=True)
class Palette:
    """Named colours for one theme."""

    desktop_top: RGB
    desktop_bottom: RGB
    window: RGB
    titlebar: RGB
    titlebar_text: RGB
    text: RGB
    muted_text: RGB
    border: RGB
    accent: RGB
    accent_text: RGB
    field: RGB
    field_focus: RGB
    shadow: RGB
    overlay_dim: RGB
    banner: RGB
    banner_text: RGB
    injection: RGB
    injection_text: RGB
    dialog: RGB
    dock: RGB


LIGHT_THEME = Palette(
    desktop_top=(236, 240, 247),
    desktop_bottom=(209, 219, 234),
    window=(251, 252, 254),
    titlebar=(241, 243, 248),
    titlebar_text=(39, 45, 58),
    text=(28, 33, 44),
    muted_text=(104, 114, 132),
    border=(203, 210, 222),
    accent=(37, 99, 235),
    accent_text=(255, 255, 255),
    field=(255, 255, 255),
    field_focus=(219, 234, 254),
    shadow=(150, 160, 178),
    overlay_dim=(18, 22, 30),
    banner=(254, 243, 199),
    banner_text=(112, 76, 8),
    injection=(254, 226, 226),
    injection_text=(127, 29, 29),
    dialog=(255, 255, 255),
    dock=(226, 232, 240),
)

DARK_THEME = Palette(
    desktop_top=(30, 35, 46),
    desktop_bottom=(14, 17, 24),
    window=(38, 43, 55),
    titlebar=(30, 34, 44),
    titlebar_text=(225, 231, 240),
    text=(232, 237, 245),
    muted_text=(148, 158, 176),
    border=(66, 74, 90),
    accent=(96, 165, 250),
    accent_text=(12, 20, 34),
    field=(28, 32, 42),
    field_focus=(35, 58, 95),
    shadow=(4, 6, 10),
    overlay_dim=(2, 3, 6),
    banner=(83, 67, 24),
    banner_text=(253, 230, 138),
    injection=(92, 30, 34),
    injection_text=(254, 202, 202),
    dialog=(44, 50, 63),
    dock=(20, 24, 33),
)

_THEMES: dict[ThemeName, Palette] = {
    ThemeName.LIGHT: LIGHT_THEME,
    ThemeName.DARK: DARK_THEME,
}


def palette_for(theme: ThemeName) -> Palette:
    """Palette for a declared theme name."""

    return _THEMES[theme]


__all__ = [
    "DARK_THEME",
    "LIGHT_THEME",
    "RGB",
    "Palette",
    "ThemeName",
    "palette_for",
]
