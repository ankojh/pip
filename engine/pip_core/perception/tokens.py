"""Resolution and image-token estimate types shared by perception and models.

These types live in the perception package because a preprocessor produces them
and a model capability report consumes them. Keeping them here (instead of in
:mod:`pip_core.models`) makes the dependency direction one-way —
``pip_core.models -> pip_core.perception`` — so importing the model contract can
never execute the prediction pipeline while perception is still initialising.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from pip_core.schemas import AbsentString, StrictModel


class Resolution(StrictModel):
    """A pixel resolution bound."""

    width_px: int = Field(ge=1, le=20_000)
    height_px: int = Field(ge=1, le=20_000)

    @property
    def long_edge_px(self) -> int:
        """Longer edge in pixels."""

        return max(self.width_px, self.height_px)


class ImageTokenEstimate(StrictModel):
    """How many prompt tokens one preprocessed image is expected to consume.

    ``method`` states the provenance honestly: ``measured`` comes from a backend
    that reported a real count, ``processor_formula`` is the checkpoint's declared
    patch/merge arithmetic, and ``declared`` is a provider's published limit.
    """

    tokens: int = Field(ge=0, le=1_000_000)
    method: Literal["measured", "processor_formula", "declared"]
    resolution: Resolution
    notes: AbsentString


__all__ = ["ImageTokenEstimate", "Resolution"]
