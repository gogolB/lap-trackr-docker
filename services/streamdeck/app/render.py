"""Pillow tile rendering for Stream Deck LCD keys.

No external image assets: every key is a high-contrast text tile described
by a hashable :class:`Tile`, so the main loop can cache rendered bytes and
only push keys whose content actually changed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont
from StreamDeck.ImageHelpers import PILHelper

logger = logging.getLogger("streamdeck.render")

_FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# MK.2 keys are 72x72; sizes are tuned for that but scale acceptably on
# other models since PILHelper creates a canvas of the native key size.
_BIG_FONT_SIZE = 26
_SMALL_FONT_SIZE = 13
_MIN_FONT_SIZE = 9
_PADDING = 4
_LINE_SPACING = 3


@dataclass(frozen=True)
class Tile:
    """One key's content. Frozen + hashable so rendered bytes can be cached."""

    lines: tuple[str, ...] = ()
    bg: str = "#101010"
    fg: str = "#e6e6e6"
    big: bool = False  # render the first line large (action keys)


BLANK = Tile()


@lru_cache(maxsize=64)
def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(_FONT_PATH, size)
    except OSError:
        logger.warning("Font %s not found; falling back to PIL default", _FONT_PATH)
        try:
            return ImageFont.load_default(size)  # Pillow >= 10.1
        except TypeError:
            return ImageFont.load_default()


def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, start_size: int):
    """Largest font size (>= _MIN_FONT_SIZE) at which ``text`` fits."""
    for size in range(start_size, _MIN_FONT_SIZE - 1, -1):
        font = _font(size)
        if draw.textlength(text, font=font) <= max_width:
            return font
    return _font(_MIN_FONT_SIZE)


def render_tile(deck, tile: Tile) -> bytes:
    """Render a Tile to the deck's native key image format."""
    image = PILHelper.create_key_image(deck, background=tile.bg)
    draw = ImageDraw.Draw(image)
    max_width = image.width - 2 * _PADDING

    lines = [line for line in tile.lines if line]
    if lines:
        fonts = []
        for i, line in enumerate(lines):
            start = _BIG_FONT_SIZE if (tile.big and i == 0) else _SMALL_FONT_SIZE
            fonts.append(_fit_font(draw, line, max_width, start))

        heights = []
        for line, font in zip(lines, fonts):
            box = draw.textbbox((0, 0), line, font=font)
            heights.append(box[3] - box[1])
        total = sum(heights) + _LINE_SPACING * (len(lines) - 1)

        y = max((image.height - total) // 2, _PADDING)
        for line, font, height in zip(lines, fonts, heights):
            # Center manually (no `anchor=`: the bitmap fallback font does
            # not support it).
            width = draw.textlength(line, font=font)
            draw.text(((image.width - width) / 2, y), line, font=font, fill=tile.fg)
            y += height + _LINE_SPACING

    return PILHelper.to_native_key_format(deck, image)


def truncate(text: str, limit: int = 12) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"
