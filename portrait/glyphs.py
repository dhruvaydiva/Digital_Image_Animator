"""
Glyph atlas.

Every candidate character is rendered once at 4x supersampling, measured for
"ink coverage", and sorted. The brightness ramp is therefore ordered by how
much light each glyph REALLY emits in this font - not by a hand-written
string - which is what gives the photographic tonal accuracy.
"""
import os
from dataclasses import dataclass
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CHARS = ".,-:/1l7IO0"   # same reference glyph set as the web version

_FONT_PATHS = [
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/lucon.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
]


def load_mono_font(size: int):
    for path in _FONT_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:                                    # Pillow can find DejaVu by name
        return ImageFont.truetype("DejaVuSansMono.ttf", size)
    except OSError:
        pass
    try:
        return ImageFont.load_default(size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


@dataclass
class Ramp:
    alpha: np.ndarray       # (K, cell_h*cell_w) float32, index 0 = blank
    chars: List[str]


PRESETS = {
    "reference": ".,-:/1l7IO0",
    "digits": "0123456789",
    "binary": "01",
    "dots": "·.:;+*oO0@",
    "blocks": "░▒▓█",
    "symbols": ".:-=+*#%@",
    "special": "·•:;+×*◦○●◆★#%&@",
    "letters": ".-:ilrcvunxzjftLCJUYXZO0QDB8@",
}


def build_ramp(cell_w: int, cell_h: int, chars: str = DEFAULT_CHARS, levels: int = 12) -> Ramp:
    candidates = [c for c in dict.fromkeys(chars) if not c.isspace()] or list(DEFAULT_CHARS)
    ss = 4
    probe = load_mono_font(100)
    advance = probe.getlength("0") / 100.0 or 0.6
    font = load_mono_font(max(4, int(round(cell_w / advance * ss))))
    bb = font.getbbox("0")
    digit_h = bb[3] - bb[1]
    y0 = (cell_h * ss - digit_h) / 2.0 - bb[1]

    tiles = {}
    for ch in candidates:
        img = Image.new("L", (cell_w * ss, cell_h * ss), 0)
        x0 = (cell_w * ss - font.getlength(ch)) / 2.0
        ImageDraw.Draw(img).text((x0, y0), ch, font=font, fill=255)
        small = img.resize((cell_w, cell_h), Image.Resampling.BOX)
        tiles[ch] = np.asarray(small, dtype=np.float32) / 255.0

    ranked = sorted(tiles, key=lambda c: tiles[c].mean())
    cover = np.array([tiles[c].mean() for c in ranked])
    ranked = [c for c, v in zip(ranked, cover) if v > 0.003]   # drops glyphs the font cannot draw
    if not ranked:
        return build_ramp(cell_w, cell_h, DEFAULT_CHARS, levels)
    cover = np.array([tiles[c].mean() for c in ranked])
    levels = max(1, min(levels, len(ranked)))

    chosen: List[str] = []
    for target in np.linspace(cover.min(), cover.max(), levels):
        order = np.argsort(np.abs(cover - target))
        for j in order:
            if ranked[j] not in chosen:
                chosen.append(ranked[j])
                break
    chosen.sort(key=lambda c: tiles[c].mean())

    alpha = np.zeros((len(chosen) + 1, cell_h * cell_w), np.float32)
    for i, ch in enumerate(chosen, start=1):
        alpha[i] = tiles[ch].ravel()
    return Ramp(alpha=alpha, chars=[" "] + chosen)
