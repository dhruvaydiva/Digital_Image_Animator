"""All tunable settings live here."""
from dataclasses import dataclass, replace
from typing import Optional, Tuple


@dataclass
class Config:
    # ---- glyph grid -------------------------------------------------
    cols: int = 120            # glyphs across (set automatically from the image shape)
    rows: int = 120            # glyphs down
    cell_w: int = 5            # PARTICLE SIZE: pixel width of one glyph cell (3 tiny ... 12 large)
    chars: str = ".,-:/1l7IO0"  # CHARACTERS: any text, special characters allowed (e.g. "·:+*#%@█")
    levels: int = 12           # how many different glyphs to use from `chars` (more = smoother tones)

    # ---- shape ------------------------------------------------------
    keep_aspect: bool = True   # True: output keeps the uploaded image's own shape
                               # False: fixed 2:3 portrait with automatic face crop
    target_glyphs: int = 30000 # DETAIL: approx. glyph count (more = finer face, slower render)

    # ---- timing -----------------------------------------------------
    fps: int = 30
    lead_seconds: float = 0.6  # dark intro with a few sparks
    form_seconds: float = 3.4  # particles fly in and form the face
    hold_seconds: float = 3.2  # finished portrait shimmers

    # ---- framing (applied on top of the automatic face crop) --------
    face_focus: float = 0.85   # 0 = whole image, 1 = tight on the detected face (auto face detection)
    zoom: float = 1.0          # >1 = tighter on the face, <1 = wider
    shift_x: float = 0.0       # -0.5 .. 0.5  (move crop left / right)
    shift_y: float = 0.0       # -0.5 .. 0.5  (move crop up / down)

    # ---- look -------------------------------------------------------
    saturation: float = 1.4
    contrast_clip: float = 2.2  # CLAHE strength
    sharpen: float = 1.0        # edge sharpness (0 = soft, 2 = crisp)
    face_boost: float = 1.0    # extra local contrast on the face (0 = off)
    vignette: float = 0.35      # darkens edges/background so the face pops (0 = off)
    isolate: float = 0.0        # extra background dimming around the face (0 = off, 1 = strong)
    bloom: float = 0.22         # glow strength once settled
    bg: Tuple[int, int, int] = (2, 3, 8)
    seed: int = 2026

    # ---- vertical "reel" layout with captions -----------------------
    reel: bool = True
    caption_top: str = "And somehow"
    caption_sub: str = "it turned interesting.."
    reel_top: int = 160        # space reserved for captions

    # ---- optional audio file muxed into the MP4 ---------------------
    audio: Optional[str] = None

    # ---- derived ----------------------------------------------------
    @property
    def cell_h(self) -> int:
        return max(4, int(round(self.cell_w * 1.5)))   # cells are taller than wide

    def fit_to_image(self, width: int, height: int) -> "Config":
        """Return a copy whose glyph grid has the same shape as the image."""
        if not self.keep_aspect:
            return self
        a = width / float(height)
        k = self.cell_h / float(self.cell_w)           # cells are taller than wide
        rows = int(round((self.target_glyphs / (k * a)) ** 0.5 / 2)) * 2
        rows = max(40, min(rows, 420))
        cols = max(40, min(int(round(k * a * rows)), 600))
        return replace(self, cols=cols, rows=rows)

    @property
    def grid_w(self) -> int:
        return self.cols * self.cell_w

    @property
    def grid_h(self) -> int:
        return self.rows * self.cell_h

    @property
    def aspect(self) -> float:
        return self.grid_w / self.grid_h

    @property
    def canvas_w(self) -> int:
        return self.grid_w

    @property
    def canvas_h(self) -> int:
        return self.grid_h + self.reel_top + 40 if self.reel else self.grid_h

    @property
    def origin_y(self) -> int:
        return self.reel_top if self.reel else 0

    @property
    def total_frames(self) -> int:
        return int(round((self.lead_seconds + self.form_seconds + self.hold_seconds) * self.fps))
