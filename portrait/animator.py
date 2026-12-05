"""
Vectorised renderer.

All glyphs are blitted with NumPy (np.bincount scatter-add), so a 14,400-glyph
frame renders in a fraction of a second instead of a slow per-glyph PIL loop.

Animation recipe (matches the reference reel):
  1. A few sparks glow near the centre of the face.
  2. Glyphs burst out of that small cloud on curved, swirling paths, flickering
     through random characters, brightest/centre pixels first.
  3. Each glyph "resolves" into the exact character + colour for its pixel.
  4. The finished portrait shimmers: soft breathing, a light sweep, a few
     glyphs flickering to neighbouring characters.
"""
import numpy as np
import cv2
from PIL import Image, ImageDraw

from .config import Config
from .glyphs import Ramp, load_mono_font

SPARK = np.array([1.0, 0.86, 0.62], np.float32)


def _find_bold_font(size):
    import os
    from PIL import ImageFont
    for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return load_mono_font(size)


class PortraitAnimator:
    def __init__(self, cfg: Config, grid_rgb: np.ndarray, ramp: Ramp, face_rel=None):
        self.cfg = cfg
        self.tiles = ramp.alpha
        K = self.tiles.shape[0]
        self.K = K
        N = cfg.cols * cfg.rows
        self.N = N
        rng = np.random.default_rng(cfg.seed)

        rgb = grid_rgb.reshape(-1, 3).astype(np.float32) / 255.0
        lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        lo, hi = np.percentile(lum, [1, 99])
        lum = np.clip((lum - lo) / (hi - lo + 1e-6), 0, 1)
        self.lum = lum

        # glyph chosen ONLY by brightness (no randomness -> faithful tones)
        idx = 1 + (lum ** 0.9 * (K - 1)).astype(np.int32)
        idx = np.clip(idx, 1, K - 1)
        idx[lum < 0.035] = 0
        self.idx = idx

        # colour: photo hue, lifted so thin glyphs stay vivid on black
        chroma = rgb / (rgb.max(1, keepdims=True) + 1e-3)
        value = np.clip(0.38 + 0.85 * lum, 0, 1)[:, None]
        self.col = np.clip((0.70 * chroma + 0.30 * np.clip(rgb * 1.6, 0, 1)) * value, 0, 1).astype(np.float32)

        # targets
        cw, ch, oy = cfg.cell_w, cfg.cell_h, cfg.origin_y
        c_idx = np.tile(np.arange(cfg.cols), cfg.rows)
        r_idx = np.repeat(np.arange(cfg.rows), cfg.cols)
        self.tx = (c_idx * cw).astype(np.float32)
        self.ty = (r_idx * ch + oy).astype(np.float32)

        # emitter: small cloud near the middle of the face
        if face_rel is not None:                       # burst starts exactly at the face
            cx0, cy0 = face_rel[0] * cfg.grid_w, face_rel[1] * cfg.grid_h + oy
        else:
            cx0, cy0 = cfg.grid_w / 2, cfg.grid_h * 0.45 + oy
        self.sx = (cx0 + rng.normal(0, cfg.grid_w * 0.045, N)).astype(np.float32)
        self.sy = (cy0 + rng.normal(0, cfg.grid_h * 0.045, N)).astype(np.float32)

        dist = np.hypot(self.tx - cx0, self.ty - cy0)
        dist /= dist.max()
        delay = 0.55 * dist ** 0.9 + 0.12 * (1 - lum) + 0.25 * rng.random(N)
        delay = (delay - delay.min()) / (delay.max() - delay.min()) * 0.62
        self.delay = delay.astype(np.float32)
        self.dur = (0.28 + 0.10 * rng.random(N)).astype(np.float32)
        self.swirl = ((rng.random(N) - 0.5) * 1.3).astype(np.float32)
        self.phase = rng.uniform(0, 2 * np.pi, N).astype(np.float32)

        # tile pixel offsets
        oyy, oxx = np.meshgrid(np.arange(ch), np.arange(cw), indexing="ij")
        self.ox = oxx.ravel().astype(np.int32)
        self.oyo = oyy.ravel().astype(np.int32)

        self.caption = self._build_caption() if cfg.reel else None

    # ------------------------------------------------------------------
    def _build_caption(self):
        cfg = self.cfg
        img = Image.new("RGBA", (cfg.canvas_w, cfg.canvas_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        big, small = _find_bold_font(54), _find_bold_font(26)
        if cfg.caption_top:
            w = d.textlength(cfg.caption_top, font=big)
            d.text(((cfg.canvas_w - w) / 2, 34), cfg.caption_top, font=big, fill=(255, 255, 255, 255))
        if cfg.caption_sub:
            w = d.textlength(cfg.caption_sub, font=small)
            d.text(((cfg.canvas_w - w) / 2 + 60, 104), cfg.caption_sub, font=small, fill=(190, 245, 20, 255))
        arr = np.asarray(img).astype(np.float32)
        return arr[..., :3], arr[..., 3:4] / 255.0

    # ------------------------------------------------------------------
    def render(self, f: int) -> np.ndarray:
        cfg = self.cfg
        W, H = cfg.canvas_w, cfg.canvas_h
        t = f / cfg.fps
        u = (t - cfg.lead_seconds) / cfg.form_seconds

        q = np.clip((u - self.delay) / self.dur, 0, 1)
        p = 1 - (1 - q) ** 3
        s = np.sin(np.pi * q) * self.swirl
        dx, dy = self.tx - self.sx, self.ty - self.sy
        x = self.sx + dx * p - dy * s
        y = self.sy + dy * p + dx * s

        flying = (q > 0) & (q < 1)
        settled = q >= 1
        alpha = np.where(q > 0, np.clip(q / 0.18, 0, 1), 0.0).astype(np.float32)

        rng = np.random.default_rng(cfg.seed * 7919 + f)
        r = rng.random(self.N)

        # glyph: scramble while flying, resolve as q -> 1
        g = self.idx.copy()
        scr = flying & (r < (1 - q) ** 0.7)
        g[scr] = rng.integers(1, self.K, int(scr.sum()))

        # colour: hot sparks while flying -> true photo colour when settled
        fly = (1 - q)[:, None]
        col = self.col * (1 - 0.55 * fly) + SPARK * 0.55 * fly
        gain = (1 + 0.6 * (1 - q)).astype(np.float32)

        # hold: shimmer, light sweep, tiny flicker
        t_hold = max(0.0, t - cfg.lead_seconds - cfg.form_seconds)
        shimmer = 0.94 + 0.06 * np.sin(2 * np.pi * 0.5 * t + self.phase)
        sweep_y = ((t_hold * 0.28) % 1.5 - 0.25) * cfg.grid_h + cfg.origin_y
        sweep = 0.35 * np.exp(-((self.ty - sweep_y) / (0.05 * cfg.grid_h)) ** 2)
        gain = gain * np.where(settled, shimmer * (1 + sweep), 1.0)
        flick = settled & (u > 1.0) & (r > 0.988)
        g[flick] = np.clip(g[flick] + rng.integers(-2, 3, int(flick.sum())), 1, self.K - 1)

        # ---- scatter-add all glyph tiles ------------------------------
        sel = np.nonzero(alpha > 0.01)[0]
        canvas = np.zeros((H, W, 3), np.float32)
        if sel.size:
            px = np.rint(x[sel]).astype(np.int32)
            py = np.rint(y[sel]).astype(np.int32)
            wgt = self.tiles[g[sel]] * (alpha[sel] * gain[sel])[:, None]
            X = px[:, None] + self.ox[None, :]
            Y = py[:, None] + self.oyo[None, :]
            ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            flat = (Y * W + X)[ok]
            for c in range(3):
                vals = (wgt * col[sel, c][:, None])[ok]
                canvas[..., c] = np.bincount(flat, weights=vals, minlength=H * W).reshape(H, W)

        # soft glow (stronger while particles are in flight)
        fly_frac = min(1.0, float(flying.mean()) * 3)
        glow = cfg.bloom + 0.45 * fly_frac
        canvas += cv2.GaussianBlur(canvas, (0, 0), 2.6) * glow

        out = canvas * 255.0 + np.array(cfg.bg, np.float32)
        if self.caption is not None:
            cap_rgb, cap_a = self.caption
            out = out * (1 - cap_a) + cap_rgb * cap_a
        return np.clip(out, 0, 255).astype(np.uint8)
