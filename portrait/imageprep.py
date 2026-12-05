"""Photo loading, face-aware cropping and tone enhancement."""
import os
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import Config

Face = Tuple[int, int, int, int]  # x, y, w, h


def load_image(path: str) -> Image.Image:
    """Open a photo and apply EXIF rotation (phone photos are often sideways)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def detect_face(pil: Image.Image) -> Optional[Face]:
    """Largest frontal face, or None."""
    try:
        base = cv2.data.haarcascades
    except AttributeError:
        return None

    rgb = np.asarray(pil)
    scale = 1.0
    longest = max(rgb.shape[:2])
    if longest > 1100:
        scale = 1100.0 / longest
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    min_side = max(40, min(gray.shape) // 12)

    for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        path = os.path.join(base, name)
        if not os.path.exists(path):
            continue
        det = cv2.CascadeClassifier(path)
        if det.empty():
            continue
        faces = det.detectMultiScale(gray, 1.1, 5, minSize=(min_side, min_side))
        if len(faces):
            x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
            return (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
    return None


def compute_box(img_w: int, img_h: int, cfg: Config, face: Optional[Face]):
    """Crop rectangle (left, top, right, bottom) with the grid's aspect ratio.

    face_focus blends between the whole image (0) and a tight head crop (1),
    so the face receives many more glyphs and keeps its detail.
    """
    aspect = cfg.aspect
    full_h = min(img_h, img_w / aspect)
    cx, cy = img_w / 2, img_h * (0.5 if cfg.keep_aspect else 0.44)
    hc = full_h
    if face:
        fx, fy, fw, fh = face
        tight_h = 3.1 * fh                           # head + hair + neck + a little shoulder
        f = min(max(cfg.face_focus if cfg.keep_aspect else 1.0, 0.0), 1.0)
        hc = full_h ** (1 - f) * min(tight_h, full_h) ** f
        fcx, fcy = fx + fw / 2, fy + fh / 2 + 0.10 * hc   # centre so the face sits ~40% from top
        cx = cx * (1 - f) + fcx * f
        cy = cy * (1 - f) + fcy * f
    hc = hc / cfg.zoom
    wc = hc * aspect
    left = cx - wc / 2 + cfg.shift_x * wc
    top = cy - hc / 2 + cfg.shift_y * hc

    k = min(1.0, img_w / wc, img_h / hc)            # never exceed the photo
    wc, hc = wc * k, hc * k
    left = min(max(left, 0), img_w - wc)
    top = min(max(top, 0), img_h - hc)
    return (left, top, left + wc, top + hc)


def enhance_to_grid(crop: Image.Image, cfg: Config, face_rel: Optional[Tuple[float, float, float]] = None) -> np.ndarray:
    """Return a (rows, cols, 3) uint8 array: one pixel per glyph cell.

    face_rel = (cx, cy, radius) of the face inside the crop, each 0..1 of crop size.
    """
    big = crop.resize((cfg.cols * 4, cfg.rows * 4), Image.Resampling.LANCZOS)
    rgb = np.asarray(big).copy()
    H4, W4 = rgb.shape[:2]

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=cfg.contrast_clip, tileGridSize=(6, 6))
    lab[..., 0] = clahe.apply(lab[..., 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * cfg.saturation, 0, 255)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    # face mask (soft ellipse) used for the extra face detail + the vignette centre
    fmask = None
    if face_rel is not None:
        fcx, fcy, fr = face_rel
        yy, xx = np.mgrid[0:H4, 0:W4].astype(np.float32)
        d = np.hypot((xx / W4 - fcx) * (W4 / H4), (yy / H4 - fcy) / 1.2) / max(fr, 1e-3)
        fmask = np.clip(1.6 - d, 0, 1)[..., None].astype(np.float32)

    if cfg.sharpen > 0:                               # unsharp mask at two scales: fine + medium detail
        fine = cv2.GaussianBlur(rgb, (0, 0), 1.6)
        mid = cv2.GaussianBlur(rgb, (0, 0), 5)
        rgb = cv2.addWeighted(rgb, 1 + 0.7 * cfg.sharpen, fine, -0.7 * cfg.sharpen, 0)
        rgb = cv2.addWeighted(rgb, 1 + 0.25 * cfg.sharpen, mid, -0.25 * cfg.sharpen, 0)

    if fmask is not None and cfg.face_boost > 0:      # local contrast on the face only
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        face_l = cv2.createCLAHE(clipLimit=2.0 + 2.0 * cfg.face_boost, tileGridSize=(10, 10)).apply(lab[..., 0])
        w = fmask[..., 0] * min(1.0, 0.6 * cfg.face_boost)
        lab[..., 0] = np.clip(lab[..., 0] * (1 - w) + face_l * w, 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    small = cv2.resize(rgb, (cfg.cols, cfg.rows), interpolation=cv2.INTER_AREA).astype(np.float32)

    if face_rel is not None:                          # expose for the FACE: bright backgrounds must not push it dark
        fcx, fcy, fr = face_rel
        yy, xx = np.mgrid[0:cfg.rows, 0:cfg.cols].astype(np.float32)
        d = np.hypot((xx / (cfg.cols - 1) - fcx) * (cfg.cols / cfg.rows) * 1.5, (yy / (cfg.rows - 1) - fcy) / 1.2)
        inner = d < fr * 0.8
        if inner.sum() > 20:
            ym = float((small[inner] @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
            small *= float(np.clip(170.0 / max(ym, 1.0), 0.8, 2.2))
            small = np.clip(small, 0, 255)
            if cfg.isolate > 0:                       # optional: background may never outshine the face
                asp = (cfg.cols * cfg.cell_w) / float(cfg.rows * cfg.cell_h)
                dd0 = np.hypot((xx / (cfg.cols - 1) - fcx) * asp, yy / (cfg.rows - 1) - fcy) / max(fr, 1e-3)
                w = np.clip((dd0 - 0.85) / 0.6, 0, 1) * cfg.isolate
                lm = small @ np.array([0.299, 0.587, 0.114], np.float32)
                cap = np.minimum(1.0, 0.55 * ym * float(np.clip(165.0 / max(ym, 1.0), 0.8, 2.2)) / np.maximum(lm, 1.0))
                small *= (1 - w + w * cap)[..., None]

    if cfg.vignette > 0:                              # fade bright backgrounds to black, centred on the FACE
        yy, xx = np.mgrid[0:cfg.rows, 0:cfg.cols].astype(np.float32)
        if face_rel is not None:
            fcx, fcy, fr = face_rel
            nx = (xx / (cfg.cols - 1) - fcx) / max(0.18, fr * 1.45)
            ny = (yy / (cfg.rows - 1) - fcy) / max(0.24, fr * 2.0)
        else:
            nx = (xx / (cfg.cols - 1) - 0.5) / 0.55
            ny = (yy / (cfg.rows - 1) - 0.46) / 0.62
        r = np.sqrt(nx * nx + ny * ny)
        mask = np.clip(1.0 - cfg.vignette * np.clip(r - 0.55, 0, None) ** 1.6 * 1.8, 0.0, 1.0)
        mask = np.maximum(mask, 0.4)                 # never fully black: the whole picture stays visible
        if face_rel is not None and cfg.isolate > 0:  # subject isolation: background sits well below the face in brightness
            asp = (cfg.cols * cfg.cell_w) / float(cfg.rows * cfg.cell_h)
            dd = np.hypot((xx / (cfg.cols - 1) - fcx) * asp, (yy / (cfg.rows - 1) - fcy)) / max(fr, 1e-3)
            mask *= 1.0 - 0.8 * cfg.isolate * np.clip((dd - 1.5) / 1.1, 0, 1) ** 1.1
        small *= mask[..., None]
    return np.clip(small, 0, 255).astype(np.uint8)


def face_in_crop(box, face: Optional[Face]):
    """(cx, cy, radius) of the face relative to the crop, or None."""
    if not face:
        return None
    l, t, r, b = box
    fx, fy, fw, fh = face
    cw, ch = r - l, b - t
    cx, cy = (fx + fw / 2 - l) / cw, (fy + fh / 2 - t) / ch
    rad = (fh * 0.60) / ch
    if not (-0.2 < cx < 1.2 and -0.2 < cy < 1.2):
        return None
    return (cx, cy, rad)


def prepare(pil: Image.Image, cfg: Config, face: Optional[Face] = None, detect: bool = True):
    """pil -> (crop image, grid rgb array, face, face position inside crop)."""
    if detect and face is None:
        face = detect_face(pil)
    box = compute_box(pil.width, pil.height, cfg, face)
    crop = pil.crop(tuple(int(round(v)) for v in box))
    frel = face_in_crop(box, face)
    return crop, enhance_to_grid(crop, cfg, frel), face, frel
