"""Rendering pipeline: photo -> MP4 + GIF + PNGs."""
import os
import shutil
import subprocess
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .animator import PortraitAnimator
from .config import Config
from .glyphs import build_ramp
from .imageprep import Face, load_image, prepare


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("FFmpeg not found. Run:  pip install imageio-ffmpeg")


def _build(photo: str, cfg: Config, face: Optional[Face] = None, detect: bool = True):
    pil = load_image(photo)
    cfg = cfg.fit_to_image(pil.width, pil.height)       # grid takes the image's own shape
    crop, grid, face, frel = prepare(pil, cfg, face=face, detect=detect)
    ramp = build_ramp(cfg.cell_w, cfg.cell_h, cfg.chars, cfg.levels)
    return crop, PortraitAnimator(cfg, grid, ramp, frel), cfg


def preview_final(photo: str, cfg: Config, face: Optional[Face] = None, detect: bool = True) -> Image.Image:
    """Render just the finished portrait (fast) so framing can be checked."""
    _, anim, cfg = _build(photo, cfg, face, detect)
    frame = int((cfg.lead_seconds + cfg.form_seconds + 0.8) * cfg.fps)
    return Image.fromarray(anim.render(frame))


def generate(photo: str, out_dir: str, cfg: Config,
             progress: Optional[Callable[[int, int], None]] = None,
             make_gif: bool = True, face: Optional[Face] = None, detect: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    crop, anim, cfg = _build(photo, cfg, face, detect)
    crop.save(os.path.join(out_dir, "source_crop.png"))

    mp4 = os.path.join(out_dir, "portrait_animation.mp4")
    gif = os.path.join(out_dir, "portrait_animation.gif")
    png = os.path.join(out_dir, "final_portrait.png")

    W, H, total = cfg.canvas_w, cfg.canvas_h, cfg.total_frames
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(cfg.fps), "-i", "-"]
    if cfg.audio:
        cmd += ["-i", cfg.audio]
    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black", "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if cfg.audio:
        cmd += ["-c:a", "aac", "-shortest"]
    cmd.append(mp4)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    gif_frames, last = [], None
    gif_w = 360
    gif_h = int(round(H * gif_w / W))
    try:
        for f in range(total):
            frame = anim.render(f)
            proc.stdin.write(frame.tobytes())
            if f % 3 == 0 or f == total - 1:
                gif_frames.append(Image.fromarray(frame).resize((gif_w, gif_h), Image.Resampling.LANCZOS))
            last = frame
            if progress:
                progress(f + 1, total)
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError("FFmpeg failed while encoding the MP4.")

    Image.fromarray(last).save(png)

    if make_gif and gif_frames:
        # one shared palette built from frames across the whole animation
        picks = [gif_frames[i] for i in np.linspace(0, len(gif_frames) - 1, 8).astype(int)]
        sheet = Image.new("RGB", (gif_w * len(picks), gif_h))
        for i, im in enumerate(picks):
            sheet.paste(im, (i * gif_w, 0))
        pal = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
        idxd = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in gif_frames]
        idxd[0].save(gif, save_all=True, append_images=idxd[1:], duration=100, loop=0, optimize=False)
    return mp4, gif, png
