#!/usr/bin/env python3
"""
Dense Glyph + Particle Portrait Animator

    python main.py                      -> opens the GUI
    python main.py photo.jpg            -> renders MP4 + GIF + PNG into ./output
    python main.py photo.jpg --help-all -> see every option
"""
import argparse
import sys


def run_cli(argv):
    from portrait import Config, generate, preview_final

    ap = argparse.ArgumentParser(description="Dense glyph + particle portrait animator")
    ap.add_argument("photo", help="path to a face photo (JPG/PNG/WEBP...)")
    ap.add_argument("-o", "--out", default="output", help="output folder (default: output)")
    ap.add_argument("--preview", action="store_true", help="only render the finished portrait (fast)")
    ap.add_argument("--no-gif", action="store_true", help="skip GIF export")
    ap.add_argument("--fixed-frame", action="store_true", help="force 2:3 portrait + auto face crop instead of keeping the image shape")
    ap.add_argument("--reel", action="store_true", help="add caption area on top")
    ap.add_argument("--no-reel", action="store_true", help="no captions / 9:16 layout (portrait only)")
    ap.add_argument("--top", default=None, help="caption line 1")
    ap.add_argument("--sub", default=None, help="caption line 2")
    ap.add_argument("--size", type=int, default=5, help="particle (glyph cell) width in px: 3 tiny ... 12 large (default 6)")
    ap.add_argument("--detail", type=int, default=30000, help="approx. number of glyphs (more = finer face, slower)")
    ap.add_argument("--chars", default=None, help='characters to use, e.g. --chars ".:+*#%%@" (special characters allowed)')
    ap.add_argument("--preset", default=None, help="character preset: reference, digits, binary, dots, blocks, symbols, special, letters")
    ap.add_argument("--levels", type=int, default=12, help="how many of the characters to use as tone levels")
    ap.add_argument("--face-focus", type=float, default=0.85, help="0 = whole image, 1 = tight on the detected face")
    ap.add_argument("--sharpness", type=float, default=1.0, help="edge sharpness 0..2")
    ap.add_argument("--face-boost", type=float, default=1.0, help="extra contrast on the face 0..2")
    ap.add_argument("--face", default=None, help="face box x,y,w,h in image pixels (use when auto-detect misses)")
    ap.add_argument("--zoom", type=float, default=1.0, help="crop zoom (>1 tighter on face)")
    ap.add_argument("--shift-x", type=float, default=0.0, help="move crop horizontally (-0.5..0.5)")
    ap.add_argument("--shift-y", type=float, default=0.0, help="move crop vertically (-0.5..0.5)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--form", type=float, default=3.4, help="seconds for the face to form")
    ap.add_argument("--hold", type=float, default=3.2, help="seconds to hold the finished face")
    ap.add_argument("--isolate", type=float, default=0.0, help="dim background around the face (0 = off, 1 = strong)")
    ap.add_argument("--vignette", type=float, default=0.35, help="darken background (0 = off)")
    ap.add_argument("--saturation", type=float, default=1.4)
    ap.add_argument("--audio", default=None, help="optional audio file to add to the MP4")
    a = ap.parse_args(argv)

    from portrait.glyphs import PRESETS
    chars = a.chars if a.chars else PRESETS.get(a.preset or "reference", PRESETS["reference"])
    cfg = Config(cell_w=max(3, a.size), target_glyphs=a.detail, chars=chars, levels=a.levels,
                 face_focus=a.face_focus, sharpen=a.sharpness, face_boost=a.face_boost, reel=a.reel and not a.no_reel, keep_aspect=not a.fixed_frame, zoom=a.zoom, shift_x=a.shift_x, shift_y=a.shift_y,
                 fps=a.fps, form_seconds=a.form, hold_seconds=a.hold,
                 vignette=a.vignette, isolate=a.isolate, saturation=a.saturation, audio=a.audio)
    if a.top is not None:
        cfg.caption_top = a.top
    if a.sub is not None:
        cfg.caption_sub = a.sub

    face = tuple(int(float(v)) for v in a.face.split(",")) if a.face else None
    if face is None:
        from portrait.imageprep import detect_face, load_image
        face = detect_face(load_image(a.photo))
        if face is None:
            print("Note: no face auto-detected (needs opencv-python 4.x). Use --face x,y,w,h to point at it.")
    import os
    if a.preview:
        os.makedirs(a.out, exist_ok=True)
        path = os.path.join(a.out, "preview.png")
        preview_final(a.photo, cfg, face=face, detect=False).save(path)
        print("Saved", path)
        return

    def prog(i, n):
        print(f"\rRendering frame {i}/{n}", end="", flush=True)

    mp4, gif, png = generate(a.photo, a.out, cfg, progress=prog, make_gif=not a.no_gif, face=face, detect=False)
    print(f"\nDone!\n  MP4: {mp4}\n  GIF: {gif}\n  PNG: {png}")


def main():
    if len(sys.argv) > 1:
        run_cli(sys.argv[1:])
    else:
        from portrait.gui import launch
        launch()


if __name__ == "__main__":
    main()
