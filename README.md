# Dense Glyph + Particle Portrait Animator

Turns a face photo into a vertical (9:16) reel: sparks gather into a glowing
cloud, burst outward, and ~14,400 tiny coloured digits/symbols resolve into
your portrait, which then shimmers.

## Two ways to use it

1. **Web version (no install):** open `web/index.html` in Chrome/Edge/Safari,
   upload a photo, adjust sliders, and use *Download video* (browser recording).
2. **Python version (best quality MP4 + GIF + captions):** see below.

Both use the same glyph set (`. , - : / 1 l 7 I O 0`) and the same animation.

## Quick start (Python)

```bash
pip install -r requirements.txt
python main.py                  # GUI (pick photo, live crop preview, generate)
python main.py me.jpg           # command line -> ./output
python main.py me.jpg --preview # only the finished frame (~1 second)
```

Windows: double-click `run_windows.bat`.  Mac/Linux: `./run_mac_linux.sh`.
(GUI needs Tkinter: it ships with Python on Windows/macOS; on Ubuntu run
`sudo apt install python3-tk`.)

Outputs (in `output/`): `portrait_animation.mp4`, `portrait_animation.gif`,
`final_portrait.png`, `source_crop.png`.

## Particle size, characters, face accuracy (new)

Faces look wrong when the glyphs are too big to hold eyes/lips, or when the whole
photo (not the face) gets the glyphs. These controls fix that:

| What | CLI | GUI / web |
|------|-----|-----------|
| Particle size (3 tiny ... 12 large) | `--size 4` | *Particle size* slider |
| Number of glyphs (finer face) | `--detail 40000` | *Detail* slider |
| Your own characters, special ones too | `--chars "·•:;+×*◦○●◆★#%&@"` | *Characters* box |
| Ready-made sets | `--preset special` (reference, digits, binary, dots, blocks, symbols, special, letters) | *Character preset* menu |
| How many tone levels to use | `--levels 14` | automatic |
| Zoom onto the face (0 whole image, 1 tight) | `--face-focus 0.85` | *Face focus* slider |
| Edge sharpness / face contrast | `--sharpness 1.5 --face-boost 1` | *Sharpness* slider |
| Tell it where the face is | `--face x,y,w,h` | **click on the face** in the preview |

Best recipe for an accurate face: `python main.py me.jpg --size 4 --detail 40000 --preset special`.
Characters are sorted automatically by how much ink they draw, so tones stay correct
for any set you type. Special characters need a font that has them (DejaVu Sans Mono
works on every OS); a character the font cannot draw is skipped.
Face auto-detection needs `opencv-python` 4.x. If it finds nothing, use `--face` or click the face.
The background is dimmed around the face so it never outshines it; `--vignette 0` turns that off.

## Image shape

By default the animation **keeps your image's own shape** (square, wide or tall); the
glyph grid is sized to match. Use `--fixed-frame` (or untick the GUI box) for the
old 2:3 portrait with automatic face crop, and `--reel` for the caption area.

## Getting the best result

* Use a **sharp, front-facing, well-lit** photo, ideally with a darker background.
* Check `source_crop.png` / the GUI preview. If framing is off, use
  `--zoom 1.2 --shift-y -0.05` (CLI) or the sliders (GUI).
* Too bright / washed out background? raise `--vignette 0.9`.
* Want more vivid colour? `--saturation 1.5`.
* Plain portrait without captions: `--no-reel`.
* Custom captions: `--top "My brain at 2am" --sub "let's do something.."`.
* Add music: `--audio song.mp3`.

## How it works (and why it's accurate)

| Step | File | What happens |
|------|------|--------------|
| Load | `imageprep.py` | EXIF-rotates phone photos, detects the face, crops head+hair at a 2:3 ratio |
| Enhance | `imageprep.py` | CLAHE contrast, saturation boost, sharpen, background vignette, one pixel per glyph |
| Glyphs | `glyphs.py` | Renders `0-9 / \| - : ; . ...` once and **sorts them by measured ink coverage**, so brightness maps to glyph weight exactly |
| Animate | `animator.py` | Vectorised NumPy renderer: spark cloud -> swirling burst -> glyph scramble -> resolve -> shimmer |
| Export | `export.py` | Pipes frames to FFmpeg (H.264 MP4) and builds a palette-stable GIF |

Everything tunable is in `portrait/config.py` (grid size `cols/rows`, cell
size, timings, glow, colours).
