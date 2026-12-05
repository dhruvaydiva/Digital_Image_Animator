"""Tkinter GUI: pick a photo, adjust the crop live, preview, then render."""
import os
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .config import Config
from .export import generate, preview_final
from .glyphs import PRESETS
from .imageprep import compute_box, detect_face, load_image

BG, FG, ACCENT = "#0b0d13", "#cbd1dc", "#f3c27b"
PREVIEW = 340


class App:
    def __init__(self, root):
        self.root = root
        self.photo = None
        self.pil = None
        self.face = None
        self.tkimg = None

        root.title("Dense Glyph + Particle Portrait")
        root.configure(bg=BG)
        root.resizable(False, False)

        tk.Label(root, text="GLYPH + PARTICLE PORTRAIT", font=("Arial", 17, "bold"),
                 fg=ACCENT, bg=BG).grid(row=0, column=0, columnspan=2, pady=(16, 2))
        tk.Label(root, text="Pick a front-facing photo, tune the crop, then generate.",
                 fg=FG, bg=BG).grid(row=1, column=0, columnspan=2, pady=(0, 10))

        # ---- left: preview ----
        left = tk.Frame(root, bg=BG)
        left.grid(row=2, column=0, padx=16, sticky="n")
        self.canvas = tk.Canvas(left, width=PREVIEW, height=PREVIEW, bg="#151824", highlightthickness=0)
        self.canvas.pack()
        self.fname = tk.Label(left, text="No image selected", fg="#aab3c3", bg=BG)
        self.fname.pack(pady=6)
        tk.Button(left, text="SELECT PHOTO", command=self.select_photo, bg="#263247", fg="white",
                  relief="flat", font=("Arial", 11, "bold"), padx=16, pady=8).pack()

        tk.Button(left, text="PREVIEW FINAL FRAME", command=self.preview, bg="#263247", fg="white",
                  relief="flat", font=("Arial", 10, "bold"), padx=14, pady=7).pack(pady=(10, 4), fill="x")
        self.go = tk.Button(left, text="GENERATE MP4 + GIF", command=self.start, bg="#b86b35",
                            fg="white", relief="flat", font=("Arial", 12, "bold"), padx=14, pady=10)
        self.go.pack(fill="x")
        self.canvas.bind("<Button-1>", self.click_face)
        # ---- right: controls ----
        holder = tk.Frame(root, bg=BG)
        holder.grid(row=2, column=1, padx=(0, 8), sticky="n")
        avail = max(300, root.winfo_screenheight() - 330)
        sc = tk.Canvas(holder, width=340, height=min(560, avail), bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(holder, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sc.pack(side="left")
        sb.pack(side="left", fill="y")
        right = tk.Frame(sc, bg=BG)
        sc.create_window((0, 0), window=right, anchor="nw")
        right.bind("<Configure>", lambda _e: sc.configure(scrollregion=sc.bbox("all")))
        root.bind_all("<MouseWheel>", lambda e: sc.yview_scroll(int(-e.delta / 120) if e.delta else 0, "units"))
        root.bind_all("<Button-4>", lambda e: sc.yview_scroll(-1, "units"))
        root.bind_all("<Button-5>", lambda e: sc.yview_scroll(1, "units"))
        self.focus = self._slider(right, "Face focus (0 whole image → 1 tight face)", 0.0, 1.0, 0.85)
        self.zoom = self._slider(right, "Zoom (tighter →)", 1.0, 3.0, 1.0)
        self.sx = self._slider(right, "Shift left / right", -0.5, 0.5, 0.0)
        self.sy = self._slider(right, "Shift up / down", -0.5, 0.5, 0.0)
        self.vig = self._slider(right, "Dark edges (vignette)", 0.0, 1.0, 0.35)
        self.iso = self._slider(right, "Dim background around face", 0.0, 1.0, 0.0)
        self.sat = self._slider(right, "Colour saturation", 0.6, 2.0, 1.25)
        self.sharp = self._slider(right, "Sharpness", 0.0, 2.0, 1.0)
        self.size = self._slider(right, "Particle size (px, smaller = finer)", 3, 12, 5, res=1)
        self.detail = self._slider(right, "Detail (glyph count, thousands)", 6, 45, 30, res=1)
        tk.Label(right, text="Character preset", fg=FG, bg=BG).pack(anchor="w")
        self.preset = tk.StringVar(value="reference")
        cb = ttk.Combobox(right, textvariable=self.preset, values=list(PRESETS) + ["custom"], state="readonly", width=20)
        cb.pack(anchor="w", pady=(0, 4))
        cb.bind("<<ComboboxSelected>>", lambda _e: self.chars_var.set(PRESETS.get(self.preset.get(), self.chars_var.get())))
        self.chars_var = self._entry(right, "Characters (type any, special ones too)", PRESETS["reference"])

        self.keep = tk.BooleanVar(value=True)
        tk.Checkbutton(right, text="Keep my image's original shape (no fixed frame)", variable=self.keep,
                       command=self.draw_preview, fg=FG, bg=BG, selectcolor="#151824",
                       activebackground=BG, activeforeground=FG).pack(anchor="w", pady=(8, 0))
        self.reel = tk.BooleanVar(value=False)
        tk.Checkbutton(right, text="Reel layout with captions (9:16)", variable=self.reel,
                       fg=FG, bg=BG, selectcolor="#151824", activebackground=BG,
                       activeforeground=FG).pack(anchor="w", pady=(2, 2))
        self.top = self._entry(right, "Caption line 1", "And somehow")
        self.sub = self._entry(right, "Caption line 2", "it turned interesting..")



        self.bar = ttk.Progressbar(root, length=700, mode="determinate")
        self.bar.grid(row=3, column=0, columnspan=2, pady=(14, 2))
        self.status = tk.Label(root, text="Ready", fg=ACCENT, bg=BG)
        self.status.grid(row=4, column=0, columnspan=2, pady=(0, 14))

    # ---------- widgets ----------
    def _slider(self, parent, label, lo, hi, val, res=0.01):
        tk.Label(parent, text=label, fg=FG, bg=BG).pack(anchor="w")
        s = tk.Scale(parent, from_=lo, to=hi, resolution=res, orient="horizontal", length=290,
                     bg=BG, fg=FG, troughcolor="#263247", highlightthickness=0,
                     command=lambda _v: self.draw_preview())
        s.set(val)
        s.pack(anchor="w")
        return s

    def _entry(self, parent, label, default):
        tk.Label(parent, text=label, fg=FG, bg=BG).pack(anchor="w")
        v = tk.StringVar(value=default)
        tk.Entry(parent, textvariable=v, width=38).pack(anchor="w", pady=(0, 4))
        return v

    # ---------- logic ----------
    def cfg(self) -> Config:
        c = Config(face_focus=self.focus.get(), sharpen=self.sharp.get(), cell_w=int(self.size.get()),
                   target_glyphs=int(self.detail.get() * 1000), chars=self.chars_var.get() or PRESETS["reference"],
                   levels=max(2, min(24, len(set(self.chars_var.get())))),
                   keep_aspect=self.keep.get(), zoom=self.zoom.get(), shift_x=self.sx.get(), shift_y=self.sy.get(),
                      vignette=self.vig.get(), isolate=self.iso.get(), saturation=self.sat.get(), reel=self.reel.get(),
                      caption_top=self.top.get(), caption_sub=self.sub.get())
        if self.pil is not None:
            c = c.fit_to_image(self.pil.width, self.pil.height)
        return c

    def select_photo(self):
        path = filedialog.askopenfilename(
            title="Select a face photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.heic"), ("All", "*.*")])
        if not path:
            return
        try:
            self.pil = load_image(path)
        except Exception as e:
            messagebox.showerror("Cannot open image", str(e))
            return
        self.photo = path
        self.fname.config(text=os.path.basename(path))
        self.status.config(text="Detecting face...")
        self.root.update_idletasks()
        self.face = detect_face(self.pil)
        self.status.config(text="Face found." if self.face else "No face auto-detected: click on the face in the preview.")
        self.draw_preview()

    def click_face(self, ev):
        """Click on the face in the preview to tell the app where it is."""
        if self.pil is None:
            return
        w, h = self.pil.size
        k = min(PREVIEW / w, PREVIEW / h)
        ox, oy = (PREVIEW - w * k) / 2, (PREVIEW - h * k) / 2
        fw = int((self.face[2] if self.face else 0.22 * min(w, h)))
        cx, cy = (ev.x - ox) / k, (ev.y - oy) / k
        self.face = (int(cx - fw / 2), int(cy - fw / 2), fw, fw)
        self.status.config(text="Face position set from your click.")
        self.draw_preview()

    def draw_preview(self):
        if self.pil is None:
            return
        w, h = self.pil.size
        k = min(PREVIEW / w, PREVIEW / h)
        img = self.pil.resize((max(1, int(w * k)), max(1, int(h * k))))
        ox, oy = (PREVIEW - img.width) // 2, (PREVIEW - img.height) // 2
        self.tkimg = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, anchor="nw", image=self.tkimg)
        l, t, r, b = compute_box(w, h, self.cfg(), self.face)
        self.canvas.create_rectangle(ox + l * k, oy + t * k, ox + r * k, oy + b * k,
                                     outline=ACCENT, width=2)

    def _need_photo(self):
        if not self.photo:
            messagebox.showwarning("Photo required", "Select a face photo first.")
            return False
        return True

    def preview(self):
        if not self._need_photo():
            return
        self.status.config(text="Rendering preview...")
        cfg = self.cfg()

        def work():
            try:
                img = preview_final(self.photo, cfg, face=self.face, detect=False)
                self.root.after(0, lambda: self.show_preview(img))
            except Exception as e:
                traceback.print_exc()
                self.root.after(0, lambda m=str(e): messagebox.showerror("Error", m))
        threading.Thread(target=work, daemon=True).start()

    def show_preview(self, img):
        self.status.config(text="Ready")
        win = tk.Toplevel(self.root)
        win.title("Final frame preview")
        win.configure(bg=BG)
        max_h = int(self.root.winfo_screenheight() * 0.85)
        k = min(1.0, max_h / img.height)
        small = img.resize((int(img.width * k), int(img.height * k)), Image.Resampling.LANCZOS)
        win._img = ImageTk.PhotoImage(small)
        tk.Label(win, image=win._img, bg=BG).pack()

    def start(self):
        if not self._need_photo():
            return
        out = filedialog.askdirectory(title="Choose output folder") or "output"
        self.go.config(state="disabled")
        self.bar["value"] = 0
        cfg = self.cfg()
        self.bar["maximum"] = cfg.total_frames
        self.status.config(text="Rendering...")

        def prog(i, n):
            self.root.after(0, lambda: (self.bar.configure(value=i),
                                        self.status.config(text=f"Rendering frame {i}/{n}")))

        def work():
            try:
                res = generate(self.photo, out, cfg, progress=prog, face=self.face, detect=False)
                self.root.after(0, lambda: self.done(res, out))
            except Exception as e:
                traceback.print_exc()
                self.root.after(0, lambda m=str(e): self.failed(m))
        threading.Thread(target=work, daemon=True).start()

    def done(self, res, out):
        self.go.config(state="normal")
        self.status.config(text="Completed.")
        messagebox.showinfo("Finished", f"Saved in:\n{os.path.abspath(out)}\n\n"
                                        f"MP4: {os.path.basename(res[0])}\n"
                                        f"GIF: {os.path.basename(res[1])}\n"
                                        f"PNG: {os.path.basename(res[2])}")

    def failed(self, msg):
        self.go.config(state="normal")
        self.status.config(text="Failed.")
        messagebox.showerror("Error", msg)


def launch():
    root = tk.Tk()
    App(root)
    root.mainloop()
