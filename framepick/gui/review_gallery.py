"""Obsidian Studio Review Gallery view & compatible Toplevel wrapper.

Matches reference 05-Review-Gallery.png: Back navigation sub-header with 100% Face Zoom,
Compare & Manual Crop tools, left Extracted photos list with independent manual checkboxes
(retained across tab switches), large responsive preview canvas, offline source-media notice,
and ±1 / ±5 frame stepping with MM:SS.ss timestamp.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from framepick.config import ORIENT_BOTH, RES_ORIGINAL
from framepick.exporter import export_selected_subset
from framepick.gui.icons import get_icon
from framepick.gui.theme import enable_dark_titlebar, get_theme_palette
from framepick.gui.widgets import (
    LazyThumbLoader,
    ScrollableFrame,
    StudioButton,
    StudioCard,
)
from framepick.models_data import SelectedCandidate
from framepick.video_io import FrameReaderCache


def _fmt_mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _bgr_to_tk(bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(1.0, max_w / max(1, w), max_h / max(1, h))
    if scale < 1.0:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


def _read_bgr_unicode(path: Path) -> Optional[np.ndarray]:
    if not path or not path.is_file():
        return None
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class _FaceZoomDialog(tk.Toplevel):
    """True 100% native pixel crop viewer for detected faces (with multi-face switcher)."""

    def __init__(self, master: tk.Misc, title: str, bgr: np.ndarray, cand: SelectedCandidate) -> None:
        super().__init__(master)
        self.title(f"100% Face Zoom — {title}")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("680x560")
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._bgr = bgr
        self._cand = cand
        self._faces = cand.metrics.faces
        self._face_idx = 0
        self._photo: Optional[ImageTk.PhotoImage] = None

        top = ttk.Frame(self, style="Panel.TFrame", padding=8)
        top.pack(fill="x")
        self._info = ttk.Label(top, text="", style="Panel.TLabel")
        self._info.pack(side="left")

        if len(self._faces) > 1:
            ttk.Button(top, text="Next Face >", command=self._next_face).pack(side="right", padx=4)
            ttk.Button(top, text="< Prev Face", command=self._prev_face).pack(side="right", padx=4)

        self._canvas = tk.Canvas(self, bg=p["canvas_bg"], highlightthickness=0)
        self._canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self._render()

    def _prev_face(self) -> None:
        self._face_idx = (self._face_idx - 1) % len(self._faces)
        self._render()

    def _next_face(self) -> None:
        self._face_idx = (self._face_idx + 1) % len(self._faces)
        self._render()

    def _render(self) -> None:
        fh, fw = self._bgr.shape[:2]
        if self._faces:
            f = self._faces[self._face_idx]
            x1, y1, x2, y2 = f.bbox
            if self._cand.source_width > 0 and self._cand.source_height > 0:
                sx = fw / float(self._cand.source_width)
                sy = fh / float(self._cand.source_height)
                if abs(sx - 1.0) > 1e-3 or abs(sy - 1.0) > 1e-3:
                    x1 = int(round(x1 * sx))
                    y1 = int(round(y1 * sy))
                    x2 = int(round(x2 * sx))
                    y2 = int(round(y2 * sy))
            pad_x = max(60, int((x2 - x1) * 0.45))
            pad_y = max(60, int((y2 - y1) * 0.45))
            cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            cx2, cy2 = min(fw, x2 + pad_x), min(fh, y2 + pad_y)
            crop = self._bgr[cy1:cy2, cx1:cx2]
            tag = "FG" if f.is_foreground else "BG"
            yaw_txt = f"{f.head_yaw_deg:+.0f}°" if f.head_yaw_deg is not None else "N/A"
            self._info.configure(
                text=(
                    f"Face {self._face_idx + 1}/{len(self._faces)} [{tag}] | "
                    f"{f.width}x{f.height}px | Eyes: {f.eye_status} (conf {f.eye_confidence:.2f}) | "
                    f"Yaw: {yaw_txt} | Sharp: {f.raw_sharpness:.1f}"
                    + (" | Possible glasses" if f.possible_glasses else "")
                )
            )
        else:
            cx, cy = fw // 2, fh // 2
            crop = self._bgr[max(0, cy - 220):min(fh, cy + 220), max(0, cx - 280):min(fw, cx + 280)]
            self._info.configure(text="No faces detected — showing 100% center crop")

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._canvas.delete("all")
        cw = max(600, self._canvas.winfo_width())
        ch = max(460, self._canvas.winfo_height())
        self._canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")


class _CompareDialog(tk.Toplevel):
    """Side-by-side comparison of two extracted photographs."""

    def __init__(self, master: tk.Misc, cand_a: SelectedCandidate, cand_b: SelectedCandidate, img_a: np.ndarray, img_b: np.ndarray) -> None:
        super().__init__(master)
        self.title("Side-by-Side Comparison")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("1120x620")
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._pa = _bgr_to_tk(img_a, 530, 400)
        self._pb = _bgr_to_tk(img_b, 530, 400)

        grid = ttk.Frame(self, padding=10)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        for col, (cand, photo, label) in enumerate(((cand_a, self._pa, "Left"), (cand_b, self._pb, "Right"))):
            panel = ttk.Frame(grid, style="Panel.TFrame", padding=8)
            panel.grid(row=0, column=col, sticky="nsew", padx=5)
            ttk.Label(panel, text=f"{label}: {cand.video_path.name} — Frame #{cand.metrics.frame_index}", style="Section.TLabel").pack(anchor="w")
            lbl = tk.Label(panel, image=photo, bg=p["canvas_bg"])
            lbl.pack(fill="both", expand=True, pady=6)
            m = cand.metrics
            gaze = f"{m.gaze_score:.2f}" if m.gaze_score is not None else "N/A"
            txt = (
                f"Timestamp: {m.timestamp_sec:.3f}s | Res: {cand.resolution}\n"
                f"Heuristic Score: {m.total_score:.1f} | Sharpness Rank: #{m.sharpness_rank}\n"
                f"Faces: {m.foreground_faces} fg / {m.total_faces} total | Eyes: {m.eyes_summary}\n"
                f"Head Facing: {m.head_facing_score:.2f} | Gaze: {gaze} | Expression: {m.natural_expression_score:.2f}"
            )
            ttk.Label(panel, text=txt, style="Muted.TLabel", justify="left").pack(anchor="w")


class _ManualCropDialog(tk.Toplevel):
    """Click-and-drag optional manual crop on a candidate photograph."""

    def __init__(self, master: tk.Misc, bgr: np.ndarray, existing_crop: Optional[tuple[int, int, int, int]] = None) -> None:
        super().__init__(master)
        self.title("Optional Manual Crop (Drag Rectangle)")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("920x620")
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self.result_crop: Optional[tuple[int, int, int, int]] = existing_crop
        self.applied = False
        self._accent = p["accent_bright"]

        self._orig_h, self._orig_w = bgr.shape[:2]
        self._scale = min(1.0, 880.0 / max(1, self._orig_w), 500.0 / max(1, self._orig_h))
        self._disp_w = max(1, int(round(self._orig_w * self._scale)))
        self._disp_h = max(1, int(round(self._orig_h * self._scale)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp = cv2.resize(rgb, (self._disp_w, self._disp_h), interpolation=cv2.INTER_AREA) if self._scale < 1.0 else rgb
        self._photo = ImageTk.PhotoImage(Image.fromarray(disp))

        ttk.Label(self, text="Drag on the image to set crop box (leave empty or click Reset to keep full resolution).", style="Subtitle.TLabel").pack(pady=(8, 4))
        self._canvas = tk.Canvas(self, width=self._disp_w, height=self._disp_h, bg=p["canvas_bg"], cursor="crosshair", highlightthickness=1, highlightbackground=p["border"])
        self._canvas.pack(pady=4)
        self._canvas.create_image(0, 0, image=self._photo, anchor="nw")
        self._rect_id = None
        self._start = None
        self._curr_box = existing_crop

        if existing_crop:
            self._draw_orig_box(existing_crop)

        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_drag)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)

        btns = ttk.Frame(self, padding=8)
        btns.pack()
        ttk.Button(btns, text="Apply Crop", style="Accent.TButton", command=self._apply).pack(side="left", padx=6)
        ttk.Button(btns, text="Reset Full Frame", command=self._reset).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=self.destroy).pack(side="left", padx=6)
        self.grab_set()

    def _draw_orig_box(self, box: tuple[int, int, int, int]) -> None:
        if self._rect_id:
            self._canvas.delete(self._rect_id)
        x1, y1, x2, y2 = box
        self._rect_id = self._canvas.create_rectangle(
            x1 * self._scale, y1 * self._scale, x2 * self._scale, y2 * self._scale,
            outline=self._accent, width=2,
        )

    def _on_press(self, event: tk.Event) -> None:
        self._start = (event.x, event.y)
        if self._rect_id:
            self._canvas.delete(self._rect_id)
            self._rect_id = None

    def _on_drag(self, event: tk.Event) -> None:
        if not self._start:
            return
        if self._rect_id:
            self._canvas.delete(self._rect_id)
        self._rect_id = self._canvas.create_rectangle(
            self._start[0], self._start[1], event.x, event.y,
            outline=self._accent, width=2,
        )

    def _on_release(self, event: tk.Event) -> None:
        if not self._start:
            return
        x1, y1 = min(self._start[0], event.x), min(self._start[1], event.y)
        x2, y2 = max(self._start[0], event.x), max(self._start[1], event.y)
        if x2 - x1 < 20 or y2 - y1 < 20:
            self._curr_box = None
            return
        ox1 = max(0, int(round(x1 / self._scale)))
        oy1 = max(0, int(round(y1 / self._scale)))
        ox2 = min(self._orig_w, int(round(x2 / self._scale)))
        oy2 = min(self._orig_h, int(round(y2 / self._scale)))
        self._curr_box = (ox1, oy1, ox2, oy2)

    def _reset(self) -> None:
        self._curr_box = None
        if self._rect_id:
            self._canvas.delete(self._rect_id)
            self._rect_id = None

    def _apply(self) -> None:
        self.result_crop = self._curr_box
        self.applied = True
        self.destroy()


class ReviewGalleryView(tk.Frame):
    """Embedded Obsidian Studio Review Gallery matching reference 05-Review-Gallery.png."""

    def __init__(
        self,
        master: tk.Misc,
        candidates: list[SelectedCandidate],
        output_dir: Path,
        export_format: str = "jpeg",
        jpeg_quality: int = 100,
        output_resolution_mode: str = RES_ORIGINAL,
        export_orientation: str = ORIENT_BOTH,
        custom_width: int = 3840,
        custom_height: int = 2160,
        subtle_sharpen: bool = False,
        *,
        on_back: Optional[Callable[[], None]] = None,
        on_footer_update: Optional[Callable[[], None]] = None,
        embedded: bool = True,
    ) -> None:
        p = get_theme_palette()
        super().__init__(master, bg=p["bg_root"], bd=0, highlightthickness=0)
        self._palette = p
        self._candidates = candidates
        self._output_dir = Path(output_dir)
        self._export_format = export_format
        self._jpeg_quality = jpeg_quality
        self._output_resolution_mode = output_resolution_mode
        self._export_orientation = export_orientation
        self._custom_width = custom_width
        self._custom_height = custom_height
        self._subtle_sharpen = subtle_sharpen
        self._on_back = on_back
        self._on_footer_update = on_footer_update
        self._embedded = embedded

        self._cache = FrameReaderCache(max_items=16)
        self._thumb_loader = LazyThumbLoader(self, max_entries=80)
        self._current_idx = 0
        self._current_bgr: Optional[np.ndarray] = None
        self._compare_anchor: Optional[int] = None
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._video_name_var = tk.StringVar(value="No video")
        self._count_var = tk.StringVar(value=f"{len(candidates)} frames")
        self._frame_var = tk.StringVar(value="Frame —")
        self._ts_var = tk.StringVar(value="00:00.00")
        self._offline_var = tk.StringVar(value="")

        self._build_ui()

        # Hidden synchronized compat Treeview for tests referencing self._tree
        self._tree = ttk.Treeview(self, columns=("sel", "video", "frame", "score", "tier"), show="headings")
        self._populate_list()
        if self._candidates:
            self._select_index(0)

    def _build_ui(self) -> None:
        p = self._palette
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # ---- Sub-header ----
        sub = tk.Frame(self, bg=p["bg_root"])
        sub.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        sub.columnconfigure(4, weight=1)
        self._sub = sub

        self._back_btn = StudioButton(sub, icon="arrow_left", variant="ghost", icon_size=18, padx=6, pady=4, command=self._handle_back)
        self._back_btn.grid(row=0, column=0, padx=(0, 6))
        self._title_lbl = tk.Label(sub, text="Review Gallery", bg=p["bg_root"], fg=p["fg_text"], font=("Segoe UI", 15, "bold"))
        self._title_lbl.grid(row=0, column=1, padx=(0, 14))
        self._sub_sep = tk.Frame(sub, width=1, height=22, bg=p["border_strong"])
        self._sub_sep.grid(row=0, column=2, padx=(0, 14))
        vid_blk = tk.Frame(sub, bg=p["bg_root"])
        vid_blk.grid(row=0, column=3, sticky="w")
        self._vid_blk = vid_blk
        self._film_icon = tk.Label(vid_blk, bg=p["bg_root"], image=get_icon("film", 16, p["fg_muted"], master=self))
        self._film_icon.pack(side="left", padx=(0, 8))
        self._vid_lbl = tk.Label(vid_blk, textvariable=self._video_name_var, bg=p["bg_root"], fg=p["fg_text"], font=("Segoe UI", 11))
        self._vid_lbl.pack(side="left")

        self._zoom_btn = StudioButton(sub, text="100% Face Zoom", icon="zoom", icon_size=14, pady=6, padx=12, command=self._open_face_zoom)
        self._zoom_btn.grid(row=0, column=5, padx=(0, 8))
        self._cmp_btn = StudioButton(sub, text="Compare", icon="compare", icon_size=14, pady=6, padx=12, command=self._compare_with_other)
        self._cmp_btn.grid(row=0, column=6, padx=(0, 8))
        self._crop_btn = StudioButton(sub, text="Manual Crop", icon="crop", icon_size=14, pady=6, padx=12, command=self._open_crop)
        self._crop_btn.grid(row=0, column=7)

        # ---- Main 2-column body ----
        body = tk.Frame(self, bg=p["bg_root"])
        body.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 8))
        body.columnconfigure(0, weight=10, minsize=290)
        body.columnconfigure(1, weight=24, minsize=560)
        body.rowconfigure(0, weight=1)
        self._body = body

        left = StudioCard(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        self._left_card = left

        lh = tk.Frame(left, bg=p["bg_panel"])
        lh.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        self._lh = lh
        self._left_title = tk.Label(lh, text="Extracted photos", bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 11, "bold"))
        self._left_title.pack(side="left")
        self._count_lbl = tk.Label(lh, textvariable=self._count_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._count_lbl.pack(side="right")

        self._list_scroll = ScrollableFrame(left, bg_key="bg_panel")
        self._list_scroll.grid(row=1, column=0, sticky="nsew", padx=4, pady=(0, 8))

        right = StudioCard(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        self._right_card = right

        self._offline_banner = tk.Frame(right, bg="#3a2e12", highlightbackground=p["warning"], highlightthickness=1)
        self._offline_lbl = tk.Label(self._offline_banner, textvariable=self._offline_var, bg="#3a2e12", fg=p["warning"], font=("Segoe UI", 8, "bold"), anchor="w")
        self._offline_lbl.pack(fill="x", padx=12, pady=5)

        self._preview_canvas = tk.Canvas(right, bg=p["canvas_bg"], highlightthickness=0, bd=0)
        self._preview_canvas.grid(row=1, column=0, sticky="nsew", padx=12, pady=(12, 8))
        self._preview_canvas.bind("<Configure>", lambda _e: self._render_preview_canvas())

        nav = tk.Frame(right, bg=p["bg_panel"])
        nav.grid(row=2, column=0, sticky="ew", padx=12, pady=(4, 12))
        nav.columnconfigure(1, weight=1)
        self._nav = nav
        self._frame_lbl = tk.Label(nav, textvariable=self._frame_var, bg=p["bg_panel"], fg=p["fg_text"], font=("Segoe UI", 10, "bold"))
        self._frame_lbl.grid(row=0, column=0, sticky="w", padx=(0, 6))

        nbtns = tk.Frame(nav, bg=p["bg_panel"])
        nbtns.grid(row=0, column=1)
        self._nbtns = nbtns
        self._btn_m5 = StudioButton(nbtns, text="« -5", pady=5, padx=8, font=("Segoe UI", 9), command=lambda: self._nudge(-5))
        self._btn_m5.pack(side="left", padx=2)
        self._btn_m1 = StudioButton(nbtns, text="‹ Prev", pady=5, padx=10, font=("Segoe UI", 9), command=lambda: self._nudge(-1))
        self._btn_m1.pack(side="left", padx=2)
        self._btn_p1 = StudioButton(nbtns, text="Next ›", pady=5, padx=10, font=("Segoe UI", 9), command=lambda: self._nudge(1))
        self._btn_p1.pack(side="left", padx=2)
        self._btn_p5 = StudioButton(nbtns, text="+5 »", pady=5, padx=8, font=("Segoe UI", 9), command=lambda: self._nudge(5))
        self._btn_p5.pack(side="left", padx=2)

        self._ts_lbl = tk.Label(nav, textvariable=self._ts_var, bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9))
        self._ts_lbl.grid(row=0, column=2, sticky="e", padx=(6, 0))

        if not self._embedded:
            ft = tk.Frame(self, bg=p["bg_header"], highlightbackground=p["border"], highlightthickness=1)
            ft.grid(row=2, column=0, sticky="ew")
            self._local_ft = ft
            self.build_footer_buttons(ft)

    def build_footer_buttons(self, container: tk.Frame) -> None:
        sel_cnt = sum(1 for c in self._candidates if c.selected)
        p = self._palette
        tk.Label(container, text=f"{sel_cnt} selected", bg=p["bg_header"], fg=p["fg_muted"], font=("Segoe UI", 9)).pack(side="left", padx=(0, 12))
        StudioButton(container, text=f"Export selected ({sel_cnt})", variant="primary", icon="download", icon_size=14, pady=7, padx=16, command=self._export_selected).pack(side="left")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self._palette = pal
        self.configure(bg=pal["bg_root"])
        for frm in (self._sub, self._vid_blk, self._body):
            frm.configure(bg=pal["bg_root"])
        self._title_lbl.configure(bg=pal["bg_root"], fg=pal["fg_text"])
        self._sub_sep.configure(bg=pal["border_strong"])
        self._vid_lbl.configure(bg=pal["bg_root"], fg=pal["fg_text"])
        self._film_icon.configure(bg=pal["bg_root"], image=get_icon("film", 16, pal["fg_muted"], master=self))
        for card in (self._left_card, self._right_card):
            card.apply_theme(pal)
        for frm in (self._lh, self._nav, self._nbtns):
            frm.configure(bg=pal["bg_panel"])
        self._left_title.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        self._count_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._frame_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_text"])
        self._ts_lbl.configure(bg=pal["bg_panel"], fg=pal["fg_muted"])
        self._list_scroll.apply_theme(pal)
        self._preview_canvas.configure(bg=pal["canvas_bg"])
        for btn in (self._back_btn, self._zoom_btn, self._cmp_btn, self._crop_btn, self._btn_m5, self._btn_m1, self._btn_p1, self._btn_p5):
            btn.apply_theme(pal)
        self._render_list()
        self._render_preview_canvas()

    def set_candidates(self, candidates: list[SelectedCandidate], output_dir: Path, **export_kwargs) -> None:
        self._candidates = candidates
        self._output_dir = Path(output_dir)
        for k in ("export_format", "jpeg_quality", "output_resolution_mode", "export_orientation", "custom_width", "custom_height", "subtle_sharpen"):
            if k in export_kwargs:
                setattr(self, f"_{k}", export_kwargs[k])
        self._count_var.set(f"{len(candidates)} frames")
        self._populate_list()
        if candidates:
            self._select_index(0)
        else:
            self._current_bgr = None
            self._render_preview_canvas()

    def _populate_list(self) -> None:
        self._tree.delete(*self._tree.get_children())
        for i, c in enumerate(self._candidates):
            self._tree.insert("", "end", iid=str(i), values=("✓" if c.selected else " ", c.video_path.name, f"#{c.metrics.frame_index}", f"{c.metrics.total_score:.1f}", c.tier.upper()))
        self._render_list()

    def _render_list(self) -> None:
        p = self._palette
        inner = self._list_scroll.inner
        for ch in inner.winfo_children():
            ch.destroy()
        self._thumb_loader.cancel_pending()

        if not self._candidates:
            tk.Label(inner, text="No extracted photos available yet.", bg=p["bg_panel"], fg=p["fg_muted"], font=("Segoe UI", 9), pady=30).pack()
            return

        for i, c in enumerate(self._candidates):
            is_act = i == self._current_idx
            bg = p["bg_selected"] if is_act else p["bg_panel"]
            bd = p["accent_bright"] if is_act else p["bg_panel"]
            rf = tk.Frame(inner, bg=bg, highlightbackground=bd, highlightthickness=1, cursor="hand2")
            rf.pack(fill="x", padx=6, pady=3)
            rf.columnconfigure(2, weight=1)

            chk_icon = get_icon("checkbox_on" if c.selected else "checkbox_off", 17, p["accent_bright"] if c.selected else p["fg_dim"], master=self)
            chk = tk.Label(rf, bg=bg, image=chk_icon, cursor="hand2")
            chk._img_ref = chk_icon  # type: ignore[attr-defined]
            chk.grid(row=0, column=0, padx=(8, 8), pady=8)
            chk.bind("<ButtonRelease-1>", lambda _e, idx=i: self._toggle_index(idx))

            tl = tk.Label(rf, bg=bg, bd=0)
            tl.grid(row=0, column=1, padx=(0, 10), pady=6)
            if c.exported_path and Path(c.exported_path).is_file():
                def _apply(ph: ImageTk.PhotoImage, target=tl) -> None:
                    try:
                        if target.winfo_exists():
                            target.configure(image=ph)
                            target._img_ref = ph  # type: ignore[attr-defined]
                    except Exception:
                        pass
                ph = self._thumb_loader.request(c.exported_path, 86, 50, _apply, is_video=False, radius=5)
                tl.configure(image=ph)
            else:
                tl.configure(image=self._thumb_loader.placeholder(86, 50))

            meta = tk.Frame(rf, bg=bg)
            meta.grid(row=0, column=2, sticky="w")
            tk.Label(meta, text=f"Frame {c.metrics.frame_index}", bg=bg, fg=p["fg_text"], font=("Segoe UI", 9, "bold"), anchor="w").pack(anchor="w")
            tk.Label(meta, text=f"Score {int(round(c.metrics.total_score))}", bg=bg, fg=p["fg_muted"], font=("Segoe UI", 8), anchor="w").pack(anchor="w")

            tier_txt = "Best" if c.tier.lower() == "best" else "Alt"
            tier_fg = p["success"] if tier_txt == "Best" else p["fg_muted"]
            tk.Label(rf, text=tier_txt, bg=bg, fg=tier_fg, font=("Segoe UI", 9, "bold")).grid(row=0, column=3, padx=(6, 12))

            for w in (rf, tl, meta):
                w.bind("<ButtonRelease-1>", lambda _e, idx=i: self._select_index(idx))
            for child in meta.winfo_children():
                child.bind("<ButtonRelease-1>", lambda _e, idx=i: self._select_index(idx))

    def _select_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._candidates):
            return
        self._current_idx = idx
        self._tree.selection_set(str(idx))
        cand = self._candidates[idx]
        bgr = _read_bgr_unicode(cand.exported_path) if cand.exported_path else None
        src_online = cand.video_path.is_file()
        if bgr is None and src_online:
            rec = self._cache.get(cand.video_path, cand.metrics.frame_index, cand.metrics.pts)
            bgr = rec[3] if rec else None
        self._current_bgr = bgr
        self._video_name_var.set(cand.video_path.name)
        self._frame_var.set(f"Frame {cand.metrics.frame_index}")
        self._ts_var.set(_fmt_mmss(cand.metrics.timestamp_sec))

        if not src_online:
            self._offline_var.set("Source video offline — ±1 / ±5 frame stepping unavailable. Exported photos remain viewable.")
            self._offline_banner.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 0))
        else:
            self._offline_banner.grid_forget()

        self._render_list()
        self._render_preview_canvas()

    def _render_preview_canvas(self) -> None:
        cv_w = self._preview_canvas
        cv_w.delete("all")
        cw = max(120, cv_w.winfo_width())
        ch = max(120, cv_w.winfo_height())
        if self._current_bgr is None:
            cv_w.create_text(cw // 2, ch // 2, text="Frame preview unavailable", fill=self._palette["fg_muted"], font=("Segoe UI", 10))
            return
        self._photo = _bgr_to_tk(self._current_bgr, max(100, cw - 8), max(100, ch - 8))
        cv_w.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")

    def _toggle_index(self, idx: int) -> None:
        # Independent checkbox toggle — NEVER alters active preview selection!
        if idx < 0 or idx >= len(self._candidates):
            return
        c = self._candidates[idx]
        c.selected = not c.selected
        self._tree.set(str(idx), "sel", "✓" if c.selected else " ")
        self._render_list()
        if self._on_footer_update is not None:
            self._on_footer_update()

    def _toggle_selected(self) -> None:
        self._toggle_index(self._current_idx)

    def _nudge(self, delta: int) -> None:
        if not self._candidates:
            return
        cand = self._candidates[self._current_idx]
        if not cand.video_path.is_file():
            messagebox.showinfo("Source Offline", f"Source video is currently offline:\n{cand.video_path}\n\nFrame stepping requires the original video.", parent=self.winfo_toplevel())
            return
        new_idx = max(0, cand.metrics.frame_index + delta)
        rec = self._cache.get(cand.video_path, new_idx, None)
        if rec is None:
            messagebox.showinfo("End of Video", f"Frame #{new_idx} is outside {cand.video_path.name}.", parent=self.winfo_toplevel())
            return
        f_idx, f_pts, f_ts, bgr = rec
        cand.metrics.frame_index = f_idx
        cand.metrics.pts = f_pts
        cand.metrics.timestamp_sec = f_ts
        self._current_bgr = bgr
        self._frame_var.set(f"Frame {f_idx}")
        self._ts_var.set(_fmt_mmss(f_ts))
        self._tree.set(str(self._current_idx), "frame", f"#{f_idx}")
        self._render_list()
        self._render_preview_canvas()

    def _open_face_zoom(self) -> None:
        if not self._candidates or self._current_bgr is None:
            return
        cand = self._candidates[self._current_idx]
        _FaceZoomDialog(self.winfo_toplevel(), f"{cand.video_path.name} #{cand.metrics.frame_index}", self._current_bgr, cand)

    def _compare_with_other(self) -> None:
        if len(self._candidates) < 2 or self._current_bgr is None:
            messagebox.showinfo("Compare", "Need at least 2 extracted photographs to compare.", parent=self.winfo_toplevel())
            return
        if self._compare_anchor is None or self._compare_anchor == self._current_idx:
            self._compare_anchor = self._current_idx
            messagebox.showinfo(
                "Compare Anchor Set",
                f"Anchor set to {self._candidates[self._current_idx].video_path.name} Frame "
                f"#{self._candidates[self._current_idx].metrics.frame_index}.\n\n"
                "Now select a second photograph and click 'Compare' again.",
                parent=self.winfo_toplevel(),
            )
            return
        cand_a = self._candidates[self._compare_anchor]
        cand_b = self._candidates[self._current_idx]
        self._compare_anchor = None
        img_a = _read_bgr_unicode(cand_a.exported_path) if cand_a.exported_path else None
        if img_a is None and cand_a.video_path.is_file():
            rec = self._cache.get(cand_a.video_path, cand_a.metrics.frame_index, cand_a.metrics.pts)
            img_a = rec[3] if rec else None
        if img_a is not None and self._current_bgr is not None:
            _CompareDialog(self.winfo_toplevel(), cand_a, cand_b, img_a, self._current_bgr)

    def _open_crop(self) -> None:
        if not self._candidates or self._current_bgr is None:
            return
        cand = self._candidates[self._current_idx]
        dlg = _ManualCropDialog(self.winfo_toplevel(), self._current_bgr, cand.manual_crop)
        self.wait_window(dlg)
        if dlg.applied:
            cand.manual_crop = dlg.result_crop

    def _export_selected(self) -> None:
        chosen = [c for c in self._candidates if c.selected]
        if not chosen:
            messagebox.showwarning("No Selection", "Select at least one photograph to export.", parent=self.winfo_toplevel())
            return
        paths = export_selected_subset(
            self._candidates,
            output_dir=self._output_dir,
            export_format=self._export_format,
            jpeg_quality=self._jpeg_quality,
            jpeg_subsampling=0,
            output_resolution_mode=self._output_resolution_mode,
            export_orientation=self._export_orientation,
            custom_width=self._custom_width,
            custom_height=self._custom_height,
            subtle_sharpen=self._subtle_sharpen,
        )
        messagebox.showinfo("Export Complete", f"Exported {len(paths)} selected photograph(s) to:\n{self._output_dir / 'Best_Photos' / 'Selected'}", parent=self.winfo_toplevel())

    def _handle_back(self) -> None:
        if self._on_back is not None:
            self._on_back()

    def shutdown(self) -> None:
        self._thumb_loader.close()


class ReviewGalleryWindow(tk.Toplevel):
    """Backward-compatible Toplevel wrapper embedding ReviewGalleryView."""

    def __init__(
        self,
        master: tk.Misc,
        candidates: list[SelectedCandidate],
        output_dir: Path,
        export_format: str = "jpeg",
        jpeg_quality: int = 100,
        output_resolution_mode: str = RES_ORIGINAL,
        export_orientation: str = ORIENT_BOTH,
        custom_width: int = 3840,
        custom_height: int = 2160,
        subtle_sharpen: bool = False,
    ) -> None:
        super().__init__(master)
        self.title("FramePick AI — Review Gallery (Optional Post-Export)")
        p = get_theme_palette()
        self.configure(bg=p["bg_root"])
        self.geometry("1220x760")
        self.minsize(960, 620)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])
        self._view = ReviewGalleryView(
            self,
            candidates,
            output_dir,
            export_format=export_format,
            jpeg_quality=jpeg_quality,
            output_resolution_mode=output_resolution_mode,
            export_orientation=export_orientation,
            custom_width=custom_width,
            custom_height=custom_height,
            subtle_sharpen=subtle_sharpen,
            on_back=self.destroy,
            embedded=False,
        )
        self._view.pack(fill="both", expand=True)

    def __getattr__(self, name: str):
        view = self.__dict__.get("_view")
        if view is not None and hasattr(view, name):
            return getattr(view, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self.configure(bg=pal["bg_root"])
        enable_dark_titlebar(self, caption_hex=pal["bg_header"])
        self._view.apply_theme(pal)

    def destroy(self) -> None:
        view = self.__dict__.get("_view")
        if view is not None:
            view.shutdown()
        super().destroy()
