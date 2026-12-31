"""Optional post-export Review Gallery for FramePick AI.

Note: Export happens automatically during processing without requiring this window.
This gallery allows inspecting extracted photos, stepping Prev/Next frames directly from
the original video, viewing 100% native face zoom, side-by-side comparison, optional manual
cropping, and re-exporting a selected subset.
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from framepick.config import ORIENT_BOTH, RES_ORIGINAL
from framepick.exporter import export_selected_subset
from framepick.gui.theme import BG_INPUT, BG_PANEL, BG_ROOT, BORDER, FG_MUTED, FG_TEXT, WARNING, enable_dark_titlebar, get_theme_palette
from framepick.models_data import SelectedCandidate
from framepick.video_io import FrameReaderCache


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

        # 1:1 native pixels (no resizing)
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

        self._orig_h, self._orig_w = bgr.shape[:2]
        self._scale = min(1.0, 880.0 / max(1, self._orig_w), 500.0 / max(1, self._orig_h))
        self._disp_w = max(1, int(round(self._orig_w * self._scale)))
        self._disp_h = max(1, int(round(self._orig_h * self._scale)))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        disp = cv2.resize(rgb, (self._disp_w, self._disp_h), interpolation=cv2.INTER_AREA) if self._scale < 1.0 else rgb
        self._photo = ImageTk.PhotoImage(Image.fromarray(disp))

        info = ttk.Label(self, text="Drag on the image to set crop box (leave empty or click Reset to keep full resolution).", style="Subtitle.TLabel")
        info.pack(pady=(8, 4))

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
            outline="#60a5fa", width=2,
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
            outline="#60a5fa", width=2,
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


class ReviewGalleryWindow(tk.Toplevel):
    """Optional post-export Review Gallery window."""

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
        self.geometry("1180x740")
        self.minsize(960, 620)
        enable_dark_titlebar(self, caption_hex=p["bg_header"])

        self._candidates = candidates
        self._output_dir = Path(output_dir)
        self._export_format = export_format
        self._jpeg_quality = jpeg_quality
        self._output_resolution_mode = output_resolution_mode
        self._export_orientation = export_orientation
        self._custom_width = custom_width
        self._custom_height = custom_height
        self._subtle_sharpen = subtle_sharpen
        self._cache = FrameReaderCache(max_items=16)
        self._current_idx = 0
        self._current_bgr: Optional[np.ndarray] = None
        self._compare_anchor: Optional[int] = None
        self._photo: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self._populate_list()
        if self._candidates:
            self._tree.selection_set("0")
            self._on_select(None)

    def _build_ui(self) -> None:
        main = ttk.Frame(self, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # Left list panel
        left = ttk.Frame(main, style="Panel.TFrame", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.rowconfigure(1, weight=1)

        ttk.Label(left, text="Extracted Photographs", style="Section.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        cols = ("sel", "video", "frame", "score", "tier")
        self._tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="browse")
        self._tree.heading("sel", text="Use")
        self._tree.heading("video", text="Video")
        self._tree.heading("frame", text="Frame")
        self._tree.heading("score", text="Score")
        self._tree.heading("tier", text="Tier")
        self._tree.column("sel", width=40, anchor="center")
        self._tree.column("video", width=125)
        self._tree.column("frame", width=65, anchor="center")
        self._tree.column("score", width=55, anchor="center")
        self._tree.column("tier", width=65, anchor="center")
        self._tree.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(left, orient="vertical", command=self._tree.yview)
        sb.grid(row=1, column=1, sticky="ns")
        self._tree.configure(yscrollcommand=sb.set)
        self._tree.bind("<<TreeviewSelect>>", self._on_select)

        lbtns = ttk.Frame(left, style="Panel.TFrame")
        lbtns.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Button(lbtns, text="Toggle Select", command=self._toggle_selected).pack(side="left", padx=(0, 4))
        ttk.Button(lbtns, text="Export Selected", style="Accent.TButton", command=self._export_selected).pack(side="right")

        # Right preview & controls panel
        right = ttk.Frame(main, style="Panel.TFrame", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        self._header_lbl = ttk.Label(right, text="No photograph selected", style="Section.TLabel")
        self._header_lbl.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self._preview_lbl = tk.Label(right, bg=get_theme_palette()["canvas_bg"], text="Preview", fg=get_theme_palette()["fg_muted"])
        self._preview_lbl.grid(row=1, column=0, sticky="nsew")

        self._meta_lbl = ttk.Label(right, text="", style="Muted.TLabel", justify="left")
        self._meta_lbl.grid(row=2, column=0, sticky="ew", pady=(8, 6))

        nav = ttk.Frame(right, style="Panel.TFrame")
        nav.grid(row=3, column=0, sticky="ew")
        ttk.Button(nav, text="<< -5 Frames", command=lambda: self._nudge(-5)).pack(side="left", padx=2)
        ttk.Button(nav, text="< Prev Frame", command=lambda: self._nudge(-1)).pack(side="left", padx=2)
        ttk.Button(nav, text="Next Frame >", command=lambda: self._nudge(1)).pack(side="left", padx=2)
        ttk.Button(nav, text="+5 Frames >>", command=lambda: self._nudge(5)).pack(side="left", padx=2)

        ttk.Button(nav, text="Manual Crop", command=self._open_crop).pack(side="right", padx=2)
        ttk.Button(nav, text="Compare Side-by-Side", command=self._compare_with_other).pack(side="right", padx=2)
        ttk.Button(nav, text="100% Face Zoom", command=self._open_face_zoom).pack(side="right", padx=2)

    def _populate_list(self) -> None:
        self._tree.delete(*self._tree.get_children())
        for i, c in enumerate(self._candidates):
            self._tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    "✓" if c.selected else " ",
                    c.video_path.name,
                    f"#{c.metrics.frame_index}",
                    f"{c.metrics.total_score:.1f}",
                    c.tier.upper(),
                ),
            )

    def _on_select(self, _event) -> None:
        sel = self._tree.selection()
        if not sel:
            return
        self._current_idx = int(sel[0])
        cand = self._candidates[self._current_idx]
        bgr = _read_bgr_unicode(cand.exported_path) if cand.exported_path else None
        if bgr is None:
            rec = self._cache.get(cand.video_path, cand.metrics.frame_index, cand.metrics.pts)
            bgr = rec[3] if rec else None
        self._current_bgr = bgr
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        if not self._candidates:
            return
        cand = self._candidates[self._current_idx]
        m = cand.metrics
        if self._current_bgr is not None:
            self._photo = _bgr_to_tk(self._current_bgr, 740, 440)
            self._preview_lbl.configure(image=self._photo, text="")
        else:
            self._preview_lbl.configure(image="", text="Frame unavailable")

        sel_tag = "SELECTED" if cand.selected else "DESELECTED"
        crop_tag = f" | Crop: {cand.manual_crop}" if cand.manual_crop else ""
        self._header_lbl.configure(
            text=f"{cand.video_path.name} — Frame #{m.frame_index} ({m.timestamp_sec:.3f}s) [{sel_tag}]{crop_tag}"
        )
        gaze_txt = f"{m.gaze_score:.2f}" if m.gaze_score is not None else "N/A"
        unc_warn = "  [EYES UNCERTAIN]" if m.has_uncertain_eyes else ""
        res_info = cand.resolution
        if cand.portrait_exported_path and cand.exported_path != cand.portrait_exported_path:
            res_info = f"{cand.resolution} (L) / {cand.portrait_resolution} (P)"
        elif cand.portrait_skipped_reason:
            res_info = f"{cand.resolution} (Portrait skipped: {cand.portrait_skipped_reason})"
        self._meta_lbl.configure(
            text=(
                f"Resolution: {res_info}   |   Sharpness Rank: #{m.sharpness_rank}   |   "
                f"Heuristic Score: {m.total_score:.1f}   |   Faces: {m.foreground_faces} fg / {m.total_faces} total\n"
                f"Eyes Open Estimate: {m.eyes_summary}{unc_warn}   |   "
                f"Head Facing: {m.head_facing_score:.2f}   |   Gaze: {gaze_txt}   |   "
                f"Expression: {m.natural_expression_score:.2f}"
            )
        )

    def _toggle_selected(self) -> None:
        if not self._candidates:
            return
        cand = self._candidates[self._current_idx]
        cand.selected = not cand.selected
        self._tree.set(str(self._current_idx), "sel", "✓" if cand.selected else " ")
        self._refresh_preview()

    def _nudge(self, delta: int) -> None:
        if not self._candidates:
            return
        cand = self._candidates[self._current_idx]
        new_idx = max(0, cand.metrics.frame_index + delta)
        rec = self._cache.get(cand.video_path, new_idx, None)
        if rec is None:
            messagebox.showinfo("End of Video", f"Frame #{new_idx} is outside {cand.video_path.name}.", parent=self)
            return
        f_idx, f_pts, f_ts, bgr = rec
        cand.metrics.frame_index = f_idx
        cand.metrics.pts = f_pts
        cand.metrics.timestamp_sec = f_ts
        self._current_bgr = bgr
        self._tree.set(str(self._current_idx), "frame", f"#{f_idx}")
        self._refresh_preview()

    def _open_face_zoom(self) -> None:
        if not self._candidates or self._current_bgr is None:
            return
        cand = self._candidates[self._current_idx]
        _FaceZoomDialog(self, f"{cand.video_path.name} #{cand.metrics.frame_index}", self._current_bgr, cand)

    def _compare_with_other(self) -> None:
        if len(self._candidates) < 2 or self._current_bgr is None:
            messagebox.showinfo("Compare", "Need at least 2 extracted photographs to compare.", parent=self)
            return
        if self._compare_anchor is None or self._compare_anchor == self._current_idx:
            self._compare_anchor = self._current_idx
            messagebox.showinfo(
                "Compare Anchor Set",
                f"Anchor set to {self._candidates[self._current_idx].video_path.name} Frame "
                f"#{self._candidates[self._current_idx].metrics.frame_index}.\n\n"
                "Now select a second photograph and click 'Compare Side-by-Side' again.",
                parent=self,
            )
            return

        cand_a = self._candidates[self._compare_anchor]
        cand_b = self._candidates[self._current_idx]
        self._compare_anchor = None
        img_a = _read_bgr_unicode(cand_a.exported_path) if cand_a.exported_path else None
        if img_a is None:
            rec = self._cache.get(cand_a.video_path, cand_a.metrics.frame_index, cand_a.metrics.pts)
            img_a = rec[3] if rec else None
        img_b = self._current_bgr
        if img_a is not None and img_b is not None:
            _CompareDialog(self, cand_a, cand_b, img_a, img_b)

    def _open_crop(self) -> None:
        if not self._candidates or self._current_bgr is None:
            return
        cand = self._candidates[self._current_idx]
        dlg = _ManualCropDialog(self, self._current_bgr, cand.manual_crop)
        self.wait_window(dlg)
        if dlg.applied:
            cand.manual_crop = dlg.result_crop
            self._refresh_preview()

    def _export_selected(self) -> None:
        chosen = [c for c in self._candidates if c.selected]
        if not chosen:
            messagebox.showwarning("No Selection", "Select at least one photograph to export.", parent=self)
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
        messagebox.showinfo(
            "Export Complete",
            f"Exported {len(paths)} selected photograph(s) to:\n{self._output_dir / 'Best_Photos' / 'Selected'}",
            parent=self,
        )
