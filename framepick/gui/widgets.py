"""Reusable Obsidian Studio UI widgets & bounded lazy thumbnail loader for FramePick AI.

All controls are real accessible Tkinter widgets (keyboard focusable, Enter/Space activatable,
live themeable across Obsidian Studio, Carbon Neutral, and Midnight Gold).
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

import cv2
from PIL import Image, ImageDraw, ImageTk

from framepick.gui.icons import get_icon, make_placeholder_thumb, make_rounded_thumb
from framepick.gui.theme import get_theme_palette


class StudioCard(tk.Frame):
    """Dark elevated card surface with crisp 1px border and live theme support."""

    def __init__(self, master: tk.Misc, *, bg_key: str = "bg_panel", border_key: str = "border", **kwargs) -> None:
        p = get_theme_palette()
        self._bg_key = bg_key
        self._border_key = border_key
        super().__init__(
            master,
            bg=p[bg_key],
            highlightbackground=p[border_key],
            highlightthickness=1,
            bd=0,
            **kwargs,
        )

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        pal = p or get_theme_palette()
        self.configure(bg=pal[self._bg_key], highlightbackground=pal[self._border_key])


class StudioButton(tk.Frame):
    """Accessible dark studio button supporting icons, variants, hover, focus, and live theming.

    Variants: 'primary' (solid blue), 'secondary' (outlined surface), 'danger' (red outline),
              'ghost' (borderless hover), 'link' (accent text link).
    """

    def __init__(
        self,
        master: tk.Misc,
        text: str = "",
        command: Optional[Callable[[], None]] = None,
        *,
        variant: str = "secondary",
        icon: Optional[str] = None,
        icon_right: Optional[str] = None,
        icon_size: int = 15,
        padx: int = 12,
        pady: int = 6,
        font: tuple = ("Segoe UI", 9, "bold"),
        state: str = "normal",
        anchor: str = "center",
    ) -> None:
        p = get_theme_palette()
        self._text = text
        self._command = command
        self._variant = variant
        self._icon_name = icon
        self._icon_right_name = icon_right
        self._icon_size = icon_size
        self._padx = padx
        self._pady = pady
        self._font = font
        self._state = state
        self._hovered = False
        self._palette = p
        self._img_left: Optional[ImageTk.PhotoImage] = None
        self._img_right: Optional[ImageTk.PhotoImage] = None

        super().__init__(master, highlightthickness=1, bd=0, takefocus=1 if state == "normal" else 0, cursor="hand2" if state == "normal" else "arrow")
        self._inner = tk.Frame(self, bd=0, highlightthickness=0)
        self._inner.pack(fill="both", expand=True, padx=padx, pady=pady)

        self._lbl_icon = tk.Label(self._inner, bd=0, highlightthickness=0)
        self._lbl_text = tk.Label(self._inner, text=text, font=font, bd=0, highlightthickness=0, anchor=anchor)
        self._lbl_icon_r = tk.Label(self._inner, bd=0, highlightthickness=0)

        self._layout_children()
        self._render_colors()

        for w in (self, self._inner, self._lbl_icon, self._lbl_text, self._lbl_icon_r):
            w.bind("<Enter>", self._on_enter)
            w.bind("<Leave>", self._on_leave)
            w.bind("<ButtonRelease-1>", self._on_click)
        self.bind("<Return>", self._on_key)
        self.bind("<space>", self._on_key)
        self.bind("<FocusIn>", lambda _e: self._render_colors(focused=True))
        self.bind("<FocusOut>", lambda _e: self._render_colors(focused=False))

    def _layout_children(self) -> None:
        for w in (self._lbl_icon, self._lbl_text, self._lbl_icon_r):
            w.pack_forget()
        if self._icon_name:
            self._lbl_icon.pack(side="left", padx=(0, 6 if self._text else 0))
        if self._text:
            self._lbl_text.pack(side="left")
        if self._icon_right_name:
            self._lbl_icon_r.pack(side="left", padx=(6 if self._text else 0, 0))

    def _colors(self, focused: bool = False) -> tuple[str, str, str]:
        p = self._palette
        if self._state != "normal":
            if self._variant == "link":
                return (self.master.cget("bg"), self.master.cget("bg"), p["fg_dim"])
            return (p["bg_disabled"], p["border"], p["fg_dim"])
        if self._variant == "primary":
            bg = p["accent_hover"] if self._hovered else p["accent"]
            bd = p["accent_fg"] if focused else bg
            return (bg, bd, "#ffffff")
        if self._variant == "danger":
            bg = p["danger_bg"] if self._hovered else p["bg_panel"]
            bd = p["danger"] if (self._hovered or focused) else p["danger_border"]
            return (bg, bd, p["danger_fg"] if self._hovered else p["danger"])
        if self._variant == "ghost":
            parent_bg = p["bg_panel"]
            try:
                parent_bg = str(self.master.cget("bg"))
            except Exception:
                pass
            bg = p["bg_hover"] if self._hovered else parent_bg
            bd = p["accent_bright"] if focused else bg
            return (bg, bd, p["fg_text"] if self._hovered else p["fg_muted"])
        if self._variant == "link":
            parent_bg = p["bg_panel"]
            try:
                parent_bg = str(self.master.cget("bg"))
            except Exception:
                pass
            bd = p["accent_bright"] if focused else parent_bg
            fg = "#93c5fd" if self._hovered else p["accent_fg"]
            return (parent_bg, bd, fg)
        # secondary (default)
        bg = p["bg_hover"] if self._hovered else p["bg_input"]
        bd = p["accent_bright"] if focused else (p["border_strong"] if self._hovered else p["border"])
        return (bg, bd, p["fg_text"])

    def _render_colors(self, focused: bool = False) -> None:
        bg, bd, fg = self._colors(focused=focused)
        self.configure(bg=bg, highlightbackground=bd, cursor="hand2" if self._state == "normal" else "arrow")
        self._inner.configure(bg=bg)
        self._lbl_icon.configure(bg=bg)
        self._lbl_text.configure(bg=bg, fg=fg, text=self._text)
        self._lbl_icon_r.configure(bg=bg)
        if self._icon_name:
            self._img_left = get_icon(self._icon_name, self._icon_size, fg, master=self)
            self._lbl_icon.configure(image=self._img_left)
        if self._icon_right_name:
            self._img_right = get_icon(self._icon_right_name, max(12, self._icon_size - 2), fg, master=self)
            self._lbl_icon_r.configure(image=self._img_right)

    def configure_btn(
        self,
        *,
        text: Optional[str] = None,
        state: Optional[str] = None,
        icon: Optional[str] = None,
        icon_right: Optional[str] = None,
        variant: Optional[str] = None,
        command: Optional[Callable[[], None]] = None,
    ) -> None:
        relayout = False
        if text is not None:
            self._text = text
        if state is not None:
            self._state = state
            self.configure(takefocus=1 if state == "normal" else 0)
        if icon is not None:
            self._icon_name = icon
            relayout = True
        if icon_right is not None:
            self._icon_right_name = icon_right
            relayout = True
        if relayout:
            self._layout_children()
        if variant is not None:
            self._variant = variant
        if command is not None:
            self._command = command
        self._render_colors()

    def cget_state(self) -> str:
        return self._state

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self._render_colors()

    def _on_enter(self, _e=None) -> None:
        if self._state == "normal":
            self._hovered = True
            self._render_colors()

    def _on_leave(self, _e=None) -> None:
        self._hovered = False
        self._render_colors()

    def _on_click(self, _e=None) -> None:
        if self._state == "normal" and self._command is not None:
            self._command()

    def _on_key(self, _e=None) -> None:
        if self._state == "normal" and self._command is not None:
            self._command()


class SegmentedControl(tk.Frame):
    """Dark pill segmented control bound to a tk.StringVar (e.g. Full scan | Fast scan)."""

    def __init__(
        self,
        master: tk.Misc,
        options: list[tuple[str, str]],
        variable: tk.StringVar,
        command: Optional[Callable[[str], None]] = None,
        *,
        font: tuple = ("Segoe UI", 9, "bold"),
        padx: int = 12,
        pady: int = 5,
    ) -> None:
        p = get_theme_palette()
        self._seg_options = list(options)  # [(label, value), ...]
        self._var = variable
        self._command = command
        self._palette = p
        self._labels: dict[str, tk.Label] = {}
        super().__init__(master, bg=p["bg_input"], highlightbackground=p["border"], highlightthickness=1, bd=0)

        for idx, (label, val) in enumerate(self._seg_options):
            self.columnconfigure(idx, weight=1, uniform="seg")
            lbl = tk.Label(
                self,
                text=label,
                font=font,
                padx=padx,
                pady=pady,
                cursor="hand2",
                takefocus=1,
                bd=0,
                highlightthickness=0,
            )
            lbl.grid(row=0, column=idx, sticky="nsew", padx=1, pady=1)
            lbl.bind("<ButtonRelease-1>", lambda _e, v=val: self._select(v))
            lbl.bind("<Return>", lambda _e, v=val: self._select(v))
            lbl.bind("<space>", lambda _e, v=val: self._select(v))
            self._labels[val] = lbl

        self._trace_id = self._var.trace_add("write", lambda *_: self._refresh())
        self.bind("<Destroy>", self._on_destroy)
        self._refresh()

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            try:
                self._var.trace_remove("write", self._trace_id)
            except Exception:
                pass

    def _select(self, val: str) -> None:
        if self._var.get() != val:
            self._var.set(val)
        if self._command is not None:
            self._command(val)
        self._refresh()

    def _refresh(self) -> None:
        p = self._palette
        cur = self._var.get()
        for val, lbl in self._labels.items():
            try:
                if not lbl.winfo_exists():
                    continue
                if val == cur:
                    lbl.configure(bg=p["accent"], fg="#ffffff")
                else:
                    lbl.configure(bg=p["bg_input"], fg=p["fg_muted"])
            except Exception:
                pass

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette["bg_input"], highlightbackground=self._palette["border"])
        self._refresh()


class RoundedProgressBar(tk.Canvas):
    """Smooth canvas-drawn pill progress bar (value 0.0 to 1.0)."""

    def __init__(self, master: tk.Misc, height: int = 8, *, bg_key: str = "bg_panel", track_key: str = "bg_input") -> None:
        p = get_theme_palette()
        self._palette = p
        self._bg_key = bg_key
        self._track_key = track_key
        self._value = 0.0
        self._fill_key = "accent_bright"
        super().__init__(master, height=height, bg=p[bg_key], highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self._redraw())

    def set_value(self, value: float, *, fill_key: Optional[str] = None) -> None:
        self._value = max(0.0, min(1.0, float(value)))
        if fill_key:
            self._fill_key = fill_key
        self._redraw()

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette[self._bg_key])
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(16, self.winfo_width())
        h = max(6, self.winfo_height())
        r = h // 2
        p = self._palette
        track = p[self._track_key]
        border = p["border"]
        self._pill(1, 1, w - 2, h - 2, r, fill=track, outline=border)
        if self._value > 0.004:
            fw = max(h, int(round((w - 2) * self._value)))
            self._pill(1, 1, min(w - 2, fw), h - 2, r, fill=p[self._fill_key], outline="")

    def _pill(self, x1: int, y1: int, x2: int, y2: int, r: int, fill: str, outline: str) -> None:
        if x2 <= x1:
            return
        rr = min(r, (x2 - x1) // 2, max(1, (y2 - y1) // 2))
        pts = [
            x1 + rr, y1, x2 - rr, y1, x2, y1, x2, y1 + rr,
            x2, y2 - rr, x2, y2, x2 - rr, y2, x1 + rr, y2,
            x1, y2, x1, y2 - rr, x1, y1 + rr, x1, y1,
        ]
        self.create_polygon(pts, smooth=True, fill=fill, outline=outline)


class SplitExportBar(tk.Canvas):
    """Two-tone rounded bar showing Best photos (blue) vs Alternatives (lavender)."""

    def __init__(self, master: tk.Misc, height: int = 12) -> None:
        p = get_theme_palette()
        self._palette = p
        self._best = 0
        self._alt = 0
        super().__init__(master, height=height, bg=p["bg_panel"], highlightthickness=0, bd=0)
        self.bind("<Configure>", lambda _e: self._redraw())

    def set_counts(self, best: int, alt: int) -> None:
        self._best = max(0, int(best))
        self._alt = max(0, int(alt))
        self._redraw()

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette["bg_panel"])
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        w = max(20, self.winfo_width())
        h = max(8, self.winfo_height())
        p = self._palette
        self.create_rectangle(0, 0, w, h, fill=p["bg_input"], outline="")
        tot = self._best + self._alt
        if tot <= 0:
            return
        bw = int(round(w * (self._best / float(tot))))
        if self._best > 0:
            self.create_rectangle(0, 0, bw, h, fill=p["accent_bright"], outline="")
        if self._alt > 0:
            self.create_rectangle(bw, 0, w, h, fill=p["lavender"], outline="")


class DonutProgressRing(tk.Label):
    """Anti-aliased circular progress ring rendered with Pillow."""

    def __init__(self, master: tk.Misc, size: int = 64, thickness: int = 6) -> None:
        self._size = size
        self._thickness = thickness
        self._pct = 0.0
        self._palette = get_theme_palette()
        self._photo: Optional[ImageTk.PhotoImage] = None
        super().__init__(master, bg=self._palette["bg_panel"], bd=0, highlightthickness=0)
        self._render()

    def set_percent(self, pct: float) -> None:
        self._pct = max(0.0, min(100.0, float(pct)))
        self._render()

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette["bg_panel"])
        self._render()

    def _render(self) -> None:
        p = self._palette
        s = self._size * 2
        t = self._thickness * 2
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad = 4
        bbox = [pad, pad, s - pad, s - pad]
        d.ellipse(bbox, outline=p["border_strong"], width=t)
        if self._pct > 0.2:
            d.arc(bbox, start=-90, end=-90 + (360.0 * self._pct / 100.0), fill=p["accent_bright"], width=t)
        resized = img.resize((self._size, self._size), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized, master=self)
        self.configure(
            image=self._photo,
            text=f"{int(round(self._pct))}%",
            compound="center",
            fg=p["fg_text"],
            font=("Segoe UI", 11, "bold"),
        )


class StudioSlider(tk.Canvas):
    """Sleek horizontal slider with filled accent track and circular thumb handle."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        variable: tk.IntVar,
        from_: int = 0,
        to: int = 100,
        command: Optional[Callable[[int], None]] = None,
        height: int = 24,
    ) -> None:
        self._palette = get_theme_palette()
        self._var = variable
        self._from = float(from_)
        self._to = float(to)
        self._command = command
        self._hovered = False
        self._dragging = False
        super().__init__(
            master,
            height=height,
            bg=self._palette["bg_panel"],
            highlightthickness=0,
            bd=0,
            takefocus=1,
            cursor="hand2",
        )
        self.bind("<Configure>", lambda _e: self._render())
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Left>", lambda _e: self._nudge(-1))
        self.bind("<Right>", lambda _e: self._nudge(1))
        self._var.trace_add("write", lambda *_: self._render())

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette["bg_panel"])
        self._render()

    def _ratio(self) -> float:
        span = max(1e-6, self._to - self._from)
        try:
            v = float(self._var.get())
        except Exception:
            v = self._from
        return max(0.0, min(1.0, (v - self._from) / span))

    def _set_from_x(self, x: float) -> None:
        w = max(20.0, float(self.winfo_width()))
        pad = 9.0
        r = max(0.0, min(1.0, (x - pad) / max(1.0, w - 2.0 * pad)))
        val = int(round(self._from + r * (self._to - self._from)))
        if val != int(self._var.get()):
            self._var.set(val)
            if self._command is not None:
                self._command(val)
        self._render()

    def _nudge(self, delta: int) -> None:
        val = int(max(self._from, min(self._to, int(self._var.get()) + delta)))
        if val != int(self._var.get()):
            self._var.set(val)
            if self._command is not None:
                self._command(val)
        self._render()

    def _on_press(self, event: tk.Event) -> None:
        self.focus_set()
        self._dragging = True
        self._set_from_x(float(event.x))

    def _on_drag(self, event: tk.Event) -> None:
        if self._dragging:
            self._set_from_x(float(event.x))

    def _on_release(self, _event: tk.Event) -> None:
        self._dragging = False
        self._render()

    def _on_enter(self, _e=None) -> None:
        self._hovered = True
        self._render()

    def _on_leave(self, _e=None) -> None:
        self._hovered = False
        self._render()

    def _render(self) -> None:
        if not self.winfo_exists():
            return
        self.delete("all")
        w = max(40, int(self.winfo_width()))
        h = max(18, int(self.winfo_height()))
        p = self._palette
        cy = h // 2
        pad = 9
        tr = 3
        tx1, tx2 = pad, w - pad
        r = self._ratio()
        cx = int(round(tx1 + r * max(1, tx2 - tx1)))

        # Unfilled track
        self.create_line(tx1, cy, tx2, cy, fill=p["border_strong"], width=tr * 2, capstyle="round")
        # Filled active track
        if cx > tx1:
            self.create_line(tx1, cy, cx, cy, fill=p["accent_bright"], width=tr * 2, capstyle="round")
        # Circular thumb handle
        rad = 8 if (self._hovered or self._dragging) else 7
        self.create_oval(
            cx - rad, cy - rad, cx + rad, cy + rad,
            fill="#e2ecff" if self._hovered else "#ffffff",
            outline=p["accent_bright"],
            width=2.5,
        )


class _DarkScrollbar(tk.Canvas):
    """Slim auto-hiding dark pill scrollbar rendered on Canvas."""

    def __init__(self, master: tk.Misc, target_canvas: tk.Canvas, *, bg_key: str = "bg_panel", width: int = 8) -> None:
        self._bg_key = bg_key
        self._palette = get_theme_palette()
        self._target = target_canvas
        self._lo = 0.0
        self._hi = 1.0
        self._hovered = False
        self._dragging = False
        self._drag_y = 0
        self._drag_lo = 0.0
        self._visible = False
        super().__init__(
            master,
            width=width,
            bg=self._palette[bg_key],
            bd=0,
            highlightthickness=0,
            takefocus=0,
            cursor="hand2",
        )
        self.bind("<Configure>", lambda _e: self._render())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set(self, first: str | float, last: str | float) -> None:
        try:
            lo, hi = float(first), float(last)
        except Exception:
            return
        self._lo = max(0.0, min(1.0, lo))
        self._hi = max(self._lo, min(1.0, hi))
        needs = not (self._lo <= 0.001 and self._hi >= 0.999)
        if needs and not self._visible:
            self._visible = True
            self.grid(row=0, column=1, sticky="ns", padx=(2, 2), pady=4)
        elif (not needs) and self._visible:
            self._visible = False
            self.grid_remove()
        self._render()

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        self.configure(bg=self._palette[self._bg_key])
        self._render()

    def _on_enter(self, _e=None) -> None:
        self._hovered = True
        self._render()

    def _on_leave(self, _e=None) -> None:
        self._hovered = False
        self._render()

    def _on_press(self, event: tk.Event) -> None:
        h = max(1, int(self.winfo_height()))
        y1 = self._lo * h
        y2 = self._hi * h
        if y1 <= event.y <= y2:
            self._dragging = True
            self._drag_y = int(event.y)
            self._drag_lo = self._lo
        else:
            span = self._hi - self._lo
            target_lo = max(0.0, min(1.0 - span, (event.y / float(h)) - span * 0.5))
            self._target.yview_moveto(target_lo)

    def _on_drag(self, event: tk.Event) -> None:
        if not self._dragging:
            return
        h = max(1.0, float(self.winfo_height()))
        span = self._hi - self._lo
        delta = (event.y - self._drag_y) / h
        target_lo = max(0.0, min(1.0 - span, self._drag_lo + delta))
        self._target.yview_moveto(target_lo)

    def _on_release(self, _e=None) -> None:
        self._dragging = False
        self._render()

    def _render(self) -> None:
        if not self.winfo_exists():
            return
        self.delete("all")
        if self._lo <= 0.001 and self._hi >= 0.999:
            return
        w = max(6, int(self.winfo_width()))
        h = max(20, int(self.winfo_height()))
        p = self._palette
        y1 = max(2, int(round(self._lo * h)))
        y2 = min(h - 2, max(y1 + 22, int(round(self._hi * h))))
        col = p["fg_dim"] if (self._hovered or self._dragging) else p["border_strong"]
        x_mid = w // 2
        self.create_line(x_mid, y1 + 3, x_mid, max(y1 + 4, y2 - 3), fill=col, width=max(4, w - 3), capstyle="round")


class ScrollableFrame(tk.Frame):
    """Responsive vertically scrollable container with slim auto-hiding dark scrollbar."""

    def __init__(self, master: tk.Misc, *, bg_key: str = "bg_panel") -> None:
        p = get_theme_palette()
        self._bg_key = bg_key
        self._palette = p
        super().__init__(master, bg=p[bg_key], bd=0, highlightthickness=0)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, bg=p[bg_key], bd=0, highlightthickness=0)
        self.vsb = _DarkScrollbar(self, self.canvas, bg_key=bg_key, width=8)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")

        self.inner = tk.Frame(self.canvas, bg=p[bg_key], bd=0, highlightthickness=0)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._on_inner_cfg)
        self.canvas.bind("<Configure>", self._on_canvas_cfg)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)

    def _on_inner_cfg(self, _e=None) -> None:
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_cfg(self, event: tk.Event) -> None:
        self.canvas.itemconfigure(self._win_id, width=event.width)

    def _on_wheel(self, event: tk.Event) -> None:
        if self.canvas.winfo_exists():
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _bind_wheel(self, _e=None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _e=None) -> None:
        try:
            self.canvas.unbind_all("<MouseWheel>")
        except Exception:
            pass

    def apply_theme(self, p: Optional[dict[str, str]] = None) -> None:
        self._palette = p or get_theme_palette()
        bg = self._palette[self._bg_key]
        self.configure(bg=bg)
        self.canvas.configure(bg=bg)
        self.inner.configure(bg=bg)
        self.vsb.apply_theme(self._palette)


class LazyThumbLoader:
    """Single-worker lazy thumbnail loader with bounded LRU cache and safe cancellation."""

    def __init__(self, master: tk.Misc, max_entries: int = 120) -> None:
        self._master = master
        self._max_entries = max(16, int(max_entries))
        self._cache: OrderedDict[tuple[str, int, int, int], ImageTk.PhotoImage] = OrderedDict()
        self._pending: set[tuple[str, int, int, int]] = set()
        self._jobs: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._callbacks: dict[tuple[str, int, int, int], list[Callable[[ImageTk.PhotoImage], None]]] = {}
        self._stop = False
        self._generation = 0
        self._placeholders: dict[tuple[int, int, str], ImageTk.PhotoImage] = {}
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        self._poll_id: Optional[str] = None
        self._schedule_poll()

    def placeholder(self, width: int, height: int) -> ImageTk.PhotoImage:
        p = get_theme_palette()
        pk = (width, height, p["bg_input"])
        if pk not in self._placeholders:
            img = make_placeholder_thumb(width, height, bg_hex=p["bg_input"], fg_hex=p["fg_dim"])
            self._placeholders[pk] = ImageTk.PhotoImage(img, master=self._master)
        return self._placeholders[pk]

    def request(
        self,
        path: Path | str,
        width: int,
        height: int,
        callback: Callable[[ImageTk.PhotoImage], None],
        *,
        is_video: bool = False,
        radius: int = 6,
    ) -> ImageTk.PhotoImage:
        key = (str(path), int(width), int(height), 1 if is_video else 0)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        self._callbacks.setdefault(key, []).append(callback)
        if key not in self._pending:
            self._pending.add(key)
            self._jobs.put((self._generation, key, str(path), width, height, is_video, radius))
        return self.placeholder(width, height)

    def cancel_pending(self) -> None:
        self._generation += 1
        self._pending.clear()
        self._callbacks.clear()
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def close(self) -> None:
        self._stop = True
        self.cancel_pending()
        self._jobs.put(None)
        if self._poll_id is not None:
            try:
                self._master.after_cancel(self._poll_id)
            except Exception:
                pass
            self._poll_id = None

    def _run(self) -> None:
        while not self._stop:
            try:
                item = self._jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None or self._stop:
                break
            gen, key, path_str, w, h, is_video, radius = item
            if gen != self._generation:
                continue
            pil_img: Optional[Image.Image] = None
            try:
                p = Path(path_str)
                if p.is_file():
                    if is_video:
                        cap = cv2.VideoCapture(str(p))
                        try:
                            ok, frame = cap.read()
                            if ok and frame is not None:
                                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        finally:
                            cap.release()
                    else:
                        with Image.open(p) as im:
                            pil_img = im.convert("RGB")
                if pil_img is not None:
                    rounded = make_rounded_thumb(pil_img, w, h, radius=radius)
                    self._results.put((gen, key, rounded))
            except Exception:
                pass

    def _schedule_poll(self) -> None:
        if self._stop:
            return
        try:
            if not self._master.winfo_exists():
                return
            self._poll_id = self._master.after(60, self._drain)
        except Exception:
            pass

    def _drain(self) -> None:
        self._poll_id = None
        if self._stop:
            return
        processed = 0
        while processed < 12:
            try:
                gen, key, rounded = self._results.get_nowait()
            except queue.Empty:
                break
            processed += 1
            self._pending.discard(key)
            if gen != self._generation:
                continue
            try:
                photo = ImageTk.PhotoImage(rounded, master=self._master)
                self._cache[key] = photo
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
                cbs = self._callbacks.pop(key, [])
                for cb in cbs:
                    try:
                        cb(photo)
                    except Exception:
                        pass
            except Exception:
                self._callbacks.pop(key, None)
        self._schedule_poll()
