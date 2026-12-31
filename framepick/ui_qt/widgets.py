"""Custom-painted PySide6 (Qt 6) Obsidian Studio widgets matching locked reference designs.

Every control is a real, accessible, interactive Qt widget rendered via QPainter/QPainterPath
with anti-aliasing, subtle surface gradients, specular bevels, soft shadows, and crisp SVG icons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from framepick.ui_qt.icons import make_placeholder_thumb, make_rounded_pixmap, render_svg_pixmap
from framepick.ui_qt.tokens import ThemeTokens, get_tokens


def _make_shadow(blur: float, dy: float, rgba: tuple[int, int, int, int], parent: QWidget) -> QGraphicsDropShadowEffect:
    eff = QGraphicsDropShadowEffect(parent)
    eff.setBlurRadius(blur)
    eff.setOffset(0.0, dy)
    eff.setColor(QColor(*rgba))
    return eff


class StudioCard(QFrame):
    """Anti-aliased rounded charcoal surface card with subtle vertical gradient & top bevel."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        tokens: Optional[ThemeTokens] = None,
        variant: str = "standard",
        shadow: bool = True,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._variant = variant
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        if shadow:
            self.setGraphicsEffect(_make_shadow(22.0, 5.0, (0, 0, 0, 95), self))

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = float(t.card_radius)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, r, r)

        grad = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
        if self._variant == "right":
            grad.setColorAt(0.0, QColor(t.card_right_top))
            grad.setColorAt(0.55, QColor(t.card_right_mid))
            grad.setColorAt(1.0, QColor(t.card_right_bottom))
        else:
            grad.setColorAt(0.0, QColor(t.card_top))
            grad.setColorAt(0.55, QColor(t.card_mid))
            grad.setColorAt(1.0, QColor(t.card_bottom))
        p.fillPath(path, grad)

        # Subtle upper ambient sheen for lifted studio depth
        p.save()
        p.setClipPath(path)
        sheen = QLinearGradient(0.0, 0.0, 0.0, min(90.0, float(self.height()) * 0.25))
        sheen.setColorAt(0.0, QColor(255, 255, 255, 16 if self._variant == "right" else 10))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(0.0, 0.0, float(self.width()), min(90.0, float(self.height()) * 0.25)), sheen)
        p.restore()

        # Subtle outer border
        p.setPen(QPen(QColor(t.border_card), 1.0))
        p.drawPath(path)

        # Crisp 1px top specular bevel highlight inside rounded corner
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect.adjusted(0.8, 0.8, -0.8, -0.8), r - 1.0, r - 1.0)
        p.save()
        p.setClipPath(clip_path)
        bevel_grad = QLinearGradient(rect.left(), 0.0, rect.right(), 0.0)
        c_edge = QColor(t.border_card_top_bevel)
        c_edge.setAlpha(60)
        c_mid = QColor(t.border_card_top_bevel)
        c_mid.setAlpha(185)
        bevel_grad.setColorAt(0.0, c_edge)
        bevel_grad.setColorAt(0.5, c_mid)
        bevel_grad.setColorAt(1.0, c_edge)
        p.setPen(QPen(bevel_grad, 1.0))
        p.drawLine(QPointF(rect.left() + r, rect.top() + 0.8), QPointF(rect.right() - r, rect.top() + 0.8))
        p.restore()
        p.end()


class HeaderNavTab(QPushButton):
    """Top navigation tab with crisp SVG icon, Medium label, and luminous active bottom bar."""

    def __init__(self, text: str, icon_name: str, parent: Optional[QWidget] = None, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        self._label_text = text
        self._icon_name = icon_name
        self._tokens = tokens or get_tokens()
        self._active = False
        self._hovered = False
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFlat(True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._update_metrics()

    def _update_metrics(self) -> None:
        f = QFont(self._tokens.font_family)
        f.setPixelSize(16)
        f.setWeight(QFont.Weight.DemiBold if self._active else QFont.Weight.Medium)
        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(self._label_text)
        # Match approved references: Extractor underline ~168px, AI Photo Enhancer ~217px
        self.setMinimumWidth(max(168, tw + 24 + 11 + 36))
        self.setMinimumHeight(self._tokens.header_height - 1)

    def set_active(self, active: bool) -> None:
        self._active = active
        self._update_metrics()
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._update_metrics()
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w, h = float(self.width()), float(self.height())
        if self._active:
            fg = t.accent_tab_bar
        elif self._hovered:
            fg = t.fg_primary
        else:
            fg = t.fg_secondary

        # Subtle top-to-bottom illumination wash behind active tab
        if self._active:
            wash = QLinearGradient(0.0, h * 0.18, 0.0, h)
            c0 = QColor(t.accent_tab_bar)
            c0.setAlpha(0)
            c1 = QColor(t.accent_tab_bar)
            c1.setAlpha(34)
            wash.setColorAt(0.0, c0)
            wash.setColorAt(1.0, c1)
            p.fillRect(QRectF(4, 0, w - 8, h - 10), wash)

        f = QFont(t.font_family)
        f.setPixelSize(16)
        f.setWeight(QFont.Weight.DemiBold if self._active else QFont.Weight.Medium)
        p.setFont(f)
        fm = QFontMetrics(f)
        icon_sz = 24
        gap = 11
        text_w = fm.horizontalAdvance(self._label_text)
        total_w = icon_sz + gap + text_w
        start_x = (w - total_w) * 0.5
        center_y = h * 0.45

        dpr = max(1.0, self.devicePixelRatioF())
        ic_pm = render_svg_pixmap(self._icon_name, icon_sz, icon_sz, fg, int(round(dpr * 100)))
        p.drawPixmap(QRectF(start_x, center_y - icon_sz * 0.5, icon_sz, icon_sz), ic_pm, QRectF(0, 0, ic_pm.width(), ic_pm.height()))

        p.setPen(QColor(fg))
        text_rect = QRectF(start_x + icon_sz + gap, center_y - 14.0, text_w + 6, 28.0)
        p.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._label_text)

        # Reference-exact luminous 5px rounded active underline (168px Extractor, ~217px Enhancer)
        if self._active:
            bar_w = min(w - 2.0, max(168.0, total_w + 36.0))
            bar_x = (w - bar_w) * 0.5
            bar_h = 4.5
            bar_y = h - 12.0
            # Soft bloom halo above & below
            for extra, alpha in ((8.0, 26), (4.5, 48), (2.0, 82)):
                halo = QPainterPath()
                halo.addRoundedRect(QRectF(bar_x - extra * 0.6, bar_y - extra * 0.5, bar_w + extra * 1.2, bar_h + extra), (bar_h + extra) * 0.5, (bar_h + extra) * 0.5)
                gc = QColor(t.accent_tab_bar)
                gc.setAlpha(alpha)
                p.fillPath(halo, gc)

            bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)
            bp = QPainterPath()
            bp.addRoundedRect(bar_rect, bar_h * 0.5, bar_h * 0.5)
            bgrad = QLinearGradient(bar_rect.left(), bar_rect.top(), bar_rect.left(), bar_rect.bottom())
            bgrad.setColorAt(0.0, QColor(t.accent_edge_highlight))
            bgrad.setColorAt(0.35, QColor(t.accent_tab_bar))
            bgrad.setColorAt(1.0, QColor(t.accent_mid))
            p.fillPath(bp, bgrad)

        if self.hasFocus() and self.focusPolicy() != Qt.FocusPolicy.NoFocus:
            # Draw focus indicator only during keyboard Tab navigation, never on startup
            if self.underMouse() is False and self.property("_kbd_focus"):
                p.setPen(QPen(QColor(t.accent_edge_highlight), 1.0))
                p.drawRoundedRect(QRectF(3, 6, w - 6, h - 12), 6, 6)
        p.end()


class PrimaryGlowButton(QPushButton):
    """Primary blue gradient CTA with crisp top highlight and subtle outer illumination."""

    def __init__(self, text: str, icon_name: str = "play_filled", parent: Optional[QWidget] = None, *, tokens: Optional[ThemeTokens] = None, height: int = 50) -> None:
        super().__init__(parent)
        self._label_text = text
        self._icon_name = icon_name
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self._pressed = False
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(height)
        self.setMinimumWidth(233)
        self._shadow = _make_shadow(28.0, 2.0, self._tokens.accent_glow_rgba, self)
        self.setGraphicsEffect(self._shadow)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._shadow.setColor(QColor(*tokens.accent_glow_rgba))
        self.update()

    def set_label(self, text: str) -> None:
        self._label_text = text
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._shadow.setBlurRadius(30.0)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self._shadow.setBlurRadius(24.0)
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        r = float(t.control_radius)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, r, r)

        if not self.isEnabled():
            p.fillPath(path, QColor("#2a2f3a"))
            p.setPen(QPen(QColor("#3c4352"), 1.0))
            p.drawPath(path)
            fg = "#747d8e"
        else:
            grad = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
            if self._pressed:
                grad.setColorAt(0.0, QColor(t.accent_pressed_top))
                grad.setColorAt(1.0, QColor(t.accent_pressed_bottom))
            elif self._hovered:
                grad.setColorAt(0.0, QColor(t.accent_hover_top))
                grad.setColorAt(1.0, QColor(t.accent_hover_bottom))
            else:
                grad.setColorAt(0.0, QColor(t.accent_top))
                grad.setColorAt(0.52, QColor(t.accent_mid))
                grad.setColorAt(1.0, QColor(t.accent_bottom))
            p.fillPath(path, grad)
            # Crisp glowing border + subtle top inner highlight
            border_c = QColor(t.accent_edge_highlight)
            border_c.setAlpha(190 if not self._pressed else 120)
            p.setPen(QPen(border_c, 1.0))
            p.drawPath(path)

            p.save()
            p.setClipPath(path)
            top_line = QColor(255, 255, 255, 95 if not self._pressed else 40)
            p.setPen(QPen(top_line, 1.0))
            p.drawLine(QPointF(rect.left() + r, rect.top() + 1.0), QPointF(rect.right() - r, rect.top() + 1.0))
            p.restore()
            fg = t.fg_on_accent

        f = QFont(t.font_family)
        f.setPixelSize(17)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        fm = QFontMetrics(f)
        ic_sz = 18
        gap = 12
        tw = fm.horizontalAdvance(self._label_text)
        total_w = (ic_sz + gap + tw) if self._icon_name else tw
        sx = (self.width() - total_w) * 0.5
        cy = self.height() * 0.5

        if self._icon_name:
            dpr = max(1.0, self.devicePixelRatioF())
            ic_pm = render_svg_pixmap(self._icon_name, ic_sz, ic_sz, fg, int(round(dpr * 100)))
            p.drawPixmap(QRectF(sx, cy - ic_sz * 0.5, ic_sz, ic_sz), ic_pm, QRectF(0, 0, ic_pm.width(), ic_pm.height()))
            sx += ic_sz + gap

        p.setPen(QColor(fg))
        p.drawText(QRectF(sx, 0.0, tw + 6, float(self.height())), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._label_text)
        p.end()


class SecondaryButton(QPushButton):
    """Crisp rounded charcoal secondary button with optional left & right SVG icons."""

    def __init__(
        self,
        text: str,
        *,
        icon_left: str = "",
        icon_right: str = "",
        height: int = 38,
        pad_x: int = 16,
        font_px: int = 14,
        strong_border: bool = False,
        tokens: Optional[ThemeTokens] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._label_text = text
        self._icon_left = icon_left
        self._icon_right = icon_right
        self._pad_x = pad_x
        self._font_px = font_px
        self._strong_border = strong_border
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self._pressed = False
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(height)
        self._sync_width()

    def _sync_width(self) -> None:
        f = QFont(self._tokens.font_family)
        f.setPixelSize(self._font_px)
        f.setWeight(QFont.Weight.Normal)
        fm = QFontMetrics(f)
        w = self._pad_x * 2 + fm.horizontalAdvance(self._label_text)
        if self._icon_left:
            w += 18 + 9
        if self._icon_right:
            w += 14 + 8
        self.setMinimumWidth(w)

    def set_text(self, text: str) -> None:
        self._label_text = text
        self._sync_width()
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        r = float(t.control_radius)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, r, r)

        if self._pressed:
            bg = t.bg_button_pressed
        elif self._hovered:
            bg = t.bg_button_hover
        else:
            bg = t.bg_button

        bd = t.border_button_strong if (self._strong_border or self._hovered) else t.border_input
        p.fillPath(path, QColor(bg))
        p.setPen(QPen(QColor(t.accent_edge_highlight if self.hasFocus() else bd), 1.0))
        p.drawPath(path)

        f = QFont(t.font_family)
        f.setPixelSize(self._font_px)
        f.setWeight(QFont.Weight.Normal)
        p.setFont(f)
        fm = QFontMetrics(f)
        fg = t.fg_primary if self.isEnabled() else t.fg_dim
        tw = fm.horizontalAdvance(self._label_text)
        total = tw
        if self._icon_left:
            total += 18 + 9
        if self._icon_right:
            total += 14 + 8
        sx = (self.width() - total) * 0.5
        cy = self.height() * 0.5
        dpr = max(1.0, self.devicePixelRatioF())

        if self._icon_left:
            pm = render_svg_pixmap(self._icon_left, 18, 18, fg, int(round(dpr * 100)))
            p.drawPixmap(QRectF(sx, cy - 9.0, 18.0, 18.0), pm, QRectF(0, 0, pm.width(), pm.height()))
            sx += 27.0

        p.setPen(QColor(fg))
        p.drawText(QRectF(sx, 0.0, tw + 4, float(self.height())), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._label_text)
        sx += tw

        if self._icon_right:
            sx += 8.0
            pm = render_svg_pixmap(self._icon_right, 14, 14, t.fg_muted, int(round(dpr * 100)))
            p.drawPixmap(QRectF(sx, cy - 7.0, 14.0, 14.0), pm, QRectF(0, 0, pm.width(), pm.height()))
        p.end()


class LinkButton(QPushButton):
    """Subtle luminous blue action link with optional left/right SVG icon."""

    def __init__(
        self,
        text: str,
        *,
        icon_left: str = "",
        icon_right: str = "",
        font_px: int = 14,
        tokens: Optional[ThemeTokens] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._label_text = text
        self._icon_left = icon_left
        self._icon_right = icon_right
        self._font_px = font_px
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFlat(True)
        self.setFixedHeight(28)
        self._custom_color: Optional[str] = None
        self._custom_weight: QFont.Weight = QFont.Weight.Normal
        self._sync_width()

    def set_text_style(self, color: Optional[str] = None, weight: QFont.Weight = QFont.Weight.Normal) -> None:
        self._custom_color = color
        self._custom_weight = weight
        self._sync_width()
        self.update()

    def _sync_width(self) -> None:
        f = QFont(self._tokens.font_family)
        f.setPixelSize(self._font_px)
        f.setWeight(getattr(self, "_custom_weight", QFont.Weight.Normal))
        fm = QFontMetrics(f)
        w = fm.horizontalAdvance(self._label_text) + 14
        if self._icon_left:
            w += 18 + 8
        if self._icon_right:
            w += 14 + 6
        self.setMinimumWidth(w)
        self.setMaximumWidth(w + 10)

    def set_icon_right(self, icon_name: str) -> None:
        self._icon_right = icon_name
        self.update()

    def set_text(self, text: str) -> None:
        self._label_text = text
        self._sync_width()
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        base_fg = self._custom_color if self._custom_color else t.fg_link
        fg = (t.fg_primary if self._custom_color else t.fg_link_hover) if self._hovered else base_fg
        dpr = max(1.0, self.devicePixelRatioF())
        sx = 2.0
        cy = self.height() * 0.5

        if self._icon_left:
            pm = render_svg_pixmap(self._icon_left, 18, 18, fg, int(round(dpr * 100)))
            p.drawPixmap(QRectF(sx, cy - 9.0, 18.0, 18.0), pm, QRectF(0, 0, pm.width(), pm.height()))
            sx += 26.0

        f = QFont(t.font_family)
        f.setPixelSize(self._font_px)
        f.setWeight(self._custom_weight)
        p.setFont(f)
        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(self._label_text)
        p.setPen(QColor(fg))
        p.drawText(QRectF(sx, 0.0, tw + 4, float(self.height())), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._label_text)
        sx += tw + 5.0

        if self._icon_right:
            pm = render_svg_pixmap(self._icon_right, 14, 14, fg, int(round(dpr * 100)))
            p.drawPixmap(QRectF(sx, cy - 7.0, 14.0, 14.0), pm, QRectF(0, 0, pm.width(), pm.height()))
        p.end()


class ThemePillButton(QPushButton):
    """Header theme selector pill matching Obsidian Studio ▾ in 01-Extractor.png."""

    def __init__(self, theme_name: str, parent: Optional[QWidget] = None, *, tokens: Optional[ThemeTokens] = None) -> None:
        super().__init__(parent)
        self._theme_name = theme_name
        self._tokens = tokens or get_tokens(theme_name)
        self._hovered = False
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedHeight(40)
        self._sync_width()

    def _sync_width(self) -> None:
        f = QFont(self._tokens.font_family)
        f.setPixelSize(14)
        fm = QFontMetrics(f)
        w = 14 + 20 + 10 + fm.horizontalAdvance(self._theme_name) + 10 + 14 + 14
        self.setMinimumWidth(max(182, w))

    def set_theme_name(self, name: str, tokens: ThemeTokens) -> None:
        self._theme_name = name
        self._tokens = tokens
        self._sync_width()
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 8.0, 8.0)
        p.fillPath(path, QColor(t.bg_input_hover if self._hovered else t.bg_input))
        p.setPen(QPen(QColor(t.border_input_hover if self._hovered else t.border_input), 1.0))
        p.drawPath(path)

        dpr = max(1.0, self.devicePixelRatioF())
        cy = self.height() * 0.5
        pal_pm = render_svg_pixmap("palette", 20, 20, t.fg_secondary, int(round(dpr * 100)))
        p.drawPixmap(QRectF(14.0, cy - 10.0, 20.0, 20.0), pal_pm, QRectF(0, 0, pal_pm.width(), pal_pm.height()))

        f = QFont(t.font_family)
        f.setPixelSize(14)
        p.setFont(f)
        p.setPen(QColor(t.fg_primary))
        p.drawText(QRectF(44.0, 0.0, self.width() - 74.0, float(self.height())), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self._theme_name)

        ch_pm = render_svg_pixmap("chevron_down", 14, 14, t.fg_secondary, int(round(dpr * 100)))
        p.drawPixmap(QRectF(self.width() - 28.0, cy - 7.0, 14.0, 14.0), ch_pm, QRectF(0, 0, ch_pm.width(), ch_pm.height()))
        p.end()


class StudioSegmentedControl(QWidget):
    """Unified rounded segmented control with blue gradient active pill and crisp internal dividers."""

    changed = Signal(str)

    def __init__(
        self,
        options: list[tuple[str, str]],
        initial: Optional[str] = None,
        *,
        tokens: Optional[ThemeTokens] = None,
        height: int = 40,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._options = list(options)
        self._value = initial if initial is not None else options[0][1]
        self._hover_idx = -1
        self.setFixedHeight(height)
        self.setMouseTracking(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def value(self) -> str:
        return self._value

    def set_value(self, val: str, *, emit: bool = False) -> None:
        if any(v == val for _, v in self._options) and val != self._value:
            self._value = val
            self.update()
            if emit:
                self.changed.emit(val)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def _index_at(self, x: float) -> int:
        if not self._options or self.width() <= 0:
            return -1
        seg_w = self.width() / float(len(self._options))
        return max(0, min(len(self._options) - 1, int(x // seg_w)))

    def mouseMoveEvent(self, event) -> None:
        idx = self._index_at(float(event.position().x()))
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        idx = self._index_at(float(event.position().x()))
        if 0 <= idx < len(self._options):
            self.set_value(self._options[idx][1], emit=True)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        n = max(1, len(self._options))
        r = float(t.control_radius)
        outer = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(outer, r, r)

        p.fillPath(clip, QColor(t.bg_input))

        # Active segment soft outward blue glow bloom
        seg_w = outer.width() / float(n)
        active_idx = next((i for i, (_, v) in enumerate(self._options) if v == self._value), 0)
        asx = outer.left() + active_idx * seg_w
        if self.isEnabled():
            for pad_x, pad_y, alpha in ((5.0, 4.0, 22), (2.5, 2.0, 44)):
                gp = QPainterPath()
                gp.addRoundedRect(QRectF(asx - pad_x, outer.top() - pad_y, seg_w + pad_x * 2, outer.height() + pad_y * 2), r + pad_y, r + pad_y)
                gc = QColor(t.accent_seg_top)
                gc.setAlpha(alpha)
                p.fillPath(gp, gc)

        p.save()
        p.setClipPath(clip)

        for i in range(n):
            sx = outer.left() + i * seg_w
            srect = QRectF(sx, outer.top(), seg_w, outer.height())
            if i == active_idx:
                grad = QLinearGradient(0.0, srect.top(), 0.0, srect.bottom())
                grad.setColorAt(0.0, QColor(t.accent_seg_top))
                grad.setColorAt(1.0, QColor(t.accent_seg_bottom))
                p.fillRect(srect, grad)
                # Subtle top inner highlight on active segment
                p.setPen(QPen(QColor(255, 255, 255, 95), 1.0))
                p.drawLine(QPointF(srect.left() + 2, srect.top() + 0.9), QPointF(srect.right() - 2, srect.top() + 0.9))
            elif i == self._hover_idx:
                p.fillRect(srect, QColor(t.bg_input_hover))

        # Crisp internal dividers
        p.setPen(QPen(QColor(t.border_input), 1.0))
        for i in range(1, n):
            dx = outer.left() + i * seg_w
            p.drawLine(QPointF(dx, outer.top() + 1.0), QPointF(dx, outer.bottom() - 1.0))
        p.restore()

        # Outer border + active border glow tint
        p.setPen(QPen(QColor(t.accent_edge_highlight if self.hasFocus() else t.border_input), 1.0))
        p.drawPath(clip)
        if self.isEnabled():
            ap = QPainterPath()
            ax1 = max(outer.left(), asx)
            aw = min(seg_w, outer.right() - ax1)
            ap.addRoundedRect(QRectF(ax1, outer.top(), aw, outer.height()), r if (active_idx in (0, n - 1)) else 2.0, r if (active_idx in (0, n - 1)) else 2.0)
            p.setPen(QPen(QColor(t.accent_edge_highlight), 1.0))
            p.drawPath(ap)

        # Segment labels
        f = QFont(t.font_family)
        f.setPixelSize(15)
        for i, (label, val) in enumerate(self._options):
            is_act = val == self._value
            f.setWeight(QFont.Weight.DemiBold if is_act else QFont.Weight.Normal)
            p.setFont(f)
            sx = outer.left() + i * seg_w
            srect = QRectF(sx, outer.top(), seg_w, outer.height())
            p.setPen(QColor(t.fg_on_accent if is_act else t.fg_primary))
            p.drawText(srect, int(Qt.AlignmentFlag.AlignCenter), label)
        p.end()


class StudioComboBox(QComboBox):
    """Custom-painted 40px rounded combobox with crisp SVG down-chevron (no OS arrow)."""

    def __init__(self, items: list[str], *, tokens: Optional[ThemeTokens] = None, height: int = 40, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self.addItems(items)
        self.setFixedHeight(height)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, float(t.control_radius), float(t.control_radius))
        p.fillPath(path, QColor(t.bg_input_hover if self._hovered else t.bg_input))
        bd = t.accent_edge_highlight if self.hasFocus() else (t.border_input_hover if self._hovered else t.border_input)
        p.setPen(QPen(QColor(bd), 1.0))
        p.drawPath(path)

        f = QFont(t.font_family)
        f.setPixelSize(15)
        p.setFont(f)
        p.setPen(QColor(t.fg_primary))
        txt_rect = QRectF(14.0, 0.0, self.width() - 44.0, float(self.height()))
        elided = QFontMetrics(f).elidedText(self.currentText(), Qt.TextElideMode.ElideRight, int(txt_rect.width()))
        p.drawText(txt_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), elided)

        dpr = max(1.0, self.devicePixelRatioF())
        ch_pm = render_svg_pixmap("chevron_down", 14, 14, t.fg_secondary, int(round(dpr * 100)))
        cy = self.height() * 0.5
        p.drawPixmap(QRectF(self.width() - 26.0, cy - 7.0, 14.0, 14.0), ch_pm, QRectF(0, 0, ch_pm.width(), ch_pm.height()))
        p.end()


class _StepperArrows(QWidget):
    """Dual crisp SVG triangle stepper arrows for rounded numeric inputs."""

    stepped = Signal(int)

    def __init__(self, *, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._hover_part = 0  # 1=up, -1=down
        self.setFixedWidth(26)
        self.setMouseTracking(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def mouseMoveEvent(self, event) -> None:
        part = 1 if event.position().y() < self.height() * 0.5 else -1
        if part != self._hover_part:
            self._hover_part = part
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_part = 0
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.stepped.emit(1 if event.position().y() < self.height() * 0.5 else -1)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        dpr = max(1.0, self.devicePixelRatioF())
        cx = self.width() * 0.5 - 2.0
        cy = self.height() * 0.5
        up_c = t.fg_primary if self._hover_part == 1 else t.fg_secondary
        dn_c = t.fg_primary if self._hover_part == -1 else t.fg_secondary
        up_pm = render_svg_pixmap("spin_up", 10, 6, up_c, int(round(dpr * 100)))
        dn_pm = render_svg_pixmap("spin_down", 10, 6, dn_c, int(round(dpr * 100)))
        p.drawPixmap(QRectF(cx - 5.0, cy - 9.0, 10.0, 6.0), up_pm, QRectF(0, 0, up_pm.width(), up_pm.height()))
        p.drawPixmap(QRectF(cx - 5.0, cy + 3.0, 10.0, 6.0), dn_pm, QRectF(0, 0, dn_pm.width(), dn_pm.height()))
        p.end()


class StudioNumericInput(QWidget):
    """Custom 40px rounded numeric input supporting int or float values with suffix."""

    value_changed = Signal(float)

    def __init__(
        self,
        *,
        value: float = 5,
        minimum: float = 0,
        maximum: float = 100,
        step: float = 1,
        decimals: int = 0,
        suffix: str = "",
        tokens: Optional[ThemeTokens] = None,
        height: int = 40,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._suffix = suffix
        self._value = float(value)
        self._hovered = False

        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 2, 4, 2)
        lay.setSpacing(2)

        self._edit = QLineEdit(self._format_value(self._value))
        self._edit.setStyleSheet(
            f"background: transparent; border: none; color: {self._tokens.fg_primary}; font-size: 15px;"
        )
        self._edit.editingFinished.connect(self._commit_edit)
        lay.addWidget(self._edit, 1)

        self._arrows = _StepperArrows(tokens=self._tokens, parent=self)
        self._arrows.stepped.connect(self._on_step)
        lay.addWidget(self._arrows)

    def _format_value(self, val: float) -> str:
        if self._decimals <= 0:
            return f"{int(round(val))}{self._suffix}"
        return f"{val:.{self._decimals}f}{self._suffix}"

    def value(self) -> float:
        return self._value

    def int_value(self) -> int:
        return int(round(self._value))

    def set_value(self, val: float, *, emit: bool = False) -> None:
        clamped = max(self._min, min(self._max, float(val)))
        self._value = clamped
        self._edit.setText(self._format_value(clamped))
        if emit:
            self.value_changed.emit(clamped)

    def _on_step(self, direction: int) -> None:
        self.set_value(self._value + direction * self._step, emit=True)

    def _commit_edit(self) -> None:
        raw = self._edit.text().strip()
        if self._suffix and raw.endswith(self._suffix.strip()):
            raw = raw[: -len(self._suffix.strip())].strip()
        try:
            parsed = float(raw)
        except ValueError:
            parsed = self._value
        self.set_value(parsed, emit=True)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._edit.setStyleSheet(f"background: transparent; border: none; color: {tokens.fg_primary}; font-size: 14px;")
        self._arrows.set_tokens(tokens)
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, float(t.control_radius), float(t.control_radius))
        p.fillPath(path, QColor(t.bg_input_hover if self._hovered else t.bg_input))
        bd = t.accent_edge_highlight if self._edit.hasFocus() else (t.border_input_hover if self._hovered else t.border_input)
        p.setPen(QPen(QColor(bd), 1.0))
        p.drawPath(path)
        p.end()


class OutputFolderField(QWidget):
    """Unified rounded output path input + vertical divider + attached folder browse button."""

    browse_clicked = Signal()
    path_changed = Signal(str)

    def __init__(self, initial_path: str = "", *, tokens: Optional[ThemeTokens] = None, height: int = 40, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 1, 1, 1)
        lay.setSpacing(0)

        self._edit = QLineEdit(initial_path)
        self._edit.setStyleSheet(
            f"background: transparent; border: none; color: {self._tokens.fg_primary}; font-size: 15px;"
        )
        self._edit.textChanged.connect(self.path_changed)
        lay.addWidget(self._edit, 1)

        self._browse_btn = QPushButton(self)
        # Fix browse button inner height dynamically if OutputFolderField resizes in compact mode
        self._browse_btn.setFixedSize(46, height - 2)
        self._browse_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._browse_btn.setFlat(True)
        self._browse_btn.clicked.connect(self.browse_clicked)
        self._update_btn_icon()
        lay.addWidget(self._browse_btn)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.height() > 6:
            self._browse_btn.setFixedHeight(self.height() - 2)

    def _update_btn_icon(self) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        self._browse_btn.setIcon(render_svg_pixmap("folder", 20, 20, self._tokens.fg_secondary, int(round(dpr * 100))))
        self._browse_btn.setIconSize(QSize(20, 20))
        self._browse_btn.setStyleSheet("QPushButton { background: transparent; border: none; } QPushButton:hover { background: rgba(255,255,255,14); border-top-right-radius: 7px; border-bottom-right-radius: 7px; }")

    def text(self) -> str:
        return self._edit.text()

    def set_text(self, val: str) -> None:
        self._edit.setText(val)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._edit.setStyleSheet(f"background: transparent; border: none; color: {tokens.fg_primary}; font-size: 14px;")
        self._update_btn_icon()
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, float(t.control_radius), float(t.control_radius))
        p.fillPath(path, QColor(t.bg_input))
        bd = t.accent_edge_highlight if self._edit.hasFocus() else t.border_input
        p.setPen(QPen(QColor(bd), 1.0))
        p.drawPath(path)
        # Vertical divider separating text field from attached browse button
        div_x = self.width() - 47.0
        p.drawLine(QPointF(div_x, rect.top() + 1.0), QPointF(div_x, rect.bottom() - 1.0))
        p.end()


class StudioProgressBar(QWidget):
    """Custom 20px rounded pill progress bar with crisp border, gradient fill & glow."""

    def __init__(self, *, height: int = 20, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._value = 0.0
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def value(self) -> float:
        return self._value

    def set_value(self, fraction: float) -> None:
        self._value = max(0.0, min(1.0, float(fraction)))
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        r = rect.height() * 0.5
        track = QPainterPath()
        track.addRoundedRect(rect, r, r)
        p.fillPath(track, QColor(t.bg_progress_track))

        if self._value > 0.004:
            fw = max(rect.height(), rect.width() * self._value)
            fill_rect = QRectF(rect.left(), rect.top(), min(rect.width(), fw), rect.height())
            # Subtle outer blue illumination along active fill
            for extra, alpha in ((5.0, 26), (2.5, 48)):
                halo = QPainterPath()
                halo.addRoundedRect(fill_rect.adjusted(-1.0, -extra * 0.5, 1.0, extra * 0.5), r + extra * 0.5, r + extra * 0.5)
                hc = QColor(t.accent_top)
                hc.setAlpha(alpha)
                p.fillPath(halo, hc)

            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, r, r)
            grad = QLinearGradient(fill_rect.left(), fill_rect.top(), fill_rect.left(), fill_rect.bottom())
            grad.setColorAt(0.0, QColor(t.accent_top))
            grad.setColorAt(0.55, QColor(t.accent_mid))
            grad.setColorAt(1.0, QColor(t.accent_bottom))
            p.save()
            p.setClipPath(track)
            p.fillPath(fill_path, grad)
            p.setPen(QPen(QColor(255, 255, 255, 95), 1.0))
            p.drawLine(QPointF(fill_rect.left() + r, fill_rect.top() + 1.0), QPointF(fill_rect.right() - r * 0.6, fill_rect.top() + 1.0))
            p.restore()

        p.setPen(QPen(QColor(t.border_progress_track), 1.0))
        p.drawPath(track)
        p.end()


@dataclass
class VideoItemData:
    path: str
    filename: str
    resolution_text: str
    duration_text: str
    status: str = "Ready"
    thumb_pixmap: Optional[QPixmap] = None


class VideoRowWidget(QFrame):
    """Source video list row matching exact 01-Extractor.png proportions & typography."""

    clicked = Signal(int)

    def __init__(
        self,
        index: int,
        item: VideoItemData,
        *,
        selected: bool = False,
        show_divider: bool = True,
        tokens: Optional[ThemeTokens] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._index = index
        self._item = item
        self._selected = selected
        self._hovered = False
        self._show_divider = show_divider
        self._tokens = tokens or get_tokens()

        self.setFixedHeight(self._tokens.row_height)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(34, 6, 20, 6)
        lay.setSpacing(20)

        # Rounded 202x82 thumbnail
        self._thumb_lbl = QLabel(self)
        self._thumb_lbl.setFixedSize(self._tokens.thumb_width, self._tokens.thumb_height)
        self._refresh_thumb()
        lay.addWidget(self._thumb_lbl)

        # Filename + resolution column
        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(3)
        info_col.addStretch(1)

        self._name_lbl = QLabel(item.filename, self)
        self._name_lbl.setStyleSheet(f"color: {self._tokens.fg_primary}; font-size: 18px; font-weight: 600;")
        info_col.addWidget(self._name_lbl)

        self._res_lbl = QLabel(item.resolution_text, self)
        self._res_lbl.setStyleSheet(f"color: {self._tokens.fg_muted}; font-size: 15px; font-weight: 400;")
        info_col.addWidget(self._res_lbl)
        info_col.addStretch(1)
        lay.addLayout(info_col, 1)

        # Duration column
        self._dur_lbl = QLabel(item.duration_text, self)
        self._dur_lbl.setFixedWidth(116)
        self._dur_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._dur_lbl.setStyleSheet(f"color: {self._tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        lay.addWidget(self._dur_lbl)

        # Status dot + label column
        st_wrap = QWidget(self)
        st_wrap.setFixedWidth(164)
        st_lay = QHBoxLayout(st_wrap)
        st_lay.setContentsMargins(32, 0, 0, 0)
        st_lay.setSpacing(10)
        self._dot = _StatusDot(self._status_color(), self)
        st_lay.addWidget(self._dot)
        self._status_lbl = QLabel(item.status, st_wrap)
        self._status_lbl.setStyleSheet(f"color: {self._tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        st_lay.addWidget(self._status_lbl)
        st_lay.addStretch(1)
        lay.addWidget(st_wrap)

    def _status_color(self) -> str:
        t = self._tokens
        sl = self._item.status.lower()
        if "fail" in sl or "error" in sl:
            return t.status_danger
        if "interrupt" in sl or "wait" in sl:
            return t.status_warning
        if "process" in sl:
            return t.status_info
        return t.status_ready_dot

    def _refresh_thumb(self) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        if self._item.thumb_pixmap is not None and not self._item.thumb_pixmap.isNull():
            pm = make_rounded_pixmap(self._item.thumb_pixmap, self._tokens.thumb_width, self._tokens.thumb_height, self._tokens.thumb_radius, dpr)
        else:
            pm = make_placeholder_thumb(self._tokens.thumb_width, self._tokens.thumb_height, self._tokens.thumb_radius, dpr)
        self._thumb_lbl.setPixmap(pm)

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.update()

    def set_compact(self, compact: bool) -> None:
        if compact:
            self.setFixedHeight(80)
            self._thumb_lbl.setFixedSize(166, 67)
            self.layout().setContentsMargins(24, 5, 16, 5)
            dpr = max(1.0, self.devicePixelRatioF())
            if self._item.thumb_pixmap is not None and not self._item.thumb_pixmap.isNull():
                pm = make_rounded_pixmap(self._item.thumb_pixmap, 166, 67, 5, dpr)
            else:
                pm = make_placeholder_thumb(166, 67, 5, dpr)
            self._thumb_lbl.setPixmap(pm)
        else:
            self.setFixedHeight(self._tokens.row_height)
            self._thumb_lbl.setFixedSize(self._tokens.thumb_width, self._tokens.thumb_height)
            self.layout().setContentsMargins(34, 6, 20, 6)
            self._refresh_thumb()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._name_lbl.setStyleSheet(f"color: {tokens.fg_primary}; font-size: 18px; font-weight: 600;")
        self._res_lbl.setStyleSheet(f"color: {tokens.fg_muted}; font-size: 15px; font-weight: 400;")
        self._dur_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        self._status_lbl.setStyleSheet(f"color: {tokens.fg_secondary}; font-size: 16px; font-weight: 400;")
        self._dot.set_color(self._status_color())
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self.clicked.emit(self._index)
        super().mousePressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._selected:
            rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
            path = QPainterPath()
            path.addRoundedRect(rect, 5.0, 5.0)
            p.fillPath(path, QColor(t.bg_row_selected))
            p.setPen(QPen(QColor(t.border_row_selected), 1.0))
            p.drawPath(path)
        elif self._hovered:
            rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
            path = QPainterPath()
            path.addRoundedRect(rect, 5.0, 5.0)
            p.fillPath(path, QColor(t.bg_row_hover))

        if self._show_divider and not self._selected:
            p.setPen(QPen(QColor(t.border_row_divider), 1.0))
            p.drawLine(QPointF(18.0, self.height() - 0.5), QPointF(self.width() - 18.0, self.height() - 0.5))
        p.end()


class _StatusDot(QWidget):
    def __init__(self, color: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._color = color
        self.setFixedSize(10, 10)

    def set_color(self, color: str) -> None:
        self._color = color
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(self._color))
        p.drawEllipse(QRectF(0.5, 0.5, 9.0, 9.0))
        p.end()


class StudioCheckBox(QCheckBox):
    """Custom rounded checkbox with crisp SVG checkmark."""

    def __init__(self, text: str, *, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._tokens = tokens or get_tokens()
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setMinimumHeight(22)
        if not text:
            self.setFixedSize(22, 22)
        self.setStyleSheet(f"QCheckBox {{ color: {self._tokens.fg_secondary}; font-size: 13px; spacing: 8px; background: transparent; border: none; }}")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.setStyleSheet(f"QCheckBox {{ color: {tokens.fg_secondary}; font-size: 13px; spacing: 8px; }}")
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        cy = self.height() * 0.5
        box = QRectF(1.5, cy - 8.5, 17.0, 17.0)
        path = QPainterPath()
        path.addRoundedRect(box, 4.0, 4.0)
        if self.isChecked():
            p.fillPath(path, QColor(t.accent))
            p.setPen(QPen(QColor(t.accent_edge_highlight), 1.0))
            p.drawPath(path)
            dpr = max(1.0, self.devicePixelRatioF())
            cm = render_svg_pixmap("check", 12, 12, "#ffffff", int(round(dpr * 100)))
            p.drawPixmap(QRectF(4.0, cy - 6.0, 12.0, 12.0), cm, QRectF(0, 0, cm.width(), cm.height()))
        else:
            p.fillPath(path, QColor(t.bg_input))
            p.setPen(QPen(QColor(t.border_input), 1.2))
            p.drawPath(path)

        if self.text():
            f = QFont(t.font_family)
            f.setPixelSize(13)
            p.setFont(f)
            p.setPen(QColor(t.fg_secondary))
            p.drawText(QRectF(26.0, 0.0, self.width() - 26.0, float(self.height())), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        p.end()


class StudioSlider(QWidget):
    """Premium blue gradient slider with glowing white-ringed thumb matching 02-AI-Photo-Enhancer.png."""

    value_changed = Signal(int)

    def __init__(
        self,
        *,
        value: int = 35,
        minimum: int = 0,
        maximum: int = 100,
        tokens: Optional[ThemeTokens] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._min = int(minimum)
        self._max = int(maximum)
        self._value = max(self._min, min(self._max, int(value)))
        self._dragging = False
        self._hovered = False
        self.setFixedHeight(28)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def value(self) -> int:
        return self._value

    def set_value(self, val: int, *, emit: bool = False) -> None:
        clamped = max(self._min, min(self._max, int(val)))
        if clamped != self._value:
            self._value = clamped
            self.update()
            if emit:
                self.value_changed.emit(clamped)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def _value_from_x(self, x: float) -> int:
        pad = 10.0
        span = max(1.0, float(self.width()) - pad * 2.0)
        frac = max(0.0, min(1.0, (x - pad) / span))
        return int(round(self._min + frac * (self._max - self._min)))

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.set_value(self._value_from_x(float(event.position().x())), emit=True)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self.set_value(self._value_from_x(float(event.position().x())), emit=True)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        self.update()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        k = event.key()
        if k in (Qt.Key.Key_Left, Qt.Key.Key_Down):
            self.set_value(self._value - 1, emit=True)
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Up):
            self.set_value(self._value + 1, emit=True)
        elif k == Qt.Key.Key_PageDown:
            self.set_value(self._value - 10, emit=True)
        elif k == Qt.Key.Key_PageUp:
            self.set_value(self._value + 10, emit=True)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = 10.0
        track_h = 8.0
        cy = self.height() * 0.5
        tw = max(1.0, float(self.width()) - pad * 2.0)
        frac = (self._value - self._min) / float(max(1, self._max - self._min))
        tx = pad + frac * tw

        # Inactive charcoal track
        track_rect = QRectF(pad, cy - track_h * 0.5, tw, track_h)
        tr_path = QPainterPath()
        tr_path.addRoundedRect(track_rect, track_h * 0.5, track_h * 0.5)
        p.fillPath(tr_path, QColor("#434853"))

        # Active blue fill with subtle glow
        if frac > 0.002:
            fill_rect = QRectF(pad, cy - track_h * 0.5, max(track_h, tx - pad), track_h)
            for extra, alpha in ((5.0, 22), (2.5, 42)):
                hp = QPainterPath()
                hp.addRoundedRect(fill_rect.adjusted(-1.0, -extra * 0.45, 1.0, extra * 0.45), (track_h + extra) * 0.5, (track_h + extra) * 0.5)
                hc = QColor(t.accent_top)
                hc.setAlpha(alpha)
                p.fillPath(hp, hc)
            fp = QPainterPath()
            fp.addRoundedRect(fill_rect, track_h * 0.5, track_h * 0.5)
            grad = QLinearGradient(fill_rect.left(), fill_rect.top(), fill_rect.left(), fill_rect.bottom())
            grad.setColorAt(0.0, QColor(t.accent_top))
            grad.setColorAt(1.0, QColor(t.accent_bottom))
            p.fillPath(fp, grad)

        # Glowing circular white-ringed blue thumb (matches 02-AI-Photo-Enhancer.png)
        rad = 10.0 if (self._hovered or self._dragging) else 9.0
        for extra, alpha in ((6.0, 26), (3.0, 56)):
            hc = QColor(t.accent_top)
            hc.setAlpha(alpha)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(hc)
            p.drawEllipse(QPointF(tx, cy), rad + extra, rad + extra)

        p.setBrush(QColor("#e8f1ff"))
        p.setPen(QPen(QColor(t.accent_edge_highlight if self.hasFocus() else "#ffffff"), 1.0))
        p.drawEllipse(QPointF(tx, cy), rad, rad)

        p.setBrush(QColor(t.accent_mid))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(tx, cy), rad - 3.2, rad - 3.2)
        p.end()


class StudioPillBadge(QLabel):
    """Subtle rounded status pill badge ('Preview only', 'Saved output', etc.)."""

    _PALETTES: dict[str, tuple[str, str, str]] = {
        "preview": ("#3a311a", "#f0c978", "#6d5827"),
        "saved": ("#153326", "#6ee7a8", "#276447"),
        "loading": ("#1a2d4f", "#93c5fd", "#2f5699"),
        "error": ("#421c20", "#fca5a5", "#7f2f37"),
        "neutral": ("#272b33", "#aeb5c2", "#404550"),
    }

    def __init__(self, text: str = "", kind: str = "neutral", parent: Optional[QWidget] = None) -> None:
        super().__init__(text, parent)
        self._kind = kind
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(26)
        self.set_kind(kind, text)

    def set_kind(self, kind: str, text: Optional[str] = None) -> None:
        self._kind = kind
        if text is not None:
            self.setText(text)
        bg, fg, bd = self._PALETTES.get(kind, self._PALETTES["neutral"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
            f"border-radius: 13px; padding: 0px 12px; font-size: 13px; font-weight: 500;"
        )


class IconSquareButton(QPushButton):
    """Compact rounded square dark icon button (e.g., filmstrip < and > arrows)."""

    def __init__(self, icon_name: str, *, size: int = 34, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._size = size
        self._tokens = tokens or get_tokens()
        self._hovered = False
        self._pressed = False
        self.setFixedSize(size, size)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._pressed = True
        self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 7.0, 7.0)
        bg = t.bg_button_pressed if self._pressed else (t.bg_button_hover if self._hovered else t.bg_input)
        bd = t.accent_edge_highlight if self.hasFocus() else (t.border_input_hover if self._hovered else t.border_input)
        p.fillPath(path, QColor(bg))
        p.setPen(QPen(QColor(bd), 1.0))
        p.drawPath(path)

        fg = t.fg_primary if self.isEnabled() else t.fg_dim
        dpr = max(1.0, self.devicePixelRatioF())
        ic = 16
        pm = render_svg_pixmap(self._icon_name, ic, ic, fg, int(round(dpr * 100)))
        cx = (self.width() - ic) * 0.5
        cy = (self.height() - ic) * 0.5
        p.drawPixmap(QRectF(cx, cy, ic, ic), pm, QRectF(0, 0, pm.width(), pm.height()))
        p.end()


class DonutProgressRing(QWidget):
    """Crisp anti-aliased donut progress ring matching 03-Video-Tracker.png."""

    def __init__(self, *, size: int = 86, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._fraction = 0.0
        self.setFixedSize(size, size)

    def set_value(self, fraction: float) -> None:
        self._fraction = max(0.0, min(1.0, float(fraction)))
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        pen_w = 8.0
        pad = pen_w * 0.5 + 3.0
        rect = QRectF(pad, pad, self.width() - pad * 2.0, self.height() - pad * 2.0)

        track_pen = QPen(QColor("#323642"), pen_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(track_pen)
        p.drawArc(rect, 0, 360 * 16)

        if self._fraction > 0.002:
            span = int(round(-self._fraction * 360.0 * 16))
            arc_pen = QPen(QColor(t.accent_top), pen_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            p.setPen(arc_pen)
            p.drawArc(rect, 90 * 16, span)

        pct = f"{int(round(self._fraction * 100))}%"
        f = QFont(t.font_family)
        f.setPixelSize(18)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(QColor(t.fg_primary))
        p.drawText(QRectF(0, 0, self.width(), self.height()), int(Qt.AlignmentFlag.AlignCenter), pct)
        p.end()


class SplitExportBar(QWidget):
    """Dual-segment rounded export breakdown bar (Best blue vs Alternatives lavender)."""

    def __init__(self, *, height: int = 18, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self._best = 0
        self._alt = 0
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_counts(self, best: int, alt: int) -> None:
        self._best = max(0, int(best))
        self._alt = max(0, int(alt))
        self.update()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        r = rect.height() * 0.35
        clip = QPainterPath()
        clip.addRoundedRect(rect, r, r)
        p.fillPath(clip, QColor(t.bg_progress_track))

        total = self._best + self._alt
        if total > 0:
            p.save()
            p.setClipPath(clip)
            bw = rect.width() * (self._best / float(total))
            if self._best > 0:
                p.fillRect(QRectF(rect.left(), rect.top(), bw, rect.height()), QColor(t.accent_top))
            if self._alt > 0:
                p.fillRect(QRectF(rect.left() + bw, rect.top(), rect.width() - bw, rect.height()), QColor("#a79bf2"))
            p.restore()
        p.setPen(QPen(QColor(t.border_card), 1.0))
        p.drawPath(clip)
        p.end()


class StudioSearchField(QWidget):
    """Rounded charcoal search input with crisp SVG magnifying glass."""

    text_changed = Signal(str)

    def __init__(self, placeholder: str = "Search...", *, height: int = 38, tokens: Optional[ThemeTokens] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = tokens or get_tokens()
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 2, 10, 2)
        lay.setSpacing(8)
        self._ic = QLabel(self)
        self._ic.setFixedSize(16, 16)
        lay.addWidget(self._ic)
        self._edit = QLineEdit(self)
        self._edit.setPlaceholderText(placeholder)
        self._edit.textChanged.connect(self.text_changed)
        lay.addWidget(self._edit, 1)
        self._sync_style()

    def text(self) -> str:
        return self._edit.text()

    def set_text(self, val: str) -> None:
        self._edit.setText(val)

    def set_placeholder(self, text: str) -> None:
        self._edit.setPlaceholderText(text)

    def _sync_style(self) -> None:
        t = self._tokens
        dpr = max(1.0, self.devicePixelRatioF())
        self._ic.setPixmap(render_svg_pixmap("search", 16, 16, t.fg_muted, int(round(dpr * 100))))
        self._edit.setStyleSheet(f"background: transparent; border: none; color: {t.fg_primary}; font-size: 14px;")

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._sync_style()
        self.update()

    def paintEvent(self, _event) -> None:
        t = self._tokens
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, float(t.control_radius), float(t.control_radius))
        p.fillPath(path, QColor(t.bg_input))
        bd = t.accent_edge_highlight if self._edit.hasFocus() else t.border_input
        p.setPen(QPen(QColor(bd), 1.0))
        p.drawPath(path)
        p.end()
