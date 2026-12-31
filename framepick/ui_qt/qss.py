"""Centralized QSS stylesheet builder driven strictly by ThemeTokens."""

from __future__ import annotations

from framepick.ui_qt.tokens import ThemeTokens


def build_stylesheet(t: ThemeTokens) -> str:
    return f"""
    QMainWindow, QWidget#RootCanvas {{
        background-color: {t.bg_canvas};
        color: {t.fg_primary};
        font-family: "{t.font_family}";
    }}
    QWidget {{
        font-family: "{t.font_family}";
        color: {t.fg_primary};
    }}
    QLabel {{
        background: transparent;
        border: none;
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 4px 1px 4px 1px;
        border: none;
    }}
    QScrollBar::handle:vertical {{
        background: {t.scroll_thumb};
        min-height: 28px;
        border-radius: 3px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {t.scroll_thumb_hover};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
        border: none;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 1px 4px 1px 4px;
        border: none;
    }}
    QScrollBar::handle:horizontal {{
        background: {t.scroll_thumb};
        min-width: 28px;
        border-radius: 3px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {t.scroll_thumb_hover};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0px;
        border: none;
    }}
    QMenu {{
        background-color: {t.bg_popup};
        border: 1px solid {t.border_input};
        border-radius: 8px;
        padding: 5px;
        color: {t.fg_primary};
        font-size: 13px;
    }}
    QMenu::item {{
        padding: 7px 14px;
        border-radius: 5px;
        background: transparent;
    }}
    QMenu::item:selected {{
        background-color: {t.bg_row_selected};
        color: {t.fg_primary};
    }}
    QMenu::separator {{
        height: 1px;
        background: {t.border_divider};
        margin: 4px 8px;
    }}
    QToolTip {{
        background-color: {t.bg_popup};
        color: {t.fg_primary};
        border: 1px solid {t.border_input};
        border-radius: 6px;
        padding: 5px 9px;
        font-size: 12px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {t.bg_popup};
        color: {t.fg_primary};
        border: 1px solid {t.border_input};
        border-radius: 8px;
        selection-background-color: {t.bg_row_selected};
        selection-color: {t.fg_primary};
        outline: 0;
        padding: 4px;
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 30px;
        padding: 4px 10px;
        border-radius: 5px;
    }}
    """
