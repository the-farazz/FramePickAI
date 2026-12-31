"""Centralized design tokens extracted directly from approved Obsidian Studio references."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemeTokens:
    """Immutable token set driving QSS, QPainter controls, SVG icons, and shadows."""

    name: str

    # Neutral charcoal surfaces (zero navy cast)
    bg_canvas: str
    bg_header: str
    bg_footer: str
    card_top: str
    card_mid: str
    card_bottom: str
    card_right_top: str
    card_right_mid: str
    card_right_bottom: str
    bg_row_selected: str
    bg_row_hover: str
    bg_input: str
    bg_input_hover: str
    bg_button: str
    bg_button_hover: str
    bg_button_pressed: str
    bg_progress_track: str
    bg_popup: str

    # Borders & dividers
    border_card: str
    border_card_top_bevel: str
    border_divider: str
    border_header_divider: str
    border_row_divider: str
    border_row_selected: str
    border_input: str
    border_input_hover: str
    border_button_strong: str
    border_progress_track: str

    # Typography colors
    fg_primary: str
    fg_secondary: str
    fg_muted: str
    fg_dim: str
    fg_link: str
    fg_link_hover: str
    fg_on_accent: str

    # Accents, gradients & illumination
    accent: str
    accent_top: str
    accent_mid: str
    accent_bottom: str
    accent_hover_top: str
    accent_hover_bottom: str
    accent_pressed_top: str
    accent_pressed_bottom: str
    accent_edge_highlight: str
    accent_seg_top: str
    accent_seg_bottom: str
    accent_tab_bar: str
    accent_glow_rgba: tuple[int, int, int, int]
    accent_tab_glow_rgba: tuple[int, int, int, int]

    # Semantic status colors
    status_ready_dot: str
    status_warning: str
    status_danger: str
    status_info: str

    # Scrollbars
    scroll_thumb: str
    scroll_thumb_hover: str

    # Exact measured reference geometry (1586x992 01-Extractor.png)
    font_family: str = "Segoe UI"
    header_height: int = 69
    footer_height: int = 76
    outer_margin_x: int = 12
    content_top_gap: int = 16
    card_gap: int = 15
    batch_top_gap: int = 14
    batch_bottom_gap: int = 14
    card_radius: int = 12
    control_radius: int = 8
    thumb_radius: int = 6
    input_height: int = 40
    button_sm_height: int = 38
    button_lg_height: int = 50
    progress_height: int = 21
    thumb_width: int = 196
    thumb_height: int = 78
    row_height: int = 91
    left_stretch: int = 635
    right_stretch: int = 365


OBSIDIAN_STUDIO = ThemeTokens(
    name="Obsidian Studio",
    # Directly measured from 01-Extractor.png neutral charcoal palette
    bg_canvas="#17181d",
    bg_header="#191b1f",
    bg_footer="#16181d",
    card_top="#25282e",
    card_mid="#212328",
    card_bottom="#1e2025",
    card_right_top="#31343a",
    card_right_mid="#2c2f35",
    card_right_bottom="#292c31",
    bg_row_selected="#303a4e",
    bg_row_hover="#282b33",
    bg_input="#24272d",
    bg_input_hover="#2c3037",
    bg_button="#23262c",
    bg_button_hover="#2f333b",
    bg_button_pressed="#1d2026",
    bg_progress_track="#1e2026",
    bg_popup="#24272d",
    # Borders & crisp specular highlights
    border_card="#3d4049",
    border_card_top_bevel="#585d68",
    border_divider="#3c3f48",
    border_header_divider="#4d515a",
    border_row_divider="#343740",
    border_row_selected="#43526e",
    border_input="#717681",
    border_input_hover="#8f95a1",
    border_button_strong="#8f95a1",
    border_progress_track="#868b95",
    # Crisp readable text hierarchy
    fg_primary="#f8f9fc",
    fg_secondary="#e9edf4",
    fg_muted="#c0c6d1",
    fg_dim="#8c929e",
    fg_link="#5ca8ff",
    fg_link_hover="#8fc4ff",
    fg_on_accent="#ffffff",
    # Studio blue accent & subtle bloom
    accent="#3b78f6",
    accent_top="#5291fc",
    accent_mid="#3873f6",
    accent_bottom="#2a61e8",
    accent_hover_top="#669ffc",
    accent_hover_bottom="#3873f6",
    accent_pressed_top="#2d64e8",
    accent_pressed_bottom="#2251cf",
    accent_edge_highlight="#a5c9ff",
    accent_seg_top="#5996fc",
    accent_seg_bottom="#427df6",
    accent_tab_bar="#4c8df5",
    accent_glow_rgba=(59, 130, 246, 135),
    accent_tab_glow_rgba=(76, 141, 245, 135),
    # Semantic colors
    status_ready_dot="#a4f48b",
    status_warning="#fbbf24",
    status_danger="#f87171",
    status_info="#60a5fa",
    # Slim scrollbars
    scroll_thumb="#494d58",
    scroll_thumb_hover="#636978",
)

CARBON_NEUTRAL = ThemeTokens(
    name="Carbon Neutral",
    bg_canvas="#141416",
    bg_header="#17171a",
    bg_footer="#141417",
    card_top="#222226",
    card_mid="#1e1e22",
    card_bottom="#1a1a1d",
    card_right_top="#28282d",
    card_right_mid="#242428",
    card_right_bottom="#202024",
    bg_row_selected="#23323e",
    bg_row_hover="#242429",
    bg_input="#202024",
    bg_input_hover="#28282d",
    bg_button="#202024",
    bg_button_hover="#2a2a30",
    bg_button_pressed="#19191c",
    bg_progress_track="#1c1c20",
    bg_popup="#222226",
    border_card="#3a3a41",
    border_card_top_bevel="#52525b",
    border_divider="#34343b",
    border_header_divider="#474750",
    border_row_divider="#303036",
    border_row_selected="#375d75",
    border_input="#686872",
    border_input_hover="#868692",
    border_button_strong="#868692",
    border_progress_track="#7a7a85",
    fg_primary="#f7f7f9",
    fg_secondary="#e6e6eb",
    fg_muted="#b6b6c0",
    fg_dim="#84848e",
    fg_link="#38bdf8",
    fg_link_hover="#7dd3fc",
    fg_on_accent="#ffffff",
    accent="#0ea5e9",
    accent_top="#38bdf8",
    accent_mid="#0ea5e9",
    accent_bottom="#0284c7",
    accent_hover_top="#5ccbfa",
    accent_hover_bottom="#0b96d6",
    accent_pressed_top="#0284c7",
    accent_pressed_bottom="#0369a1",
    accent_edge_highlight="#a5e3ff",
    accent_seg_top="#2cb5f4",
    accent_seg_bottom="#0a93d2",
    accent_tab_bar="#38bdf8",
    accent_glow_rgba=(14, 165, 233, 130),
    accent_tab_glow_rgba=(56, 189, 248, 125),
    status_ready_dot="#a4f48b",
    status_warning="#fbbf24",
    status_danger="#f87171",
    status_info="#38bdf8",
    scroll_thumb="#464650",
    scroll_thumb_hover="#60606c",
)

MIDNIGHT_GOLD = ThemeTokens(
    name="Midnight Gold",
    bg_canvas="#141312",
    bg_header="#171615",
    bg_footer="#141312",
    card_top="#23211f",
    card_mid="#1f1d1b",
    card_bottom="#1b1918",
    card_right_top="#2a2724",
    card_right_mid="#252220",
    card_right_bottom="#211f1d",
    bg_row_selected="#382d1c",
    bg_row_hover="#272320",
    bg_input="#22201e",
    bg_input_hover="#2b2825",
    bg_button="#22201e",
    bg_button_hover="#2d2925",
    bg_button_pressed="#191715",
    bg_progress_track="#1d1b19",
    bg_popup="#24211e",
    border_card="#3e3934",
    border_card_top_bevel="#575049",
    border_divider="#37322e",
    border_header_divider="#4c4640",
    border_row_divider="#322e2a",
    border_row_selected="#75592b",
    border_input="#70685f",
    border_input_hover="#8f8579",
    border_button_strong="#8f8579",
    border_progress_track="#82796f",
    fg_primary="#f9f7f3",
    fg_secondary="#eae4dc",
    fg_muted="#bfb6aa",
    fg_dim="#8c8378",
    fg_link="#f5b841",
    fg_link_hover="#fcd074",
    fg_on_accent="#11100e",
    accent="#d97706",
    accent_top="#f59e0b",
    accent_mid="#d97706",
    accent_bottom="#b45309",
    accent_hover_top="#fbbf24",
    accent_hover_bottom="#c96a06",
    accent_pressed_top="#b45309",
    accent_pressed_bottom="#92400e",
    accent_edge_highlight="#fde68a",
    accent_seg_top="#f59e0b",
    accent_seg_bottom="#d97706",
    accent_tab_bar="#f59e0b",
    accent_glow_rgba=(245, 158, 11, 120),
    accent_tab_glow_rgba=(245, 158, 11, 115),
    status_ready_dot="#a4f48b",
    status_warning="#fbbf24",
    status_danger="#f87171",
    status_info="#60a5fa",
    scroll_thumb="#4d4640",
    scroll_thumb_hover="#675f56",
)

THEMES: dict[str, ThemeTokens] = {
    OBSIDIAN_STUDIO.name: OBSIDIAN_STUDIO,
    CARBON_NEUTRAL.name: CARBON_NEUTRAL,
    MIDNIGHT_GOLD.name: MIDNIGHT_GOLD,
}
THEME_ORDER: tuple[str, ...] = tuple(THEMES.keys())


def get_tokens(theme_name: str = "Obsidian Studio") -> ThemeTokens:
    return THEMES.get(theme_name, OBSIDIAN_STUDIO)
