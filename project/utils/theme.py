"""Unified visual system for ATP Match Intelligence."""
from dataclasses import dataclass
import textwrap


@dataclass
class ColorPalette:
    PRIMARY: str = "#080B0A"
    SURFACE: str = "#101513"
    SURFACE_2: str = "#151C18"
    SECONDARY: str = "#6EA8FF"
    ACCENT_SPORT: str = "#D7FF45"
    ACCENT_CLAY: str = "#C97A5A"
    SUCCESS: str = "#7FE27B"
    WARNING: str = "#F2B84B"
    ERROR: str = "#FF6B5F"
    NEUTRAL_LIGHT: str = "#34423A"
    NEUTRAL_DARK: str = "#202A25"
    NEUTRAL_DARKER: str = "#080B0A"
    TEXT_PRIMARY: str = "#F4F7F4"
    TEXT_SECONDARY: str = "#AAB7AF"
    TEXT_TERTIARY: str = "#6F7E75"
    OVERLAY_LIGHT: str = "rgba(255,255,255,0.04)"
    OVERLAY_BORDER: str = "rgba(255,255,255,0.10)"
    COURT_GREEN_DARK: str = "#060A08"

    def to_css_variable(self, name: str) -> str:
        return f"var(--{name.lower()})"


class Spacing:
    XS, SM, MD, LG, XL, XXL, XXXL = 4, 8, 12, 16, 24, 32, 48


class BorderRadius:
    SM, MD, LG, FULL = 8, 12, 18, 999


class Shadow:
    SMALL = "0 2px 8px rgba(0,0,0,.16)"
    MEDIUM = "0 12px 28px rgba(0,0,0,.22)"
    LARGE = "0 18px 44px rgba(0,0,0,.28)"
    GLASS = "0 10px 30px rgba(0,0,0,.20)"


class Typography:
    FONT_FAMILY = "Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    FONT_DISPLAY = "Inter, ui-sans-serif, system-ui, sans-serif"
    FONT_MONO = "'JetBrains Mono', 'SFMono-Regular', Consolas, monospace"
    GOOGLE_FONTS_IMPORT = ""
    H1_SIZE, H1_WEIGHT = 42, 800
    H2_SIZE, H2_WEIGHT = 24, 750
    H3_SIZE, H3_WEIGHT = 18, 700
    BODY_SIZE, BODY_WEIGHT = 15, 400
    SMALL_SIZE, SMALL_WEIGHT = 12, 400
    MONOSPACE = "Consolas, monospace"


class IconSize:
    SM, MD, LG, XL = 16, 20, 24, 32


class ButtonStyle:
    BORDER_RADIUS, FONT_WEIGHT, PADDING_Y, PADDING_X = 10, 700, 9, 16


class TableStyle:
    HEADER_BG = "#17201B"
    ROW_HOVER_BG = "rgba(215,255,69,.05)"
    BORDER_COLOR = "rgba(255,255,255,.08)"
    ROW_HEIGHT = 34


class ChartTheme:
    @staticmethod
    def layout_defaults(colors: ColorPalette | None = None) -> dict:
        c = colors or ColorPalette()
        return dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=c.TEXT_PRIMARY, family=Typography.FONT_FAMILY, size=12),
            margin=dict(l=8, r=8, t=28, b=8),
            hoverlabel=dict(bgcolor=c.SURFACE_2, font=dict(color=c.TEXT_PRIMARY)),
        )

    @staticmethod
    def axis_defaults(colors: ColorPalette | None = None) -> dict:
        c = colors or ColorPalette()
        return dict(
            gridcolor="rgba(255,255,255,.07)",
            zerolinecolor="rgba(255,255,255,.10)",
            linecolor="rgba(255,255,255,.12)",
            tickfont=dict(color=c.TEXT_SECONDARY, size=11),
        )


class AlertStyle:
    INFO_BG = "rgba(110,168,255,.08)"
    INFO_BORDER = "#6EA8FF"
    SUCCESS_BG = "rgba(127,226,123,.08)"
    SUCCESS_BORDER = "#7FE27B"
    WARNING_BG = "rgba(242,184,75,.08)"
    WARNING_BORDER = "#F2B84B"
    ERROR_BG = "rgba(255,107,95,.08)"
    ERROR_BORDER = "#FF6B5F"


class Animation:
    DURATION_FAST = "150ms"
    DURATION_NORMAL = "220ms"
    DURATION_SLOW = "320ms"
    EASE_IN_OUT = "ease-in-out"
    EASE_OUT = "ease-out"
    EASE_CUBIC = "cubic-bezier(.22,1,.36,1)"
    FADE = f"opacity {DURATION_NORMAL} {EASE_IN_OUT}"
    SLIDE = f"transform {DURATION_SLOW} {EASE_CUBIC}"
    SCALE = f"transform {DURATION_FAST} {EASE_OUT}"

    @staticmethod
    def pulse_keyframe() -> str:
        return "@keyframes pulse {0%,100%{opacity:1}50%{opacity:.55}}"

    @staticmethod
    def slide_in_keyframe() -> str:
        return "@keyframes slideIn{from{transform:translateY(8px);opacity:0}to{transform:translateY(0);opacity:1}}"

    @staticmethod
    def fade_in_keyframe() -> str:
        return "@keyframes fadeIn{from{opacity:0}to{opacity:1}}"


class GlassmorphismStyle:
    @staticmethod
    def card_style(color_bg: str = "rgba(16,21,19,.92)") -> dict:
        return {
            "background": color_bg,
            "backdrop_filter": "blur(14px)",
            "border": f"1px solid {ColorPalette.OVERLAY_BORDER}",
            "box_shadow": Shadow.GLASS,
        }

    @staticmethod
    def get_css() -> str:
        c = ColorPalette()
        return f"""
        <style>
        :root {{ --bg:{c.PRIMARY}; --surface:{c.SURFACE}; --surface2:{c.SURFACE_2}; --accent:{c.ACCENT_SPORT}; --text:{c.TEXT_PRIMARY}; --muted:{c.TEXT_SECONDARY}; --faint:{c.TEXT_TERTIARY}; --border:{c.OVERLAY_BORDER}; }}
        .stApp {{ background: radial-gradient(900px 500px at 85% -10%, rgba(215,255,69,.07), transparent 60%), radial-gradient(700px 420px at -10% 30%, rgba(110,168,255,.05), transparent 60%), {c.PRIMARY}; color:{c.TEXT_PRIMARY}; }}
        .stApp, .stApp * {{ font-family:{Typography.FONT_FAMILY}; }}
        .block-container {{ max-width:1440px; padding:2.4rem 2.8rem 3rem; }}
        section[data-testid="stSidebar"] {{ background:linear-gradient(180deg,#070A08 0%,#0B110E 100%); border-right:1px solid rgba(255,255,255,.06); }}
        section[data-testid="stSidebar"] > div {{ padding:1.1rem .9rem; }}
        .sidebar-brand {{ display:flex; gap:12px; align-items:center; padding:.35rem .35rem .55rem; }}
        .brand-mark {{ width:34px; height:34px; border-radius:50%; background:{c.ACCENT_SPORT}; position:relative; box-shadow:0 0 24px rgba(215,255,69,.16); flex:0 0 auto; }}
        .brand-mark:before,.brand-mark:after {{ content:''; position:absolute; width:18px; height:10px; border:2px solid {c.PRIMARY}; border-color:{c.PRIMARY} transparent {c.PRIMARY} transparent; border-radius:50%; top:10px; left:8px; transform:rotate(34deg); }}
        .brand-mark:after {{ transform:rotate(-34deg); }}
        .brand-kicker,.side-section-label {{ font-family:{Typography.FONT_MONO}; font-size:9px; letter-spacing:1.8px; color:{c.TEXT_TERTIARY}; text-transform:uppercase; }}
        .brand-name {{ margin-top:2px; font-size:14px; line-height:1.02; font-weight:800; letter-spacing:.6px; color:{c.TEXT_PRIMARY}; }}
        .brand-sub {{ font-size:10px; color:{c.TEXT_TERTIARY}; padding:0 .35rem .95rem; border-bottom:1px solid rgba(255,255,255,.06); }}
        .side-section-label {{ padding:.95rem .35rem .45rem; }}
        .model-label {{ margin-top:.25rem; }}
        [data-testid="stSidebar"] [role="radiogroup"] {{ gap:4px; }}
        [data-testid="stSidebar"] [role="radio"] {{ border-radius:10px; padding:9px 10px; color:{c.TEXT_SECONDARY}; background:transparent; }}
        [data-testid="stSidebar"] [role="radio"]:hover {{ background:rgba(255,255,255,.035); color:{c.TEXT_PRIMARY}; }}
        [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {{ background:rgba(215,255,69,.09); color:{c.TEXT_PRIMARY}; box-shadow:inset 3px 0 0 {c.ACCENT_SPORT}; }}
        [data-testid="stSidebar"] [role="radio"] > div:first-child {{ display:none; }}
        .model-status-card {{ border:1px solid rgba(255,255,255,.07); background:rgba(255,255,255,.025); border-radius:14px; padding:12px; margin:.2rem .25rem 0; }}
        .status-row {{ display:flex; align-items:center; gap:7px; font-size:11px; font-weight:700; }}
        .live-dot {{ width:7px; height:7px; border-radius:50%; background:{c.ACCENT_SPORT}; box-shadow:0 0 10px rgba(215,255,69,.55); }}
        .status-pill {{ margin-left:auto; font-family:{Typography.FONT_MONO}; font-size:8px; color:{c.ACCENT_SPORT}; border:1px solid rgba(215,255,69,.22); border-radius:999px; padding:2px 6px; }}
        .model-stats {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:12px; }}
        .model-stats div {{ background:{c.SURFACE}; border-radius:10px; padding:8px; }}
        .model-stats span,.sidebar-footer span {{ display:block; font-family:{Typography.FONT_MONO}; font-size:8px; color:{c.TEXT_TERTIARY}; letter-spacing:1px; }}
        .model-stats strong {{ display:block; margin-top:3px; font-size:17px; }}
        .sidebar-footer {{ margin:1rem .25rem 0; padding:12px 10px; border-top:1px solid rgba(255,255,255,.06); }}
        .sidebar-footer strong {{ display:block; margin-top:5px; font-size:12px; }}
        .sidebar-footer small {{ display:block; color:{c.TEXT_TERTIARY}; margin-top:3px; line-height:1.4; }}
        h1 {{ font-size:42px !important; line-height:1.03 !important; font-weight:800 !important; letter-spacing:-1.4px !important; margin:0 0 .35rem !important; }}
        h2 {{ font-size:24px !important; line-height:1.12 !important; font-weight:750 !important; letter-spacing:-.5px !important; margin:1.4rem 0 .55rem !important; }}
        h3 {{ font-size:18px !important; line-height:1.2 !important; font-weight:700 !important; margin:1rem 0 .45rem !important; }}
        .eyebrow {{ font-family:{Typography.FONT_MONO}; font-size:10px; color:{c.ACCENT_SPORT}; letter-spacing:2.4px; text-transform:uppercase; margin-bottom:7px; }}
        .page-subtitle {{ color:{c.TEXT_SECONDARY}; max-width:860px; line-height:1.6; font-size:14px; }}
        hr {{ border-color:rgba(255,255,255,.06) !important; margin:1.3rem 0 !important; }}
        [data-testid="stMetric"] {{ background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.02)); border:1px solid rgba(255,255,255,.07); border-radius:14px; padding:13px 15px; }}
        [data-testid="stMetricLabel"] {{ color:{c.TEXT_TERTIARY} !important; font-family:{Typography.FONT_MONO}; font-size:9px !important; text-transform:uppercase; letter-spacing:1px; }}
        [data-testid="stMetricValue"] {{ color:{c.TEXT_PRIMARY} !important; font-size:28px !important; font-weight:750; letter-spacing:-.6px; }}
        [data-testid="stMetricDelta"] {{ font-size:10px !important; }}
        [data-testid="stForm"] {{ background:linear-gradient(180deg,rgba(255,255,255,.035),rgba(255,255,255,.018)); border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:18px 20px 14px; }}
        .stButton > button, .stFormSubmitButton > button {{ border-radius:10px !important; border:1px solid rgba(255,255,255,.10) !important; font-weight:700 !important; min-height:40px; transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease !important; }}
        .stButton > button:hover, .stFormSubmitButton > button:hover {{ transform:translateY(-1px); box-shadow:0 8px 20px rgba(0,0,0,.20); border-color:rgba(215,255,69,.28) !important; }}
        input, textarea {{ border-radius:10px !important; }}
        div[data-baseweb="select"] > div {{ border-radius:10px !important; background:{c.SURFACE} !important; border-color:rgba(255,255,255,.08) !important; }}
        [data-testid="stDateInput"] > div > div {{ border-radius:10px !important; background:{c.SURFACE} !important; border-color:rgba(255,255,255,.08) !important; }}
        [data-testid="stDataFrame"] {{ border:1px solid rgba(255,255,255,.07); border-radius:14px; overflow:hidden; }}
        div[data-testid="stTabs"] > div:first-child {{ gap:6px; border-bottom:1px solid rgba(255,255,255,.06); }}
        div[data-testid="stTabs"] button[role="tab"] {{ padding:9px 12px; color:{c.TEXT_TERTIARY}; border-radius:9px 9px 0 0; font-size:12px; font-weight:700; }}
        div[data-testid="stTabs"] button[aria-selected="true"] {{ color:{c.TEXT_PRIMARY}; background:rgba(215,255,69,.06); }}
        [data-testid="stExpander"] {{ border:1px solid rgba(255,255,255,.07) !important; border-radius:12px !important; background:rgba(255,255,255,.018); }}
        .stAlert {{ border-radius:12px !important; border:1px solid rgba(255,255,255,.08) !important; }}
        .section-label {{ font-family:{Typography.FONT_MONO}; font-size:9px; color:{c.TEXT_TERTIARY}; letter-spacing:1.6px; text-transform:uppercase; margin-top:1.3rem; margin-bottom:.4rem; }}
        .hero-panel {{ border:1px solid rgba(255,255,255,.08); background:linear-gradient(135deg,rgba(255,255,255,.045),rgba(255,255,255,.018)); border-radius:22px; padding:26px; box-shadow:0 20px 50px rgba(0,0,0,.22); position:relative; overflow:hidden; }}
        .hero-panel:after {{ content:''; position:absolute; width:260px; height:260px; border-radius:50%; background:rgba(215,255,69,.07); filter:blur(30px); right:-80px; top:-100px; pointer-events:none; }}
        .soft-card {{ border:1px solid rgba(255,255,255,.07); background:rgba(255,255,255,.02); border-radius:16px; padding:16px; }}
        .micro {{ font-family:{Typography.FONT_MONO}; font-size:9px; color:{c.TEXT_TERTIARY}; letter-spacing:1px; text-transform:uppercase; }}
        .big-number {{ font-size:40px; line-height:1; font-weight:800; letter-spacing:-1.2px; }}
        .pill {{ display:inline-flex; align-items:center; gap:5px; padding:4px 8px; border-radius:999px; font-family:{Typography.FONT_MONO}; font-size:9px; letter-spacing:.6px; border:1px solid rgba(255,255,255,.08); color:{c.TEXT_SECONDARY}; background:rgba(255,255,255,.025); }}
        .accent {{ color:{c.ACCENT_SPORT}; }}
        .muted {{ color:{c.TEXT_SECONDARY}; }}
        ::-webkit-scrollbar {{ width:8px; height:8px; }}
        ::-webkit-scrollbar-track {{ background:{c.PRIMARY}; }}
        ::-webkit-scrollbar-thumb {{ background:#27332D; border-radius:999px; }}
        @keyframes pageIn {{ from{{opacity:0;transform:translateY(5px)}} to{{opacity:1;transform:translateY(0)}} }}
        .main .block-container {{ animation:pageIn .28s ease-out; }}
        </style>
        """


def inject_theme_css() -> str:
    import streamlit as st
    st.markdown(textwrap.dedent(GlassmorphismStyle.get_css()), unsafe_allow_html=True)


COLOR_SCHEMES = {
    "win": ColorPalette.SUCCESS,
    "loss": ColorPalette.ERROR,
    "high_confidence": ColorPalette.SUCCESS,
    "medium_confidence": ColorPalette.WARNING,
    "low_confidence": ColorPalette.ERROR,
    "neutral": ColorPalette.NEUTRAL_LIGHT,
}


def get_color_by_value(value: float, min_val: float = 0, max_val: float = 1) -> str:
    if max_val <= min_val:
        return ColorPalette().NEUTRAL_LIGHT
    ratio = max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))
    return ColorPalette().SUCCESS if ratio >= 0.66 else ColorPalette().WARNING if ratio >= 0.33 else ColorPalette().ERROR
