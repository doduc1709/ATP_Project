"""ATP Match Prediction System — application shell."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from project.utils.logger import get_logger
from project.utils.theme import ColorPalette, inject_theme_css

logger = get_logger(__name__)

PAGE_OPTIONS = [
    ("Overview", "dashboard"),
    ("Match Center", "prediction"),
    ("Tournament Lab", "bracket"),
    ("Player Explorer", "player_profile"),
    ("Research Lab", "analytics"),
    ("Dataset", "dataset"),
]

PAGE_LABEL_TO_KEY = {label: key for label, key in PAGE_OPTIONS}


def configure_page() -> None:
    st.set_page_config(
        page_title="ATP Match Intelligence",
        page_icon="🎾",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "About": "ATP Match Intelligence — Nhóm 9 · DHKL18A3HN",
        },
    )
    inject_theme_css()


def init_session_state() -> None:
    st.session_state.setdefault("current_page", "Overview")


def load_primary_metrics() -> dict:
    path = PROJECT_ROOT / "experiments" / "test_evaluation.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("CatBoost_tuned") or data.get("CatBoost_baseline") or {}
    except Exception as exc:
        logger.warning("Cannot read test_evaluation.json: %s", exc)
        return {}


def _brand() -> None:
    p = ColorPalette()
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="brand-mark"><span></span></div>
            <div>
                <div class="brand-kicker">ATP · RESEARCH</div>
                <div class="brand-name">MATCH<br>INTELLIGENCE</div>
            </div>
        </div>
        <div class="brand-sub">Nhóm 9 · DHKL18A3HN · NCKH</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    _brand()
    p = ColorPalette()

    st.sidebar.markdown('<div class="side-section-label">WORKSPACE</div>', unsafe_allow_html=True)
    labels = [label for label, _ in PAGE_OPTIONS]
    current = st.session_state.get("current_page", labels[0])
    selected = st.sidebar.radio(
        "Navigation",
        labels,
        index=labels.index(current) if current in labels else 0,
        label_visibility="collapsed",
    )
    st.session_state.current_page = selected

    metric = load_primary_metrics()
    auc = metric.get("auc")
    acc = metric.get("accuracy")

    st.sidebar.markdown('<div class="side-section-label model-label">MODEL</div>', unsafe_allow_html=True)
    auc_text = f"{auc:.3f}" if isinstance(auc, (int, float)) else "—"
    acc_text = f"{acc:.1%}" if isinstance(acc, (int, float)) else "—"
    st.sidebar.markdown(
        f"""
        <div class="model-status-card">
            <div class="status-row"><span class="live-dot"></span><span>CatBoost tuned</span><span class="status-pill">LIVE</span></div>
            <div class="model-stats">
                <div><span>TEST AUC</span><strong>{auc_text}</strong></div>
                <div><span>ACCURACY</span><strong>{acc_text}</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        f"""
        <div class="sidebar-footer">
            <span>DATA WINDOW</span>
            <strong>2020 — 2025</strong>
            <small>Pre-match features · leakage audited</small>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return PAGE_LABEL_TO_KEY.get(selected, "dashboard")


def render_about() -> None:
    from project.services.data_fetcher import load_datasets

    st.markdown('<div class="eyebrow">ABOUT THE PROJECT</div>', unsafe_allow_html=True)
    st.title("ATP Match Intelligence")
    st.markdown(
        "Hệ thống hỗ trợ phân tích và dự đoán kết quả trận đấu ATP bằng Machine Learning + Explainable AI. "
        "Giao diện được thiết kế theo hướng **sports intelligence**: ít nhiễu, ưu tiên dữ liệu và câu chuyện nghiên cứu."
    )

    df_clean, _ = load_datasets()
    if df_clean.empty:
        st.warning("Chưa tải được dữ liệu processed.")
        return

    n_matches = len(df_clean)
    n_players = pd.concat([df_clean["winner_name"], df_clean["loser_name"]]).nunique()
    n_tourneys = df_clean["tourney_name"].nunique()
    metric = load_primary_metrics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches", f"{n_matches:,}")
    c2.metric("Players", f"{n_players:,}")
    c3.metric("Tournaments", f"{n_tourneys:,}")
    c4.metric("Test AUC", f"{metric.get('auc', 0):.3f}")

    st.markdown("### Research design")
    st.markdown(
        "**Temporal split** (chia dữ liệu theo thời gian) · **pre-match feature engineering** (đặc trưng chỉ dùng thông tin trước trận) · "
        "**ablation** (thử nghiệm đóng góp từng nhóm feature) · **walk-forward validation** (kiểm tra lần lượt theo các giai đoạn thời gian) · "
        "**SHAP** (giải thích ảnh hưởng của từng feature)."
    )


def main() -> None:
    configure_page()
    init_session_state()
    page = render_sidebar()

    if page == "dashboard":
        from project.pages import Home
        Home.show()
    elif page == "prediction":
        from project.pages import Prediction
        Prediction.show()
    elif page == "bracket":
        from project.pages import Bracket
        Bracket.show()
    elif page == "player_profile":
        from project.pages import PlayerProfile
        PlayerProfile.show()
    elif page == "analytics":
        from project.pages import Analytics
        Analytics.show()
    elif page == "dataset":
        from project.pages import Dataset
        Dataset.show()
    elif page == "about":
        render_about()
    else:
        render_about()


if __name__ == "__main__":
    main()
