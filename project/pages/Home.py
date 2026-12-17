"""Overview — product-style landing page for the research app."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from project.components.cards import metric_card
from project.services.data_fetcher import load_datasets
from project.utils.theme import ColorPalette, ChartTheme
from src.utils.model_registry import PRIMARY_MODEL_NAME

BASE_DIR = Path(__file__).resolve().parents[2]


@st.cache_data(show_spinner=False)
def load_real_metrics():
    metrics_path = BASE_DIR / "experiments" / "metrics.json"
    eval_path = BASE_DIR / "experiments" / "test_evaluation.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    return metrics, evaluation


@st.cache_data(show_spinner=False)
def compute_real_dataset_stats(df: pd.DataFrame):
    if df.empty:
        return None
    return {
        "matches": len(df),
        "players": pd.concat([df["winner_name"], df["loser_name"]]).nunique(),
        "tournaments": df["tourney_name"].nunique(),
        "date_min": df["tourney_date"].min(),
        "date_max": df["tourney_date"].max(),
    }


def _model_snapshot(metrics: dict, primary_name: str, colors: ColorPalette) -> None:
    rows = []
    for name, vals in metrics.items():
        if not name.endswith("_tuned"):
            continue
        rows.append(
            {
                "model": name.replace("_tuned", "").replace("_baseline", ""),
                "auc": vals.get("auc", 0),
                "accuracy": vals.get("accuracy", 0),
                "primary": name == primary_name,
            }
        )
    rows = sorted(rows, key=lambda x: x["auc"], reverse=True)

    html = ['<div class="soft-card" style="height:100%;">',
            '<div class="micro">MODEL SNAPSHOT</div>',
            '<div style="font-size:12px;color:#AAB7AF;margin:.35rem 0 .8rem;">So sánh trên cùng tập test</div>']
    for r in rows:
        label = r["model"]
        dot = colors.ACCENT_SPORT if r["primary"] else colors.NEUTRAL_LIGHT
        value = f"{r['auc']:.3f}"
        width = max(4, min(100, r["auc"] * 100))
        html.append(
            f'<div style="display:grid;grid-template-columns:94px 1fr 44px;gap:10px;align-items:center;margin:10px 0;">'
            f'<span style="font-size:11px;color:#AAB7AF;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{label}</span>'
            f'<div style="height:6px;border-radius:99px;background:#202A25;overflow:hidden;"><div style="height:100%;width:{width:.0f}%;background:{dot};border-radius:99px;"></div></div>'
            f'<strong style="font-family:Consolas,monospace;font-size:11px;text-align:right;">{value}</strong>'
            f'</div>'
        )
    html.append('</div>')
    st.markdown("".join(html), unsafe_allow_html=True)


def show() -> None:
    metrics, evaluation = load_real_metrics()
    df_clean, _ = load_datasets()
    stats = compute_real_dataset_stats(df_clean)
    colors = ColorPalette()
    primary = evaluation.get(PRIMARY_MODEL_NAME) or evaluation.get("CatBoost_tuned") or {}

    st.markdown('<div class="eyebrow">ATP · MATCH INTELLIGENCE</div>', unsafe_allow_html=True)

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown('<div class="hero-panel">', unsafe_allow_html=True)
        st.markdown("<div class='pill'><span class='live-dot'></span> RESEARCH BUILD · PRE-MATCH ONLY</div>", unsafe_allow_html=True)
        st.markdown("# Predict the match.<br>Understand why.", unsafe_allow_html=True)
        st.markdown(
            "Một hệ thống phân tích ATP tập trung vào **prediction + explainability**: xác suất trước trận, hồ sơ đối đầu, feature impact và kiểm định nghiên cứu.",
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Test accuracy", f"{primary.get('accuracy', 0):.1%}")
        c2.metric("ROC AUC", f"{primary.get('auc', 0):.3f}")
        c3.metric("Test matches", f"{len(df_clean):,}")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div class='section-label'>WHAT YOU CAN DO</div>", unsafe_allow_html=True)
        a, b, c = st.columns(3)
        with a:
            st.markdown('<div class="soft-card"><div class="micro">01 · MATCH</div><h3 style="margin:.35rem 0;">Predict</h3><div class="muted">Chọn 2 tay vợt và nhận xác suất thắng từ model thật.</div></div>', unsafe_allow_html=True)
        with b:
            st.markdown('<div class="soft-card"><div class="micro">02 · EXPLAIN</div><h3 style="margin:.35rem 0;">Why</h3><div class="muted">SHAP, Elo, H2H và form giải thích lý do phía sau dự đoán.</div></div>', unsafe_allow_html=True)
        with c:
            st.markdown('<div class="soft-card"><div class="micro">03 · RESEARCH</div><h3 style="margin:.35rem 0;">Validate</h3><div class="muted">Ablation, walk-forward, calibration và statistical testing.</div></div>', unsafe_allow_html=True)

    with right:
        if evaluation:
            _model_snapshot(evaluation, PRIMARY_MODEL_NAME, colors)
        else:
            st.markdown('<div class="soft-card"><div class="micro">MODEL STATUS</div><h3>Metrics unavailable</h3><div class="muted">Chưa tìm thấy experiments/metrics.json.</div></div>', unsafe_allow_html=True)

        if stats:
            st.markdown("<div class='section-label'>DATASET</div>", unsafe_allow_html=True)
            st.markdown(
                f'''<div class="soft-card">
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
                <div><span class="micro">PLAYERS</span><div class="big-number" style="font-size:26px;margin-top:3px;">{stats['players']:,}</div></div>
                <div><span class="micro">TOURNAMENTS</span><div class="big-number" style="font-size:26px;margin-top:3px;">{stats['tournaments']:,}</div></div>
                </div>
                <div style="margin-top:12px;color:#6F7E75;font-size:10px;font-family:Consolas,monospace;">WINDOW · {pd.Timestamp(stats['date_min']).year} — {pd.Timestamp(stats['date_max']).year}</div>
                </div>''',
                unsafe_allow_html=True,
            )

    st.markdown("<div class='section-label'>RESEARCH SIGNALS</div>", unsafe_allow_html=True)
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.markdown('<div class="soft-card"><div class="micro">LEAKAGE</div><h3 style="color:#7FE27B;">Audited</h3><div class="muted">Feature engineering giữ thông tin ở thời điểm trước trận.</div></div>', unsafe_allow_html=True)
    with r2:
        st.markdown('<div class="soft-card"><div class="micro">ABLATION</div><h3>+ Elo</h3><div class="muted">Nhóm Elo tạo ra phần cải thiện AUC rõ nhất trong thử nghiệm.</div></div>', unsafe_allow_html=True)
    with r3:
        st.markdown('<div class="soft-card"><div class="micro">WALK-FORWARD</div><h3>Stable</h3><div class="muted">AUC theo quý nằm trong một khoảng khá hẹp.</div></div>', unsafe_allow_html=True)
    with r4:
        st.markdown('<div class="soft-card"><div class="micro">ROI</div><h3 style="color:#F2B84B;">Caution</h3><div class="muted">Backtest được diễn giải cùng CI 95%, không overclaim.</div></div>', unsafe_allow_html=True)

    st.markdown("<div class='section-label'>START HERE</div>", unsafe_allow_html=True)
    if st.button("Open Match Center", use_container_width=True, type="primary"):
        st.session_state.current_page = "Match Center"
        st.rerun()
