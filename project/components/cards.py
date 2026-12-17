"""Reusable UI cards for ATP Match Intelligence."""
from typing import Optional
import textwrap
import streamlit as st
from project.utils.theme import ColorPalette, BorderRadius, Typography


def _render_html(html: str) -> None:
    cleaned = "\n".join(line for line in textwrap.dedent(html).splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def metric_card(label: str, value: str, change: Optional[str] = None,
                color: str = None, icon: str = None,
                help_text: Optional[str] = None) -> None:
    c = ColorPalette()
    accent = color or c.ACCENT_SPORT
    _render_html(f'''
    <div class="soft-card" style="position:relative;overflow:hidden;height:100%;">
      <div style="position:absolute;left:0;top:0;width:3px;height:100%;background:{accent};"></div>
      <div class="micro">{label}</div>
      <div style="display:flex;align-items:baseline;gap:8px;margin-top:5px;">
        <div class="big-number">{value}</div>
        {f'<span style="font-family:Consolas,monospace;font-size:10px;color:{accent};">{change}</span>' if change else ''}
      </div>
      {f'<div style="color:{c.TEXT_TERTIARY};font-size:10px;margin-top:7px;">{icon} {help_text}</div>' if help_text else ''}
    </div>
    ''')


def stat_card(title: str, value: str, subtitle: Optional[str] = None,
              metric: Optional[dict] = None) -> None:
    c = ColorPalette()
    _render_html(f'''
    <div class="soft-card" style="height:100%;">
      <div class="micro">{title}</div>
      <div style="font-size:31px;line-height:1;font-weight:800;letter-spacing:-.8px;margin-top:7px;">{value}</div>
      {f'<div style="font-size:10px;color:{c.TEXT_TERTIARY};margin-top:6px;">{subtitle}</div>' if subtitle else ''}
      {f'<div style="font-family:Consolas,monospace;color:{c.ACCENT_SPORT};font-size:10px;margin-top:9px;">{metric["label"]}: {metric["value"]}</div>' if metric else ''}
    </div>
    ''')


def kpi_grid(metrics: list, columns: int = 4) -> None:
    cols = st.columns(columns)
    for idx, metric in enumerate(metrics):
        with cols[idx % columns]:
            metric_card(
                label=metric['label'], value=metric['value'],
                change=metric.get('change'), color=metric.get('color'),
                icon=metric.get('icon'), help_text=metric.get('help_text'),
            )


def info_card(title: str, content: str, icon: str = "",
              style: str = "info") -> None:
    c = ColorPalette()
    accent = {
        "info": c.SECONDARY, "warning": c.WARNING,
        "success": c.SUCCESS, "error": c.ERROR,
    }.get(style, c.SECONDARY)
    _render_html(f'''
    <div class="soft-card" style="border-left:3px solid {accent};height:100%;">
      <div class="micro">{icon} {title}</div>
      <div style="font-size:12px;color:{c.TEXT_SECONDARY};line-height:1.6;margin-top:8px;white-space:pre-line;">{content}</div>
    </div>
    ''')


def progress_card(title: str, value: float, max_value: float = 1.0,
                  show_percentage: bool = True, color: str = None) -> None:
    c = ColorPalette()
    accent = color or c.ACCENT_SPORT
    pct = min(100, max(0, value / max_value * 100)) if max_value else 0
    label = f"{pct:.1f}%" if show_percentage else ""
    _render_html(f'''
    <div class="soft-card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span class="micro">{title}</span><strong style="font-family:Consolas,monospace;font-size:10px;">{label}</strong>
      </div>
      <div style="height:6px;background:{c.NEUTRAL_DARK};border-radius:99px;overflow:hidden;margin-top:8px;">
        <div style="height:100%;width:{pct:.1f}%;background:{accent};border-radius:99px;"></div>
      </div>
    </div>
    ''')
