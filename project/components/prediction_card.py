import streamlit as st
from project.utils.theme import ColorPalette


def _player_block(name: str, prob: float, winner: bool, colors: ColorPalette) -> str:
    color = colors.ACCENT_SPORT if winner else colors.TEXT_SECONDARY
    badge = '<span class="pill" style="color:#D7FF45;border-color:rgba(215,255,69,.24);">MODEL LEAN</span>' if winner else '<span class="pill">UNDERDOG</span>'
    return f'''
    <div class="soft-card" style="text-align:center;padding:22px 18px;min-height:180px;display:flex;flex-direction:column;justify-content:center;">
      <div class="micro">PLAYER</div>
      <div style="font-size:18px;font-weight:800;margin:8px 0 4px;color:{color};">{name}</div>
      <div style="font-size:52px;line-height:1;font-weight:850;letter-spacing:-2px;">{prob:.1f}<span style="font-size:18px;color:#6F7E75;">%</span></div>
      <div style="margin-top:10px;">{badge}</div>
    </div>'''


def render_prediction_card(player_a, player_b, prob_a, prob_b, winner):
    colors = ColorPalette()
    st.markdown('<div class="section-label">MATCH PROJECTION</div>', unsafe_allow_html=True)
    col_a, mid, col_b = st.columns([1, .34, 1], gap="medium")
    with col_a:
        st.markdown(_player_block(player_a, prob_a, player_a == winner, colors), unsafe_allow_html=True)
    with mid:
        st.markdown(
            '<div style="height:100%;display:flex;align-items:center;justify-content:center;flex-direction:column;gap:8px;">'
            '<div style="font-family:Consolas,monospace;font-size:10px;color:#6F7E75;letter-spacing:1.5px;">VS</div>'
            '<div style="width:1px;height:54px;background:rgba(255,255,255,.08);"></div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(_player_block(player_b, prob_b, player_b == winner, colors), unsafe_allow_html=True)

    edge = abs(prob_a - prob_b)
    leader = winner
    st.markdown(
        f'''<div class="soft-card" style="margin-top:12px;padding:12px 14px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:15px;">
          <div><span class="micro">PRIMARY SIGNAL</span><div style="font-size:13px;font-weight:750;margin-top:4px;">{leader} · model probability lead {edge:.1f} pts</div></div>
          <div style="width:180px;max-width:36%;height:7px;background:#202A25;border-radius:999px;overflow:hidden;">
             <div style="width:{max(prob_a,prob_b):.1f}%;height:100%;background:#D7FF45;border-radius:999px;"></div>
          </div>
        </div></div>''',
        unsafe_allow_html=True,
    )
