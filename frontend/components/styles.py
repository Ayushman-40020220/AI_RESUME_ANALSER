"""CSS injection and glassmorphism HTML helper renderers."""

from pathlib import Path
from typing import Iterable

import streamlit as st


CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "custom.css"


def inject_custom_css() -> None:
    """Load and inject custom dark futuristic glassmorphism CSS into Streamlit."""
    if CSS_PATH.exists():
        css_text = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_hero(title: str, subtitle: str) -> None:
    """Render a glowing hero header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a styled glassmorphism KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skill_badges(skills: Iterable[str], variant: str = "neutral") -> None:
    """Render wrapped pill badges for skills.

    variant: match | miss-req | miss-pref | related | neutral
    """
    items = [s for s in skills if s]
    if not items:
        st.caption("None detected.")
        return
    cls = {
        "match": "badge-match",
        "miss-req": "badge-miss-req",
        "miss-pref": "badge-miss-pref",
        "related": "badge-related",
    }.get(variant, "badge-neutral")
    chips = "".join(f'<span class="skill-badge {cls}">{skill}</span>' for skill in items)
    st.markdown(f'<div class="badge-wrap">{chips}</div>', unsafe_allow_html=True)


def render_evidence_box(source: str, quote: str) -> None:
    """Render a resume evidence quote card."""
    safe_quote = (quote or "").replace("<", "&lt;").replace(">", "&gt;")
    safe_source = (source or "").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f"""
        <div class="evidence-box">
            <div class="evidence-source">{safe_source}</div>
            <div>&ldquo;{safe_quote}&rdquo;</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(text: str) -> None:
    """Render the transparent scoring methodology and responsible AI notice."""
    safe_text = (text or "").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(f'<div class="disclaimer-box"><strong>Responsible AI &amp; Scoring Notice:</strong> {safe_text}</div>', unsafe_allow_html=True)
