"""Interactive dark-themed Plotly visualizations for alignment analytics."""

from typing import Dict, List

import plotly.graph_objects as go


VIOLET = "#8B5CF6"
CYAN = "#06B6D4"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
GRID = "rgba(148, 163, 184, 0.14)"
TEXT = "#E2E8F0"


def _apply_dark_layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Space Grotesk, sans-serif", size=15, color="#F8FAFC")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,15,32,0.45)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        height=height,
        margin=dict(l=30, r=24, t=48, b=36),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def alignment_gauge(score: float, label: str = "Overall Alignment") -> go.Figure:
    """Radial gauge chart for the overall alignment score."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC", "family": "Space Grotesk"}},
            title={"text": label, "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                "bar": {"color": VIOLET},
                "bgcolor": "rgba(15, 23, 42, 0.65)",
                "borderwidth": 1,
                "bordercolor": "rgba(139, 92, 246, 0.35)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(244, 63, 94, 0.22)"},
                    {"range": [40, 70], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [70, 100], "color": "rgba(6, 182, 212, 0.24)"},
                ],
            },
        )
    )
    return _apply_dark_layout(fig, height=290)


def component_scores_bar(
    semantic: float,
    skill: float,
    project: float,
    experience: float,
    weights: Dict[str, float],
) -> go.Figure:
    """Horizontal bar visualization of component scores and weighted contributions."""
    labels = ["Semantic Similarity", "Skill Coverage", "Project Evidence", "Experience Evidence"]
    raw_vals = [semantic, skill, project, experience]
    w_vals = [
        weights.get("semantic", 0.35) * 100,
        weights.get("skills", 0.40) * 100,
        weights.get("projects", 0.15) * 100,
        weights.get("experience", 0.10) * 100,
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=raw_vals,
            orientation="h",
            marker=dict(color=[CYAN, VIOLET, EMERALD, AMBER], line=dict(width=0)),
            text=[f"{v:.1f}% (weight {w:.0f}%)" for v, w in zip(raw_vals, w_vals)],
            textposition="auto",
            name="Component Score",
        )
    )
    fig.update_xaxes(range=[0, 100], gridcolor=GRID, title="Score (%)")
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _apply_dark_layout(fig, "Explainable Score Breakdown", height=300)


def skill_gap_donut(matched: int, missing_req: int, missing_pref: int, related: int) -> go.Figure:
    """Donut chart summarizing the 4 skill-gap categories."""
    labels = ["Matching Skills", "Missing Required", "Missing Preferred", "Related to Verify"]
    values = [matched, missing_req, missing_pref, related]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values if sum(values) > 0 else [1, 0, 0, 0],
                hole=0.62,
                marker=dict(colors=[EMERALD, ROSE, AMBER, CYAN], line=dict(color="#070914", width=2)),
                textinfo="label+percent",
                hoverinfo="label+value",
            )
        ]
    )
    return _apply_dark_layout(fig, "Skill Gap Distribution", height=320)


def skills_by_category_bar(skills_by_category: Dict[str, List[str]]) -> go.Figure:
    """Bar chart of detected resume skills grouped by category."""
    cats = list(skills_by_category.keys())
    counts = [len(skills_by_category[c]) for c in cats]
    fig = go.Figure(
        go.Bar(
            x=cats,
            y=counts,
            marker=dict(color=CYAN, opacity=0.88),
            text=counts,
            textposition="outside",
        )
    )
    fig.update_yaxes(gridcolor=GRID, title="Skill Count")
    fig.update_xaxes(tickangle=-18)
    return _apply_dark_layout(fig, "Detected Skills by Category", height=320)


def multi_job_comparison_chart(matches: List[Dict]) -> go.Figure:
    """Grouped bar chart comparing one resume across multiple job descriptions."""
    titles = [m["job_title"][:28] for m in matches]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Overall", x=titles, y=[m["overall_score"] for m in matches], marker_color=VIOLET))
    fig.add_trace(go.Bar(name="Semantic", x=titles, y=[m["semantic_score"] for m in matches], marker_color=CYAN))
    fig.add_trace(go.Bar(name="Skills", x=titles, y=[m["skill_score"] for m in matches], marker_color=EMERALD))
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 100], gridcolor=GRID, title="Alignment Score (%)")
    return _apply_dark_layout(fig, "Resume Comparison Across Job Roles", height=360)


def history_trend_chart(matches: List[Dict]) -> go.Figure:
    """Line chart tracking alignment scores across historical analyses."""
    ordered = list(reversed(matches))
    x_labels = [f"#{m['id']} {m['job_title'][:16]}" for m in ordered]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=[m["overall_score"] for m in ordered],
            mode="lines+markers",
            name="Overall Alignment",
            line=dict(color=VIOLET, width=3),
            marker=dict(size=8, color=CYAN),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=[m["skill_score"] for m in ordered],
            mode="lines+markers",
            name="Skill Coverage",
            line=dict(color=EMERALD, width=2, dash="dot"),
            marker=dict(size=6),
        )
    )
    fig.update_yaxes(range=[0, 100], gridcolor=GRID, title="Score (%)")
    fig.update_xaxes(tickangle=-20, gridcolor=GRID)
    return _apply_dark_layout(fig, "Alignment Score History", height=310)
