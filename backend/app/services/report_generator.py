"""PDF analysis report generator powered by ReportLab."""

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.config import get_settings


DARK_BG = colors.HexColor("#0F172A")
VIOLET = colors.HexColor("#6D28D9")
CYAN = colors.HexColor("#0891B2")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
GREEN = colors.HexColor("#047857")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")


def _safe(value: object) -> str:
    return escape(str(value or ""))


def generate_match_pdf(match_data: Dict[str, object]) -> bytes:
    """Render an explainable resume-to-job alignment report as PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title="AI Resume Alignment Report",
        author="AI Resume Analyzer & Job Matcher",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.white,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#E2E8F0"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        textColor=DARK_BG,
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=SLATE,
        leading=13,
    )
    small_style = ParagraphStyle(
        "Small",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        textColor=MUTED,
        leading=11,
    )

    explanation = match_data.get("explanation", {}) or {}
    created_raw = match_data.get("created_at")
    if isinstance(created_raw, datetime):
        analysis_date = created_raw.strftime("%Y-%m-%d %H:%M UTC")
    else:
        analysis_date = str(created_raw or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    story: List = []

    # Header banner
    banner_content = [
        [Paragraph("AI RESUME ANALYZER &amp; JOB MATCHER", title_style)],
        [Paragraph("Explainable Resume-to-Job Alignment Report", subtitle_style)],
    ]
    banner = Table(banner_content, colWidths=[7.0 * inch])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), DARK_BG),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (-1, 0), 14),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 14),
                ("LINEBELOW", (0, -1), (-1, -1), 3, VIOLET),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 12))

    # Metadata block
    meta_rows = [
        [Paragraph("<b>Resume Filename</b>", body_style), Paragraph(_safe(match_data.get("resume_filename")), body_style),
         Paragraph("<b>Analysis Date</b>", body_style), Paragraph(_safe(analysis_date), body_style)],
        [Paragraph("<b>Target Job Title</b>", body_style), Paragraph(_safe(match_data.get("job_title")), body_style),
         Paragraph("<b>Company</b>", body_style), Paragraph(_safe(match_data.get("job_company") or "N/A"), body_style)],
        [Paragraph("<b>Embedding Backend</b>", body_style), Paragraph(_safe(explanation.get("embedding_backend", "N/A")), body_style),
         Paragraph("<b>Match ID</b>", body_style), Paragraph(_safe(match_data.get("id", "-")), body_style)],
    ]
    meta_table = Table(meta_rows, colWidths=[1.35 * inch, 2.2 * inch, 1.25 * inch, 2.2 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_ROW),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # KPI summary strip
    overall = float(match_data.get("overall_score", 0.0))
    semantic = float(match_data.get("semantic_score", 0.0))
    skill = float(match_data.get("skill_score", 0.0))
    project = float(match_data.get("project_score", 0.0))
    experience = float(match_data.get("experience_score", 0.0))

    kpi_style_val = ParagraphStyle("KPIVal", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=16, textColor=VIOLET, alignment=1)
    kpi_style_lbl = ParagraphStyle("KPILbl", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, textColor=MUTED, alignment=1)
    kpi_rows = [
        [
            Paragraph(f"{overall:.1f}%", kpi_style_val),
            Paragraph(f"{semantic:.1f}%", kpi_style_val),
            Paragraph(f"{skill:.1f}%", kpi_style_val),
            Paragraph(f"{project:.1f}%", kpi_style_val),
            Paragraph(f"{experience:.1f}%", kpi_style_val),
        ],
        [
            Paragraph("OVERALL ALIGNMENT", kpi_style_lbl),
            Paragraph("SEMANTIC SIMILARITY", kpi_style_lbl),
            Paragraph("SKILL COVERAGE", kpi_style_lbl),
            Paragraph("PROJECT EVIDENCE", kpi_style_lbl),
            Paragraph("EXPERIENCE EVIDENCE", kpi_style_lbl),
        ],
    ]
    kpi_table = Table(kpi_rows, colWidths=[1.4 * inch] * 5)
    kpi_table.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.75, VIOLET),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F3FF")),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    story.append(kpi_table)

    # Matching skills
    matching_skills = explanation.get("matching_skills", []) or []
    story.append(Paragraph(f"1. Recognized Matching Skills ({len(matching_skills)})", h2_style))
    if matching_skills:
        rows = [[
            Paragraph("<b>Skill</b>", body_style),
            Paragraph("<b>Category</b>", body_style),
            Paragraph("<b>Priority</b>", body_style),
            Paragraph("<b>Supporting Resume Evidence</b>", body_style),
        ]]
        for item in matching_skills[:20]:
            rows.append([
                Paragraph(f"<font color='#047857'><b>{_safe(item.get('skill_name'))}</b></font>", body_style),
                Paragraph(_safe(item.get("category")), body_style),
                Paragraph(_safe(str(item.get("importance", "required")).title()), body_style),
                Paragraph(_safe(str(item.get("resume_evidence", ""))[:140]), small_style),
            ])
        t = Table(rows, colWidths=[1.25 * inch, 1.25 * inch, 0.8 * inch, 3.7 * inch], repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_ROW]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t)
    else:
        story.append(Paragraph("No overlapping skills from the catalog were detected.", body_style))

    # Skill gaps
    missing_req = explanation.get("missing_required_skills", []) or []
    missing_pref = explanation.get("missing_preferred_skills", []) or []
    related = explanation.get("related_skills_to_verify", []) or []
    story.append(Paragraph("2. Skill Gap Analysis", h2_style))
    gap_rows = [
        [Paragraph("<b>Gap Category</b>", body_style), Paragraph("<b>Detected Skills</b>", body_style)],
        [
            Paragraph("<font color='#B91C1C'><b>Required Skills Not Detected</b></font>", body_style),
            Paragraph(_safe(", ".join(x.get("skill_name", "") for x in missing_req) or "None"), body_style),
        ],
        [
            Paragraph("<font color='#B45309'><b>Preferred Skills Not Detected</b></font>", body_style),
            Paragraph(_safe(", ".join(x.get("skill_name", "") for x in missing_pref) or "None"), body_style),
        ],
        [
            Paragraph("<b>Related Skills to Verify</b>", body_style),
            Paragraph(
                _safe(
                    "; ".join(
                        f"{x.get('target_skill')} (via {', '.join(x.get('related_skills_in_resume', []))})"
                        for x in related
                    ) or "None"
                ),
                body_style,
            ),
        ],
    ]
    gap_table = Table(gap_rows, colWidths=[2.1 * inch, 4.9 * inch])
    gap_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(gap_table)

    # Recommendations
    recs = explanation.get("recommendations", {}) or {}
    story.append(Paragraph("3. Personalized Learning &amp; Portfolio Recommendations", h2_style))
    study_topics = recs.get("study_topics", []) or []
    if study_topics:
        for topic in study_topics[:6]:
            story.append(Paragraph(
                f"&bull; <b>{_safe(topic.get('skill'))}</b> ({_safe(topic.get('priority'))}): {_safe(topic.get('guidance'))}",
                body_style,
            ))
    suggested_projects = recs.get("suggested_projects", []) or []
    if suggested_projects:
        story.append(Spacer(1, 5))
        story.append(Paragraph("<b>Suggested Practical Projects:</b>", body_style))
        for proj in suggested_projects[:4]:
            story.append(Paragraph(f"&bull; {_safe(proj)}", body_style))

    portfolio_tips = recs.get("portfolio_improvements", []) or []
    if portfolio_tips:
        story.append(Spacer(1, 5))
        story.append(Paragraph("<b>Portfolio Improvements:</b>", body_style))
        for tip in portfolio_tips[:4]:
            story.append(Paragraph(f"&bull; {_safe(tip)}", body_style))

    # Methodology & limitations
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.75, color=BORDER))
    story.append(Paragraph("4. Scoring Methodology &amp; Limitations", h2_style))
    story.append(Paragraph(f"<b>Formula:</b> {_safe(explanation.get('formula', 'N/A'))}", body_style))
    story.append(Paragraph(
        f"<b>Raw Cosine Similarity:</b> {_safe(explanation.get('raw_cosine_similarity', 'N/A'))} "
        f"| <b>Weights:</b> {_safe(explanation.get('weights', {}))}",
        small_style,
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        _safe(explanation.get("disclaimer", "")),
        ParagraphStyle("Disclaimer", parent=small_style, textColor=RED, backColor=colors.HexColor("#FEF2F2"), borderPadding=6),
    ))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes


def save_report_copy(match_id: int, pdf_bytes: bytes) -> Path:
    """Optionally save generated PDF inside the configured reports directory."""
    settings = get_settings()
    out_dir = Path(settings.reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"match_report_{match_id}.pdf"
    path.write_bytes(pdf_bytes)
    return path
