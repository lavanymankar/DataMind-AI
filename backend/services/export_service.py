"""PDF and Excel (.xlsx) report generation service using ReportLab, Matplotlib, and OpenPyXL."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.core.config import REPORTS_DIR
from backend.core.security import sanitize_spreadsheet_cell


def generate_excel_report(report_id: str, report_payload: Dict[str, Any], df: pd.DataFrame) -> Path:
    """Create a multi-sheet styled Excel analytical workbook."""
    out_path = REPORTS_DIR / f"DataMind_Report_{report_id}.xlsx"
    wb = Workbook()

    header_fill = PatternFill(start_color="4F46E5", end_color="4F46E5", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=15, bold=True, color="1E1B4B")
    bold_font = Font(name="Calibri", size=11, bold=True)

    # Sheet 1: Executive Summary
    ws_exec = wb.active
    ws_exec.title = "Executive Summary"
    ws_exec["A1"] = report_payload.get("title", "DataMind AI Analytical Report")
    ws_exec["A1"].font = title_font
    ws_exec["A2"] = f"Built by APEX PROGRAMMERS | Dataset: {report_payload.get('dataset_name', '')}"
    ws_exec["A4"] = "Executive Summary"
    ws_exec["A4"].font = bold_font
    ws_exec["A5"] = sanitize_spreadsheet_cell(report_payload.get("executive_summary", ""))
    ws_exec["A5"].alignment = Alignment(wrap_text=True)

    kpis = report_payload.get("kpis", {})
    row_idx = 7
    ws_exec[f"A{row_idx}"] = "Metric"
    ws_exec[f"B{row_idx}"] = "Value"
    for cell in (ws_exec[f"A{row_idx}"], ws_exec[f"B{row_idx}"]):
        cell.fill = header_fill
        cell.font = header_font
    for k, v in kpis.items():
        row_idx += 1
        ws_exec[f"A{row_idx}"] = str(k).replace("_", " ").title()
        ws_exec[f"B{row_idx}"] = sanitize_spreadsheet_cell(v)

    ws_exec.column_dimensions["A"].width = 36
    ws_exec.column_dimensions["B"].width = 72

    def _add_table_sheet(title: str, columns: List[str], rows: List[List[Any]]) -> None:
        ws = wb.create_sheet(title=title[:31])
        for c_i, col_name in enumerate(columns, start=1):
            cell = ws.cell(row=1, column=c_i, value=col_name)
            cell.fill = header_fill
            cell.font = header_font
        for r_i, r_vals in enumerate(rows, start=2):
            for c_i, val in enumerate(r_vals, start=1):
                ws.cell(row=r_i, column=c_i, value=sanitize_spreadsheet_cell(val))
        for c_i, col_name in enumerate(columns, start=1):
            col_letter = ws.cell(row=1, column=c_i).column_letter
            ws.column_dimensions[col_letter].width = max(16, min(48, len(str(col_name)) + 12))

    # Sheet 2: Verified Findings
    findings = report_payload.get("verified_findings", [])
    _add_table_sheet(
        "Verified Findings",
        ["Category", "Title", "Statement", "Severity/Impact", "Evidence Quality", "Confidence", "Verification Status"],
        [
            [
                f.get("category", ""),
                f.get("title", ""),
                f.get("statement", ""),
                f.get("severity_or_impact", ""),
                f.get("evidence_quality", ""),
                f.get("confidence", ""),
                f.get("verification_status", ""),
            ]
            for f in findings
        ],
    )

    # Sheet 3: Anomalies
    anomalies = report_payload.get("sections", {}).get("anomalies", [])
    _add_table_sheet(
        "Anomalies",
        ["Column", "Observed Value/Segment", "Method", "Threshold", "Severity", "Explanation"],
        [
            [
                a.get("column", ""),
                a.get("observed_value_or_segment", ""),
                a.get("detection_method", ""),
                a.get("threshold", ""),
                a.get("severity", ""),
                a.get("explanation", ""),
            ]
            for a in anomalies
        ],
    )

    # Sheet 4: Statistical Findings
    corrs = report_payload.get("sections", {}).get("correlations", [])
    _add_table_sheet(
        "Statistical Correlations",
        ["Feature A", "Feature B", "Pearson r", "Pearson p-value", "Spearman rho", "Significant", "Strength"],
        [
            [
                c.get("feature_a", ""),
                c.get("feature_b", ""),
                c.get("pearson_r", ""),
                c.get("pearson_p", ""),
                c.get("spearman_rho", ""),
                c.get("statistically_significant", ""),
                c.get("strength", ""),
            ]
            for c in corrs
        ],
    )

    # Sheet 5: Model Benchmarks
    models = report_payload.get("sections", {}).get("models", [])
    _add_table_sheet(
        "Predictive Models",
        ["Model", "Task", "Primary Metric", "Score", "Train Size", "Test Size", "Metrics JSON"],
        [
            [
                m.get("model_name", ""),
                m.get("task", ""),
                m.get("primary_metric", ""),
                m.get("primary_score", ""),
                m.get("train_size", ""),
                m.get("test_size", ""),
                str(m.get("metrics", {})),
            ]
            for m in models
        ],
    )

    # Sheet 6: Recommendations
    recs = report_payload.get("sections", {}).get("recommendations", [])
    _add_table_sheet(
        "Recommendations",
        ["Title", "Recommended Action", "Expected Impact", "Impact Score", "Confidence", "Business Risk"],
        [
            [
                r.get("title", ""),
                r.get("action", ""),
                r.get("expected_impact", ""),
                r.get("impact_score", ""),
                r.get("confidence", ""),
                r.get("business_risk", ""),
            ]
            for r in recs
        ],
    )

    # Sheet 7: Dataset Sample (up to 200 rows)
    sample_df = df.head(200)
    _add_table_sheet(
        "Dataset Preview",
        [str(c) for c in sample_df.columns],
        [[row[c] if pd.notna(row[c]) else "" for c in sample_df.columns] for _, row in sample_df.iterrows()],
    )

    wb.save(out_path)
    return out_path


def _build_chart_image(report_payload: Dict[str, Any]) -> io.BytesIO | None:
    """Render a clean Matplotlib summary chart for embedding in the PDF report."""
    corrs = report_payload.get("sections", {}).get("correlations", [])[:6]
    models = report_payload.get("sections", {}).get("models", [])[:4]
    if not corrs and not models:
        return None

    fig, axes = plt.subplots(1, 2 if (corrs and models) else 1, figsize=(9.0, 3.2), dpi=160)
    if not isinstance(axes, (list, tuple)) and not hasattr(axes, "__len__"):
        axes = [axes]

    ax_idx = 0
    if corrs:
        ax = axes[ax_idx]
        labels = [f"{c['feature_a'][:10]}↔{c['feature_b'][:10]}" for c in corrs][::-1]
        vals = [c["pearson_r"] for c in corrs][::-1]
        bar_colors = ["#4F46E5" if v >= 0 else "#E11D48" for v in vals]
        ax.barh(labels, vals, color=bar_colors, height=0.55)
        ax.set_title("Top Pearson Correlations", fontsize=10, fontweight="bold", color="#1E293B")
        ax.set_xlim(-1.05, 1.05)
        ax.axvline(0, color="#94A3B8", linewidth=0.8)
        ax.tick_params(labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax_idx += 1

    if models and ax_idx < len(axes):
        ax = axes[ax_idx]
        m_names = [m["model_name"].replace(" Regressor", "").replace(" Classifier", "") for m in models]
        m_scores = [m["primary_score"] for m in models]
        ax.bar(m_names, m_scores, color="#7C3AED", width=0.5)
        ax.set_title(f"Model Comparison ({models[0].get('primary_metric', 'Score')})", fontsize=10, fontweight="bold", color="#1E293B")
        ax.tick_params(axis="x", labelsize=8, rotation=15)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(report_id: str, report_payload: Dict[str, Any]) -> Path:
    """Generate a professionally formatted PDF analytical report via ReportLab."""
    out_path = REPORTS_DIR / f"DataMind_Report_{report_id}.pdf"
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DMTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E1B4B"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "DMSubtitle", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#4F46E5"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "DMH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#312E81"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "DMBody", parent=styles["Normal"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#334155"), spaceAfter=6
    )

    story: List[Any] = []
    story.append(Paragraph(report_payload.get("title", "DataMind AI Analytical Report"), title_style))
    story.append(
        Paragraph(
            f"DataMind AI — Autonomous Multi-Agent Data Analyst | Built by APEX PROGRAMMERS | Dataset: {report_payload.get('dataset_name', '')}",
            subtitle_style,
        )
    )

    story.append(Paragraph("1. Executive Summary", h2_style))
    story.append(Paragraph(report_payload.get("executive_summary", ""), body_style))

    # KPI table
    kpis = report_payload.get("kpis", {})
    if kpis:
        kpi_rows = [["Metric", "Verified Value"]] + [
            [str(k).replace("_", " ").title(), str(v)] for k, v in kpis.items()
        ]
        tbl = Table(kpi_rows, colWidths=[2.6 * inch, 4.5 * inch])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4F46E5")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(Spacer(1, 4))
        story.append(tbl)

    chart_buf = _build_chart_image(report_payload)
    if chart_buf is not None:
        story.append(Spacer(1, 10))
        story.append(Paragraph("2. Analytical Visualizations", h2_style))
        story.append(Image(chart_buf, width=7.0 * inch, height=2.5 * inch))

    # Verified Findings
    findings = report_payload.get("verified_findings", [])[:12]
    if findings:
        story.append(Spacer(1, 8))
        story.append(Paragraph("3. Evidence-Verified Findings", h2_style))
        for f in findings:
            story.append(
                Paragraph(
                    f"<b>[{f.get('category', '').upper()} | {f.get('evidence_quality', '').upper()} EVIDENCE]</b> "
                    f"{f.get('title', '')}: {f.get('statement', '')}",
                    body_style,
                )
            )

    # Recommendations
    recs = report_payload.get("sections", {}).get("recommendations", [])[:6]
    if recs:
        story.append(Spacer(1, 6))
        story.append(Paragraph("4. Actionable Recommendations", h2_style))
        for r in recs:
            story.append(
                Paragraph(
                    f"<b>{r.get('title', '')}</b> (Impact {r.get('impact_score', '')}/100, Confidence {int(float(r.get('confidence', 0))*100)}%): "
                    f"{r.get('action', '')} — <i>Expected:</i> {r.get('expected_impact', '')}",
                    body_style,
                )
            )

    # Methodology & Limitations
    story.append(Spacer(1, 6))
    story.append(Paragraph("5. Methodology, Assumptions & Limitations", h2_style))
    for item in report_payload.get("methodology", []):
        story.append(Paragraph(f"• {item}", body_style))
    for lim in report_payload.get("limitations", []):
        story.append(Paragraph(f"• <i>Limitation:</i> {lim}", body_style))

    doc.build(story)
    return out_path
