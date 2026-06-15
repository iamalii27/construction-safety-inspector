import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image as RLImage
from reportlab.lib.enums import TA_CENTER, TA_LEFT

NAVY   = HexColor("#0D2137")
BLUE   = HexColor("#1B4F8A")
RED    = HexColor("#C0392B")
ORANGE = HexColor("#E67E22")
GREEN  = HexColor("#1E8449")
LGRAY  = HexColor("#F0F4F8")
GRAY   = HexColor("#4A5568")
WHITE  = white

OUTPUT_DIR = "outputs"

def get_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle",   fontName="Helvetica-Bold", fontSize=20, textColor=WHITE,           alignment=TA_CENTER, spaceAfter=4))
    styles.add(ParagraphStyle(name="ReportSub",     fontName="Helvetica",      fontSize=10, textColor=HexColor("#C8D6E5"), alignment=TA_CENTER, spaceAfter=2))
    styles.add(ParagraphStyle(name="SectionHdr",    fontName="Helvetica-Bold", fontSize=12, textColor=WHITE,           spaceAfter=4, spaceBefore=6))
    styles.add(ParagraphStyle(name="Body",          fontName="Helvetica",      fontSize=10, textColor=GRAY,            spaceAfter=3, leading=14))
    styles.add(ParagraphStyle(name="BodyBold",      fontName="Helvetica-Bold", fontSize=10, textColor=GRAY,            spaceAfter=3))
    styles.add(ParagraphStyle(name="Footer",        fontName="Helvetica",      fontSize=8,  textColor=HexColor("#888888"), alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="AlertTitle",    fontName="Helvetica-Bold", fontSize=13, textColor=WHITE,           alignment=TA_CENTER, spaceAfter=3))
    styles.add(ParagraphStyle(name="MetricNum",     fontName="Helvetica-Bold", fontSize=22, textColor=NAVY,            alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="MetricLabel",   fontName="Helvetica",      fontSize=9,  textColor=GRAY,            alignment=TA_CENTER))
    return styles

def section_bar(text, styles):
    t = Table([[Paragraph(text, styles["SectionHdr"])]], colWidths=[170*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), NAVY),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ("TOPPADDING",    (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
    ]))
    return t

def safe_text(text):
    """Remove non-latin characters to prevent encoding errors"""
    if not text:
        return ""
    return "".join(c if ord(c) < 256 else " " for c in str(text)).strip()

def generate_safety_report_pdf(hazards, similar_cases, report_text, image_path, evaluation):
    styles = get_styles()
    now = datetime.now()
    filename = f"safety_report_{now.strftime('%Y%m%d_%H%M%S')}.pdf"
    output_path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    doc = SimpleDocTemplate(output_path, pagesize=A4,
        rightMargin=15*mm, leftMargin=15*mm, topMargin=15*mm, bottomMargin=15*mm)
    story = []

    # ── HEADER ──
    hdata = [
        [Paragraph("CONSTRUCTION SITE SAFETY INSPECTION REPORT", styles["ReportTitle"])],
        [Paragraph(f"Generated: {now.strftime('%Y-%m-%d %H:%M')}  |  Site: {os.path.basename(image_path)}", styles["ReportSub"])],
        [Paragraph("Powered by Claude Vision + KOSHA RAG Database", styles["ReportSub"])],
    ]
    ht = Table(hdata, colWidths=[170*mm])
    ht.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), NAVY),
        ("LEFTPADDING",   (0,0), (-1,-1), 15),
        ("RIGHTPADDING",  (0,0), (-1,-1), 15),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(ht)
    story.append(Spacer(1, 6*mm))

    # ── METRICS ──
    high = [h for h in hazards if h["severity"] == "HIGH"]
    med  = [h for h in hazards if h["severity"] == "MEDIUM"]
    low  = [h for h in hazards if h["severity"] == "LOW"]
    score = evaluation.get("score", 0)

    mt = Table([
        [
            Paragraph(str(len(hazards)), styles["MetricNum"]),
            Paragraph(str(len(high)),    ParagraphStyle("mh", fontName="Helvetica-Bold", fontSize=22, alignment=TA_CENTER, textColor=RED)),
            Paragraph(str(len(med)),     ParagraphStyle("mm", fontName="Helvetica-Bold", fontSize=22, alignment=TA_CENTER, textColor=ORANGE)),
            Paragraph(str(len(low)),     ParagraphStyle("ml", fontName="Helvetica-Bold", fontSize=22, alignment=TA_CENTER, textColor=GREEN)),
            Paragraph(f"{score}/10",     ParagraphStyle("ms", fontName="Helvetica-Bold", fontSize=22, alignment=TA_CENTER, textColor=BLUE)),
        ],
        [
            Paragraph("Total Hazards",   styles["MetricLabel"]),
            Paragraph("HIGH",            styles["MetricLabel"]),
            Paragraph("MEDIUM",          styles["MetricLabel"]),
            Paragraph("LOW",             styles["MetricLabel"]),
            Paragraph("Report Quality",  styles["MetricLabel"]),
        ]
    ], colWidths=[34*mm]*5)
    mt.setStyle(TableStyle([
        ("BOX",           (0,0), (-1,-1), 0.5, HexColor("#C8D6E5")),
        ("INNERGRID",     (0,0), (-1,-1), 0.5, HexColor("#C8D6E5")),
        ("BACKGROUND",    (0,0), (-1,-1), LGRAY),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    story.append(mt)
    story.append(Spacer(1, 5*mm))

    # ── URGENT ALERT ──
    if high:
        at = Table([
            [Paragraph("STOP WORK IMMEDIATELY", styles["AlertTitle"])],
            [Paragraph(f"{len(high)} HIGH severity hazard(s) require immediate corrective action before work resumes.",
                ParagraphStyle("ab", fontName="Helvetica", fontSize=10, textColor=WHITE, alignment=TA_CENTER))],
        ], colWidths=[170*mm])
        at.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), RED),
            ("LEFTPADDING",   (0,0), (-1,-1), 12),
            ("RIGHTPADDING",  (0,0), (-1,-1), 12),
            ("TOPPADDING",    (0,0), (-1,-1), 6),
            ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ]))
        story.append(at)
        story.append(Spacer(1, 4*mm))

    # ── ANNOTATED IMAGE ──
    annotated = os.path.join(OUTPUT_DIR, "annotated_" + os.path.basename(image_path))
    if os.path.exists(annotated):
        story.append(section_bar("2D Hazard Visualization", styles))
        story.append(Spacer(1, 3*mm))
        story.append(RLImage(annotated, width=160*mm, height=90*mm))
        story.append(Spacer(1, 4*mm))

    # ── HAZARDS ──
    story.append(section_bar("Detected Hazards", styles))
    story.append(Spacer(1, 3*mm))

    for i, h in enumerate(hazards):
        sev   = h["severity"]
        color = {"HIGH": RED, "MEDIUM": ORANGE, "LOW": GREEN}.get(sev, GRAY)
        bg    = {"HIGH": HexColor("#FDECEA"), "MEDIUM": HexColor("#FEF3E2"), "LOW": HexColor("#E9F7EF")}.get(sev, LGRAY)

        rows = [
            [Paragraph(f"Hazard {i+1}  [{sev}]  Confidence: {h['confidence']}%",
                ParagraphStyle("ht", fontName="Helvetica-Bold", fontSize=10, textColor=color))],
            [Paragraph(safe_text(h["description_en"]), styles["Body"])],
            [Paragraph(f"Regulation: {safe_text(h.get('regulation', 'N/A'))}", styles["Body"])],
        ]
        if "classification" in h:
            rows.append([Paragraph(f"Hazard Type: {safe_text(h['classification'].get('hazard_type', 'N/A'))}", styles["Body"])])
        if h.get("immediate_action_required") or sev == "HIGH":
            rows.append([Paragraph("Immediate action required before resuming work.", 
                ParagraphStyle("ia", fontName="Helvetica-Bold", fontSize=9, textColor=RED))])

        card = Table(rows, colWidths=[165*mm])
        card.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), bg),
            ("BOX",           (0,0), (-1,-1), 1, color),
            ("LEFTPADDING",   (0,0), (-1,-1), 8),
            ("RIGHTPADDING",  (0,0), (-1,-1), 8),
            ("TOPPADDING",    (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]))
        story.append(card)
        story.append(Spacer(1, 3*mm))

    # ── SIMILAR CASES ──
    story.append(section_bar("Similar Past Incidents (KOSHA Database)", styles))
    story.append(Spacer(1, 3*mm))

    for i, case in enumerate(similar_cases):
        source = safe_text(case["source"])
        crows = [
            [Paragraph(f"Case {i+1}  |  Source: {source}",
                ParagraphStyle("ct", fontName="Helvetica-Bold", fontSize=9, textColor=BLUE))],
            [Paragraph(f"Source document: {source}", styles["Body"])],
            [Paragraph("Full case details available in the KOSHA accident database.", styles["Body"])],
        ]
        ct = Table(crows, colWidths=[165*mm])
        ct.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (-1,-1), LGRAY),
            ("BOX",           (0,0), (-1,-1), 0.5, HexColor("#C8D6E5")),
            ("LEFTPADDING",   (0,0), (-1,-1), 8),
            ("RIGHTPADDING",  (0,0), (-1,-1), 8),
            ("TOPPADDING",    (0,0), (-1,-1), 4),
            ("BOTTOMPADDING", (0,0), (-1,-1), 4),
        ]))
        story.append(ct)
        story.append(Spacer(1, 2*mm))

    # ── REQUIRED ACTIONS ──
    story.append(section_bar("Required Immediate Actions", styles))
    story.append(Spacer(1, 3*mm))
    actions = [
        "1. Halt all machinery operations until HIGH severity hazards are resolved.",
        "2. Ensure all workers wear required PPE before resuming work.",
        "3. Install machine guards on all exposed rotating parts.",
        "4. Clear work area of debris and scattered materials.",
        "5. Report findings to site manager within 1 hour.",
        "6. Schedule follow-up inspection after corrective actions are complete.",
    ]
    for action in actions:
        story.append(Paragraph(action, styles["Body"]))
    story.append(Spacer(1, 4*mm))

    # ── FOOTER ──
    story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor("#C8D6E5")))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(f"Construction Site Safety Inspector  |  Claude Vision + KOSHA RAG  |  {now.strftime('%Y-%m-%d %H:%M')}", styles["Footer"]))
    story.append(Paragraph("Muhammad Ali  |  Student ID: 2026311007  |  LLM-AE-AI  |  Kyung Hee University", styles["Footer"]))

    doc.build(story)
    print(f"PDF report saved: {output_path}")
    return output_path


def generate_weekly_pdf(report_text, report_count, alert_count):
    styles = get_styles()
    now = datetime.now()
    filename = f"weekly_summary_{now.strftime('%Y%m%d')}.pdf"
    output_path = os.path.join(OUTPUT_DIR, filename)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    doc = SimpleDocTemplate(output_path, pagesize=A4,
        rightMargin=15*mm, leftMargin=15*mm, topMargin=15*mm, bottomMargin=15*mm)
    story = []

    # ── HEADER ──
    hdata = [
        [Paragraph("WEEKLY SAFETY SUMMARY REPORT", styles["ReportTitle"])],
        [Paragraph(f"Week of: {now.strftime('%Y-%m-%d')}  |  Construction Site Safety Inspector", styles["ReportSub"])],
        [Paragraph("Powered by Claude Vision + KOSHA RAG Database", styles["ReportSub"])],
    ]
    ht = Table(hdata, colWidths=[170*mm])
    ht.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), NAVY),
        ("LEFTPADDING",   (0,0), (-1,-1), 15),
        ("RIGHTPADDING",  (0,0), (-1,-1), 15),
        ("TOPPADDING",    (0,0), (-1,-1), 8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 8),
    ]))
    story.append(ht)
    story.append(Spacer(1, 6*mm))

    # ── METRICS ──
    status_color = RED if alert_count > 0 else GREEN
    status_text  = "ACTION REQUIRED" if alert_count > 0 else "ALL CLEAR"

    wm = Table([
        [
            Paragraph(str(report_count), ParagraphStyle("wn", fontName="Helvetica-Bold", fontSize=28, alignment=TA_CENTER, textColor=NAVY)),
            Paragraph(str(alert_count),  ParagraphStyle("wa", fontName="Helvetica-Bold", fontSize=28, alignment=TA_CENTER, textColor=RED if alert_count > 0 else GREEN)),
            Paragraph(status_text,       ParagraphStyle("ws", fontName="Helvetica-Bold", fontSize=14, alignment=TA_CENTER, textColor=status_color)),
        ],
        [
            Paragraph("Inspections This Week", styles["MetricLabel"]),
            Paragraph("Urgent Alerts Fired",   styles["MetricLabel"]),
            Paragraph("Site Status",           styles["MetricLabel"]),
        ]
    ], colWidths=[56*mm, 56*mm, 58*mm])
    wm.setStyle(TableStyle([
        ("BOX",           (0,0), (-1,-1), 0.5, HexColor("#C8D6E5")),
        ("INNERGRID",     (0,0), (-1,-1), 0.5, HexColor("#C8D6E5")),
        ("BACKGROUND",    (0,0), (-1,-1), LGRAY),
        ("TOPPADDING",    (0,0), (-1,-1), 10),
        ("BOTTOMPADDING", (0,0), (-1,-1), 10),
        ("VALIGN",        (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(wm)
    story.append(Spacer(1, 6*mm))

    # ── DETAILS ──
    story.append(section_bar("Weekly Report Details", styles))
    story.append(Spacer(1, 3*mm))

    for line in report_text.split("\n"):
        line = line.strip()
        if not line or line.startswith("=") or line.startswith("-"):
            story.append(Spacer(1, 1*mm))
            continue
        safe = safe_text(line)
        if not safe:
            continue
        if any(line.startswith(k) for k in ["WEEKLY", "INSPECTION", "URGENT", "ACTION", "RECOMMENDATIONS", "Generated", "Powered"]):
            story.append(Paragraph(f"<b>{safe}</b>", styles["Body"]))
        else:
            story.append(Paragraph(safe, styles["Body"]))

    # ── FOOTER ──
    story.append(Spacer(1, 6*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=HexColor("#C8D6E5")))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(f"Construction Site Safety Inspector  |  Claude Vision + KOSHA RAG  |  {now.strftime('%Y-%m-%d')}", styles["Footer"]))
    story.append(Paragraph("Muhammad Ali  |  Student ID: 2026311007  |  LLM-AE-AI  |  Kyung Hee University", styles["Footer"]))

    doc.build(story)
    print(f"Weekly PDF saved: {output_path}")
    return output_path


if __name__ == "__main__":
    print("PDF Generator ready!")