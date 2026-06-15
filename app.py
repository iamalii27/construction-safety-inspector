import streamlit as st
import os
from PIL import Image
from datetime import datetime

st.set_page_config(
    page_title="Construction Site Safety Inspector",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ Construction Site Safety Inspector")
st.markdown("### 건설현장 안전점검 시스템")
st.markdown("---")

@st.cache_resource
def load_inspector():
    from inspector import inspect_photo, inspect_pdf, chunks
    return inspect_photo, inspect_pdf, len(chunks)

@st.cache_resource
def load_yolo():
    from yolo_compare import run_yolo, get_yolo_limitations
    return run_yolo, get_yolo_limitations

@st.cache_resource
def load_pdf_generator():
    from pdf_generator import generate_safety_report_pdf, generate_weekly_pdf
    return generate_safety_report_pdf, generate_weekly_pdf

with st.spinner("Loading AI system and RAG index..."):
    inspect_photo, inspect_pdf, chunk_count = load_inspector()

st.success(f"System ready! RAG index loaded: {chunk_count} KOSHA accident cases")

if "photo_result" not in st.session_state:
    st.session_state.photo_result = None
if "pdf_result" not in st.session_state:
    st.session_state.pdf_result = None
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None
if "yolo_result" not in st.session_state:
    st.session_state.yolo_result = None
if "yolo_claude_result" not in st.session_state:
    st.session_state.yolo_claude_result = None
if "weekly_report" not in st.session_state:
    st.session_state.weekly_report = None
if "pdf_report_path" not in st.session_state:
    st.session_state.pdf_report_path = None
if "weekly_pdf_path" not in st.session_state:
    st.session_state.weekly_pdf_path = None

st.sidebar.title("About This System")
st.sidebar.markdown("""
**Construction Site Safety Inspector**

An LLM-powered system that:
- Detects hazards in site photos
- Analyzes incident PDF reports
- Retrieves similar KOSHA cases
- Generates bilingual PDF reports
- Sends urgent prevention alerts
- Compares Claude vs YOLO detection
- Generates weekly safety summaries

**Technologies:**
- Claude Vision (W6)
- RAG Pipeline (W5)
- Tool Use (W4)
- Citations (W6)
- LLM-as-Judge (W3)
- MCP Server (W7)
- YOLO v11 Comparison
""")
st.sidebar.markdown("---")
st.sidebar.markdown("**Developer:** Muhammad Ali")
st.sidebar.markdown("**Student ID:** 2026311007")
st.sidebar.markdown("**Course:** LLM-AE-AI")
st.sidebar.markdown("**University:** Kyung Hee University")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📸 Photo Inspection",
    "📄 PDF Analysis",
    "📊 Batch Processing",
    "🔬 YOLO vs Claude",
    "📅 Weekly Summary"
])

# ── TAB 1: Photo Inspection ──
with tab1:
    st.header("Construction Site Photo Inspection")
    st.markdown("Upload a construction site photo to detect safety hazards")

    uploaded_photo = st.file_uploader(
        "Upload site photo",
        type=["jpg", "jpeg", "png"],
        key="photo_uploader"
    )

    if uploaded_photo:
        photo_path = f"temp_{uploaded_photo.name}"
        with open(photo_path, "wb") as f:
            f.write(uploaded_photo.getbuffer())

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original Photo")
            st.image(uploaded_photo, use_container_width=True)

        if st.button("Analyze Photo for Hazards", type="primary", key="analyze_photo"):
            with st.spinner("Claude Vision is analyzing the photo..."):
                st.session_state.photo_result = inspect_photo(photo_path)
                st.session_state.pdf_report_path = None

        if st.session_state.photo_result:
            result = st.session_state.photo_result
            hazards = result["hazards"]
            report = result["report"]
            evaluation = result["evaluation"]
            annotated = result["annotated_image"]

            with col2:
                st.subheader("Annotated Photo")
                if os.path.exists(annotated):
                    st.image(annotated, use_container_width=True)

            st.markdown("---")

            # Prevention Alert
            if result.get("alert"):
                alert = result["alert"]
                st.error(f"URGENT SAFETY ALERT — {alert['high_count']} HIGH severity hazard(s) require immediate action!")
                with st.expander("View Full Alert / 전체 경고 보기", expanded=True):
                    st.code(alert["text"])
                st.download_button(
                    label="Download Alert (TXT)",
                    data=alert["text"],
                    file_name="safety_alert.txt",
                    mime="text/plain",
                    key="download_alert"
                )

            st.markdown("---")
            st.subheader("Detected Hazards")
            high = [h for h in hazards if h["severity"] == "HIGH"]
            med  = [h for h in hazards if h["severity"] == "MEDIUM"]
            low  = [h for h in hazards if h["severity"] == "LOW"]

            col_h, col_m, col_l, col_t = st.columns(4)
            col_h.metric("HIGH", len(high))
            col_m.metric("MEDIUM", len(med))
            col_l.metric("LOW", len(low))
            col_t.metric("TOTAL", len(hazards))

            for hazard in hazards:
                with st.expander(f"[{hazard['severity']}] {hazard['description_en'][:60]}... (Confidence: {hazard['confidence']}%)"):
                    st.markdown(f"**English:** {hazard['description_en']}")
                    st.markdown(f"**Korean:** {hazard.get('description_ko', 'N/A')}")
                    st.markdown(f"**Regulation:** {hazard.get('regulation', 'N/A')}")
                    if "classification" in hazard:
                        st.markdown(f"**Type:** {hazard['classification']['hazard_type']}")

            st.markdown("---")
            st.subheader("Report Quality")
            score = evaluation.get("score", 0)
            st.progress(score / 10)
            st.markdown(f"**Score: {score}/10** — {evaluation.get('feedback', '')}")

            st.markdown("---")
            st.subheader("Full Safety Report / 안전점검 보고서")
            st.markdown(report)

            st.markdown("---")
            st.subheader("Download Report")

            col_dl1, col_dl2 = st.columns(2)

            with col_dl1:
                st.download_button(
                    label="Download Report (TXT)",
                    data=report,
                    file_name="safety_report.txt",
                    mime="text/plain",
                    key="download_report_txt"
                )

            with col_dl2:
                if st.button("Generate PDF Report", key="gen_pdf"):
                    with st.spinner("Generating professional PDF report..."):
                        generate_safety_report_pdf, _ = load_pdf_generator()
                        st.session_state.pdf_report_path = generate_safety_report_pdf(
                            hazards,
                            result["similar_cases"],
                            report,
                            photo_path,
                            evaluation
                        )

                if st.session_state.pdf_report_path and os.path.exists(st.session_state.pdf_report_path):
                    with open(st.session_state.pdf_report_path, "rb") as f:
                        st.download_button(
                            label="Download PDF Report",
                            data=f.read(),
                            file_name=os.path.basename(st.session_state.pdf_report_path),
                            mime="application/pdf",
                            key="download_pdf"
                        )

# ── TAB 2: PDF Analysis ──
with tab2:
    st.header("Incident Report PDF Analysis")
    st.markdown("Upload a construction incident PDF report for analysis")

    uploaded_pdf = st.file_uploader(
        "Upload incident PDF",
        type=["pdf"],
        key="pdf_uploader"
    )

    if uploaded_pdf:
        pdf_path = f"temp_{uploaded_pdf.name}"
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.getbuffer())

        st.info(f"PDF uploaded: {uploaded_pdf.name}")

        if st.button("Analyze Incident Report", type="primary", key="analyze_pdf"):
            with st.spinner("Analyzing incident report..."):
                st.session_state.pdf_result = inspect_pdf(pdf_path)

        if st.session_state.pdf_result:
            result = st.session_state.pdf_result
            incident = result["incident_info"]
            report = result["report"]
            evaluation = result["evaluation"]

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Incident Summary")
                st.markdown(f"**Type:** {incident.get('accident_type', 'N/A')}")
                st.markdown(f"**Korean:** {incident.get('accident_type_ko', 'N/A')}")
                st.markdown(f"**Cause:** {incident.get('cause', 'N/A')}")
                st.markdown(f"**Severity:** {incident.get('severity', 'N/A')}")

            with col2:
                st.subheader("Report Quality")
                score = evaluation.get("score", 0)
                st.progress(score / 10)
                st.markdown(f"**Score: {score}/10**")

            st.markdown("---")
            st.subheader("Full Analysis Report / 분석 보고서")
            st.markdown(report)

            st.download_button(
                label="Download Analysis (TXT)",
                data=report,
                file_name="incident_analysis.txt",
                mime="text/plain",
                key="download_pdf_report"
            )

# ── TAB 3: Batch Processing ──
with tab3:
    st.header("Batch Photo Processing")
    st.markdown("Upload multiple photos at once for batch inspection")

    uploaded_files = st.file_uploader(
        "Upload multiple site photos",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader"
    )

    if uploaded_files:
        st.info(f"{len(uploaded_files)} photos uploaded")

        cols = st.columns(min(len(uploaded_files), 3))
        for i, f in enumerate(uploaded_files):
            with cols[i % 3]:
                st.image(f, caption=f.name, use_container_width=True)

        if st.button("Analyze All Photos", type="primary", key="batch_analyze"):
            all_results = []
            total_hazards = 0
            total_high = 0
            progress = st.progress(0)
            status = st.empty()

            for i, uploaded in enumerate(uploaded_files):
                status.text(f"Analyzing {uploaded.name}...")
                path = f"temp_batch_{uploaded.name}"
                with open(path, "wb") as f:
                    f.write(uploaded.getbuffer())

                result = inspect_photo(path)
                if result:
                    high_count = len([h for h in result["hazards"] if h["severity"] == "HIGH"])
                    all_results.append({
                        "file": uploaded.name,
                        "hazards": len(result["hazards"]),
                        "high": high_count,
                        "risk": result["hazards"][0]["severity"] if result["hazards"] else "NONE",
                        "alert": result.get("alert")
                    })
                    total_hazards += len(result["hazards"])
                    total_high += high_count

                if os.path.exists(path):
                    os.remove(path)

                progress.progress((i + 1) / len(uploaded_files))

            st.session_state.batch_results = {
                "results": all_results,
                "total": total_hazards,
                "total_high": total_high,
                "count": len(uploaded_files)
            }
            status.text("Batch analysis complete!")

        if st.session_state.batch_results:
            batch = st.session_state.batch_results
            st.markdown("---")
            st.subheader("Batch Summary / 일괄 점검 요약")

            col1, col2, col3 = st.columns(3)
            col1.metric("Photos Analyzed", batch["count"])
            col2.metric("Total Hazards", batch["total"])
            col3.metric("HIGH Severity", batch["total_high"])

            for r in batch["results"]:
                if r["high"] > 0:
                    st.error(f"**{r['file']}**: {r['hazards']} hazards ({r['high']} HIGH) — IMMEDIATE ACTION REQUIRED")
                else:
                    st.warning(f"**{r['file']}**: {r['hazards']} hazards — Review recommended")

# ── TAB 4: YOLO vs Claude ──
with tab4:
    st.header("YOLO v11 vs Claude Vision Comparison")
    st.markdown("Upload a photo to see the difference between YOLO and Claude")
    st.info("This comparison directly addresses: **Why Claude instead of YOLO?**")

    uploaded_compare = st.file_uploader(
        "Upload construction site photo for comparison",
        type=["jpg", "jpeg", "png"],
        key="compare_uploader"
    )

    if uploaded_compare:
        compare_path = f"temp_compare_{uploaded_compare.name}"
        with open(compare_path, "wb") as f:
            f.write(uploaded_compare.getbuffer())

        st.subheader("Original Photo")
        st.image(uploaded_compare, use_container_width=True)

        if st.button("Run Both Systems", type="primary", key="run_comparison"):
            run_yolo, get_yolo_limitations = load_yolo()
            col1, col2 = st.columns(2)
            with col1:
                with st.spinner("Running YOLO v11..."):
                    st.session_state.yolo_result = run_yolo(compare_path)
            with col2:
                with st.spinner("Running Claude Vision..."):
                    st.session_state.yolo_claude_result = inspect_photo(compare_path)

        if st.session_state.yolo_result and st.session_state.yolo_claude_result:
            yolo = st.session_state.yolo_result
            claude_result = st.session_state.yolo_claude_result

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("YOLO v11 Detection")
                if os.path.exists(yolo["annotated_image"]):
                    st.image(yolo["annotated_image"], use_container_width=True)
                st.markdown("**Detections:**")
                for d in yolo["detections"]:
                    st.markdown(f"- {d['label']} ({d['confidence']}%)")
                st.error(f"Total: {yolo['total']} generic object(s) detected")
                st.markdown("**What YOLO cannot do:**")
                run_yolo, get_yolo_limitations = load_yolo()
                for lim in get_yolo_limitations():
                    st.markdown(f"❌ {lim}")

            with col2:
                st.subheader("Claude Vision Detection")
                if os.path.exists(claude_result["annotated_image"]):
                    st.image(claude_result["annotated_image"], use_container_width=True)
                st.markdown("**Hazards Detected:**")
                for h in claude_result["hazards"]:
                    st.markdown(f"- [{h['severity']}] {h['description_en'][:50]}... ({h['confidence']}%)")
                st.success(f"Total: {len(claude_result['hazards'])} specific safety hazard(s) with full report")
                st.markdown("**What Claude can do:**")
                for cap in [
                    "Identifies specific safety violations with context",
                    "Searches KOSHA historical accident database",
                    "Generates bilingual Korean and English PDF reports",
                    "Cites specific regulation codes",
                    "Provides prevention recommendations",
                    "Fires urgent alerts for HIGH severity hazards",
                    "Assesses overall site risk level",
                    "No training data required",
                    "Reads and analyzes PDF incident reports",
                    "Works via MCP server in Claude Desktop",
                ]:
                    st.markdown(f"✅ {cap}")

            st.markdown("---")
            st.success("Claude Vision provides 10x more actionable safety intelligence than YOLO. YOLO detects objects. Claude prevents accidents.")

            st.markdown("---")
            st.subheader("Full Claude Safety Report")
            st.markdown(claude_result["report"])

            st.download_button(
                label="Download Claude Report (TXT)",
                data=claude_result["report"],
                file_name="comparison_safety_report.txt",
                mime="text/plain",
                key="download_compare_report"
            )

# ── TAB 5: Weekly Summary ──
with tab5:
    st.header("Weekly Safety Summary Report")
    st.markdown("Generate a summary of all safety inspections from this week")
    st.info("This feature demonstrates continuous site monitoring and accident prevention through trend analysis.")

    if st.button("Generate Weekly Summary", type="primary", key="weekly_summary"):
        reports_dir = "outputs"
        alerts_dir = os.path.join("outputs", "alerts")

        report_files = []
        if os.path.exists(reports_dir):
            report_files = [f for f in os.listdir(reports_dir) if f.endswith(".txt") and not f.startswith("weekly")]

        alert_files = []
        if os.path.exists(alerts_dir):
            alert_files = [f for f in os.listdir(alerts_dir) if f.endswith(".txt")]

        now = datetime.now().strftime("%Y-%m-%d")

        summary_lines = []
        summary_lines.append("WEEKLY SAFETY SUMMARY REPORT")
        summary_lines.append("주간 안전 요약 보고서")
        summary_lines.append("=" * 50)
        summary_lines.append(f"Week of: {now}")
        summary_lines.append(f"System: Construction Site Safety Inspector")
        summary_lines.append("")
        summary_lines.append("INSPECTION STATISTICS / 점검 통계")
        summary_lines.append("-" * 30)
        summary_lines.append(f"Total reports generated: {len(report_files)}")
        summary_lines.append(f"Total urgent alerts fired: {len(alert_files)}")
        summary_lines.append("")

        if alert_files:
            summary_lines.append("URGENT ALERTS THIS WEEK / 이번 주 긴급 경고")
            summary_lines.append("-" * 30)
            for af in alert_files:
                summary_lines.append(f"  Alert: {af}")
            summary_lines.append("")
            summary_lines.append("ACTION REQUIRED: Review all alerts and confirm hazards resolved.")
            summary_lines.append("조치 필요: 모든 경고를 검토하고 위험 요소가 해결되었는지 확인하십시오.")
        else:
            summary_lines.append("No urgent alerts this week. / 이번 주 긴급 경고 없음.")

        summary_lines.append("")
        summary_lines.append("RECOMMENDATIONS / 권고사항")
        summary_lines.append("-" * 30)
        summary_lines.append("1. Continue daily photo inspections")
        summary_lines.append("2. Ensure all HIGH alerts are resolved within 24 hours")
        summary_lines.append("3. Share this report with site management")
        summary_lines.append("4. Schedule follow-up inspections for flagged areas")
        summary_lines.append("")
        summary_lines.append("Generated by: Construction Site Safety Inspector")
        summary_lines.append("Powered by: Claude Vision + KOSHA RAG Database")
        summary_lines.append("=" * 50)

        weekly_text = "\n".join(summary_lines)
        st.session_state.weekly_report = weekly_text
        st.session_state.weekly_pdf_path = None

        weekly_path = os.path.join("outputs", f"weekly_summary_{now}.txt")
        with open(weekly_path, "w", encoding="utf-8") as f:
            f.write(weekly_text)

    if st.session_state.weekly_report:
        st.markdown("---")
        st.subheader("Weekly Report Generated!")

        reports_dir = "outputs"
        alerts_dir = os.path.join("outputs", "alerts")
        report_count = len([f for f in os.listdir(reports_dir) if f.endswith(".txt") and not f.startswith("weekly")]) if os.path.exists(reports_dir) else 0
        alert_count = len(os.listdir(alerts_dir)) if os.path.exists(alerts_dir) else 0

        col1, col2, col3 = st.columns(3)
        col1.metric("Reports This Week", report_count)
        col2.metric("Urgent Alerts", alert_count)
        col3.metric("System Status", "ACTION REQUIRED" if alert_count > 0 else "ALL CLEAR")

        st.code(st.session_state.weekly_report)

        st.markdown("---")
        st.subheader("Download Weekly Report")
        col_w1, col_w2 = st.columns(2)

        with col_w1:
            st.download_button(
                label="Download Weekly Report (TXT)",
                data=st.session_state.weekly_report,
                file_name=f"weekly_summary_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                key="download_weekly_txt"
            )

        with col_w2:
            if st.button("Generate Weekly PDF", key="gen_weekly_pdf"):
                with st.spinner("Generating professional weekly PDF..."):
                    _, generate_weekly_pdf = load_pdf_generator()
                    st.session_state.weekly_pdf_path = generate_weekly_pdf(
                        st.session_state.weekly_report,
                        report_count,
                        alert_count
                    )

            if st.session_state.weekly_pdf_path and os.path.exists(st.session_state.weekly_pdf_path):
                with open(st.session_state.weekly_pdf_path, "rb") as f:
                    st.download_button(
                        label="Download Weekly PDF",
                        data=f.read(),
                        file_name=os.path.basename(st.session_state.weekly_pdf_path),
                        mime="application/pdf",
                        key="download_weekly_pdf"
                    )