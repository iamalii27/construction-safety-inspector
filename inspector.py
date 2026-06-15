import os
import json
import pickle
import base64
import anthropic
import voyageai
import fitz
import numpy as np
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
import io

load_dotenv()

INDEX_DIR = "data/index"
OUTPUT_DIR = "outputs"

# Initialize clients
claude = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
voyage = voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))

# Load RAG index
print("Loading RAG index...")
with open(os.path.join(INDEX_DIR, "chunks.json"), "r", encoding="utf-8") as f:
    chunks = json.load(f)
with open(os.path.join(INDEX_DIR, "bm25.pkl"), "rb") as f:
    bm25 = pickle.load(f)
with open(os.path.join(INDEX_DIR, "embeddings.pkl"), "rb") as f:
    embeddings = pickle.load(f)
print(f"Loaded {len(chunks)} chunks from index")

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def hybrid_search(query, top_k=5):
    """RRF hybrid search combining BM25 and VoyageAI"""
    bm25_scores = bm25.get_scores(query.split())
    bm25_ranked = np.argsort(bm25_scores)[::-1]

    query_embedding = voyage.embed([query], model="voyage-large-2").embeddings[0]
    semantic_scores = [cosine_similarity(query_embedding, emb) for emb in embeddings]
    semantic_ranked = np.argsort(semantic_scores)[::-1]

    rrf_scores = {}
    k = 60
    for rank, idx in enumerate(bm25_ranked[:50]):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)
    for rank, idx in enumerate(semantic_ranked[:50]):
        rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)

    top_indices = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    return [chunks[i] for i in top_indices]

def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")

def analyze_photo(image_path):
    print(f"\nAnalyzing photo: {image_path}")

    ext = image_path.lower().split(".")[-1]
    media_type = "image/jpeg" if ext in ["jpg", "jpeg"] else "image/png"

    image_data = encode_image(image_path)

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        system="""You are an expert Korean construction site safety inspector with deep knowledge of KOSHA regulations.

When analyzing construction site photos:
1. Identify all visible safety hazards
2. For each hazard provide:
   - Description in English and Korean
   - Severity: HIGH, MEDIUM, or LOW
   - Confidence score (0-100%)
   - Approximate location in image (top-left, top-right, center, bottom-left, bottom-right, top-center, bottom-center, center-left, center-right)
   - Relevant KOSHA regulation reference

Return your response in this exact JSON format:
{
  "hazards": [
    {
      "description_en": "English description",
      "description_ko": "Korean description",
      "severity": "HIGH",
      "confidence": 85,
      "location": "top-right",
      "regulation": "KOSHA Act Article 38"
    }
  ],
  "overall_risk": "HIGH",
  "site_safe": false
}

If no hazards found, return hazards as empty list and site_safe as true.""",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data
                        }
                    },
                    {
                        "type": "text",
                        "text": "Analyze this construction site photo for safety hazards. Return JSON only."
                    }
                ]
            }
        ]
    )

    result_text = response.content[0].text
    if "```json" in result_text:
        result_text = result_text.split("```json")[1].split("```")[0]
    elif "```" in result_text:
        result_text = result_text.split("```")[1].split("```")[0]

    return json.loads(result_text.strip())

def analyze_pdf(pdf_path):
    print(f"\nAnalyzing PDF: {pdf_path}")

    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1500,
        system="""You are an expert Korean construction safety analyst.

Extract key information from this incident report and return JSON:
{
  "accident_type": "type of accident",
  "accident_type_ko": "Korean type",
  "date": "date if found",
  "location": "location if found",
  "cause": "main cause in English",
  "cause_ko": "main cause in Korean",
  "injuries": "injury description",
  "hazard_description": "hazard description for RAG search",
  "severity": "HIGH/MEDIUM/LOW"
}""",
        messages=[
            {
                "role": "user",
                "content": f"Extract information from this incident report:\n\n{text[:3000]}"
            }
        ]
    )

    result_text = response.content[0].text
    if "```json" in result_text:
        result_text = result_text.split("```json")[1].split("```")[0]
    elif "```" in result_text:
        result_text = result_text.split("```")[1].split("```")[0]

    return json.loads(result_text.strip())

def classify_hazard(description, severity):
    """Tool Use: classify hazard type and regulation"""
    hazard_map = {
        "fall": {"type": "추락 (Fall)", "regulation": "KOSHA Act Article 38, 42"},
        "electrical": {"type": "감전 (Electrical)", "regulation": "KOSHA Act Article 301, 302"},
        "collapse": {"type": "붕괴 (Collapse)", "regulation": "KOSHA Act Article 52"},
        "fire": {"type": "화재 (Fire)", "regulation": "KOSHA Act Article 241"},
        "struck": {"type": "충돌 (Struck by)", "regulation": "KOSHA Act Article 14"},
        "caught": {"type": "끼임 (Caught in)", "regulation": "KOSHA Act Article 87"},
    }

    desc_lower = description.lower()
    for key, value in hazard_map.items():
        if key in desc_lower or any(word in desc_lower for word in [
            "scaffold", "fall", "drop", "height", "추락", "비계",
            "electric", "wire", "감전", "전기",
            "collapse", "wall", "붕괴",
            "fire", "화재", "burn",
            "hit", "struck", "충돌",
            "caught", "끼임"
        ]):
            return {
                "hazard_type": value["type"],
                "severity": severity,
                "regulation": value["regulation"],
                "immediate_action_required": severity == "HIGH"
            }

    return {
        "hazard_type": "기타 위험 (Other Hazard)",
        "severity": severity,
        "regulation": "KOSHA General Safety Standards",
        "immediate_action_required": severity == "HIGH"
    }

def draw_hazard_boxes(image_path, hazards):
    """Draw colored bounding boxes on image for 2D visualization"""
    img = Image.open(image_path)
    draw = ImageDraw.Draw(img)
    width, height = img.size

    location_map = {
        "top-left":     (int(width*0.02), int(height*0.02), int(width*0.45), int(height*0.45)),
        "top-right":    (int(width*0.55), int(height*0.02), int(width*0.98), int(height*0.45)),
        "center":       (int(width*0.25), int(height*0.25), int(width*0.75), int(height*0.75)),
        "bottom-left":  (int(width*0.02), int(height*0.55), int(width*0.45), int(height*0.98)),
        "bottom-right": (int(width*0.55), int(height*0.55), int(width*0.98), int(height*0.98)),
        "top-center":   (int(width*0.25), int(height*0.02), int(width*0.75), int(height*0.45)),
        "bottom-center":(int(width*0.25), int(height*0.55), int(width*0.75), int(height*0.98)),
        "center-left":  (int(width*0.02), int(height*0.25), int(width*0.45), int(height*0.75)),
        "center-right": (int(width*0.55), int(height*0.25), int(width*0.98), int(height*0.75)),
    }

    color_map = {
        "HIGH":   (255, 50,  50),
        "MEDIUM": (255, 165, 0),
        "LOW":    (50,  205, 50)
    }

    label_bg_map = {
        "HIGH":   (180, 0,   0),
        "MEDIUM": (180, 100, 0),
        "LOW":    (0,   140, 0)
    }

    for i, hazard in enumerate(hazards):
        location = hazard.get("location", "center").lower().replace(" ", "-")
        severity = hazard.get("severity", "MEDIUM")
        color = color_map.get(severity, (255, 165, 0))
        label_bg = label_bg_map.get(severity, (180, 100, 0))
        coords = location_map.get(location, location_map["center"])

        x1, y1, x2, y2 = coords

        for thickness in range(4):
            draw.rectangle(
                [x1+thickness, y1+thickness, x2-thickness, y2-thickness],
                outline=color
            )

        corner_len = min(30, (x2-x1)//6)
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
        for cx, cy in corners:
            dx = corner_len if cx == x1 else -corner_len
            dy = corner_len if cy == y1 else -corner_len
            draw.line([(cx, cy), (cx+dx, cy)], fill=color, width=4)
            draw.line([(cx, cy), (cx, cy+dy)], fill=color, width=4)

        short_desc = hazard['description_en'][:35]
        label = f" {i+1}. [{severity}] {short_desc}... "
        font_size = max(14, width // 60)

        label_h = font_size + 10
        draw.rectangle([x1, y1-label_h-2, x1+len(label)*font_size//2+10, y1], fill=label_bg)
        draw.text((x1+4, y1-label_h+2), label, fill=(255, 255, 255))

    legend_y = height - 60
    legend_items = [("HIGH", (180,0,0)), ("MEDIUM", (180,100,0)), ("LOW", (0,140,0))]
    draw.rectangle([0, legend_y-10, width, height], fill=(0,0,0))
    x_offset = 20
    for label, color in legend_items:
        draw.rectangle([x_offset, legend_y, x_offset+30, legend_y+30], fill=color)
        draw.text((x_offset+38, legend_y+5), label, fill=(255,255,255))
        x_offset += 160

    output_path = os.path.join(OUTPUT_DIR, "annotated_" + os.path.basename(image_path))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    img.save(output_path)
    print(f"Annotated image saved: {output_path}")
    return output_path

def generate_alert(hazards, image_path):
    """Generate urgent prevention alert when HIGH hazards are found"""
    high_hazards = [h for h in hazards if h["severity"] == "HIGH"]

    if not high_hazards:
        return None

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    alert_lines = []
    alert_lines.append("URGENT SAFETY ALERT / 긴급 안전 경고")
    alert_lines.append("=" * 50)
    alert_lines.append(f"Site / 현장: {os.path.basename(image_path)}")
    alert_lines.append(f"Time / 시간: {now}")
    alert_lines.append(f"HIGH severity hazards / 고위험 발견: {len(high_hazards)}")
    alert_lines.append("")
    alert_lines.append("STOP WORK IMMEDIATELY / 즉시 작업 중단")
    alert_lines.append("")
    alert_lines.append("Critical findings / 주요 발견사항:")
    for i, h in enumerate(high_hazards):
        alert_lines.append(f"  {i+1}. {h['description_en']}")
        alert_lines.append(f"     Korean: {h.get('description_ko', 'N/A')}")
        alert_lines.append(f"     Regulation: {h.get('regulation', 'N/A')}")

    alert_lines.append("")
    alert_lines.append("Required actions within 1 hour / 1시간 내 필요 조치:")
    alert_lines.append("  1. Halt all machinery operations / 모든 기계 작동 중단")
    alert_lines.append("  2. Enforce PPE policy before resuming / PPE 착용 후 재개")
    alert_lines.append("  3. Fix all HIGH severity hazards / 고위험 요소 즉시 시정")
    alert_lines.append("  4. Report to site manager / 현장 소장 보고")
    alert_lines.append("")
    alert_lines.append("Generated by: Construction Site Safety Inspector")
    alert_lines.append("Powered by: Claude Vision + KOSHA RAG Database")
    alert_lines.append("=" * 50)

    alert_text = "\n".join(alert_lines)

    alerts_dir = os.path.join(OUTPUT_DIR, "alerts")
    os.makedirs(alerts_dir, exist_ok=True)
    alert_filename = f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    alert_path = os.path.join(alerts_dir, alert_filename)
    with open(alert_path, "w", encoding="utf-8") as f:
        f.write(alert_text)

    print(f"\nURGENT ALERT GENERATED: {alert_path}")
    return {
        "text": alert_text,
        "path": alert_path,
        "high_count": len(high_hazards)
    }

def generate_report(hazards, similar_cases, input_type, source_name):
    """Generate bilingual safety report with citations"""
    hazard_text = json.dumps(hazards, ensure_ascii=False, indent=2)
    cases_text = "\n\n".join([
        f"Case {i+1} (Source: {c['source']}):\n{c['text'][:500]}"
        for i, c in enumerate(similar_cases)
    ])

    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=3000,
        system="""You are an expert Korean construction safety inspector generating official safety reports.

Generate a comprehensive bilingual (Korean and English) safety report. Include:
1. Executive Summary (English and Korean)
2. Detected Hazards with severity and confidence scores
3. Similar Past Incidents from KOSHA database (cite sources)
4. Prevention Recommendations (specific and actionable)
5. Required Immediate Actions
6. Overall Risk Assessment

Format the report professionally with clear sections.
Always cite the KOSHA source documents provided.""",
        messages=[
            {
                "role": "user",
                "content": f"""Generate a safety report for: {source_name}

DETECTED HAZARDS:
{hazard_text}

SIMILAR PAST INCIDENTS FROM KOSHA DATABASE:
{cases_text}

Create a professional bilingual safety report with prevention recommendations and cited sources."""
            }
        ]
    )

    return response.content[0].text

def evaluate_report(report):
    """LLM-as-Judge: evaluate report quality"""
    response = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[
            {
                "role": "user",
                "content": f"""Rate this safety report from 1-10 on these criteria:
1. Completeness (are all hazards addressed?)
2. Actionability (are recommendations specific?)
3. Citation quality (are sources properly cited?)
4. Bilingual quality (both languages present?)

Report to evaluate:
{report[:2000]}

Return JSON: {{"score": 8, "feedback": "brief feedback", "pass": true}}"""
            }
        ]
    )

    result = response.content[0].text
    if "```json" in result:
        result = result.split("```json")[1].split("```")[0]
    elif "```" in result:
        result = result.split("```")[1].split("```")[0]

    return json.loads(result.strip())

def inspect_photo(image_path):
    """Full pipeline for photo inspection"""
    print(f"\n{'='*60}")
    print(f"CONSTRUCTION SITE SAFETY INSPECTION")
    print(f"Input: {image_path}")
    print(f"{'='*60}")

    vision_result = analyze_photo(image_path)
    hazards = vision_result.get("hazards", [])

    if not hazards:
        print("No hazards detected. Site appears safe.")
        return None

    print(f"\nDetected {len(hazards)} hazard(s):")
    for h in hazards:
        print(f"  [{h['severity']}] {h['description_en']} (Confidence: {h['confidence']}%)")

    annotated_path = draw_hazard_boxes(image_path, hazards)

    for hazard in hazards:
        classification = classify_hazard(hazard["description_en"], hazard["severity"])
        hazard["classification"] = classification

    print("\nSearching KOSHA database for similar incidents...")
    search_query = " ".join([h["description_en"] for h in hazards])
    similar_cases = hybrid_search(search_query, top_k=3)
    print(f"Found {len(similar_cases)} similar past incidents")

    # Generate prevention alert for HIGH hazards
    alert = generate_alert(hazards, image_path)

    print("\nGenerating safety report...")
    report = generate_report(hazards, similar_cases, "photo", image_path)

    print("\nEvaluating report quality...")
    evaluation = evaluate_report(report)
    print(f"Report quality score: {evaluation['score']}/10")

    report_path = os.path.join(OUTPUT_DIR, "safety_report.txt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")

    return {
        "hazards": hazards,
        "similar_cases": similar_cases,
        "report": report,
        "evaluation": evaluation,
        "annotated_image": annotated_path,
        "alert": alert
    }

def inspect_pdf(pdf_path):
    """Full pipeline for PDF inspection"""
    print(f"\n{'='*60}")
    print(f"INCIDENT REPORT ANALYSIS")
    print(f"Input: {pdf_path}")
    print(f"{'='*60}")

    pdf_info = analyze_pdf(pdf_path)
    print(f"\nAccident type: {pdf_info.get('accident_type', 'Unknown')}")
    print(f"Cause: {pdf_info.get('cause', 'Unknown')}")

    print("\nSearching KOSHA database for similar incidents...")
    similar_cases = hybrid_search(pdf_info.get("hazard_description", ""), top_k=3)

    print("\nGenerating analysis report...")
    report = generate_report([pdf_info], similar_cases, "pdf", pdf_path)

    evaluation = evaluate_report(report)
    print(f"Report quality score: {evaluation['score']}/10")

    report_path = os.path.join(OUTPUT_DIR, "incident_analysis.txt")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")

    return {
        "incident_info": pdf_info,
        "similar_cases": similar_cases,
        "report": report,
        "evaluation": evaluation
    }

if __name__ == "__main__":
    print("Construction Site Safety Inspector")
    print("Test mode - checking system...")
    print(f"RAG index loaded: {len(chunks)} chunks ready")
    print("System ready!")