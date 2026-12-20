import html
import io
import math
import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from services.live_verifier import verify_claim_end_to_end

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fake_news_model.joblib"
IST = timezone(timedelta(hours=5, minutes=30))

# Verified directly against rows in D:\truthlens_ai\data\raw\WELFake_Dataset.csv:
# 0 = Real / Genuine news, 1 = Fake / Sensational news
REAL_LABEL = 0
FAKE_LABEL = 1

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Eye of Truth (TruthLens AI) | Live Fact & Rumor Checker",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------- GLOBAL CSS (SENT VIA st.html) ----------------
CUSTOM_CSS = """
<style>
.stApp {
    background:
        radial-gradient(900px 420px at 12% -5%, rgba(56, 189, 248, 0.14), transparent 60%),
        radial-gradient(800px 420px at 88% 0%, rgba(139, 92, 246, 0.16), transparent 58%),
        linear-gradient(180deg, #070b14 0%, #050810 55%, #03050a 100%);
    color: #e2e8f0;
}

@keyframes blinkPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(1.45); }
}
@keyframes spinSlow {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
@keyframes spinReverse {
    from { transform: rotate(360deg); }
    to { transform: rotate(0deg); }
}
@keyframes radarWave {
    0% { r: 18; opacity: 0.85; }
    100% { r: 62; opacity: 0; }
}
@keyframes rumorFlow {
    0% { stroke-dashoffset: 40; }
    100% { stroke-dashoffset: 0; }
}
@keyframes floatNode {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}
@keyframes slideReveal {
    0% { opacity: 0; transform: translateY(14px); }
    100% { opacity: 1; transform: translateY(0); }
}

.eot-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 28px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.90), rgba(30, 27, 75, 0.72));
    border: 1px solid rgba(99, 102, 241, 0.36);
    border-radius: 22px;
    padding: 24px 30px;
    margin-bottom: 18px;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    animation: slideReveal 0.45s ease-out;
}
.eot-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.42);
    color: #6ee7b7;
    font-size: 0.75rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    letter-spacing: 0.6px;
    margin-bottom: 10px;
}
.eot-live-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    animation: blinkPulse 1.5s infinite ease-in-out;
}
.eot-title {
    font-size: 2.35rem;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8 0%, #818cf8 48%, #e879f9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 4px 0;
    letter-spacing: -0.6px;
    line-height: 1.12;
}
.eot-tamil-tag {
    color: #c4b5fd;
    font-size: 0.92rem;
    font-weight: 600;
    margin: 0 0 8px 0;
    letter-spacing: 0.2px;
}
.eot-subtitle {
    color: #94a3b8;
    font-size: 0.95rem;
    line-height: 1.55;
    max-width: 610px;
    margin: 0;
}

.orbit-cw {
    transform-origin: 120px 68px;
    animation: spinSlow 18s linear infinite;
}
.orbit-ccw {
    transform-origin: 120px 68px;
    animation: spinReverse 13s linear infinite;
}
.radar-ring-1 { animation: radarWave 2.6s infinite ease-out; }
.radar-ring-2 { animation: radarWave 2.6s 1.3s infinite ease-out; }
.rumor-line {
    stroke-dasharray: 5 5;
    animation: rumorFlow 1.7s linear infinite;
}
.node-float { animation: floatNode 2.8s ease-in-out infinite; }

.verdict-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    border-radius: 22px;
    padding: 24px 28px;
    margin: 8px 0 18px 0;
    border-left: 6px solid;
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.42);
    animation: slideReveal 0.45s ease-out;
}
.verdict-real {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(6, 78, 59, 0.26));
    border-color: #10b981;
    border-top: 1px solid rgba(16, 185, 129, 0.35);
    border-right: 1px solid rgba(16, 185, 129, 0.35);
    border-bottom: 1px solid rgba(16, 185, 129, 0.35);
}
.verdict-fake {
    background: linear-gradient(135deg, rgba(239, 68, 68, 0.16), rgba(127, 29, 29, 0.26));
    border-color: #ef4444;
    border-top: 1px solid rgba(239, 68, 68, 0.35);
    border-right: 1px solid rgba(239, 68, 68, 0.35);
    border-bottom: 1px solid rgba(239, 68, 68, 0.35);
}
.verdict-unverified {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(120, 53, 15, 0.26));
    border-color: #f59e0b;
    border-top: 1px solid rgba(245, 158, 11, 0.35);
    border-right: 1px solid rgba(245, 158, 11, 0.35);
    border-bottom: 1px solid rgba(245, 158, 11, 0.35);
}
.verdict-eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    opacity: 0.85;
    margin-bottom: 4px;
}
.verdict-headline {
    font-size: 1.78rem;
    font-weight: 800;
    margin: 0 0 10px 0;
    letter-spacing: -0.3px;
}
.verdict-body {
    font-size: 1.03rem;
    line-height: 1.62;
    color: #f1f5f9;
    margin: 0 0 12px 0;
    max-width: 780px;
}
.verdict-claim-box {
    font-size: 0.84rem;
    color: #cbd5e1;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 8px 12px;
    display: inline-block;
}

.news-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 15px;
    padding: 15px 17px;
    margin-bottom: 10px;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    animation: slideReveal 0.4s ease-out;
}
.news-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
}
.news-card-title {
    display: block;
    font-weight: 650;
    color: #38bdf8;
    text-decoration: none;
    font-size: 0.96rem;
    line-height: 1.42;
    margin-bottom: 7px;
}
.news-card-title:hover {
    color: #7dd3fc;
    text-decoration: underline;
}
.news-card-meta {
    font-size: 0.79rem;
    color: #94a3b8;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}
.ed-tag {
    display: inline-block;
    font-size: 0.69rem;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    letter-spacing: 0.4px;
}
.ed-en {
    background: rgba(56, 189, 248, 0.18);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
}
.ed-ta {
    background: rgba(168, 85, 247, 0.20);
    color: #d8b4fe;
    border: 1px solid rgba(168, 85, 247, 0.38);
}
.rel-track {
    width: 100%;
    height: 5px;
    background: rgba(51, 65, 85, 0.7);
    border-radius: 999px;
    margin-top: 10px;
    overflow: hidden;
}
.rel-fill {
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    border-radius: 999px;
}

.signal-pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    margin: 4px 6px 4px 0;
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #e2e8f0;
}
.signal-warn {
    background: rgba(239, 68, 68, 0.18);
    border-color: rgba(239, 68, 68, 0.45);
    color: #fca5a5;
}
.signal-ok {
    background: rgba(16, 185, 129, 0.18);
    border-color: rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #6366f1, #8b5cf6);
    border: none;
    border-radius: 12px;
    font-weight: 700;
    box-shadow: 0 8px 22px rgba(99, 102, 241, 0.38);
    transition: transform 0.18s ease, filter 0.18s ease;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    filter: brightness(1.08);
}

@media (max-width: 760px) {
    .eot-hero, .verdict-hero {
        flex-direction: column;
        align-items: flex-start;
        padding: 18px 20px;
    }
    .eot-title { font-size: 1.85rem; }
    .verdict-headline { font-size: 1.4rem; }
}
</style>
"""
st.html(CUSTOM_CSS)

# ---------------- SESSION STATE ----------------
DEFAULTS: dict[str, Any] = {
    "input_text": "",
    "history": [],
    "last_shared_payload": "",
    "view": "scanner",
    "active_result": None,
    "open_verdict_popup": False,
    "open_forensic_drawer": False,
    "scan_counter": 0,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------- HELPERS ----------------
@st.cache_resource
def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def predict_probabilities(model, text: str) -> tuple[float, float]:
    """Maps probabilities safely using model.classes_ instead of fixed indices."""
    probs = model.predict_proba([text])[0]
    prob_map = dict(zip(model.classes_, probs))
    return float(prob_map.get(REAL_LABEL, 0.0)), float(prob_map.get(FAKE_LABEL, 0.0))


def extract_text_from_file(uploaded_file) -> str:
    file_name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if file_name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore")
    if file_name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
        return "\n".join(
            df.astype(str).apply(lambda row: " | ".join(row.values), axis=1).tolist()
        )
    if file_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    raise ValueError("Unsupported format. Please upload a .txt, .csv, or .pdf file.")


def analyze_linguistic_signals(text: str) -> dict[str, Any]:
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    exclamations = text.count("!")
    questions = text.count("?")
    caps_words = [w for w in words if len(w) >= 3 and w.isupper()]
    caps_ratio = (len(caps_words) / word_count * 100) if word_count > 0 else 0.0

    trigger_terms = [
        "urgent", "forward", "shocking", "breaking", "100% confirmed",
        "guaranteed", "miracle", "before deleted", "share immediately",
        "secret trick", "click link", "viral", "alert",
    ]
    lower_text = text.lower()
    found_triggers = [term for term in trigger_terms if term in lower_text]

    return {
        "word_count": word_count,
        "exclamations": exclamations,
        "questions": questions,
        "caps_ratio": caps_ratio,
        "triggers": found_triggers,
    }


def safe_href(url: str) -> str:
    clean = str(url or "").strip()
    if clean.startswith(("https://", "http://")):
        return html.escape(clean, quote=True)
    return "#"


def verdict_theme(verdict: str) -> dict[str, str]:
    v = str(verdict or "UNVERIFIED").upper()
    if v == "REAL":
        return {
            "css": "verdict-real",
            "title": "REAL NEWS · CONFIRMED",
            "badge_color": "green",
            "accent": "#10b981",
            "glow": "rgba(16,185,129,0.5)",
            "icon": "✅",
            "short": "REAL",
        }
    if v == "FAKE":
        return {
            "css": "verdict-fake",
            "title": "FAKE / RUMOR DETECTED",
            "badge_color": "red",
            "accent": "#ef4444",
            "glow": "rgba(239,68,68,0.5)",
            "icon": "🚨",
            "short": "FAKE",
        }
    return {
        "css": "verdict-unverified",
        "title": "UNVERIFIED · CAUTION",
        "badge_color": "orange",
        "accent": "#f59e0b",
        "glow": "rgba(245,158,11,0.5)",
        "icon": "⚠️",
        "short": "UNVERIFIED",
    }


def build_confidence_ring_svg(confidence: str, verdict: str, anim_id: str) -> str:
    theme = verdict_theme(verdict)
    conf_key = str(confidence or "Low").strip().lower()
    pct = 90 if conf_key == "high" else (62 if conf_key == "medium" else 34)
    radius = 50
    circumference = 2 * math.pi * radius
    target_offset = circumference * (1 - pct / 100.0)
    label_txt = html.escape(conf_key.upper() if conf_key else "LOW")
    safe_anim = re.sub(r"[^a-zA-Z0-9_]", "", anim_id)

    return f"""
<div style="flex-shrink:0; text-align:center;">
<style>
@keyframes ringSweep_{safe_anim} {{
    from {{ stroke-dashoffset: {circumference:.2f}; }}
    to {{ stroke-dashoffset: {target_offset:.2f}; }}
}}
.ring-anim-{safe_anim} {{
    animation: ringSweep_{safe_anim} 1.05s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}}
</style>
<svg width="136" height="136" viewBox="0 0 136 136" xmlns="http://www.w3.org/2000/svg">
<circle cx="68" cy="68" r="{radius}" fill="rgba(15,23,42,0.72)" stroke="rgba(148,163,184,0.22)" stroke-width="10" />
<circle cx="68" cy="68" r="{radius}" fill="none" stroke="{theme['accent']}" stroke-width="10" stroke-linecap="round"
stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{target_offset:.2f}"
transform="rotate(-90 68 68)" class="ring-anim-{safe_anim}" />
<text x="68" y="65" text-anchor="middle" fill="#f8fafc" font-size="18" font-weight="800" font-family="sans-serif">{label_txt}</text>
<text x="68" y="83" text-anchor="middle" fill="#94a3b8" font-size="9.5" font-weight="700" letter-spacing="1.2" font-family="sans-serif">CONFIDENCE</text>
</svg>
</div>
"""


def build_hero_html(compact: bool = False) -> str:
    if compact:
        return """
<div class="eot-hero" style="padding:14px 22px; margin-bottom:14px;">
<div>
<div class="eot-badge"><span class="eot-live-dot"></span> EYE OF TRUTH · INTELLIGENCE REPORT</div>
<div class="eot-title" style="font-size:1.55rem;">Eye of Truth <span style="font-size:1rem; font-weight:600; opacity:0.85;">· மெய்க்கண்</span></div>
</div>
<div style="color:#94a3b8; font-size:0.82rem;">TruthLens AI &nbsp;·&nbsp; Live EN + TA Evidence &nbsp;·&nbsp; ML Style Engine</div>
</div>
"""
    return """
<div class="eot-hero">
<div>
<div class="eot-badge"><span class="eot-live-dot"></span> REAL-TIME RUMOR INTERCEPTOR ACTIVE</div>
<div class="eot-title">Eye of Truth</div>
<div class="eot-tamil-tag">மெய்க்கண் · TruthLens AI — “எப்பொருள் யார்யார்வாய்க் கேட்பினும் அப்பொருள் மெய்ப்பொருள் காண்ப தறிவு”</div>
<p class="eot-subtitle">Paste any WhatsApp forward, breaking claim in English, Tamil, or Tanglish, or upload a document (.txt, .csv, .pdf) to launch a full-screen verification report backed by live news feeds and ML style telemetry.</p>
</div>
<div style="flex-shrink:0;">
<svg width="240" height="136" viewBox="0 0 240 136" xmlns="http://www.w3.org/2000/svg">
<line x1="24" y1="30" x2="120" y2="68" stroke="#f87171" stroke-width="1.8" class="rumor-line" />
<line x1="30" y1="108" x2="120" y2="68" stroke="#fbbf24" stroke-width="1.8" class="rumor-line" />
<line x1="216" y1="28" x2="120" y2="68" stroke="#38bdf8" stroke-width="1.8" class="rumor-line" />
<line x1="208" y1="108" x2="120" y2="68" stroke="#34d399" stroke-width="1.8" class="rumor-line" />
<g class="node-float">
<circle cx="24" cy="30" r="7" fill="#ef4444" opacity="0.9" />
<circle cx="30" cy="108" r="6.5" fill="#f59e0b" opacity="0.9" />
<circle cx="216" cy="28" r="7" fill="#38bdf8" opacity="0.9" />
<circle cx="208" cy="108" r="6.5" fill="#10b981" opacity="0.9" />
</g>
<circle cx="120" cy="68" r="18" fill="none" stroke="#818cf8" stroke-width="1.8" class="radar-ring-1" />
<circle cx="120" cy="68" r="18" fill="none" stroke="#38bdf8" stroke-width="1.8" class="radar-ring-2" />
<circle cx="120" cy="68" r="46" fill="none" stroke="rgba(129,140,248,0.45)" stroke-width="1.4" stroke-dasharray="6 8" class="orbit-cw" />
<circle cx="120" cy="68" r="35" fill="none" stroke="rgba(56,189,248,0.5)" stroke-width="1.4" stroke-dasharray="4 6" class="orbit-ccw" />
<path d="M 86 68 Q 120 42 154 68 Q 120 94 86 68 Z" fill="rgba(30,27,75,0.92)" stroke="#818cf8" stroke-width="2.2" />
<circle cx="120" cy="68" r="13" fill="#0f172a" stroke="#38bdf8" stroke-width="2" />
<circle cx="120" cy="68" r="5.5" fill="#e879f9" />
<circle cx="123" cy="65" r="2" fill="#f8fafc" />
</svg>
</div>
</div>
"""


def build_report_txt(res: dict[str, Any]) -> str:
    rag = res["rag_result"]
    lines = [
        "EYE OF TRUTH (TRUTHLENS AI) — VERIFICATION REPORT",
        "=" * 52,
        f"Timestamp (IST): {res['timestamp_full']}",
        f"Verdict:         {rag['verdict']} ({rag['confidence']} confidence)",
        f"Language:        {rag.get('detected_language', 'Unknown')}",
        f"Source Input:    {res['source_summary']}",
        "",
        "UNDERSTOOD CLAIM:",
        rag.get("understood_claim", ""),
        "",
        "EXPLANATION:",
        rag.get("simple_explanation", ""),
        "",
        f"SEARCH QUERY USED: {rag.get('query_used', '')}",
        f"ML STYLE SCORE: Genuine {res['genuine_prob'] * 100:.1f}% | Fake/Sensational {res['fake_prob'] * 100:.1f}%",
        "",
        "LIVE NEWS EVIDENCE:",
    ]
    for idx, art in enumerate(rag.get("articles", []), start=1):
        lines.append(
            f"{idx}. [{art.get('edition', 'EN')}] {art.get('title', '')} "
            f"({art.get('source', '')} | {art.get('published', '')})\n   {art.get('link', '')}"
        )
    if not rag.get("articles"):
        lines.append("No matching live news headlines retrieved.")
    return "\n".join(lines)


def build_style_donut_chart(genuine_prob: float, fake_prob: float) -> alt.Chart:
    g_pct = round(genuine_prob * 100, 1)
    f_pct = round(fake_prob * 100, 1)
    df = pd.DataFrame(
        {
            "Category": ["Genuine Style", "Fake / Sensational Style"],
            "Score": [g_pct, f_pct],
        }
    )
    arc = (
        alt.Chart(df)
        .mark_arc(innerRadius=58, outerRadius=96, cornerRadius=6, padAngle=0.03)
        .encode(
            theta=alt.Theta("Score:Q"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=["Genuine Style", "Fake / Sensational Style"],
                    range=["#10b981", "#ef4444"],
                ),
                legend=alt.Legend(
                    orient="bottom",
                    title=None,
                    labelColor="#cbd5e1",
                    labelFontSize=12,
                ),
            ),
            tooltip=[
                alt.Tooltip("Category:N"),
                alt.Tooltip("Score:Q", title="Probability (%)", format=".1f"),
            ],
        )
    )
    center_label = (
        alt.Chart(pd.DataFrame({"label": [f"{g_pct:.0f}%"]}))
        .mark_text(fontSize=24, fontWeight="bold", color="#f8fafc", dy=-6)
        .encode(text="label:N")
    )
    center_sub = (
        alt.Chart(pd.DataFrame({"sub": ["Genuine Style"]}))
        .mark_text(fontSize=10.5, color="#94a3b8", dy=15)
        .encode(text="sub:N")
    )
    return (
        (arc + center_label + center_sub)
        .properties(height=270)
        .configure_view(stroke=None)
        .configure(background="transparent")
    )


def build_signals_bar_chart(signals: dict[str, Any]) -> alt.Chart:
    df = pd.DataFrame(
        {
            "Signal": [
                "ALL-CAPS Ratio (%)",
                "Exclamation Intensity",
                "Urgency Trigger Score",
                "Question Marks",
            ],
            "Intensity": [
                min(100.0, round(signals["caps_ratio"], 1)),
                min(100.0, signals["exclamations"] * 20.0),
                min(100.0, len(signals["triggers"]) * 25.0),
                min(100.0, signals["questions"] * 20.0),
            ],
        }
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, height=24)
        .encode(
            x=alt.X(
                "Intensity:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Normalized Signal Level (0–100)",
                axis=alt.Axis(labelColor="#94a3b8", titleColor="#94a3b8", gridColor="rgba(148,163,184,0.12)"),
            ),
            y=alt.Y(
                "Signal:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelColor="#e2e8f0", labelLimit=180),
            ),
            color=alt.condition(
                alt.datum.Intensity >= 40,
                alt.value("#f43f5e"),
                alt.value("#38bdf8"),
            ),
            tooltip=["Signal:N", alt.Tooltip("Intensity:Q", format=".1f")],
        )
        .properties(height=250)
        .configure_view(stroke=None)
        .configure(background="transparent")
    )
    return bars


# ---------------- DIALOGS (FLOATING POPUP + RIGHT-SIDE DRAWER) ----------------
@st.dialog("Instant Verification Verdict", width="large", position="center", icon=":material/fact_check:")
def show_verdict_modal(res: dict[str, Any]) -> None:
    rag = res["rag_result"]
    theme = verdict_theme(rag["verdict"])
    ring_html = build_confidence_ring_svg(rag["confidence"], rag["verdict"], f"modal_{res['id']}")

    st.html(
        f"""
<div class="verdict-hero {theme['css']}" style="margin-top:0;">
<div>
<div class="verdict-eyebrow">{theme['icon']} &nbsp;EYE OF TRUTH VERDICT SEAL</div>
<div class="verdict-headline">{html.escape(theme['title'])}</div>
<p class="verdict-body">{html.escape(rag.get('simple_explanation', ''))}</p>
<div class="verdict-claim-box"><strong>Claim:</strong> {html.escape(rag.get('understood_claim', '')[:220])}</div>
</div>
{ring_html}
</div>
"""
    )

    articles = rag.get("articles", [])
    if articles:
        st.caption("Top Matching Live Headlines:")
        for art in articles[:2]:
            ed = html.escape(art.get("edition", "EN"))
            ed_cls = "ed-ta" if ed == "TA" else "ed-en"
            st.html(
                f"""
<div class="news-card" style="padding:11px 14px;">
<a class="news-card-title" style="font-size:0.9rem; margin-bottom:4px;" href="{safe_href(art.get('link', ''))}" target="_blank" rel="noopener noreferrer">{html.escape(art.get('title', ''))}</a>
<div class="news-card-meta">
<span class="ed-tag {ed_cls}">{ed}</span>
<span><strong>{html.escape(art.get('source', 'News'))}</strong></span>
<span>· {html.escape(art.get('published', ''))}</span>
</div>
</div>
"""
            )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Explore Full Report", type="primary", icon=":material/analytics:", width="stretch", key=f"mdl_exp_{res['id']}"):
            st.rerun()
    with c2:
        if st.button("Verify Another Claim", icon=":material/search:", width="stretch", key=f"mdl_new_{res['id']}"):
            st.session_state.view = "scanner"
            st.session_state.input_text = ""
            st.rerun()


@st.dialog("Forensic Inspection Drawer", width="medium", position="right", icon=":material/troubleshoot:")
def show_forensic_drawer(res: dict[str, Any]) -> None:
    rag = res["rag_result"]
    signals = res["signals"]
    st.badge(f"{rag['verdict']} · {rag['confidence']} Confidence", color=verdict_theme(rag["verdict"])["badge_color"])
    st.caption(f"Scanned at {res['timestamp_full']} · Input: {res['source_summary']}")
    st.divider()

    st.markdown("**Understood Claim**")
    st.info(rag.get("understood_claim", "—"))

    st.markdown("**Search Query Executed (EN / TA / Time Window)**")
    st.code(rag.get("query_used", "—"), language="text")

    st.markdown("**WELFake ML Writing-Style Probabilities**")
    c1, c2 = st.columns(2)
    c1.metric("Genuine Style", f"{res['genuine_prob'] * 100:.1f}%", border=True)
    c2.metric("Fake / Sensational", f"{res['fake_prob'] * 100:.1f}%", border=True)
    st.caption("ML style checks English article phrasing and plays a supporting role; live dated news takes priority for current events.")

    st.markdown("**Linguistic Risk Signals**")
    st.write(
        f"Words: **{signals['word_count']}** · "
        f"ALL-CAPS: **{signals['caps_ratio']:.1f}%** · "
        f"Exclamations: **{signals['exclamations']}** · "
        f"Questions: **{signals['questions']}**"
    )
    if signals["triggers"]:
        st.warning("Trigger terms: " + ", ".join(signals["triggers"]))
    else:
        st.success("No urgency/chain-forward trigger phrases detected.")

    st.markdown("**Analyzed Content Preview**")
    st.text_area(
        "Analyzed text",
        value=res["input_text"][:2500],
        height=170,
        disabled=True,
        label_visibility="collapsed",
        key=f"drw_prev_{res['id']}",
    )


# ---------------- VERIFICATION PIPELINE ----------------
def run_verification(model, final_text: str, source_summary: str, api_key: str) -> None:
    genuine_prob, fake_prob = predict_probabilities(model, final_text)
    signals = analyze_linguistic_signals(final_text)

    with st.status("Intercepting claim & scanning live news feeds...", expanded=True) as status:
        st.write("Parsing language, spelling, and time sensitivity (IST)...")
        st.write("Running WELFake ML linguistic classifier...")
        rag_result = verify_claim_end_to_end(
            user_text=final_text,
            ml_genuine_prob=genuine_prob,
            ml_fake_prob=fake_prob,
            api_key=api_key,
        )
        st.write(f"Indexed {len(rag_result.get('articles', []))} live headline(s). Building full report...")
        status.update(label="Verification complete — opening verdict report!", state="complete", expanded=False)

    st.session_state.scan_counter += 1
    now_ist = datetime.now(IST)
    snippet = final_text.replace("\n", " ").strip()
    if len(snippet) > 78:
        snippet = snippet[:75] + "..."

    record = {
        "id": st.session_state.scan_counter,
        "time": now_ist.strftime("%I:%M %p"),
        "timestamp_full": now_ist.strftime("%d %b %Y, %I:%M:%S %p IST"),
        "claim_snippet": snippet,
        "input_text": final_text,
        "source_summary": source_summary,
        "genuine_prob": genuine_prob,
        "fake_prob": fake_prob,
        "signals": signals,
        "rag_result": rag_result,
    }

    st.session_state.active_result = record
    st.session_state.history.insert(0, record)
    st.session_state.history = st.session_state.history[:15]
    st.session_state.view = "report"
    st.session_state.open_verdict_popup = True

    verdict = rag_result.get("verdict", "UNVERIFIED")
    if verdict == "REAL":
        st.toast("Eye of Truth: Confirmed REAL news!", icon="✅")
    elif verdict == "FAKE":
        st.toast("Eye of Truth Alert: Likely FAKE / Rumor!", icon="🚨")
    else:
        st.toast("Eye of Truth: Unverified — review live sources carefully.", icon="⚠️")

    st.rerun()


# ---------------- INIT MODEL & API KEY ----------------
model = load_model()
env_api_key = os.getenv("GEMINI_API_KEY", "").strip()

# Detect incoming shared text via URL (?text=... or ?title=...)
incoming_shared = (
    st.query_params.get("text", "") or st.query_params.get("title", "")
).strip()
auto_trigger_share = False
if incoming_shared and incoming_shared != st.session_state.last_shared_payload:
    st.session_state.input_text = incoming_shared
    st.session_state.last_shared_payload = incoming_shared
    auto_trigger_share = True

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 👁️ Eye of Truth")
    st.caption("மெய்க்கண் · TruthLens AI")
    st.divider()

    st.markdown("**System Status**")
    if model is not None:
        st.success("ML Classifier: Online")
    else:
        st.error("ML Classifier: Missing")

    if env_api_key:
        st.success("Live AI Brain: Online")
        manual_api_key = env_api_key
    else:
        st.warning("API Key Not Found in .env")
        manual_api_key = st.text_input("Gemini API Key", type="password")

    st.divider()
    if st.button("New Verification Scan", icon=":material/search:", width="stretch"):
        st.session_state.view = "scanner"
        st.session_state.open_verdict_popup = False
        st.session_state.open_forensic_drawer = False
        st.rerun()

    if st.session_state.active_result is not None:
        if st.button("Open Latest Report", icon=":material/analytics:", width="stretch"):
            st.session_state.view = "report"
            st.rerun()

    sample_encoded = urllib.parse.quote("Pondicherry university 7 year old girl news")
    st.link_button(
        "Test Share Link",
        url=f"/?text={sample_encoded}",
        icon=":material/bolt:",
        width="stretch",
    )

    if st.session_state.history:
        st.divider()
        st.markdown("**Session History**")
        for item in st.session_state.history[:8]:
            v_icon = verdict_theme(item["rag_result"]["verdict"])["icon"]
            if st.button(
                f"{v_icon} {item['claim_snippet'][:28]} ({item['time']})",
                key=f"sb_hist_{item['id']}",
                width="stretch",
            ):
                st.session_state.active_result = item
                st.session_state.view = "report"
                st.session_state.open_verdict_popup = False
                st.rerun()

        if st.button("Clear History", icon=":material/delete:", width="stretch"):
            st.session_state.history = []
            st.session_state.active_result = None
            st.session_state.view = "scanner"
            st.rerun()

# ---------------- AUTO-TRIGGER FROM SHARE URL ----------------
if auto_trigger_share and model is not None:
    st.html(build_hero_html(compact=False))
    run_verification(model, incoming_shared, "Shared Message (URL)", manual_api_key)

# ---------------- STAGE 1: CENTERED COMMAND SCANNER ----------------
if st.session_state.view == "scanner" or st.session_state.active_result is None:
    st.html(build_hero_html(compact=False))

    _, center_col, _ = st.columns([0.08, 0.84, 0.08])
    with center_col:
        with st.container(border=True):
            mode = st.segmented_control(
                "Input mode",
                options=["Paste Claim / Rumor", "Upload Document", "Both Combined"],
                default="Paste Claim / Rumor",
                required=True,
                label_visibility="collapsed",
                key="scan_mode_ctrl",
            )

            pasted_val = st.session_state.input_text
            if mode in ("Paste Claim / Rumor", "Both Combined"):
                pasted_val = st.text_area(
                    "Type or paste any claim, question, or WhatsApp forward (English, Tamil, or Tanglish)",
                    key="input_text",
                    height=165,
                    placeholder="Example: Today morning Pondicherry news real or fake?  •  இன்றைய செய்தி உண்மையா?",
                )

            uploaded_file = None
            if mode in ("Upload Document", "Both Combined"):
                uploaded_file = st.file_uploader(
                    "Attach a document (.txt, .csv, .pdf)",
                    type=["txt", "csv", "pdf"],
                    key="scanner_file_uploader",
                )

            b_col1, b_col2 = st.columns([3, 1])
            with b_col1:
                scan_clicked = st.button(
                    "Intercept & Verify Claim",
                    type="primary",
                    icon=":material/bolt:",
                    width="stretch",
                    disabled=(model is None),
                )
            with b_col2:
                if st.button("Clear", icon=":material/delete:", width="stretch"):
                    st.session_state.last_shared_payload = ""
                    st.query_params.clear()
                    if "input_text" in st.session_state:
                        del st.session_state["input_text"]
                    st.rerun()

        if scan_clicked:
            parts = []
            sources = []
            if mode in ("Paste Claim / Rumor", "Both Combined") and pasted_val.strip():
                parts.append(pasted_val.strip())
                sources.append("Pasted Message")
            if mode in ("Upload Document", "Both Combined") and uploaded_file is not None:
                try:
                    extracted = extract_text_from_file(uploaded_file).strip()
                    if extracted:
                        parts.append(extracted)
                        sources.append(f"File: {uploaded_file.name}")
                    else:
                        st.warning(f"No readable text found inside `{uploaded_file.name}`.")
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")

            final_text = "\n\n".join(parts).strip()
            if not final_text:
                st.warning("Please enter a claim/message or upload a non-empty file before scanning.")
            else:
                run_verification(model, final_text, " + ".join(sources), manual_api_key)

        # Feature strip badges
        st.html(
            """
<div style="text-align:center; margin-top:10px; opacity:0.9;">
<span class="signal-pill">🌐 Live EN + TA News Feeds</span>
<span class="signal-pill">🕒 IST Date-Aware Checks</span>
<span class="signal-pill">📄 PDF · CSV · TXT Upload</span>
<span class="signal-pill">🪟 Pop-up Verdict & Slide-Out Forensics</span>
</div>
"""
        )

        # Clickable recent verification cards
        if st.session_state.history:
            st.markdown("#### Recent Verifications")
            recent_items = st.session_state.history[:6]
            for row_start in range(0, len(recent_items), 3):
                cols = st.columns(3)
                for col, item in zip(cols, recent_items[row_start : row_start + 3]):
                    theme = verdict_theme(item["rag_result"]["verdict"])
                    with col:
                        with st.container(border=True):
                            st.badge(f"{theme['icon']} {theme['short']}", color=theme["badge_color"])
                            st.caption(f"{item['claim_snippet']}  \n*{item['time']}*")
                            if st.button("Open Report", key=f"card_open_{item['id']}", width="stretch"):
                                st.session_state.active_result = item
                                st.session_state.view = "report"
                                st.session_state.open_verdict_popup = False
                                st.rerun()

# ---------------- STAGE 2: FULL-WIDTH INTELLIGENCE REPORT ----------------
else:
    res = st.session_state.active_result
    rag = res["rag_result"]
    signals = res["signals"]
    articles = rag.get("articles", [])
    theme = verdict_theme(rag["verdict"])

    st.html(build_hero_html(compact=True))

    # Action Toolbar
    t1, t2, t3, t4 = st.columns([1.15, 1.35, 1.35, 1.0])
    with t1:
        if st.button("New Scan", icon=":material/arrow_back:", width="stretch"):
            st.session_state.view = "scanner"
            st.session_state.open_verdict_popup = False
            st.rerun()
    with t2:
        if st.button("Verdict Popup", icon=":material/bolt:", type="primary", width="stretch"):
            st.session_state.open_verdict_popup = True
    with t3:
        if st.button("Forensic Drawer", icon=":material/troubleshoot:", width="stretch"):
            st.session_state.open_forensic_drawer = True
    with t4:
        with st.popover("Share / Export", icon=":material/share:", width="stretch"):
            share_q = urllib.parse.quote(res["input_text"][:280])
            st.markdown("**Direct Re-Check Link**")
            st.code(f"/?text={share_q}", language="text")
            st.download_button(
                "Download Report (.txt)",
                data=build_report_txt(res),
                file_name=f"eye_of_truth_report_{res['id']}.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
            )

    # Full-Width Animated Verdict Hero + Radial Confidence Ring
    ring_svg = build_confidence_ring_svg(rag["confidence"], rag["verdict"], f"hero_{res['id']}")
    st.html(
        f"""
<div class="verdict-hero {theme['css']}">
<div>
<div class="verdict-eyebrow">{theme['icon']} &nbsp;LIVE VERIFICATION RESULT &nbsp;·&nbsp; {html.escape(res['timestamp_full'])}</div>
<div class="verdict-headline">{html.escape(theme['title'])}</div>
<p class="verdict-body">{html.escape(rag.get('simple_explanation', ''))}</p>
<div class="verdict-claim-box">
<strong>Understood claim:</strong> {html.escape(rag.get('understood_claim', ''))}
</div>
</div>
{ring_svg}
</div>
"""
    )

    # Native Badge Row
    b1, b2, b3, b4 = st.columns(4)
    b1.badge(f"Language: {rag.get('detected_language', 'English')}", color="violet")
    b2.badge(f"Source: {res['source_summary']}", color="blue")
    b3.badge(f"Live Headlines: {len(articles)}", color="green" if articles else "gray")
    b4.badge(f"Confidence: {rag.get('confidence', 'Low')}", color=theme["badge_color"])

    # KPI Bento Strip with Mini Sparklines
    sim_series = [float(a.get("similarity", 0.0) or 0.0) for a in articles] if articles else [0.0]
    top_match = max(sim_series) if articles else 0.0
    en_count = sum(1 for a in articles if a.get("edition", "EN") == "EN")
    ta_count = sum(1 for a in articles if a.get("edition", "EN") == "TA")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Live Sources Found",
        len(articles),
        f"{en_count} EN · {ta_count} TA",
        delta_color="off",
        border=True,
        chart_data=sim_series if len(sim_series) >= 2 else [len(articles), max(1, en_count), max(0, ta_count)],
        chart_type="bar",
    )
    m2.metric(
        "Top Keyword Relevance",
        f"{top_match:.1f}%",
        "TF-IDF overlap" if articles else "No RSS match",
        delta_color="off",
        border=True,
    )
    m3.metric(
        "ML Genuine Style",
        f"{res['genuine_prob'] * 100:.1f}%",
        f"Fake style {res['fake_prob'] * 100:.1f}%",
        delta_color="off",
        border=True,
    )
    m4.metric(
        "Urgency Triggers",
        len(signals["triggers"]),
        f"ALL-CAPS {signals['caps_ratio']:.1f}%",
        delta_color="inverse" if signals["triggers"] else "off",
        border=True,
    )

    st.write("")

    # Interactive Report Tabs
    tab_evidence, tab_analytics, tab_forensics = st.tabs(
        [
            "📰 Live Evidence Deck",
            "📊 AI & Style Analytics",
            "🔎 Forensics & Export",
        ]
    )

    with tab_evidence:
        available_editions = ["All"]
        if any(a.get("edition", "EN") == "EN" for a in articles):
            available_editions.append("EN")
        if any(a.get("edition", "EN") == "TA" for a in articles):
            available_editions.append("TA")

        selected_ed = "All"
        if len(available_editions) > 2:
            selected_ed = st.pills(
                "Filter news edition",
                options=available_editions,
                default="All",
                selection_mode="single",
                key=f"ed_pills_{res['id']}",
            ) or "All"

        filtered_articles = (
            articles
            if selected_ed == "All"
            else [a for a in articles if a.get("edition", "EN") == selected_ed]
        )

        st.caption(f"Live query executed: `{rag.get('query_used', '')}`")

        if filtered_articles:
            for row_start in range(0, len(filtered_articles), 2):
                grid_cols = st.columns(2)
                for col, art in zip(grid_cols, filtered_articles[row_start : row_start + 2]):
                    ed = str(art.get("edition", "EN")).upper()
                    ed_cls = "ed-ta" if ed == "TA" else "ed-en"
                    sim_val = float(art.get("similarity", 0.0) or 0.0)
                    bar_w = min(100.0, max(6.0, sim_val))
                    with col:
                        st.html(
                            f"""
<div class="news-card">
<a class="news-card-title" href="{safe_href(art.get('link', ''))}" target="_blank" rel="noopener noreferrer">{html.escape(art.get('title', ''))}</a>
<div class="news-card-meta">
<span class="ed-tag {ed_cls}">{html.escape(ed)}</span>
<span><strong>{html.escape(art.get('source', 'News'))}</strong></span>
<span>· {html.escape(art.get('published', 'Date unknown'))}</span>
</div>
<div class="rel-track"><div class="rel-fill" style="width:{bar_w:.1f}%;"></div></div>
</div>
"""
                        )
                        with st.popover("Quick details", icon=":material/open_in_new:"):
                            st.write(f"**Publisher:** {art.get('source', 'News')}")
                            st.write(f"**Published:** {art.get('published', 'Date unknown')}")
                            st.write(f"**Edition:** {ed}")
                            st.write(f"**Keyword Match:** {sim_val:.1f}%")
                            st.link_button("Open Article", url=art.get("link", "#"), width="stretch")
        else:
            st.info("No live news headlines matched this filter or claim.")

    with tab_analytics:
        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                st.markdown("##### WELFake ML Writing-Style Split")
                st.altair_chart(
                    build_style_donut_chart(res["genuine_prob"], res["fake_prob"]),
                    width="stretch",
                )
                st.caption("Evaluates English article phrasing learned from WELFake (0 = Real, 1 = Fake).")
        with chart_right:
            with st.container(border=True):
                st.markdown("##### Linguistic Risk Signal Levels")
                st.altair_chart(build_signals_bar_chart(signals), width="stretch")
                trigger_html = (
                    "".join(
                        f'<span class="signal-pill signal-warn">Trigger: {html.escape(t)}</span>'
                        for t in signals["triggers"]
                    )
                    if signals["triggers"]
                    else '<span class="signal-pill signal-ok">No urgency triggers detected</span>'
                )
                st.html(
                    f"""
<div style="margin-top:6px;">
<span class="signal-pill">Words: {signals['word_count']}</span>
<span class="signal-pill">Caps: {signals['caps_ratio']:.1f}%</span>
{trigger_html}
</div>
"""
                )

    with tab_forensics:
        f_col1, f_col2 = st.columns([1.3, 0.7])
        with f_col1:
            with st.container(border=True):
                st.markdown("##### Original Input / Extracted Document")
                st.text_area(
                    "Analyzed content",
                    value=res["input_text"][:4000],
                    height=220,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"for_txt_{res['id']}",
                )
        with f_col2:
            with st.container(border=True):
                st.markdown("##### Diagnostic Metadata")
                st.write(f"**Scan ID:** `#{res['id']}`")
                st.write(f"**Time (IST):** {res['timestamp_full']}")
                st.write(f"**Language:** {rag.get('detected_language', 'English')}")
                st.write(f"**Input Source:** {res['source_summary']}")
                st.write("**Query Sent:**")
                st.code(rag.get("query_used", ""), language="text")
                st.download_button(
                    "Download Full Report (.txt)",
                    data=build_report_txt(res),
                    file_name=f"eye_of_truth_report_{res['id']}.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    width="stretch",
                )
                st.divider()
                st.caption("Was this verdict helpful?")
                fb = st.feedback("thumbs", key=f"fb_rating_{res['id']}")
                if fb == 1:
                    st.caption("Thanks — marked as helpful!")
                elif fb == 0:
                    st.caption("Thanks for the feedback — try including more detail or source names.")

    # Open at most ONE dialog per rerun (reset flag first so ESC/outside-click never re-opens it)
    if st.session_state.open_verdict_popup:
        st.session_state.open_verdict_popup = False
        show_verdict_modal(res)
    elif st.session_state.open_forensic_drawer:
        st.session_state.open_forensic_drawer = False
        show_forensic_drawer(res)
