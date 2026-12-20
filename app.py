import io
import os
import re
import urllib.parse
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from services.live_verifier import verify_claim_end_to_end

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fake_news_model.joblib"

# Verified directly against rows in D:\truthlens_ai\data\raw\WELFake_Dataset.csv:
# 0 = Real / Genuine news, 1 = Fake / Sensational news
REAL_LABEL = 0
FAKE_LABEL = 1

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="TruthLens AI | Real-Time Rumor Interceptor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- CUSTOM CSS + ANIMATIONS ----------------
st.markdown(
    """<style>
.stApp {
    background: radial-gradient(circle at top left, #0b1120 0%, #060913 55%, #03050a 100%);
    color: #e2e8f0;
}
.hero-wrapper {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(30, 27, 75, 0.78));
    border: 1px solid rgba(99, 102, 241, 0.4);
    border-radius: 20px;
    padding: 22px 28px;
    margin-bottom: 22px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
    overflow: hidden;
    position: relative;
}
.hero-title {
    font-size: 2.25rem;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #e879f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    color: #94a3b8;
    font-size: 0.96rem;
    margin: 0;
    max-width: 560px;
    line-height: 1.5;
}
.live-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #6ee7b7;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
    letter-spacing: 0.5px;
}
.live-dot {
    width: 8px;
    height: 8px;
    background: #10b981;
    border-radius: 50%;
    animation: blinkPulse 1.4s infinite ease-in-out;
}
@keyframes blinkPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.35; transform: scale(1.4); }
}
@keyframes radarWave {
    0% { r: 10; opacity: 0.9; }
    100% { r: 58; opacity: 0; }
}
@keyframes rumorFlow {
    0% { stroke-dashoffset: 48; }
    100% { stroke-dashoffset: 0; }
}
@keyframes floatNode {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
}
@keyframes cardSlideIn {
    0% { opacity: 0; transform: translateY(12px); }
    100% { opacity: 1; transform: translateY(0); }
}
.radar-ring-1 { animation: radarWave 2.4s infinite ease-out; }
.radar-ring-2 { animation: radarWave 2.4s 1.2s infinite ease-out; }
.rumor-line {
    stroke-dasharray: 6 6;
    animation: rumorFlow 1.6s linear infinite;
}
.node-float { animation: floatNode 2.6s ease-in-out infinite; }
.glass-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    animation: cardSlideIn 0.4s ease-out;
}
.verdict-card {
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 18px;
    border-left: 6px solid;
    animation: cardSlideIn 0.45s ease-out;
}
.verdict-genuine {
    background: rgba(16, 185, 129, 0.14);
    border-color: #10b981;
    border-top: 1px solid rgba(16, 185, 129, 0.35);
    border-right: 1px solid rgba(16, 185, 129, 0.35);
    border-bottom: 1px solid rgba(16, 185, 129, 0.35);
}
.verdict-fake {
    background: rgba(239, 68, 68, 0.14);
    border-color: #ef4444;
    border-top: 1px solid rgba(239, 68, 68, 0.35);
    border-right: 1px solid rgba(239, 68, 68, 0.35);
    border-bottom: 1px solid rgba(239, 68, 68, 0.35);
}
.verdict-uncertain {
    background: rgba(245, 158, 11, 0.14);
    border-color: #f59e0b;
    border-top: 1px solid rgba(245, 158, 11, 0.35);
    border-right: 1px solid rgba(245, 158, 11, 0.35);
    border-bottom: 1px solid rgba(245, 158, 11, 0.35);
}
.verdict-label {
    font-size: 1.45rem;
    font-weight: 800;
    margin: 0 0 8px 0;
}
.verdict-explanation {
    font-size: 1.02rem;
    line-height: 1.55;
    color: #f1f5f9;
    margin: 0 0 10px 0;
}
.verdict-meta {
    font-size: 0.84rem;
    color: #cbd5e1;
    margin: 0;
}
.news-item {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.news-item:hover {
    border-color: rgba(56, 189, 248, 0.55);
    transform: translateX(3px);
}
.news-title {
    font-weight: 600;
    color: #38bdf8;
    text-decoration: none;
    font-size: 0.94rem;
}
.news-meta {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 4px;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #2563eb, #6366f1, #8b5cf6);
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 0.68rem 1rem;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.35);
}
</style>""",
    unsafe_allow_html=True,
)

# ---------------- SESSION STATE & INSTANT SHARE RECEIVER ----------------
if "input_text" not in st.session_state:
    st.session_state.input_text = ""
if "history" not in st.session_state:
    st.session_state.history = []
if "last_shared_payload" not in st.session_state:
    st.session_state.last_shared_payload = ""

incoming_shared = (
    st.query_params.get("text", "") or st.query_params.get("title", "")
).strip()
auto_trigger_share = False

if incoming_shared and incoming_shared != st.session_state.last_shared_payload:
    st.session_state.input_text = incoming_shared
    st.session_state.last_shared_payload = incoming_shared
    auto_trigger_share = True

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


def analyze_linguistic_signals(text: str) -> dict:
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    exclamations = text.count("!")
    caps_words = [w for w in words if len(w) >= 3 and w.isupper()]
    caps_ratio = (len(caps_words) / word_count * 100) if word_count > 0 else 0.0

    trigger_terms = [
        "urgent", "forward", "shocking", "breaking", "100% confirmed",
        "guaranteed", "miracle", "before deleted", "share immediately",
        "secret trick", "click link", "viral",
    ]
    lower_text = text.lower()
    found_triggers = [term for term in trigger_terms if term in lower_text]

    return {
        "word_count": word_count,
        "exclamations": exclamations,
        "caps_ratio": caps_ratio,
        "triggers": found_triggers,
    }


model = load_model()
env_api_key = os.getenv("GEMINI_API_KEY", "").strip()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("### 🛡️ TruthLens AI")
    st.caption("Real-Time Social Media Rumor Interceptor")
    st.divider()

    st.markdown("**Engine Status**")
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
    st.markdown("**Instant Share Link**")
    st.caption(
        "Any external app or Share button can send a message directly to TruthLens AI via URL:"
    )
    sample_share_msg = "Pondicherry university 7 year old girl news"
    encoded_sample = urllib.parse.quote(sample_share_msg)
    st.markdown(f"[⚡ Simulate Incoming Share](/?text={encoded_sample})")

    if st.button("Clear Workspace", use_container_width=True):
        st.session_state.input_text = ""
        st.session_state.last_shared_payload = ""
        st.query_params.clear()
        st.rerun()

    if st.session_state.history:
        st.divider()
        st.markdown("**Recent Interceptions**")
        for item in st.session_state.history[:5]:
            st.caption(f"**{item['verdict']}** — {item['time']}")

# ---------------- ANIMATED HERO BANNER (NO BLANK LINES OR INDENTATION) ----------------
hero_html = """<div class="hero-wrapper">
<div>
<div class="live-badge"><span class="live-dot"></span> AI RUMOR INTERCEPTOR ACTIVE</div>
<div class="hero-title">TruthLens AI</div>
<p class="hero-subtitle">Stop viral rumors before they spread. Share or paste any forwarded message, breaking claim, or document (.txt, .csv, .pdf) for instant live-news verification.</p>
</div>
<div style="flex-shrink: 0;">
<svg width="240" height="125" viewBox="0 0 240 125" xmlns="http://www.w3.org/2000/svg">
<line x1="28" y1="30" x2="120" y2="62" stroke="#f87171" stroke-width="2" class="rumor-line" />
<line x1="34" y1="95" x2="120" y2="62" stroke="#fbbf24" stroke-width="2" class="rumor-line" />
<line x1="212" y1="28" x2="120" y2="62" stroke="#38bdf8" stroke-width="2" class="rumor-line" />
<line x1="205" y1="96" x2="120" y2="62" stroke="#34d399" stroke-width="2" class="rumor-line" />
<g class="node-float">
<circle cx="28" cy="30" r="8" fill="#ef4444" opacity="0.85" />
<circle cx="34" cy="95" r="7" fill="#f59e0b" opacity="0.85" />
<circle cx="212" cy="28" r="8" fill="#38bdf8" opacity="0.85" />
<circle cx="205" cy="96" r="7" fill="#10b981" opacity="0.85" />
</g>
<circle cx="120" cy="62" r="14" fill="none" stroke="#818cf8" stroke-width="2" class="radar-ring-1" />
<circle cx="120" cy="62" r="14" fill="none" stroke="#38bdf8" stroke-width="2" class="radar-ring-2" />
<circle cx="120" cy="62" r="20" fill="#1e1b4b" stroke="#818cf8" stroke-width="2.5" />
<text x="120" y="67" text-anchor="middle" fill="#e0e7ff" font-size="13" font-weight="800" font-family="sans-serif">AI</text>
</svg>
</div>
</div>"""
st.markdown(hero_html, unsafe_allow_html=True)

# ---------------- MAIN WORKSPACE ----------------
col_left, col_right = st.columns([1.05, 0.95], gap="large")

with col_left:
    st.markdown("#### 1. Shared Message or Document")
    pasted_text = st.text_area(
        "Paste or share any forwarded message, rumor, or question",
        key="input_text",
        height=210,
        placeholder="Paste a WhatsApp forward, news claim, or question here...",
    )
    uploaded_file = st.file_uploader(
        "Attach a file (.txt, .csv, .pdf)",
        type=["txt", "csv", "pdf"],
    )
    verify_clicked = st.button(
        "⚡ Intercept & Verify Now",
        type="primary",
        use_container_width=True,
        disabled=(model is None),
    )

with col_right:
    st.markdown("#### 2. Instant AI Verdict")

    should_run = verify_clicked or auto_trigger_share

    if not should_run:
        st.markdown(
            """<div class="glass-card">
<p style="margin:0; color:#94a3b8; font-size:0.95rem;">Waiting for incoming message or file...</p>
<p style="margin:10px 0 0 0; color:#cbd5e1; font-size:0.9rem;">Share a forwarded message directly to TruthLens AI or paste it on the left. Our AI will scan live global news and notify you immediately if it is <strong style="color:#34d399;">REAL</strong> or <strong style="color:#f87171;">FAKE</strong>.</p>
</div>""",
            unsafe_allow_html=True,
        )
    else:
        combined_parts = []
        sources = []

        if pasted_text.strip():
            combined_parts.append(pasted_text.strip())
            sources.append("Shared Message" if auto_trigger_share else "Pasted Text")

        if uploaded_file is not None:
            try:
                extracted = extract_text_from_file(uploaded_file).strip()
                if extracted:
                    combined_parts.append(extracted)
                    sources.append(f"File: {uploaded_file.name}")
                else:
                    st.warning(f"No readable text found inside `{uploaded_file.name}`.")
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

        final_text = "\n\n".join(combined_parts).strip()

        if not final_text:
            st.warning("Please enter a message or upload a non-empty file.")
        else:
            genuine_prob, fake_prob = predict_probabilities(model, final_text)
            source_summary = " + ".join(sources)

            with st.status("🛰️ Intercepting claim & scanning live world news...", expanded=True) as status:
                st.write("Analyzing message intent & linguistic signals...")
                rag_result = verify_claim_end_to_end(
                    user_text=final_text,
                    ml_genuine_prob=genuine_prob,
                    ml_fake_prob=fake_prob,
                    api_key=manual_api_key,
                )
                status.update(label="✅ Verification Complete", state="complete", expanded=False)

            verdict = rag_result["verdict"]
            if verdict == "REAL":
                verdict_class = "verdict-genuine"
                verdict_title = "✅ REAL NEWS (Confirmed)"
                st.toast("TruthLens AI: Confirmed REAL news!", icon="✅")
            elif verdict == "FAKE":
                verdict_class = "verdict-fake"
                verdict_title = "🚨 FAKE / RUMOR DETECTED"
                st.toast("TruthLens AI Alert: Likely FAKE / Rumor!", icon="🚨")
            else:
                verdict_class = "verdict-uncertain"
                verdict_title = "⚠️ UNVERIFIED / CAUTION"
                st.toast("TruthLens AI: Unverified — check sources carefully.", icon="⚠️")

            st.session_state.history.insert(
                0,
                {
                    "verdict": verdict,
                    "time": datetime.now().strftime("%H:%M:%S"),
                },
            )

            st.markdown(
                f"""<div class="verdict-card {verdict_class}">
<div class="verdict-label">{verdict_title}</div>
<p class="verdict-explanation">{rag_result['simple_explanation']}</p>
<p class="verdict-meta">Confidence: <strong>{rag_result['confidence']}</strong> &nbsp;|&nbsp; Source: <strong>{source_summary}</strong></p>
</div>""",
                unsafe_allow_html=True,
            )

            st.markdown("##### 🌐 Live News Evidence")
            st.caption(f"Search query: `{rag_result['query_used']}`")

            if rag_result["articles"]:
                for art in rag_result["articles"]:
                    st.markdown(
                        f"""<div class="news-item">
<a class="news-title" href="{art['link']}" target="_blank">{art['title']}</a>
<div class="news-meta">Source: <strong>{art['source']}</strong> &nbsp;|&nbsp; {art['published']}</div>
</div>""",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No matching live news headlines were found for this claim.")

            with st.expander("🔬 Technical Breakdown (ML Style Model & Signals)"):
                st.write(
                    f"**WELFake ML Style Score:** Genuine `{genuine_prob * 100:.1f}%` | "
                    f"Fake/Sensational `{fake_prob * 100:.1f}%`"
                )
                signals = analyze_linguistic_signals(final_text)
                st.write(
                    f"**Words:** {signals['word_count']} | "
                    f"**ALL-CAPS Ratio:** {signals['caps_ratio']:.1f}% | "
                    f"**Exclamations (!):** {signals['exclamations']}"
                )
                if signals["triggers"]:
                    st.write("**Trigger words:** " + ", ".join(signals["triggers"]))
                st.text_area(
                    "Analyzed Content Preview",
                    value=final_text[:2000],
                    height=120,
                    disabled=True,
                )
