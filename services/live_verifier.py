import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import requests
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"
IST = timezone(timedelta(hours=5, minutes=30))


def _now_ist() -> datetime:
    """Returns current India Standard Time even when hosted on UTC cloud servers."""
    return datetime.now(IST)


def _get_genai_client(api_key: str | None = None):
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        return None
    return genai.Client(api_key=key)


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Safely extracts a JSON object even if wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _detect_time_window_fallback(text: str) -> str:
    """Simple keyword fallback to detect recency intent."""
    lower = text.lower()
    today_terms = [
        "today", "this morning", "tonight", "just now", "breaking",
        "innaiku", "inniki", "indru", "இன்று", "இன்னைக்கு", "காலை",
    ]
    recent_terms = ["yesterday", "nethu", "நேற்று", "last night", "recent", "latest"]
    week_terms = ["this week", "past week", "indha vaaram", "இந்த வாரம்"]

    if any(t in lower for t in today_terms):
        return "1d"
    if any(t in lower for t in recent_terms):
        return "3d"
    if any(t in lower for t in week_terms):
        return "7d"
    return ""


def _parse_pub_date(pub_date: str) -> datetime | None:
    if not pub_date:
        return None
    try:
        dt = parsedate_to_datetime(pub_date)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(IST)
    except Exception:
        return None


def _format_age_label(pub_dt: datetime | None, now_ist: datetime) -> str:
    if pub_dt is None:
        return "Date unknown"
    diff_sec = (now_ist - pub_dt).total_seconds()
    date_str = pub_dt.strftime("%d %b %Y, %I:%M %p IST")
    if diff_sec < 0:
        return f"Today ({date_str})"
    hours = int(diff_sec // 3600)
    if hours < 1:
        mins = max(1, int(diff_sec // 60))
        return f"{mins} min ago ({date_str})"
    if hours < 24 and pub_dt.date() == now_ist.date():
        return f"Today, {hours}h ago ({date_str})"
    days = (now_ist.date() - pub_dt.date()).days
    if days == 1:
        return f"Yesterday ({date_str})"
    return f"{days} days ago ({date_str})"


def build_fallback_query(text: str, max_words: int = 8) -> str:
    """Fallback query cleaner when no Gemini API key is configured."""
    cleaned = re.sub(r"http\S+|www\.\S+", " ", text)
    cleaned = re.sub(
        r"\b(is this|fake or real|real or fake|true or false|unmaiya|poiyya|"
        r"today|yesterday|morning|news|pls|please|check|happened|like that)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    words = [w for w in cleaned.split() if len(w) > 1]
    return " ".join(words[:max_words]).strip()


def prepare_multilingual_query(
    user_text: str,
    now_ist: datetime,
    api_key: str | None = None,
) -> dict[str, str]:
    """
    Uses Gemini to understand English, Tamil, or Tanglish (with typos),
    build clean English + Tamil RSS queries, and detect time sensitivity.
    """
    fallback_window = _detect_time_window_fallback(user_text)
    fallback_query = build_fallback_query(user_text)

    client = _get_genai_client(api_key)
    if client is None:
        return {
            "search_query_en": fallback_query,
            "search_query_ta": "",
            "time_window": fallback_window,
            "detected_language": "English",
            "understood_claim": user_text[:200],
        }

    today_str = now_ist.strftime("%A, %d %B %Y")
    prompt = f"""
You are a real-time fact-checking query assistant.
Current date in India (IST): {today_str}

The user entered the following message (it may be English with typos, Tamil, Tanglish, or a WhatsApp forward):
\"\"\"{user_text[:1500]}\"\"\"

Return ONLY a valid JSON object with these exact keys:
- "detected_language": "English", "Tamil", or "Tanglish"
- "understood_claim": a clear 1-sentence English summary of what the user is asking or claiming (preserve whether they asked about TODAY/this morning/yesterday, and fix typos like 'gild' -> 'girl', 'pondecherry' -> 'Pondicherry')
- "search_query_en": a clean 3 to 7 word English Google News search query (do NOT include words like 'fake', 'real', 'true', 'false', 'today', 'yesterday', 'news')
- "search_query_ta": a short 2 to 5 word Tamil script search query for local Tamil news coverage if relevant to Tamil Nadu/Puducherry/India (otherwise empty string "")
- "time_window": "1d" if the user asks about today/this morning/tonight/breaking/innaiku/இன்று, "3d" if yesterday/nethu/நேற்று/recent, "7d" if this week, otherwise ""
"""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        data = _extract_json_block(response.text or "")
        time_window = str(data.get("time_window") or "").strip().lower()
        if time_window not in {"1d", "3d", "7d", "30d", ""}:
            time_window = fallback_window
        if not time_window and fallback_window:
            time_window = fallback_window

        return {
            "search_query_en": (data.get("search_query_en") or fallback_query).strip(),
            "search_query_ta": str(data.get("search_query_ta") or "").strip(),
            "time_window": time_window,
            "detected_language": data.get("detected_language") or "English",
            "understood_claim": data.get("understood_claim") or user_text[:200],
        }
    except Exception:
        return {
            "search_query_en": fallback_query,
            "search_query_ta": "",
            "time_window": fallback_window,
            "detected_language": "English",
            "understood_claim": user_text[:200],
        }


def fetch_google_news_rss(
    query: str,
    now_ist: datetime,
    time_window: str = "",
    max_results: int = 20,
    hl: str = "en-IN",
    gl: str = "IN",
    ceid: str = "IN:en",
    edition_label: str = "EN",
) -> list[dict[str, Any]]:
    """Fetches live news headlines from Google News RSS with optional recency filter."""
    if not query.strip():
        return []

    full_query = f"{query.strip()} when:{time_window}" if time_window else query.strip()
    encoded_query = urllib.parse.quote(full_query, safe=":")
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl={hl}&gl={gl}&ceid={ceid}"

    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": "TruthLensAI/3.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except Exception:
        return []

    articles: list[dict[str, Any]] = []
    for item in root.findall(".//item")[:max_results]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "Google News").strip() if source_el is not None else "Google News"

        if title and link:
            pub_dt = _parse_pub_date(pub_date)
            articles.append(
                {
                    "title": title,
                    "link": link,
                    "published": _format_age_label(pub_dt, now_ist),
                    "published_ts": pub_dt.timestamp() if pub_dt else 0.0,
                    "source": source,
                    "edition": edition_label,
                }
            )
    return articles


def _deduplicate_articles(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for art in articles:
        norm_title = re.sub(r"\W+", "", art["title"].lower())[:60]
        if norm_title in seen or art["link"] in seen:
            continue
        seen.add(norm_title)
        seen.add(art["link"])
        unique.append(art)
    return unique


def rank_and_sort_evidence(
    clean_claim: str,
    articles: list[dict[str, Any]],
    time_window: str = "",
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """
    Deduplicates and ranks retrieved English + Tamil headlines.
    For time-sensitive queries ('1d', '3d', '7d'), newest articles come first.
    """
    unique = _deduplicate_articles(articles)
    if not unique:
        return []

    # Safe TF-IDF similarity for English titles (won't crash on Tamil-only text)
    scores = [0.0] * len(unique)
    try:
        corpus = [clean_claim] + [a["title"] for a in unique]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(corpus)
        raw_scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
        scores = [round(float(s) * 100, 1) for s in raw_scores]
    except ValueError:
        pass

    ranked = []
    for article, score in zip(unique, scores):
        enriched = dict(article)
        enriched["similarity"] = score
        ranked.append(enriched)

    if time_window in {"1d", "3d", "7d"}:
        # Prioritize breaking/newest coverage first, then similarity
        ranked.sort(key=lambda x: (x["published_ts"], x["similarity"]), reverse=True)
    else:
        ranked.sort(key=lambda x: (x["similarity"], x["published_ts"]), reverse=True)

    return ranked[:top_k]


def generate_final_rag_verdict(
    user_text: str,
    understood_claim: str,
    detected_language: str,
    time_window: str,
    articles: list[dict[str, Any]],
    ml_genuine_prob: float,
    ml_fake_prob: float,
    now_ist: datetime,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Combines timestamped live English + Tamil news headlines with ML signals
    while strictly checking whether each article actually matches the requested date.
    """
    client = _get_genai_client(api_key)
    if client is None:
        return {
            "verdict": "UNVERIFIED",
            "confidence": "Low",
            "simple_explanation": "Add your GEMINI_API_KEY in .env / Streamlit Secrets to enable live date-aware verification.",
        }

    today_str = now_ist.strftime("%A, %d %B %Y, %I:%M %p IST")
    news_context = "\n".join(
        f"- [{a['edition']}] {a['title']} | Source: {a['source']} | Published: {a['published']}"
        for a in articles
    ) or "No live news articles were returned."

    recency_note = (
        f"YES (user asked about a recent time window: last {time_window})."
        if time_window
        else "No specific date/recency word detected."
    )

    prompt = f"""
You are TruthLens AI, a strict, date-aware real-time fact-checker.

CURRENT DATE & TIME IN INDIA: {today_str}
User's original input: \"\"\"{user_text[:1500]}\"\"\"
Understood claim: {understood_claim}
Time-sensitive query? {recency_note}
Detected language: {detected_language}

Live English + Tamil Google News headlines (sorted newest first when time-sensitive):
{news_context}

Supporting ML writing-style model score (only measures English article style; unreliable on short questions or Tamil/Tanglish):
- Genuine style: {ml_genuine_prob * 100:.1f}%
- Fake/sensational style: {ml_fake_prob * 100:.1f}%

CRITICAL RULES:
1. Check every headline's exact Published date against CURRENT DATE ({today_str}).
2. NEVER treat an older incident (e.g., from 7–10 days ago) as confirmation of something the user says happened TODAY or THIS MORNING.
3. If the user asks about TODAY/THIS MORNING:
   - Return "REAL" ONLY if at least one headline was actually published today/within the last 24 hours and matches the claim.
   - If NO headline from today matches (even if an older story about the same city exists), return "UNVERIFIED" and explicitly state: (a) no matching report from today appeared in the retrieved RSS feeds yet (breaking local reports sometimes appear first on TV/YouTube before news feeds index them), AND (b) clearly mention the separate older incident's exact date so the user is not confused.
4. Do NOT hallucinate names or facts that are not in the retrieved headlines above.
5. Write a clear, friendly 2-4 sentence "simple_explanation" in the user's language:
   - "Tamil" -> natural Tamil
   - "Tanglish" -> simple Tanglish
   - "English" -> simple English

Return ONLY a valid JSON object with these exact keys:
- "verdict": "REAL", "FAKE", or "UNVERIFIED"
- "confidence": "High", "Medium", or "Low"
- "simple_explanation": string
"""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        data = _extract_json_block(response.text or "")
        verdict = str(data.get("verdict", "UNVERIFIED")).upper()
        if verdict not in {"REAL", "FAKE", "UNVERIFIED"}:
            verdict = "UNVERIFIED"
        return {
            "verdict": verdict,
            "confidence": data.get("confidence", "Medium"),
            "simple_explanation": data.get("simple_explanation", "Could not generate explanation."),
        }
    except Exception as exc:
        return {
            "verdict": "UNVERIFIED",
            "confidence": "Low",
            "simple_explanation": f"AI reasoning encountered an error: {exc}",
        }


def verify_claim_end_to_end(
    user_text: str,
    ml_genuine_prob: float,
    ml_fake_prob: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Full date-aware, bilingual (English + Tamil) live RAG verification pipeline."""
    now_ist = _now_ist()
    query_info = prepare_multilingual_query(user_text, now_ist=now_ist, api_key=api_key)

    en_query = query_info["search_query_en"]
    ta_query = query_info["search_query_ta"]
    time_window = query_info["time_window"]

    articles: list[dict[str, Any]] = []
    # 1. Fetch fresh English + Tamil Google News RSS (with time filter if detected)
    articles.extend(
        fetch_google_news_rss(
            en_query,
            now_ist=now_ist,
            time_window=time_window,
            hl="en-IN",
            gl="IN",
            ceid="IN:en",
            edition_label="EN",
        )
    )
    if ta_query:
        articles.extend(
            fetch_google_news_rss(
                ta_query,
                now_ist=now_ist,
                time_window=time_window,
                hl="ta",
                gl="IN",
                ceid="IN:ta",
                edition_label="TA",
            )
        )

    # 2. Fallback: if a strict 1d/3d window returned nothing, widen the search
    #    (articles keep their exact age labels so Gemini will NOT confuse dates)
    used_fallback = False
    if not articles and time_window:
        used_fallback = True
        articles.extend(
            fetch_google_news_rss(en_query, now_ist=now_ist, time_window="", hl="en-IN", gl="IN", ceid="IN:en", edition_label="EN")
        )
        if ta_query:
            articles.extend(
                fetch_google_news_rss(ta_query, now_ist=now_ist, time_window="", hl="ta", gl="IN", ceid="IN:ta", edition_label="TA")
            )

    top_matches = rank_and_sort_evidence(
        query_info["understood_claim"],
        articles,
        time_window=time_window,
        top_k=8,
    )

    final_verdict = generate_final_rag_verdict(
        user_text=user_text,
        understood_claim=query_info["understood_claim"],
        detected_language=query_info["detected_language"],
        time_window=time_window,
        articles=top_matches,
        ml_genuine_prob=ml_genuine_prob,
        ml_fake_prob=ml_fake_prob,
        now_ist=now_ist,
        api_key=api_key,
    )

    display_query = en_query + (f" when:{time_window}" if time_window and not used_fallback else "")
    if ta_query:
        display_query += f" | {ta_query}"

    return {
        "detected_language": query_info["detected_language"],
        "understood_claim": query_info["understood_claim"],
        "query_used": display_query,
        "verdict": final_verdict["verdict"],
        "confidence": final_verdict["confidence"],
        "simple_explanation": final_verdict["simple_explanation"],
        "articles": top_matches,
    }
