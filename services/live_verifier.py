import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any

import requests
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

GEMINI_MODEL = "gemini-3.5-flash-lite"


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


def build_fallback_query(text: str, max_words: int = 10) -> str:
    """Fallback query cleaner when no Gemini API key is configured."""
    cleaned = re.sub(r"http\S+|www\.\S+", " ", text)
    cleaned = re.sub(
        r"\b(is this|fake or real|real or fake|true or false|unmaiya|poiyya|news|pls|please|check)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    words = [w for w in cleaned.split() if len(w) > 1]
    return " ".join(words[:max_words]).strip()


def prepare_multilingual_query(user_text: str, api_key: str | None = None) -> dict[str, str]:
    """
    Uses Gemini to understand English, Tamil, or Tanglish (even with typos),
    fix spelling, and create a clean English Google News search query.
    """
    client = _get_genai_client(api_key)
    if client is None:
        return {
            "search_query": build_fallback_query(user_text),
            "detected_language": "English",
            "understood_claim": user_text[:200],
        }

    prompt = f"""
You are a helpful fact-checking assistant.
The user entered the following text (it may be English with typos, Tamil, or Tanglish/Romanized Tamil, or a forwarded WhatsApp message):
\"\"\"{user_text[:1500]}\"\"\"

Return ONLY a valid JSON object with these exact keys:
- "detected_language": "English", "Tamil", or "Tanglish"
- "understood_claim": a short, clear 1-sentence English summary of what the user is asking or claiming (fix any spelling mistakes like 'gild' -> 'girl')
- "search_query": a clean 4 to 8 word English Google News search query to verify this claim (do NOT include words like 'fake', 'real', 'true', 'false', 'is it')
"""
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        data = _extract_json_block(response.text or "")
        return {
            "search_query": data.get("search_query") or build_fallback_query(user_text),
            "detected_language": data.get("detected_language") or "English",
            "understood_claim": data.get("understood_claim") or user_text[:200],
        }
    except Exception:
        return {
            "search_query": build_fallback_query(user_text),
            "detected_language": "English",
            "understood_claim": user_text[:200],
        }


def fetch_google_news_rss(
    query: str,
    max_results: int = 8,
    hl: str = "en-IN",
    gl: str = "IN",
    ceid: str = "IN:en",
) -> list[dict[str, str]]:
    """Fetches live news headlines from Google News RSS (no API key required)."""
    if not query.strip():
        return []

    encoded_query = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl={hl}&gl={gl}&ceid={ceid}"

    try:
        response = requests.get(url, timeout=10, headers={"User-Agent": "TruthLensAI/2.0"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except Exception:
        return []

    articles: list[dict[str, str]] = []
    for item in root.findall(".//item")[:max_results]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        source = (source_el.text or "Google News").strip() if source_el is not None else "Google News"

        if title and link:
            articles.append(
                {
                    "title": title,
                    "link": link,
                    "published": pub_date,
                    "source": source,
                }
            )
    return articles


def rank_evidence(clean_claim: str, articles: list[dict[str, str]], top_k: int = 5) -> list[dict[str, Any]]:
    """Ranks retrieved headlines by TF-IDF cosine similarity against the cleaned claim."""
    if not articles:
        return []

    corpus = [clean_claim] + [a["title"] for a in articles]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    ranked = []
    for article, score in zip(articles, scores):
        enriched = dict(article)
        enriched["similarity"] = round(float(score) * 100, 1)
        ranked.append(enriched)

    ranked.sort(key=lambda x: x["similarity"], reverse=True)
    return ranked[:top_k]


def generate_final_rag_verdict(
    user_text: str,
    understood_claim: str,
    detected_language: str,
    articles: list[dict[str, Any]],
    ml_genuine_prob: float,
    ml_fake_prob: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    Combines live Google News evidence + ML style score into ONE clear,
    user-friendly verdict in the user's own language (English, Tamil, or Tanglish).
    """
    client = _get_genai_client(api_key)
    if client is None:
        if articles and articles[0]["similarity"] >= 20.0:
            return {
                "verdict": "REAL",
                "confidence": "Medium",
                "simple_explanation": "Matching live news articles were found from news publishers. Add a Gemini API key in .env for full AI reasoning and Tamil/Tanglish support.",
            }
        return {
            "verdict": "UNVERIFIED",
            "confidence": "Low",
            "simple_explanation": "Add your free GEMINI_API_KEY in .env so TruthLens AI can read the live news articles, understand typos/Tamil/Tanglish, and give a single clear verdict.",
        }

    news_context = "\n".join(
        f"- {a['title']} (Source: {a['source']}, Date: {a['published']})"
        for a in articles
    ) or "No live news articles were found."

    prompt = f"""
You are TruthLens AI, a clear and trustworthy fact-checker for everyday users.

User's original input:
\"\"\"{user_text[:1500]}\"\"\"

Cleaned claim understood: {understood_claim}
Detected user language: {detected_language}

Live Google News headlines retrieved right now:
{news_context}

Supporting ML writing-style model score (Note: this model only checks English article writing style and can be inaccurate on short questions or Tamil/Tanglish):
- Genuine style: {ml_genuine_prob * 100:.1f}%
- Fake/sensational style: {ml_fake_prob * 100:.1f}%

Instructions:
1. Prioritize the LIVE GOOGLE NEWS headlines over the writing-style ML score when deciding if a real-world event actually happened.
2. Decide ONE final verdict:
   - "REAL" -> Multiple credible news headlines confirm this event/claim happened.
   - "FAKE" -> News headlines debunk it as a rumor/hoax, OR it is clearly a classic scam/chain forward with no credible news backing.
   - "UNVERIFIED" -> Not enough live news evidence to confirm or deny.
3. Write a simple, friendly 2-3 sentence explanation that a normal person can immediately understand.
   - If detected_language is "Tamil", write "simple_explanation" in clear, natural Tamil.
   - If detected_language is "Tanglish", write "simple_explanation" in clear, friendly Tanglish (or simple English + Tanglish).
   - If detected_language is "English", write "simple_explanation" in simple English.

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
    """Full multilingual RAG verification pipeline."""
    query_info = prepare_multilingual_query(user_text, api_key=api_key)
    raw_articles = fetch_google_news_rss(query_info["search_query"])
    top_matches = rank_evidence(query_info["understood_claim"], raw_articles, top_k=5)
    final_verdict = generate_final_rag_verdict(
        user_text=user_text,
        understood_claim=query_info["understood_claim"],
        detected_language=query_info["detected_language"],
        articles=top_matches,
        ml_genuine_prob=ml_genuine_prob,
        ml_fake_prob=ml_fake_prob,
        api_key=api_key,
    )

    return {
        "detected_language": query_info["detected_language"],
        "understood_claim": query_info["understood_claim"],
        "query_used": query_info["search_query"],
        "verdict": final_verdict["verdict"],
        "confidence": final_verdict["confidence"],
        "simple_explanation": final_verdict["simple_explanation"],
        "articles": top_matches,
    }
