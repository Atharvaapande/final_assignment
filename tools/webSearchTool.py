# tools/webSearchTool.py
import os
from dotenv import load_dotenv
from tavily import TavilyClient
from ddgs import DDGS

load_dotenv()

_BACKENDS = ["duckduckgo", "bing", "brave", "mojeek", "wikipedia"]


def _format_ddg(results: list) -> str:
    return "\n".join(
        f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body', '')[:400]}\n"
        for r in results
    )


def web_search(query: str) -> str:
    """Searches the web using Tavily (with DuckDuckGo fallback) and returns top results.

    Args:
        query: Search query or keywords.
    """
    tavily_key = os.getenv("TAVILY_API")
    if tavily_key:
        try:
            client = TavilyClient(api_key=tavily_key)
            response = client.search(query=query, max_results=4, search_depth="basic")
            results = response.get("results", [])
            if results:
                out = []
                for r in results:
                    out.append(
                        f"Title: {r.get('title')}\n"
                        f"URL: {r.get('url')}\n"
                        f"Content: {r.get('content', '')[:300]}\n"
                    )
                return "\n".join(out)
        except Exception as e:
            # Fall through to DuckDuckGo if Tavily fails
            pass

    errors = []
    candidates = [query]
    words = query.split()
    if len(words) > 4:
        candidates.append(" ".join(words[:4]))

    for q in candidates:
        for backend in _BACKENDS:
            try:
                results = list(DDGS().text(q, backend=backend, max_results=5))
                if results:
                    return f"Results for '{q}' (via {backend}):\n" + _format_ddg(results)
            except Exception as e:
                errors.append(f"{backend}: {type(e).__name__}")

    return (
        f"No web results for '{query}'. Try search_wikipedia instead, "
        f"or use different keywords. ({'; '.join(errors[:3])})"
    )


def visit_webpage(url: str) -> str:
    """Fetches and extracts clean text from a webpage or PDF URL.

    Args:
        url: The full http/https URL to read.
    """
    tavily_key = os.getenv("TAVILY_API")
    if tavily_key:
        try:
            client = TavilyClient(api_key=tavily_key)
            res = client.extract(urls=[url])
            results = res.get("results", [])
            if results and results[0].get("raw_content"):
                return results[0]["raw_content"][:4000]
        except Exception:
            pass

    try:
        import requests
        import re
        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            timeout=15,
        )
        r.raise_for_status()
        if "pdf" in r.headers.get("content-type", "").lower() or url.lower().endswith(".pdf"):
            import fitz
            doc = fitz.open(stream=r.content, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc[:5])
            return text[:4000]
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:4000]
    except Exception as e:
        return f"Failed to read URL '{url}': {e}"
