# tools/wikipediaTool.py
import requests
import re
from smolagents import tool

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) (HFResearchAgent/1.0; mailto:eval_bot@university.edu)"
}
API_URL = "https://en.wikipedia.org/w/api.php"

@tool
def search_wikipedia(query: str) -> str:
    """Searches Wikipedia across all articles, project pages, and candidate logs.

    Args:
        query: Short search query or keywords.
    """
    try:
        params = {
            "action": "query",
            "list": "search",
            "srnamespace": "*",
            "srsearch": query,
            "format": "json"
        }
        r = requests.get(API_URL, headers=HEADERS, params=params, timeout=10).json()
        items = r.get("query", {}).get("search", [])
        if not items:
            return f"No results found for '{query}'."
        titles = [f"- {it['title']}" for it in items[:6]]
        return "Found Wikipedia pages:\n" + "\n".join(titles)
    except Exception as e:
        return f"Search error: {e}"

@tool
def read_wikipedia_page(page_title: str, filter_keyword: str = "") -> str:
    """Reads the content of a specific Wikipedia page or section.

    Args:
        page_title: The exact title of the Wikipedia page (e.g. 'Wikipedia:Featured articles promoted in 2016').
        filter_keyword: Optional keyword to filter relevant paragraphs or table rows (e.g. 'November' or 'dinosaur').
    """
    try:
        params = {
            "action": "parse",
            "page": page_title,
            "prop": "wikitext",
            "format": "json"
        }
        r = requests.get(API_URL, headers=HEADERS, params=params, timeout=10).json()
        if "error" in r:
            return f"Error opening page '{page_title}': {r['error'].get('info', 'Not found')}"
            
        raw = r.get("parse", {}).get("wikitext", {}).get("*", "")
        # Clean basic wikitext syntax
        clean = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
        clean = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", clean)

        if filter_keyword:
            keyword_lower = filter_keyword.lower()
            matching_lines = [line for line in clean.split("\n") if keyword_lower in line.lower()]
            if matching_lines:
                return f"Matching lines on page '{page_title}' for keyword '{filter_keyword}':\n" + "\n".join(matching_lines[:30])
        
        return f"Content of '{page_title}':\n" + clean[:3500]
    except Exception as e:
        return f"Error reading page: {e}"
