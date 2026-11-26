# tools/webSearchTool.py
from smolagents import tool
from ddgs import DDGS

@tool
def web_search(query: str) -> str:
    """Searches the web using concise keywords.

    Args:
        query: Short keywords (2-4 words) to search the web.
    """
    try:
        results = list(DDGS().text(query, backend="lite", max_results=3))
        if not results:
            return f"No results found for '{query}'."
        out = []
        for r in results:
            out.append(f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body')}\n")
        return "\n".join(out)
    except Exception as e:
        return f"Search error for '{query}': {e}"
