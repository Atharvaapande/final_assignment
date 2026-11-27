# tools/wikipediaTool.py
import requests
import re

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) (HFResearchAgent/1.0; mailto:eval_bot@university.edu)"
}
API_URL = "https://en.wikipedia.org/w/api.php"


def extract_relevant_content(raw: str, filter_keyword: str, max_chars: int = 6000) -> str:
    """Extract relevant Wikipedia content without losing its structural context.

    Priority:
    1. Match a section heading and return the complete section.
    2. If no heading matches, return the complete table containing the keyword.
    3. Otherwise, return surrounding paragraph/list context.
    """
    if not filter_keyword:
        return raw[:max_chars]

    keyword = filter_keyword.strip().lower()

    # 1. Try matching a complete section by its heading.
    headings = list(re.finditer(
        r"(?m)^(={2,6})\s*(.*?)\s*\1\s*$",
        raw
    ))
    for i, heading in enumerate(headings):
        heading_title = heading.group(2).strip().lower()
        if keyword in heading_title:
            section_start = heading.end()
            section_end = len(raw)
            current_level = len(heading.group(1))
            # Stop at the next heading of the same or higher level.
            for next_heading in headings[i + 1:]:
                next_level = len(next_heading.group(1))
                if next_level <= current_level:
                    section_end = next_heading.start()
                    break
            section = raw[section_start:section_end].strip()
            return f"== Section: {heading.group(2).strip()} ==\n" + section[:max_chars]

    # 2. If no heading matches, return the complete table
    # containing the keyword. This preserves related rows and headers.
    lines = raw.splitlines()
    table_start = False
    tables = []
    current_table = []
    for line in lines:
        if line.strip().startswith("{|"):
            table_start = True
            current_table = [line]
        elif table_start:
            current_table.append(line)
            if line.strip().startswith("|}"):
                table_str = "\n".join(current_table)
                if keyword in table_str.lower():
                    tables.append(table_str)
                table_start = False
                current_table = []

    if tables:
        return "\n\n".join(tables)[:max_chars]

    # 3. Fallback: return paragraphs containing the keyword
    paragraphs = raw.split("\n\n")
    matching_paragraphs = [p.strip() for p in paragraphs if keyword in p.lower()]
    if matching_paragraphs:
        return "\n\n".join(matching_paragraphs)[:max_chars]

    return raw[:max_chars]


def search_wikipedia(query: str) -> str:
    """Searches Wikipedia articles and project pages.

    Args:
        query: Short search query or keywords.
    """
    # Search articles (ns 0) and project pages (ns 4: logs, lists, FA candidates)
    # separately, so project pages are not buried under article results.
    sections = []
    for ns, label in (("0", "Articles"), ("4", "Wikipedia project pages (lists, logs, archives)")):
        try:
            params = {
                "action": "query",
                "list": "search",
                "srnamespace": ns,
                "srsearch": query,
                "srlimit": 5,
                "format": "json"
            }
            response = requests.get(API_URL, headers=HEADERS, params=params, timeout=20)
            response.raise_for_status()
            items = response.json().get("query", {}).get("search", [])
            if items:
                lines = [
                    f"- {item['title']}: {re.sub(r'<.*?>', '', item['snippet'])[:150]}"
                    for item in items
                ]
                sections.append(f"{label}:\n" + "\n".join(lines))
        except Exception as e:
            sections.append(f"{label}: search failed ({e})")

    return "\n\n".join(sections) if sections else "No Wikipedia results found."


def _compact_wikitext(raw: str) -> str:
    """Strip markup noise so pages use far fewer LLM tokens."""
    text = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)  # references
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)                  # [[link|label]] -> label
    text = re.sub(r'(?m)^\{\|.*$', "{|", text)                                      # table style attrs
    text = re.sub(r"(?m)^\|-\s*$\n?", "", text)                                     # table row separators
    text = re.sub(r'\s*(class|style|width|align)="[^"]*"', "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _suggest_titles(title: str) -> str:
    """When a page does not exist, return close matching titles.

    Tries title prefixes (dropping trailing words) so e.g. a non-existent
    'X promoted in November 2016' still suggests 'X promoted in 2016'.
    """
    try:
        words = title.split()
        for cut in range(len(words), max(len(words) - 4, 1), -1):
            prefix = " ".join(words[:cut])
            params = {"action": "opensearch", "search": prefix, "limit": 6,
                      "namespace": 4 if title.startswith("Wikipedia:") else 0, "format": "json"}
            data = requests.get(API_URL, headers=HEADERS, params=params, timeout=10).json()
            suggestions = data[1] if len(data) > 1 else []
            if suggestions:
                return ", ".join(f"'{s}'" for s in suggestions)
        return "none (use search_wikipedia)"
    except Exception:
        return "none (use search_wikipedia)"


def read_wikipedia_page(page_title: str, filter_keyword: str | None = None) -> str:
    """Reads a Wikipedia page (article or project page) and extracts relevant content.

    Args:
        page_title: Exact title of the Wikipedia page, as shown in search results.
        filter_keyword: Optional section heading, topic, phrase or date (e.g. a month and year) used to return only the matching section or table. Omit it to read the start of the page.
    """
    try:
        params = {
            "action": "parse",
            "page": page_title,
            "prop": "wikitext",
            "redirects": 1,
            "format": "json"
        }
        r = requests.get(API_URL, headers=HEADERS, params=params, timeout=15).json()
        if "error" in r:
            return (
                f"Page '{page_title}' not found ({r['error'].get('info', '')}). "
                f"Closest existing titles: {_suggest_titles(page_title)}"
            )

        raw = r.get("parse", {}).get("wikitext", {}).get("*", "")
        clean = _compact_wikitext(raw)

        if filter_keyword:
            return extract_relevant_content(clean, filter_keyword, max_chars=3000)
        return clean[:2500]

    except Exception as e:
        return f"Error reading page: {e}"
