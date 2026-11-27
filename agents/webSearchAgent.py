import os
import sys
import asyncio
from concurrent.futures import ThreadPoolExecutor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.groq import Groq
from tools.wikipediaTool import search_wikipedia, read_wikipedia_page
from tools.webSearchTool import web_search, visit_webpage

load_dotenv()

SYSTEM_PROMPT = """You are a general-purpose factual research agent.
Your goal is to answer questions accurately in as few steps as possible using the available tools.

RESEARCH WORKFLOW:
1. Understand the question:
   - Identify the exact entity, event, person, date, location, relationship, or fact being requested.
   - Identify any constraints such as a year, month, category, ranking, or specific source.
2. Discover relevant information:
   - Use `web_search` or `search_wikipedia` with concise keywords.
   - `search_wikipedia` returns both articles AND Wikipedia project pages (lists, logs, archives, nomination pages).
   - Do not assume a search-result snippet contains enough evidence.
3. Inspect the source carefully:
   - Use `read_wikipedia_page(page_title, filter_keyword)` to inspect relevant pages.
   - ALWAYS pass `filter_keyword` (e.g. a month/year, section heading, or topic) when reading large list/log pages.
   - When information is presented in a table, inspect its headers and all relevant rows.
   - Stop immediately once the evidence clearly answers the question; do not make redundant searches.
4. Verify and answer (CRITICAL — EXACT MATCH FORMATTING):
   - Make sure the evidence directly supports the requested fact.
   - Output ONLY the exact, bare answer string and NOTHING ELSE.
   - NO full sentences, NO explanations, NO reasoning, NO "FINAL ANSWER:" prefix.
   - NO markdown formatting (no **bold**, no *italics*, no `code`, no quotes, no trailing period).
   - Examples: output `FunkMonk` (not `The nominator is **FunkMonk**.`), output `42` (not `42.`), output `b, e` (if asked for a comma-separated list).
"""

llm = Groq(
    model="qwen/qwen3.8-27b",
    api_key=os.getenv("GROQ_API"),
    temperature=0,
)

web_search_agent = FunctionAgent(
    name="ResearchAgent",
    description="Researches factual questions using Tavily web search, webpage/PDF reader, and Wikipedia.",
    tools=[web_search, visit_webpage, search_wikipedia, read_wikipedia_page],
    llm=llm,
    system_prompt=SYSTEM_PROMPT,
    streaming=False,
    verbose=False,
)


async def _run_async(question: str) -> str:
    response = await web_search_agent.run(user_msg=question)
    text = str(response).strip()
    # Strip accidental markdown bold/backticks/surrounding quotes
    text = text.strip("*`\"' ")
    return text


def run_research(question: str) -> str:
    """Synchronous entry point for running the LlamaIndex research agent."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_run_async(question))
    # If an event loop is already running (e.g. inside Gradio/Jupyter), run in a worker thread
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _run_async(question)).result()


if __name__ == "__main__":
    question = "How many studio albums were published by Mercedes Sosa between 2000 and 2009 (included)? You can use the latest 2022 version of english wikipedia."
    print(run_research(question))
