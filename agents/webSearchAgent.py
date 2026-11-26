import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel
from tools.wikipediaTool import search_wikipedia, read_wikipedia_page
from tools.webSearchTool import web_search

load_dotenv()

web_search_agent = CodeAgent(
    tools=[search_wikipedia, read_wikipedia_page, web_search],
    model=LiteLLMModel(
        model_id="groq/openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API"),
        temperature=0.0
    ),
    max_steps=5,
    instructions="""
You are an expert factual research agent.
Use your tools to find accurate facts:
1. First use `search_wikipedia` or `web_search` with short keywords to discover the relevant page titles or article names.
2. Use `read_wikipedia_page(page_title=..., filter_keyword=...)` to inspect the exact section or table rows from that page.
3. Finish by calling `final_answer(...)` with only the concise, direct answer (e.g., the person's name or username).
"""
)

if __name__ == "__main__":
    result = web_search_agent.run("Who nominated the only Featured Article on English Wikipedia about a dinosaur that was promoted in November 2016?")
    print("\nResult:", result)
