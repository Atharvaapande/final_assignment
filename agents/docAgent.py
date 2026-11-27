import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel

load_dotenv()

docAgent = CodeAgent(
    tools=[],
    model=LiteLLMModel(
        model_id="groq/openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API"),
        temperature=0,
    ),
    max_steps=4,
    instructions="""
You are an expert document, code, and spreadsheet analyzer agent.
Generate concise Python code using the authorized libraries to read the provided file and answer the question.
Always end with final_answer(...) passing ONLY the exact, bare answer (no explanation, no sentences, no markdown).
""",
    additional_authorized_imports=["fitz", "pymupdf", "docx", "openpyxl", "pandas", "csv", "json"],
)