import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel

load_dotenv()

math_agent = CodeAgent(
    tools=[],
    model=LiteLLMModel(
        model_id="groq/openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API"),
        temperature=0.1,
    ),
    additional_authorized_imports=["numpy", "pandas", "math", "openpyxl"],
    instructions=(
        "Write concise, bug-free Python code and execute it in Step 1 using only the allowed packages. "
        "Always end your code with final_answer(...) on the first attempt without unnecessary comments. "
        "EXACT MATCH FORMATTING: pass ONLY the exact, bare answer string to final_answer(...) "
        "(no full sentences, no explanations, no markdown bold/backticks/quotes, no trailing period; e.g. '4' or 'b, e')."
    ),
    max_steps=4
)

def math_solving(problem: str) -> str:
    """
    Solves any type of mathematical questions
    Args:
    problem (str): The mathematical problem to solve
    Return:
    str | any: The result of the solved mathematical problem
    """
    result = math_agent.run(problem)
    return str(result).strip().strip("*`\"' ")