import os
from dotenv import load_dotenv
from smolagents import CodeAgent, LiteLLMModel

load_dotenv()

math_agent = CodeAgent(
    tools=[],
    model=LiteLLMModel(
        model_id="groq/openai/gpt-oss-120b",
        api_key=os.getenv("GROQ_API"),
        temperature=0.1
    ),
    additional_authorized_imports=["numpy","pandas"],
    instructions="Write concise, bug-free Python code and execute it in Step 1, used only the required and allowed python packages to solve the given mathematical problem and answer directly don't give the explanation or steps just give the direct final answer, for example - question is 1+3 then give direct answer as - 4, don't explain anything or give the steps. Always end your code with final_answer(...) on the first attempt without unnecessary comments.",
    max_steps=4
)

def math_solving(problem: str) -> str | any:
    """
    Solves any type of mathematical questions
    Args:
    problem (str): The mathematical problem to solve
    Return:
    str | any: The result of the solved mathematical problem
    """
    result = math_agent.run(problem)
    return result