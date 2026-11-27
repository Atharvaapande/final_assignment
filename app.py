import os
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
import gradio as gr
import requests
import pandas as pd
from dotenv import load_dotenv
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.groq import Groq

from agents.mathAgent import math_solving
from agents.webSearchAgent import run_research
from tools.docsTool import use_docs_agent
from tools.audioTool import analyze_audio
from tools.vissionTool import analyze_image
from tools.chessTool import get_best_chess_move

load_dotenv()


def _noop():
    return None

# (Keep Constants as is)
# --- Constants ---
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"

# --- Basic Agent Definition ---
# ----- THIS IS WERE YOU CAN BUILD WHAT YOU WANT ------
def attach_file_if_needed(api_url: str, task_id: str, file_name: str, question_text: str) -> str:
    """Downloads task attachment if present and appends local path to the question."""
    if not file_name:
        return question_text
    os.makedirs("downloads", exist_ok=True)
    local_path = os.path.join("downloads", file_name).replace("\\", "/")
    if not os.path.exists(local_path):
        r = requests.get(f"{api_url}/files/{task_id}", timeout=30)
        r.raise_for_status()
        with open(local_path, "wb") as f:
            f.write(r.content)
    return f"{question_text}\n\nAttached file path: {local_path}"

MANAGER_PROMPT = """You are the Manager Agent coordinating specialized tools and sub-agents to solve GAIA benchmark questions.

AVAILABLE TOOLS & AGENTS:
1. `run_research(question)`: For factual web research, Wikipedia lookups, and reading webpages/PDFs.
2. `math_solving(problem)`: For math, logic puzzles, set/table operations, or Python calculations.
3. `use_docs_agent(file_path, problem)`: For reading and analyzing attached .py, .xlsx, .csv, .pdf, or .docx files.
4. `analyze_audio(file_path, question)`: For transcribing and answering questions about attached .mp3/.wav audio files.
5. `analyze_image(img_path, question)`: For analyzing attached .png/.jpg images.
6. `get_best_chess_move(fen)`: For finding the winning chess move in algebraic notation from a FEN string.

MULTI-STEP WORKFLOWS:
- **Chess Position Image**: First call `analyze_image(img_path, "Extract the exact FEN string of this chessboard position. Pay attention to whose turn it is ('w' or 'b'). Return ONLY the FEN string.")`, then pass that FEN to `get_best_chess_move(fen)`.
- **Attached Files**: When `Attached file path: <path>` is in the prompt, route it to the matching file tool (`use_docs_agent`, `analyze_audio`, or `analyze_image`).
- **Pure Reasoning / Text Puzzles** (e.g. reversed text, botanical classification): Answer directly without unnecessary tool calls.

OUTPUT FORMAT (CRITICAL — EXACT MATCH):
- Return ONLY the exact, bare answer string and NOTHING ELSE.
- NO sentences, NO explanations, NO "FINAL ANSWER:" prefix, NO markdown (**bold**, `code`, quotes), NO trailing period.
"""


class ManagerAgent:
    def __init__(self):
        llm = Groq(
            model="qwen/qwen3.8-27b",
            api_key=os.getenv("GROQ_API"),
            temperature=0,
        )
        self.agent = FunctionAgent(
            name="ManagerAgent",
            description="Coordinates specialist tools and sub-agents to answer questions.",
            tools=[
                run_research,
                math_solving,
                use_docs_agent,
                analyze_audio,
                analyze_image,
                get_best_chess_move,
            ],
            llm=llm,
            system_prompt=MANAGER_PROMPT,
            streaming=False,
            verbose=False,
        )

    async def _arun(self, question: str) -> str:
        resp = await self.agent.run(user_msg=question)
        return str(resp).strip().strip("*`\"' ")

    def __call__(self, question: str) -> str:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._arun(question))
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self._arun(question)).result()

def run_local_test(limit: int = 5):
    """Fetches questions, downloads attachments, runs agent, and returns table WITHOUT submitting."""
    agent = ManagerAgent()
    questions_data = requests.get(f"{DEFAULT_API_URL}/questions", timeout=15).json()
    subset = questions_data[:int(limit)]
    total = len(subset)

    results_log = []
    for idx, item in enumerate(subset, 1):
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            continue
        print(f"\n[{idx}/{total}] Running ({task_id[:8]}): {question_text[:80]}...", flush=True)
        t0 = time.time()
        try:
            question_text = attach_file_if_needed(DEFAULT_API_URL, task_id, item.get("file_name", ""), question_text)
            ans = agent(question_text)
        except Exception as e:
            ans = f"AGENT ERROR: {e}"
        print(f"[{idx}/{total}] Answer ({time.time() - t0:.1f}s): {ans}", flush=True)
        results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": ans})

    return f"Local test finished ({len(results_log)} questions). Not submitted.", pd.DataFrame(results_log)

def run_and_submit_all( profile: gr.OAuthProfile | None):
    """
    Fetches all questions, runs the BasicAgent on them, submits all answers,
    and displays the results.
    """
    # --- Determine HF Space Runtime URL and Repo URL ---
    space_id = os.getenv("SPACE_ID") # Get the SPACE_ID for sending link to the code

    if profile:
        username= f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"
    submit_url = f"{api_url}/submit"

    # 1. Instantiate Agent ( modify this part to create your agent)
    try:
        agent = ManagerAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None
    # In the case of an app running as a hugging Face space, this link points toward your codebase ( usefull for others so please keep it public)
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
             print("Fetched questions list is empty.")
             return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
         print(f"Error decoding JSON response from questions endpoint: {e}")
         print(f"Response text: {response.text[:500]}")
         return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run your Agent
    results_log = []
    answers_payload = []
    total = len(questions_data)
    print(f"Running agent on {total} questions...", flush=True)
    for idx, item in enumerate(questions_data, 1):
        task_id = item.get("task_id")
        question_text = item.get("question")
        if not task_id or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}", flush=True)
            continue
        print(f"\n[{idx}/{total}] Running ({task_id[:8]}): {question_text[:80]}...", flush=True)
        t0 = time.time()
        try:
            question_text = attach_file_if_needed(api_url, task_id, item.get("file_name", ""), question_text)
            submitted_answer = agent(question_text)
            print(f"[{idx}/{total}] Answer ({time.time() - t0:.1f}s): {submitted_answer}", flush=True)
            answers_payload.append({"task_id": task_id, "submitted_answer": submitted_answer})
            results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": submitted_answer})
        except Exception as e:
             print(f"[{idx}/{total}] Error ({time.time() - t0:.1f}s): {e}", flush=True)
             results_log.append({"Task ID": task_id, "Question": question_text, "Submitted Answer": f"AGENT ERROR: {e}"})

    if not answers_payload:
        print("Agent did not produce any answers to submit.")
        return "Agent did not produce any answers to submit.", pd.DataFrame(results_log)

    # 4. Prepare Submission 
    submission_data = {"username": username.strip(), "agent_code": agent_code, "answers": answers_payload}
    status_update = f"Agent finished. Submitting {len(answers_payload)} answers for user '{username}'..."
    print(status_update)

    # 5. Submit
    print(f"Submitting {len(answers_payload)} answers to: {submit_url}")
    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()
        result_data = response.json()
        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )
        print("Submission successful.")
        results_df = pd.DataFrame(results_log)
        return final_status, results_df
    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"
        status_message = f"Submission Failed: {error_detail}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.Timeout:
        status_message = "Submission Failed: The request timed out."
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except requests.exceptions.RequestException as e:
        status_message = f"Submission Failed: Network error - {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df
    except Exception as e:
        status_message = f"An unexpected error occurred during submission: {e}"
        print(status_message)
        results_df = pd.DataFrame(results_log)
        return status_message, results_df


# --- Build Gradio Interface using Blocks ---
with gr.Blocks() as demo:
    gr.Markdown("# Basic Agent Evaluation Runner")
    gr.Markdown(
        """
        **Instructions:**

        1.  Please clone this space, then modify the code to define your agent's logic, the tools, the necessary packages, etc ...
        2.  Log in to your Hugging Face account using the button below. This uses your HF username for submission.
        3.  Click 'Run Evaluation & Submit All Answers' to fetch questions, run your agent, submit answers, and see the score.

        ---
        **Disclaimers:**
        Once clicking on the "submit button, it can take quite some time ( this is the time for the agent to go through all the questions).
        This space provides a basic setup and is intentionally sub-optimal to encourage you to develop your own, more robust solution. For instance for the delay process of the submit button, a solution could be to cache the answers and submit in a seperate action or even to answer the questions in async.
        """
    )

    gr.LoginButton()

    with gr.Row():
        test_limit = gr.Number(value=5, label="Local Test Limit", precision=0, minimum=1, maximum=20)
        test_button = gr.Button("Test Locally (No Submit)")
        run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")

    status_output = gr.Textbox(label="Run Status / Submission Result", lines=5, interactive=False)
    # Removed max_rows=10 from DataFrame constructor
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    test_button.click(
        fn=run_local_test,
        inputs=[test_limit],
        outputs=[status_output, results_table]
    )
    run_button.click(
        fn=run_and_submit_all,
        outputs=[status_output, results_table]
    )

if __name__ == "__main__":
    print("\n" + "-"*30 + " App Starting " + "-"*30)
    # Check for SPACE_HOST and SPACE_ID at startup for information
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID") # Get SPACE_ID at startup

    if space_host_startup:
        print(f"✅ SPACE_HOST found: {space_host_startup}")
        print(f"   Runtime URL should be: https://{space_host_startup}.hf.space")
    else:
        print("ℹ️  SPACE_HOST environment variable not found (running locally?).")

    if space_id_startup: # Print repo URLs if SPACE_ID is found
        print(f"✅ SPACE_ID found: {space_id_startup}")
        print(f"   Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(f"   Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main")
    else:
        print("ℹ️  SPACE_ID environment variable not found (running locally?). Repo URL cannot be determined.")

    print("-"*(60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for Basic Agent Evaluation...")
    demo.launch(debug=True, share=False)