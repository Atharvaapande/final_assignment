# agents/audioAgent.py
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
_client = Groq(api_key=os.getenv("GROQ_API"))

def analyze_audio(file_path: str, question: str) -> str:
    """Transcribes an audio file with Whisper and answers a question about it."""
    # 1. Transcribe with Whisper
    with open(file_path, "rb") as f:
        transcript = _client.audio.transcriptions.create(
            file=(os.path.basename(file_path), f.read()),
            model="whisper-large-v3-turbo",
            response_format="text",
        )

    # 2. Extract exact answer with a chat LLM
    resp = _client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        temperature=0,
        messages=[
            {"role": "system", "content": "Answer the question using ONLY the transcript. Return ONLY the exact bare answer (no sentences, no markdown)."},
            {"role": "user", "content": f"Transcript:\n{transcript}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content.strip().strip("*`\"' ")