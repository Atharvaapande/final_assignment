import os
import base64
import mimetypes
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
_client = Groq(api_key=os.getenv("GROQ_API"))

def analyze_image(img_path: str, question: str) -> str:
    """Analyzes an image file and returns the exact, concise answer to the question."""
    try:
        mime_type, _ = mimetypes.guess_type(img_path)
        mime_type = mime_type or "image/png"

        with open(img_path, "rb") as f:
            b64_img = base64.b64encode(f.read()).decode("utf-8")

        resp = _client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": "Analyze the image carefully and answer ONLY with the exact, bare answer (no sentences, no markdown, no extra text)."
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
                    ],
                },
            ],
        )
        return resp.choices[0].message.content.strip().strip("*`\"' ")
    except Exception as e:
        return f"Image analysis failed: {e}"