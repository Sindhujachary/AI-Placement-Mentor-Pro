import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-2.5-flash")


def generate_answer_stream(question, context):

    # 🔥 prevent empty calls
    if not question or not context:
        yield "No input provided"
        return

    prompt = f"""
You are an AI Placement Mentor.

Context:
{context}

Question:
{question}

Answer clearly in points.
"""

    try:
        response = model.generate_content(prompt, stream=True)

        for chunk in response:
            if chunk.text:
                yield chunk.text

    except Exception as e:
        yield f"⚠️ API Error: {str(e)}"