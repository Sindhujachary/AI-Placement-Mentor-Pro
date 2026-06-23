from transformers import pipeline

# Load model once
generator = pipeline("text-generation", model="gpt2")


def generate_answer(question, context):

    prompt = f"""
You are an AI Placement Mentor.

Use the context below to answer the question clearly.

Context:
{context}

Question:
{question}

Give a structured, interview-ready answer.
"""

    output = generator(
        prompt,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7
    )

    text = output[0]["generated_text"]

    return text.replace(prompt, "").strip()