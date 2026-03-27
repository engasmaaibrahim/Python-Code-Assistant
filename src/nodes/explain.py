import os
from openai import OpenAI

def explain_code_node(state):
    code = state["input"]
    gemini_client = OpenAI(api_key=os.getenv("GEMINI_API_KEY"), base_url="https://generativelanguage.googleapis.com/v1beta")
    response = gemini_client.chat.completions.create(
        model="models/gemini-1.5-flash",
        messages=[
            {"role": "system", "content": "You are a helpful Python code explainer."},
            {"role": "user", "content": f"Explain the following Python code:\n{code}"}
        ],
        temperature=0.4,
        max_tokens=500
    )
    return {"messages": [{"role": "assistant", "content": response.choices[0].message.content}]}
